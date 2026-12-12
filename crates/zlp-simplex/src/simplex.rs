// Copyright (c) 2026 Liyan Zhao <i@zly2006.me>
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

//! Dual simplex LP solver with DSE/Devex pricing, BFRT, equilibration scaling and Markowitz+FT LU.

use crate::dual_rhs::{DualDevex, DualRhs};
use crate::dual_row::{DualRow, INF, NONBASIC_MOVE_FREE};
use crate::factor::{LuFactor, copy_solve_rhs};
use crate::incremental::{BasisSnapshot, certifies_infeasibility, certifies_primal_ray};
use crate::ipm_form::ProductSum;
use crate::matrix::SparseMatrix;
use crate::mps::LpModel;
use crate::primal::{
    PrimalPricing, alternate_entering, crash_start_basis, crash_start_basis_zero_cost,
    restore_logical_basis,
};
use crate::scaling::Scaling;
use crate::vector::{Bounds, SparseVec};
use std::cell::RefCell;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

thread_local! {
    static SIMPLEX_CANCEL_FLAG: RefCell<Option<Arc<AtomicBool>>> = const { RefCell::new(None) };
}

/// Run `f` with a thread-local cooperative cancellation flag observed directly
/// by native dual/primal simplex pivot loops (and crossover warm simplex).
pub fn with_cancel_flag<R>(flag: Option<Arc<AtomicBool>>, f: impl FnOnce() -> R) -> R {
    struct Guard(Option<Arc<AtomicBool>>);
    impl Drop for Guard {
        fn drop(&mut self) {
            SIMPLEX_CANCEL_FLAG.with(|cell| {
                *cell.borrow_mut() = self.0.take();
            });
        }
    }
    let prev = SIMPLEX_CANCEL_FLAG.with(|cell| cell.replace(flag));
    let _guard = Guard(prev);
    f()
}

pub(crate) fn current_cancel_flag() -> Option<Arc<AtomicBool>> {
    SIMPLEX_CANCEL_FLAG.with(|cell| cell.borrow().clone())
}

pub fn has_cancel_flag() -> bool {
    SIMPLEX_CANCEL_FLAG.with(|cell| cell.borrow().is_some())
}

pub(crate) fn is_cancelled() -> bool {
    SIMPLEX_CANCEL_FLAG.with(|cell| {
        cell.borrow()
            .as_ref()
            .is_some_and(|flag| flag.load(Ordering::Relaxed))
    })
}

/// HiGHS 1.16.1 HEkkControl.cpp: compare the extra DSE solve with the
/// densest ordinary solve/PRICE result, using zero-initialized 0.05 EWMAs.
#[derive(Default)]
struct DseDensitySwitch {
    ftran_density: f64,
    btran_density: f64,
    pivot_row_density: f64,
    dse_density: f64,
    costly_iterations: usize,
    assessed_iteration: usize,
}

impl DseDensitySwitch {
    fn smooth(average: &mut f64, density: f64) {
        *average = 0.95 * *average + 0.05 * density;
    }

    fn should_switch(&mut self, iterations: usize, total_variables: usize) -> bool {
        // Numerical rebuilds can reprice the same iteration. Count it once.
        if iterations <= self.assessed_iteration {
            return false;
        }
        self.assessed_iteration = iterations;
        let ordinary_density = self
            .btran_density
            .max(self.ftran_density)
            .max(self.pivot_row_density);
        let costly = ordinary_density > 0.0
            && self.dse_density > 0.01
            && (self.dse_density / ordinary_density).powi(2) > 1000.0;
        if costly {
            self.costly_iterations += 1;
        }
        costly
            && self.costly_iterations as f64 > 0.05 * iterations as f64
            // On a million-variable LP the size-based warmup alone would
            // require 100,000 pivots. Two thousand individually costly
            // solves also provide a sample, independently of the LP size.
            && (iterations as f64 > 0.1 * total_variables as f64 || self.costly_iterations >= 2048)
    }
}

/// A recent dense solve can keep the rolling mean high for many pivots. If
/// both halves of the last solve were sparse and this RHS is tiny, let the
/// factorizer try bounded symbolic reach again.
pub(crate) fn pivot_solve_history(
    rows: usize,
    input: usize,
    last_support: usize,
    mean: f64,
) -> f64 {
    if rows >= 4096 && input <= rows / 256 && last_support <= rows / 64 {
        mean.min(last_support as f64 / rows as f64)
    } else {
        mean
    }
}

/// Deterministic xorshift64* generator shared by tie breaking, pricing, and perturbation.
#[inline]
pub(crate) fn xorshift64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    x.wrapping_mul(0x2545F4914F6CDD1D)
}

/// Scaled CSC values and unified `[0..num_col)` structural + `[num_col..tot_num)` logical bounds/costs.
pub(crate) struct ScaledModel {
    pub(crate) scaling: Scaling,
    pub(crate) a_value: Vec<f64>,
    pub(crate) orig_bounds: Vec<Bounds>,
    pub(crate) orig_cost: Vec<f64>,
    pub(crate) row_lb: Vec<f64>,
    pub(crate) row_ub: Vec<f64>,
}

/// Copy and optionally equilibrate `orig`, then build the unified variable representation:
/// `0..num_col` structural variables `x_j` and `num_col..tot_num` logical variables `s_i`
/// satisfying `A x + s = 0` (`s_i in [-row_ub[i], -row_lb[i]]`, cost `0`).
pub(crate) fn prepare_scaled_model(orig: &LpModel, enable_scaling: bool) -> ScaledModel {
    let (num_row, num_col) = (orig.num_row, orig.num_col);
    let tot_num = num_row + num_col;
    let mut a_value = orig.a_value.clone();
    let mut col_cost = orig.col_cost.clone();
    let mut col_lb = orig.col_lb.clone();
    let mut col_ub = orig.col_ub.clone();
    let mut row_lb = orig.row_lb.clone();
    let mut row_ub = orig.row_ub.clone();
    let scaling = if enable_scaling && num_row > 0 && num_col > 0 {
        let s = Scaling::compute_equilibration(
            num_row,
            num_col,
            &orig.a_start,
            &orig.a_index,
            &orig.a_value,
        );
        s.apply(
            num_row,
            num_col,
            &orig.a_start,
            &orig.a_index,
            &mut a_value,
            &mut col_cost,
            &mut col_lb,
            &mut col_ub,
            &mut row_lb,
            &mut row_ub,
        );
        s
    } else {
        Scaling::identity(num_row, num_col)
    };
    let mut orig_bounds = vec![Bounds::FREE; tot_num];
    let mut orig_cost = vec![0.0; tot_num];
    for c in 0..num_col {
        orig_bounds[c] = Bounds::new(col_lb[c], col_ub[c]);
    }
    orig_cost[..num_col].copy_from_slice(&col_cost[..num_col]);
    for r in 0..num_row {
        let lb = if row_ub[r] >= INF * 0.5 {
            -INF
        } else {
            -row_ub[r]
        };
        let ub = if row_lb[r] <= -INF * 0.5 {
            INF
        } else {
            -row_lb[r]
        };
        orig_bounds[num_col + r] = Bounds::new(lb, ub);
    }
    ScaledModel {
        scaling,
        a_value,
        orig_bounds,
        orig_cost,
        row_lb,
        row_ub,
    }
}

/// Amortized deadline + cooperative cancellation check for simplex pivot loops.
pub(crate) struct StopCheck<'a> {
    deadline: Option<Instant>,
    cancel: Option<&'a AtomicBool>,
    tls_cancel: Option<Arc<AtomicBool>>,
    countdown: u32,
}

impl<'a> StopCheck<'a> {
    pub(crate) fn new(deadline: Option<Instant>, cancel: Option<&'a AtomicBool>) -> Self {
        Self {
            deadline,
            cancel,
            tls_cancel: current_cancel_flag(),
            countdown: 0,
        }
    }

    #[inline]
    pub(crate) fn is_stopped(&mut self) -> bool {
        if self.cancel.is_some_and(|f| f.load(Ordering::Relaxed))
            || self
                .tls_cancel
                .as_ref()
                .is_some_and(|f| f.load(Ordering::Relaxed))
        {
            return true;
        }
        if let Some(end) = self.deadline {
            if self.countdown == 0 {
                self.countdown = 63;
                return Instant::now() >= end;
            }
            self.countdown -= 1;
        }
        false
    }
}

/// Construct a failed or timed-out `SolveResult` with NaN residuals and elapsed time.
pub(crate) fn failed_solve_result(
    status: LpStatus,
    num_col: usize,
    iterations: usize,
    mut profile: SimplexProfile,
    start: Instant,
) -> SolveResult {
    profile.total_secs = start.elapsed().as_secs_f64();
    SolveResult {
        status,
        objective: f64::NAN,
        iterations,
        primal_residual: f64::NAN,
        dual_residual: f64::NAN,
        col_value: vec![0.0; num_col],
        profile,
    }
}

/// Dot product of two sparse vectors, iterating over the shorter support.
#[inline]
pub(crate) fn sparse_dot(a: &SparseVec, b: &SparseVec) -> f64 {
    let (short, other) = if a.count <= b.count { (a, b) } else { (b, a) };
    short.index[..short.count]
        .iter()
        .map(|&i| short.array[i] * other.array[i])
        .sum()
}

/// Copy sparse vector support and values from `src` into an empty/cleared `dst`.
#[inline]
pub(crate) fn copy_sparse(src: &SparseVec, dst: &mut SparseVec) {
    dst.clear();
    for &r in &src.index[..src.count] {
        dst.array[r] = src.array[r];
    }
    dst.index[..src.count].copy_from_slice(&src.index[..src.count]);
    dst.count = src.count;
}

/// Apply `dst -= scale * src` using a dense scan when `src` is >= 50% full and
/// 4-way unrolled indexed updates otherwise.
#[inline]
pub(crate) fn sparse_sub_scaled(dst: &mut [f64], src: &SparseVec, scale: f64) {
    let n = dst.len();
    let arr = &src.array[..n];
    if src.count * 2 >= n {
        for (d, &a) in dst.iter_mut().zip(arr) {
            *d -= scale * a;
        }
    } else {
        let (chunks, rem) = src.index[..src.count].as_chunks::<4>();
        for c in chunks {
            dst[c[0]] -= scale * arr[c[0]];
            dst[c[1]] -= scale * arr[c[1]];
            dst[c[2]] -= scale * arr[c[2]];
            dst[c[3]] -= scale * arr[c[3]];
        }
        for &i in rem {
            dst[i] -= scale * arr[i];
        }
    }
}

/// Dot product of structural or logical column `col` with dense `vector`.
#[inline]
pub(crate) fn column_dot(matrix: &SparseMatrix, col: usize, vector: &[f64]) -> f64 {
    if col >= matrix.num_col {
        return vector[col - matrix.num_col];
    }
    let (start, end) = (matrix.a_start[col], matrix.a_start[col + 1]);
    let (idx_chunks, idx_rem) = matrix.a_index[start..end].as_chunks::<4>();
    let (val_chunks, val_rem) = matrix.a_value[start..end].as_chunks::<4>();
    let (mut s0, mut s1, mut s2, mut s3) = (0.0, 0.0, 0.0, 0.0);
    for (ic, vc) in idx_chunks.iter().zip(val_chunks) {
        s0 += vc[0] * vector[ic[0] as usize];
        s1 += vc[1] * vector[ic[1] as usize];
        s2 += vc[2] * vector[ic[2] as usize];
        s3 += vc[3] * vector[ic[3] as usize];
    }
    let mut dot = (s0 + s1) + (s2 + s3);
    for (&r, &v) in idx_rem.iter().zip(val_rem) {
        dot += v * vector[r as usize];
    }
    dot
}

/// Update DSE edge weights (and optionally `basic_primal -= theta_primal * aq` in the same cache pass)
/// from `cross_arr` (either permuted via `col_to_row` when `unpermuted_perm` is `Some`, or direct).
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_dse_weights(
    aq: &SparseVec,
    row_out: usize,
    inv_ap: f64,
    w_p: f64,
    cross_arr: &[f64],
    unpermuted_perm: Option<&[u32]>,
    weights: &mut [f64],
    mut basic_primal: Option<(&mut [f64], f64)>,
) {
    let n = weights.len();
    let aq_arr = &aq.array[..n];
    if aq.count * 2 >= n {
        match (&mut basic_primal, unpermuted_perm) {
            (Some((primal, step)), Some(c2r)) => {
                let s = *step;
                let primal = &mut primal[..n];
                let c2r = &c2r[..n];
                for r in 0..n {
                    let a = aq_arr[r];
                    if a != 0.0 {
                        primal[r] -= s * a;
                        let ratio = a * inv_ap;
                        weights[r] = (weights[r] - 2.0 * ratio * cross_arr[c2r[r] as usize]
                            + ratio * ratio * w_p)
                            .max(1e-4);
                    }
                }
            }
            (Some((primal, step)), None) => {
                let s = *step;
                let primal = &mut primal[..n];
                let cross = &cross_arr[..n];
                for r in 0..n {
                    let a = aq_arr[r];
                    if a != 0.0 {
                        primal[r] -= s * a;
                        let ratio = a * inv_ap;
                        weights[r] =
                            (weights[r] - 2.0 * ratio * cross[r] + ratio * ratio * w_p).max(1e-4);
                    }
                }
            }
            (None, Some(c2r)) => {
                let c2r = &c2r[..n];
                for r in 0..n {
                    let a = aq_arr[r];
                    if a != 0.0 {
                        let ratio = a * inv_ap;
                        weights[r] = (weights[r] - 2.0 * ratio * cross_arr[c2r[r] as usize]
                            + ratio * ratio * w_p)
                            .max(1e-4);
                    }
                }
            }
            (None, None) => {
                let cross = &cross_arr[..n];
                for r in 0..n {
                    let a = aq_arr[r];
                    if a != 0.0 {
                        let ratio = a * inv_ap;
                        weights[r] =
                            (weights[r] - 2.0 * ratio * cross[r] + ratio * ratio * w_p).max(1e-4);
                    }
                }
            }
        }
        weights[row_out] = (w_p * inv_ap * inv_ap).max(1e-4);
        return;
    }

    let rows = &aq.index[..aq.count];
    match (&mut basic_primal, unpermuted_perm) {
        (Some((primal, step)), Some(c2r)) => {
            let s = *step;
            for &r in rows {
                let a = aq_arr[r];
                primal[r] -= s * a;
                let ratio = a * inv_ap;
                weights[r] = (weights[r] - 2.0 * ratio * cross_arr[c2r[r] as usize]
                    + ratio * ratio * w_p)
                    .max(1e-4);
            }
        }
        (Some((primal, step)), None) => {
            let s = *step;
            for &r in rows {
                let a = aq_arr[r];
                primal[r] -= s * a;
                let ratio = a * inv_ap;
                weights[r] =
                    (weights[r] - 2.0 * ratio * cross_arr[r] + ratio * ratio * w_p).max(1e-4);
            }
        }
        (None, Some(c2r)) => {
            for &r in rows {
                let ratio = aq_arr[r] * inv_ap;
                weights[r] = (weights[r] - 2.0 * ratio * cross_arr[c2r[r] as usize]
                    + ratio * ratio * w_p)
                    .max(1e-4);
            }
        }
        (None, None) => {
            for &r in rows {
                let ratio = aq_arr[r] * inv_ap;
                weights[r] =
                    (weights[r] - 2.0 * ratio * cross_arr[r] + ratio * ratio * w_p).max(1e-4);
            }
        }
    }
    weights[row_out] = (w_p * inv_ap * inv_ap).max(1e-4);
}

/// Exchange basis row `row` with nonbasic slot `nb`, update the leaving nonbasic's bound/direction,
/// and update the CSR nonbasic partition.
#[allow(clippy::too_many_arguments)]
pub(crate) fn swap_basis_slot(
    matrix: &mut SparseMatrix,
    base_index: &mut [usize],
    nonbase_index: &mut [usize],
    inverse_nonbase: &mut [i32],
    nonbasic_val: &mut [f64],
    nonbasic_move: &mut [i8],
    work_bounds: &[Bounds],
    row: usize,
    nb: usize,
    out_bound: f64,
    out_move: i8,
) {
    let entering = nonbase_index[nb];
    let leaving = base_index[row];
    base_index[row] = entering;
    nonbase_index[nb] = leaving;
    inverse_nonbase[entering] = -1;
    inverse_nonbase[leaving] = nb as i32;
    nonbasic_val[nb] = out_bound;
    nonbasic_move[nb] = if work_bounds[leaving].is_fixed() {
        0
    } else {
        out_move
    };
    matrix.update_partition(nb, entering, leaving);
}

/// DSE weight drift guard: re-prices selected rows and schedules rotating nonpivot samples.
pub(crate) struct DseDrift {
    next_check: usize,
    watch_until: usize,
    sample: usize,
}

impl DseDrift {
    pub(crate) fn new() -> Self {
        Self {
            next_check: 256,
            watch_until: 0,
            sample: 0,
        }
    }

    /// HiGHS rejects a row whose underestimated squared norm made it look
    /// more than four times as attractive as its actual pricing merit.
    pub(crate) fn correct(
        &mut self,
        rhs: &mut DualRhs,
        row: usize,
        norm2: f64,
        iteration: usize,
    ) -> bool {
        let exact = norm2.max(1e-4);
        let updated = rhs.work_weight[row];
        rhs.work_weight[row] = exact;
        let underestimated = updated < 0.25 * exact;
        if underestimated || updated * 0.25 > exact || !updated.is_finite() {
            self.watch_until = iteration.saturating_add(256);
            self.next_check = self.next_check.min(iteration.saturating_add(16));
        }
        if updated != exact {
            rhs.mark_row_dirty(row);
        }
        underestimated || !updated.is_finite()
    }

    /// Check a rotating nonpivot row whose weight was updated recursively.
    /// Singleton columns change only the pivot weight, already known exactly.
    pub(crate) fn sample_row(
        &mut self,
        iteration: usize,
        column: &SparseVec,
        pivot: usize,
    ) -> Option<usize> {
        if iteration < self.next_check || column.count < 2 {
            return None;
        }
        let interval = if iteration < self.watch_until {
            16
        } else {
            256
        };
        self.next_check = iteration.saturating_add(interval);
        let mut slot = self.sample % column.count;
        if column.index[slot] == pivot {
            slot = (slot + 1) % column.count;
        }
        self.sample = slot + 1;
        Some(column.index[slot])
    }
}

/// Count accepted, nearly stationary dual pivots. A long run on distinct
/// variables (e.g. a zero-cost identity block) need not perturb the LP.
/// Shared with the incremental solver so cold starts escalate perturbations
/// under the same evidence-based criteria as the command line's dual route.
pub(crate) struct DualStall {
    last_pivot: Vec<usize>,
    consecutive: usize,
    window_pivots: usize,
    window_degenerate: usize,
    window_repeated: bool,
    pub(crate) level: usize,
    pending: bool,
}

impl DualStall {
    /// Escalate progressively from 5*dual_tol (~5e-7) by ~10x steps up to the
    /// 1e-3 relative cap in `perturb_nonbasic_costs`, plus a final reseed at cap.
    const MULTIPLIERS: [f64; 6] = [5.0, 50.0, 500.0, 2_000.0, 10_000.0, 10_000.0];
    const WINDOW_LEN: usize = 128;

    pub(crate) fn new(rows: usize) -> Self {
        Self {
            last_pivot: vec![0; rows],
            consecutive: 0,
            window_pivots: 0,
            window_degenerate: 0,
            window_repeated: false,
            level: 0,
            pending: false,
        }
    }

    pub(crate) fn reset(&mut self) {
        self.consecutive = 0;
        self.window_pivots = 0;
        self.window_degenerate = 0;
        self.window_repeated = false;
        self.level = 0;
        self.pending = false;
    }

    /// Appended cut rows grow the basis row count; keep the repeat-detection
    /// table covering every possible leaving row.
    pub(crate) fn ensure_rows(&mut self, rows: usize) {
        if rows > self.last_pivot.len() {
            self.last_pivot.resize(rows, 0);
        }
    }

    pub(crate) fn record(&mut self, iteration: usize, row: usize, stationary: bool, warm: bool) {
        if self.level == Self::MULTIPLIERS.len() {
            return;
        }
        self.window_pivots += 1;
        if stationary {
            self.consecutive += 1;
            self.window_degenerate += 1;
            // Replacing a variable added during the same plateau is evidence
            // of basis churn. Iterations are one-based and span both phases.
            let repeated = self.last_pivot[row] > iteration - self.consecutive;
            if self.last_pivot[row] > iteration.saturating_sub(self.window_pivots) {
                self.window_repeated = true;
            }
            let shift = self.level.min(3);
            // A crossover vertex also merits a perturbation after a longer
            // plateau across entirely distinct rows.
            self.pending = (repeated && self.consecutive >= (8 << shift))
                || (warm && self.consecutive >= (16 << shift));
            self.last_pivot[row] = iteration;
        } else {
            self.consecutive = 0;
        }
        // Intermittent degenerate bursts (where occasional tiny nonzero steps
        // reset `consecutive`) still need progressive perturbation escalation.
        if !self.pending && self.window_pivots >= Self::WINDOW_LEN {
            if self.window_degenerate * 4 >= self.window_pivots
                && (self.level > 0 || warm || self.window_repeated)
            {
                self.pending = true;
            }
            self.window_pivots = 0;
            self.window_degenerate = 0;
            self.window_repeated = false;
        }
    }

    pub(crate) fn disable(&mut self) {
        self.pending = false;
        self.level = Self::MULTIPLIERS.len();
    }

    pub(crate) fn take_multiplier(&mut self) -> Option<f64> {
        if !self.pending {
            return None;
        }
        self.pending = false;
        self.consecutive = 0;
        self.window_pivots = 0;
        self.window_degenerate = 0;
        self.window_repeated = false;
        let multiplier = Self::MULTIPLIERS[self.level];
        self.level += 1;
        Some(multiplier)
    }
}

/// Check whether zero dual steps are still repairing basic bounds. In a
/// degenerate model the objective can stay flat while whole rows are solved.
#[derive(Default)]
struct WarmDualPlateau {
    steps: usize,
    sample: Option<(usize, f64)>,
}

impl WarmDualPlateau {
    fn stalled(&mut self, stationary: bool, infeas_squared: &[f64]) -> bool {
        if !stationary {
            *self = Self::default();
            return false;
        }
        self.steps += 1;
        if !self.steps.is_multiple_of(16) {
            return false;
        }
        let mut count = 0;
        let mut sum = 0.;
        for &v in infeas_squared {
            if v > 0. {
                count += 1;
                sum += v.sqrt();
            }
        }
        self.sample
            .replace((count, sum))
            .is_some_and(|(previous_count, previous_sum)| {
                count != 0 && count >= previous_count && sum >= previous_sum * (1. - 1e-9)
            })
    }
}

/// Detect degenerate cycling or zero-progress thrashing during unperturbed
/// Dantzig primal cleanup after unperturbing dual simplex costs.
struct CleanupStall {
    total_pivots: usize,
    consecutive_zero: usize,
    window_pivots: usize,
    window_degenerate: usize,
    window_obj_gain: f64,
    stalled_windows: usize,
    max_pivots: usize,
    zero_limit: usize,
    window_limit: usize,
}

impl CleanupStall {
    const WINDOW_LEN: usize = 128;

    fn new(num_row: usize, guarded: bool) -> Self {
        Self {
            total_pivots: 0,
            consecutive_zero: 0,
            window_pivots: 0,
            window_degenerate: 0,
            window_obj_gain: 0.0,
            stalled_windows: 0,
            max_pivots: if guarded {
                (num_row / 2).clamp(256, 2048)
            } else {
                num_row.saturating_mul(2).clamp(1024, 8192)
            },
            zero_limit: if guarded { 32 } else { 64 },
            window_limit: if guarded { 1 } else { 2 },
        }
    }

    fn reset(&mut self) {
        self.total_pivots = 0;
        self.consecutive_zero = 0;
        self.window_pivots = 0;
        self.window_degenerate = 0;
        self.window_obj_gain = 0.0;
        self.stalled_windows = 0;
    }

    fn record_pivot(&mut self, primal_step: f64, reduced_cost: f64, obj_scale: f64) -> bool {
        self.total_pivots += 1;
        self.window_pivots += 1;
        if primal_step.abs() <= 1e-12 {
            self.consecutive_zero += 1;
            self.window_degenerate += 1;
        } else {
            self.consecutive_zero = 0;
        }
        self.window_obj_gain += (reduced_cost * primal_step).abs();
        self.check_stalled(obj_scale)
    }

    fn record_flip(&mut self, entering_step: f64, reduced_cost: f64, obj_scale: f64) -> bool {
        self.total_pivots += 1;
        self.window_pivots += 1;
        self.consecutive_zero = 0;
        self.window_obj_gain += (reduced_cost * entering_step).abs();
        self.check_stalled(obj_scale)
    }

    fn check_stalled(&mut self, obj_scale: f64) -> bool {
        if self.consecutive_zero >= self.zero_limit || self.total_pivots >= self.max_pivots {
            return true;
        }
        if self.window_pivots >= Self::WINDOW_LEN {
            let high_degeneracy = self.window_degenerate * 4 >= self.window_pivots;
            let flat_objective = self.window_obj_gain <= 1e-12 * obj_scale.max(1.0);
            if high_degeneracy || flat_objective {
                self.stalled_windows += 1;
            } else {
                self.stalled_windows = 0;
            }
            self.window_pivots = 0;
            self.window_degenerate = 0;
            self.window_obj_gain = 0.0;
            if self.stalled_windows >= self.window_limit {
                return true;
            }
        }
        false
    }
}

/// HiGHS compresses very large objective ranges before perturbing costs.
/// Scale in the same units as the costs passed to the factorization.
#[allow(clippy::too_many_arguments)]
pub(crate) fn perturb_nonbasic_costs(
    nonbasics: &[usize],
    moves: &[i8],
    original: &[f64],
    priority: &[u32],
    salt: u32,
    base: f64,
    cost: &mut [f64],
    dual: &mut [f64],
) {
    let largest = original.iter().fold(0.0_f64, |m, c| m.max(c.abs()));
    let magnitude = if largest == 0.0 {
        1.0
    } else if largest > 100.0 {
        largest.sqrt().sqrt()
    } else {
        largest
    };
    // Cap the relative change as well as damping outliers. A large cost in
    // an unrelated column must not overwhelm the local objective.
    let relative = (base * magnitude).min(1e-3);
    for (i, &col) in nonbasics.iter().enumerate() {
        if matches!(moves[i], -1 | 1) {
            let draw = (priority[col] ^ salt).wrapping_mul(0x9e37_79b9);
            let jitter = 1.0 + f64::from(draw) / f64::from(u32::MAX);
            let shift = f64::from(moves[i]) * jitter * relative * (1.0 + original[col].abs());
            let shifted = cost[col] + shift;
            if shifted.is_finite() {
                // Only nonbasic costs change, so B^-T c_B is still valid.
                dual[i] += shifted - cost[col];
                cost[col] = shifted;
            }
        }
    }
}

/// The dense CSR path streams both the row and column arrays. Estimate
/// whether scattering the selected rows justifies scanning those arrays,
/// including a sparse BTRAN that selects one very wide linking row.
struct PivotRowWork {
    entries: Vec<usize>,
    dense_threshold: usize,
    min_rows: usize,
}

impl PivotRowWork {
    fn new(entries: Vec<usize>, columns: usize) -> Self {
        let dense_threshold = (entries.len() + columns).div_ceil(3);
        let max_per_row = 1 + entries.iter().max().copied().unwrap_or(0);
        Self {
            entries,
            dense_threshold,
            min_rows: dense_threshold.div_ceil(max_per_row),
        }
    }

    fn dense(&self, rho: &SparseVec) -> bool {
        // Even the widest possible support cannot pay for a full scan.
        if rho.count < self.min_rows {
            return false;
        }
        let mut entries = rho.count;
        for &r in &rho.index[..rho.count] {
            entries += self.entries[r];
            if entries >= self.dense_threshold {
                return true;
            }
        }
        false
    }
}

/// Scatter signed endpoint changes and retain cancellations before FTRAN.
/// The expansion scratch grows with the touched rows and is reused across batches.
pub(crate) fn collect_bound_displacement(
    matrix: &SparseMatrix,
    changes: impl Iterator<Item = (usize, f64, f64)>,
    sums: &mut Vec<ProductSum>,
    rhs: &mut SparseVec,
) -> bool {
    rhs.clear();
    sums.clear();
    for (col, from, to) in changes {
        let mut add = |row, coeff| {
            if rhs.marks[row] == 0 {
                rhs.marks[row] = 1;
                // Packing is invalid after clear(). Reuse its index storage to
                // locate the compact accumulator assigned to this row.
                rhs.pack_index[row] = sums.len();
                sums.push(ProductSum::default());
                rhs.index[rhs.count] = row;
                rhs.count += 1;
            }
            let sum = &mut sums[rhs.pack_index[row]];
            if to != 0.0 {
                sum.add_product(to, coeff);
            }
            if from != 0.0 {
                sum.add_product(-from, coeff);
            }
        };
        if col < matrix.num_col {
            for k in matrix.a_start[col]..matrix.a_start[col + 1] {
                add(matrix.a_index[k] as usize, matrix.a_value[k]);
            }
        } else {
            add(col - matrix.num_col, 1.0);
        }
    }
    let mut count = 0;
    let mut finite = true;
    for k in 0..rhs.count {
        let row = rhs.index[k];
        rhs.marks[row] = 0;
        let dx = sums[k].value();
        rhs.array[row] = dx;
        if dx != 0.0 {
            rhs.index[count] = row;
            count += 1;
            finite &= dx.is_finite();
        }
    }
    rhs.count = count;
    finite
}

/// Flip nonbasics in `flips` to their opposite bounds and scatter the displacement into `rhs`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn collect_bound_flips(
    matrix: &SparseMatrix,
    flips: &[usize],
    nonbasics: &[usize],
    moves: &mut [i8],
    values: &mut [f64],
    bounds: &[Bounds],
    sums: &mut Vec<ProductSum>,
    rhs: &mut SparseVec,
) -> bool {
    let opposite = |col: usize, movement| {
        let b = bounds[col];
        if movement == 1 { b.ub } else { b.lb }
    };
    let changes = flips.iter().map(|&i| {
        let col = nonbasics[i];
        (col, values[i], opposite(col, moves[i]))
    });
    if let [i] = *flips
        && (values[i] == 0.0 || opposite(nonbasics[i], moves[i]) == 0.0)
    {
        // One nonzero endpoint gives one rounded product per row. CSC
        // columns are canonical, so there is no cancellation to accumulate.
        let delta = opposite(nonbasics[i], moves[i]) - values[i];
        matrix.collect_col(nonbasics[i], rhs);
        for &r in &rhs.index[..rhs.count] {
            rhs.array[r] *= delta;
            if !rhs.array[r].is_finite() {
                return false;
            }
        }
    } else if !collect_bound_displacement(matrix, changes, sums, rhs) {
        return false;
    }
    for &i in flips {
        values[i] = opposite(nonbasics[i], moves[i]);
        moves[i] = -moves[i];
    }
    true
}

/// For a RHS supported on basic unit columns, B^-1 e_r = e_r. This
/// identity also holds when the rest of the basis has accumulated updates.
pub(crate) fn needs_ftran(rhs: &SparseVec, basis: &[usize], num_col: usize) -> bool {
    rhs.index[..rhs.count]
        .iter()
        .any(|&r| basis[r] != num_col + r)
}

/// Synthetic work budget, following HEkk::updateFactor's accumulated-work
/// comparison and 50-update minimum. LuFactor exposes no operation counters,
/// so triangular work and fresh build work are estimates in HiGHS tick units;
/// FT row-ETA storage is counted on every solve, never just on insertion.
/// Work-balance reinversion scheduler shared with the incremental solver so
/// both dual-simplex entry points refactorize on the same policy.
pub(crate) struct ReinversionWork {
    build_ticks: f64,
    triangular_entries: usize,
    solve_ticks: f64,
    max_updates: usize,
}

impl ReinversionWork {
    pub(crate) fn new(factor: &LuFactor, update_limit: usize) -> Self {
        let mut elimination_entries = 0.0;
        for k in 0..factor.num_row {
            let lower = factor.l_start[k + 1] - factor.l_start[k];
            let upper = factor.ur_lastp[k] - factor.ur_start[k];
            elimination_entries += lower as f64 * upper as f64;
        }
        let triangular_entries = factor.l_index.len() + factor.u_index.len();
        Self {
            // Build loading/finishing plus the outer-product elimination work.
            build_ticks: (160.0 * factor.num_row as f64
                + 60.0 * triangular_entries as f64
                + 80.0 * elimination_entries)
                .max(1.0),
            triangular_entries,
            solve_ticks: 0.0,
            // refactor_freq remains an explicit safety limit. The default
            // allows cheap chains past 100 updates, but never beyond 750.
            max_updates: if update_limit == 100 {
                750
            } else {
                update_limit.clamp(1, 750)
            },
        }
    }

    pub(crate) fn record_solve(
        &mut self,
        factor: &LuFactor,
        input_count: usize,
        output_count: usize,
    ) {
        if input_count == 0 {
            return;
        }
        let touched = input_count.max(output_count).min(factor.num_row);
        let density = touched as f64 / factor.num_row.max(1) as f64;
        self.solve_ticks += 20.0 * touched as f64
            + 10.0 * density * self.triangular_entries as f64
            + 20.0 * factor.pf_pivot_index.len() as f64
            + 5.0 * factor.pf_index.len() as f64;
    }

    /// Whether accumulated triangular-solve work has caught up with the cost
    /// of a fresh factorization. The incremental solver consults this for
    /// large models, where the command line route's reinversion cadence also
    /// becomes work-driven.
    pub(crate) fn solve_ticks_due(&self) -> bool {
        self.solve_ticks >= self.build_ticks
    }

    pub(crate) fn should_rebuild(&self, factor: &LuFactor, updates: usize) -> bool {
        // Scale-invariant FT storage budget: allow row-ETA entries up to the
        // size of the triangular factor itself (with a small floor for
        // identity bases), letting the continuous work-balance curve drive
        // reinversion cadence without an arbitrary row-count step cliff.
        let pf_limit = self.triangular_entries.max(4096);
        updates >= self.max_updates
            || factor.pf_index.len() > pf_limit
            || (updates >= 50 && self.solve_ticks >= self.build_ticks)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, serde::Serialize, serde::Deserialize)]
pub enum LpStatus {
    Optimal,
    Infeasible,
    Unbounded,
    MaxIterations,
    TimeLimit,
    NumericalError,
}

#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct SimplexProfile {
    /// Actual basis exchanges, excluding bound flips.
    pub basis_pivots: usize,
    pub primal_phase1_pivots: usize,
    pub bound_perturbations: usize,
    /// Counts on the incoming simplex basis in working units, before Phase 1.
    pub warm_infeasibilities: Option<(usize, usize)>,
    pub total_secs: f64,
    pub setup_secs: f64,
    pub factor_secs: f64,
    pub ftran_secs: f64,
    pub dse_secs: f64,
    /// Full FTRANs used exclusively for steepest-edge weights.
    pub dse_ftrans: usize,
    /// Exact BTRAN checks on nonpivot rows following recursive weight updates.
    pub dse_weight_checks: usize,
    /// Accepted dual pivots priced with the Devex framework.
    pub devex_pivots: usize,
    /// Accepted dual pivots on auxiliary Phase 1 bounds.
    pub dual_phase1_pivots: usize,
    /// Adaptive cost perturbations applied after a dual stall.
    pub cost_perturbations: usize,
    /// Stationary dual pivots or primal pivots of negligible step length.
    pub degenerate_pivots: usize,
    /// Completed dual observation windows with negligible objective change.
    pub stalled_windows: usize,
    /// The optional stall guard ended the solve with MaxIterations.
    pub stall_bailout: bool,
    /// Full solves for aggregated bound flips.
    pub bfrt_ftrans: usize,
    pub btran_secs: f64,
    pub pivot_row_secs: f64,
    pub dual_row_secs: f64,
    pub dual_rhs_secs: f64,
    pub update_secs: f64,
    pub refactor_count: usize,
    /// Exponentially smoothed BTRAN density observed during Dual Simplex.
    #[serde(default)]
    pub observed_btran_density: f64,
    /// Online-calibrated Simplex wall-time estimate (seconds) from early pivot throughput.
    #[serde(default)]
    pub online_calibrated_secs: f64,
}

impl SimplexProfile {
    pub(crate) fn record_warm_infeasibilities(&mut self, method: &str, primal: usize, dual: usize) {
        self.warm_infeasibilities = Some((primal, dual));
        // Flush the entry counts to stderr before a hard external timeout can
        // prevent the caller from reporting this attempt's final statistics.
        eprintln!("crossover cleanup_{method} start: primal_infeas={primal}, dual_infeas={dual}");
    }
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct SolveResult {
    pub status: LpStatus,
    pub objective: f64,
    pub iterations: usize,
    pub primal_residual: f64,
    pub dual_residual: f64,
    pub col_value: Vec<f64>,
    pub profile: SimplexProfile,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, serde::Serialize, serde::Deserialize)]
pub enum SimplexMethod {
    #[default]
    Dual,
    Primal,
    Auto,
}

/// Observe successive windows of accepted dual pivots on the same working LP.
#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub struct StallBailoutOptions {
    pub min_pivots: usize,
    pub min_secs: f64,
    /// Tolerance relative to max(1, |starting objective excluding offset|).
    pub relative_objective_tol: f64,
    /// Minimum fraction of window wall time spent in LU rebuilds (0 to 1).
    pub min_refactor_fraction: f64,
    /// Competing Step-0 IPM price (seconds) for online hyper-sparse Simplex bailout (0 = disabled).
    #[serde(default)]
    pub online_ipm_price_secs: f64,
    /// Estimated total pivots for online throughput calibration (0 = disabled).
    #[serde(default)]
    pub online_est_pivots: f64,
}

impl Default for StallBailoutOptions {
    fn default() -> Self {
        Self {
            min_pivots: 100,
            min_secs: 1.0,
            relative_objective_tol: 1e-9,
            min_refactor_fraction: 0.5,
            online_ipm_price_secs: 0.0,
            online_est_pivots: 0.0,
        }
    }
}

struct StallWindow {
    iteration: usize,
    start: Instant,
    objective: f64,
    factor_secs: f64,
}

impl StallWindow {
    fn observe(
        window: &mut Option<Self>,
        policy: &StallBailoutOptions,
        iteration: usize,
        now: Instant,
        objective: impl FnOnce() -> f64,
        profile: &mut SimplexProfile,
    ) -> bool {
        if let Some(prev) = window.as_ref() {
            if iteration - prev.iteration < policy.min_pivots.max(1)
                || (now - prev.start).as_secs_f64() < policy.min_secs
            {
                return false;
            }
        }
        let objective = objective();
        let Some(prev) = window.replace(Self {
            iteration,
            start: now,
            objective,
            factor_secs: profile.factor_secs,
        }) else {
            return false;
        };
        let change = (objective - prev.objective).abs();
        if change.is_finite()
            && change <= policy.relative_objective_tol * prev.objective.abs().max(1.0)
        {
            profile.stalled_windows += 1;
            let refactor_secs = profile.factor_secs - prev.factor_secs;
            return refactor_secs > 0.0
                && refactor_secs
                    >= policy.min_refactor_fraction * (now - prev.start).as_secs_f64();
        }
        false
    }
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct DualSimplexOptions {
    pub max_iter: usize,
    /// Absolute wall-clock deadline shared by all attempts at this LP.
    #[serde(skip)]
    pub deadline: Option<Instant>,
    pub primal_tol: f64,
    pub dual_tol: f64,
    /// Dual update safety limit; 100 (default) selects work-based scheduling
    /// with a hard cap of 750. Smaller values can force earlier reinversion.
    pub refactor_freq: usize,
    pub enable_scaling: bool,
    pub seed: u64,
    pub method: SimplexMethod,
}

impl Default for DualSimplexOptions {
    fn default() -> Self {
        Self {
            max_iter: 200_000,
            deadline: None,
            primal_tol: 1e-7,
            dual_tol: 1e-7,
            refactor_freq: 100,
            enable_scaling: true,
            seed: 2022,
            method: SimplexMethod::Dual,
        }
    }
}

pub(crate) const CERTIFICATE_TOL: f64 = 1e-8;
/// Relative floating-point tolerance for huge-scale models (`||x||`, `||Ax||`,
/// `||c||`, `||A^T y||` >> 1e4). For any term with `scale <= 1e4`,
/// `scaled_certificate_tol(1e-8, scale) == 1e-8` identically, preserving strict
/// absolute accuracy on normal-scale models while avoiding impossible sub-ULP
/// absolute checks on `1e7`–`1e12` scale models.
pub(crate) const CERTIFICATE_REL_TOL: f64 = 1e-12;

#[inline]
pub(crate) fn scaled_certificate_tol(base_tol: f64, scale: f64) -> f64 {
    if !base_tol.is_finite() || base_tol <= 0.0 {
        return base_tol;
    }
    let rel = (base_tol * 1e-4).min(CERTIFICATE_REL_TOL);
    base_tol.max(rel * scale)
}

impl DualSimplexOptions {
    pub(crate) fn for_unscaled_retry(&self) -> Self {
        Self {
            primal_tol: self.primal_tol.min(CERTIFICATE_TOL),
            dual_tol: self.dual_tol.min(CERTIFICATE_TOL),
            ..*self
        }
    }

    /// A warm solve that only missed the tighter original-unit certificate
    /// can polish from its supplied vertex within the remaining pivot budget.
    pub(crate) fn needs_certificate_retry(&self, result: &SolveResult) -> bool {
        result.status == LpStatus::NumericalError
            && result.iterations < self.max_iter
            && result.primal_residual <= self.primal_tol
            && result.dual_residual <= self.dual_tol
            && result.primal_residual.max(result.dual_residual) > CERTIFICATE_TOL
    }

    /// Enable the stall guard for this solve. A guarded stop returns
    /// MaxIterations with profile.stall_bailout set. Row multipliers follow
    /// the same convention as solve_lp_with_dual.
    pub fn solve_with_stall_bailout(
        &self,
        orig: &LpModel,
        policy: StallBailoutOptions,
    ) -> (SolveResult, Option<Vec<f64>>) {
        solve_impl(orig, self, self.method, Some(policy), true)
    }
}

pub fn solve_lp(orig: &LpModel, opts: &DualSimplexOptions) -> SolveResult {
    solve_with_method(orig, opts, opts.method)
}

/// As solve_lp, with original-model row multipliers when the optimal basis
/// comes from the dual solver. Reduced costs are c - A^T y. A primal-method
/// result (including Auto selecting primal) or a nonoptimal solve returns None.
pub fn solve_lp_with_dual(
    orig: &LpModel,
    opts: &DualSimplexOptions,
) -> (SolveResult, Option<Vec<f64>>) {
    solve_impl(orig, opts, opts.method, None, true)
}

/// Validate a warm-start request (deadline/cancel, max_iter, basis partition) and return
/// an early failure `SolveResult` if the solve cannot start.
pub(crate) fn check_warm_start_entry(
    lp: &LpModel,
    basis: &BasisSnapshot,
    opts: &DualSimplexOptions,
    cancel: Option<&AtomicBool>,
    start: Instant,
) -> Option<SolveResult> {
    let stopped = opts.deadline.is_some_and(|end| start >= end)
        || cancel.is_some_and(|flag| flag.load(Ordering::Relaxed));
    let status = if stopped {
        LpStatus::TimeLimit
    } else if opts.max_iter == 0 {
        LpStatus::MaxIterations
    } else if !valid_vertex_basis(lp, basis) {
        LpStatus::NumericalError
    } else {
        return None;
    };
    Some(SolveResult {
        status,
        objective: f64::NAN,
        iterations: 0,
        primal_residual: f64::INFINITY,
        dual_residual: f64::INFINITY,
        col_value: Vec::new(),
        profile: SimplexProfile::default(),
    })
}

/// Evaluate a nonbasic variable's value from its working bounds and movement flag.
#[inline]
pub(crate) fn value_on_side(lo: f64, hi: f64, movement: i8) -> f64 {
    match movement {
        0 | 1 => lo,
        -1 => hi,
        NONBASIC_MOVE_FREE => 0.0,
        _ => unreachable!("invalid nonbasic side"),
    }
}

/// Refactor the supplied [A I] basis and return the final partition and native
/// row multipliers on success. A guarded Phase 2 stall exports its last legal
/// partition for primal recovery. Numerical failures retain the supplied basis.
pub fn solve_dual_from_basis(
    lp: &LpModel,
    basis: &mut BasisSnapshot,
    opts: &DualSimplexOptions,
    cancel: Option<&AtomicBool>,
) -> (SolveResult, Option<Vec<f64>>) {
    let start = Instant::now();
    if let Some(refusal) = check_warm_start_entry(lp, basis, opts, cancel, start) {
        return (refusal, None);
    }
    let mut attempt = |unscaled, iters, profile| {
        solve_attempt_inner(
            lp,
            opts,
            unscaled,
            iters,
            profile,
            start,
            None,
            true,
            Some(WarmStart { basis, cancel }),
        )
    };
    let (result, dual) = attempt(false, 0, SimplexProfile::default());
    if opts.needs_certificate_retry(&result)
        && !opts.deadline.is_some_and(|end| Instant::now() >= end)
        && !cancel.is_some_and(|flag| flag.load(Ordering::Relaxed))
    {
        attempt(true, result.iterations, result.profile)
    } else {
        (result, dual)
    }
}

struct WarmStart<'a> {
    basis: &'a mut BasisSnapshot,
    cancel: Option<&'a AtomicBool>,
}

/// Validate that `basis` is a consistent vertex partition for `lp`.
pub(crate) fn valid_vertex_basis(lp: &LpModel, basis: &BasisSnapshot) -> bool {
    if basis.num_row != lp.num_row
        || basis.base_index.len() != lp.num_row
        || basis.nonbase_index.len() != lp.num_col
        || basis.nonbasic_move.len() != lp.num_col
    {
        return false;
    }
    let mut seen = vec![false; lp.num_row + lp.num_col];
    for &j in basis.base_index.iter().chain(&basis.nonbase_index) {
        if j >= seen.len() || std::mem::replace(&mut seen[j], true) {
            return false;
        }
    }
    basis
        .nonbase_index
        .iter()
        .zip(&basis.nonbasic_move)
        .all(|(&j, &movement)| {
            let (lo, hi) = if j < lp.num_col {
                (lp.col_lb[j], lp.col_ub[j])
            } else {
                let r = j - lp.num_col;
                (-lp.row_ub[r], -lp.row_lb[r])
            };
            match movement {
                0 => lo == hi && lo.abs() < INF * 0.5,
                1 => lo < hi && lo > -INF * 0.5,
                -1 => lo < hi && hi < INF * 0.5,
                NONBASIC_MOVE_FREE => lo <= -INF * 0.5 && hi >= INF * 0.5,
                _ => false,
            }
        })
}

fn select_method(model: &LpModel) -> SimplexMethod {
    let m = model.num_row;
    let n = model.num_col;
    if m == 0 || n < m || n < 128 {
        return SimplexMethod::Dual;
    }
    // Very wide problems favor primal even when most columns are boxed.
    // A higher aspect ratio also captures smaller models with the same shape.
    if (n >= 50_000 && n / m >= 4) || (n >= 2_000 && n / m >= 20) {
        return SimplexMethod::Primal;
    }
    let equalities = model
        .row_lb
        .iter()
        .zip(&model.row_ub)
        .filter(|(l, u)| l == u)
        .count();
    let mut movable = 0;
    let mut free = 0;
    let mut boxed = 0;
    for (&lo, &hi) in model.col_lb.iter().zip(&model.col_ub) {
        if hi > lo {
            movable += 1;
            free += usize::from(lo <= -INF * 0.5 && hi >= INF * 0.5);
            boxed += usize::from(lo > -INF * 0.5 && hi < INF * 0.5);
        }
    }
    let width = movable as f64 / m as f64;
    // Equality rows give the crash basis targets. Free nonbasics can require
    // dual cost shifts, whereas boxed columns can exploit dual bound flips.
    let equality_heavy = equalities * 2 >= m;
    let many_free = movable > 0 && free * 4 >= movable;
    let mostly_boxed = boxed * 2 >= movable;
    if (width >= 1.0 && equality_heavy && !mostly_boxed)
        || (width >= 2.0 && many_free)
        || (width >= 4.0 && movable >= 20_000 && !mostly_boxed)
    {
        SimplexMethod::Primal
    } else {
        SimplexMethod::Dual
    }
}

pub(crate) fn solve_with_method(
    orig: &LpModel,
    opts: &DualSimplexOptions,
    requested: SimplexMethod,
) -> SolveResult {
    solve_impl(orig, opts, requested, None, false).0
}

fn solve_impl(
    orig: &LpModel,
    opts: &DualSimplexOptions,
    requested: SimplexMethod,
    stall_bailout: Option<StallBailoutOptions>,
    export_dual: bool,
) -> (SolveResult, Option<Vec<f64>>) {
    let start = Instant::now();
    if opts.deadline.is_some_and(|end| Instant::now() >= end) || is_cancelled() {
        return (
            SolveResult {
                status: LpStatus::TimeLimit,
                iterations: 0,
                objective: f64::NAN,
                primal_residual: f64::NAN,
                dual_residual: f64::NAN,
                col_value: vec![0.0; orig.num_col],
                profile: SimplexProfile::default(),
            },
            None,
        );
    }
    let primary = if requested == SimplexMethod::Auto {
        select_method(orig)
    } else {
        requested
    };
    let attempt = |method, unscaled, iterations, profile| match method {
        SimplexMethod::Primal => (
            crate::primal::solve_attempt(orig, opts, unscaled, iterations, profile, start),
            None,
        ),
        SimplexMethod::Dual => solve_attempt_inner(
            orig,
            opts,
            unscaled,
            iterations,
            profile,
            start,
            stall_bailout,
            export_dual,
            None,
        ),
        SimplexMethod::Auto => unreachable!(),
    };
    let alternate = if primary == SimplexMethod::Primal {
        SimplexMethod::Dual
    } else {
        SimplexMethod::Primal
    };
    let (mut result, mut dual) = attempt(primary, false, 0, SimplexProfile::default());
    // Retry each method once with strict pivots in original units. Only Auto
    // may switch methods. Only counters and the absolute deadline survive.
    for (method, unscaled) in [(primary, true), (alternate, false), (alternate, true)] {
        if result.status != LpStatus::NumericalError
            || (requested != SimplexMethod::Auto && method == alternate)
        {
            break;
        }
        if opts.deadline.is_some_and(|end| Instant::now() >= end) || is_cancelled() {
            result.status = LpStatus::TimeLimit;
            break;
        }
        if result.iterations >= opts.max_iter {
            result.status = LpStatus::MaxIterations;
            break;
        }
        (result, dual) = attempt(method, unscaled, result.iterations, result.profile);
    }
    (result, dual)
}

#[cfg(test)]
fn solve_attempt(
    orig: &LpModel,
    opts: &DualSimplexOptions,
    unscaled_restart: bool,
    iterations: usize,
    prof: SimplexProfile,
    t_all: Instant,
) -> SolveResult {
    solve_attempt_inner(
        orig,
        opts,
        unscaled_restart,
        iterations,
        prof,
        t_all,
        None,
        false,
        None,
    )
    .0
}

fn solve_attempt_inner(
    orig: &LpModel,
    opts: &DualSimplexOptions,
    unscaled_restart: bool,
    mut iterations: usize,
    mut prof: SimplexProfile,
    t_all: Instant,
    stall_bailout: Option<StallBailoutOptions>,
    export_dual: bool,
    warm: Option<WarmStart<'_>>,
) -> (SolveResult, Option<Vec<f64>>) {
    let t_setup = Instant::now();
    let strict_options = unscaled_restart.then(|| opts.for_unscaled_retry());
    let opts = strict_options.as_ref().unwrap_or(opts);
    let mut stable_pivots = unscaled_restart;

    let num_row = orig.num_row;
    let num_col = orig.num_col;
    let tot_num = num_row + num_col;

    if num_row == 0 || num_col == 0 {
        let mut result = solve_empty_model(orig, opts, iterations, prof, t_all);
        if let Some(start) = warm
            && num_row == 0
            && result.status == LpStatus::Optimal
        {
            // Zero-cost boxed columns may have many optima. Keep their supplied side.
            for (&j, movement) in start
                .basis
                .nonbase_index
                .iter()
                .zip(&mut start.basis.nonbasic_move)
            {
                if orig.col_lb[j] < orig.col_ub[j] {
                    if orig.col_cost[j] > 0.0 {
                        *movement = 1;
                    }
                    if orig.col_cost[j] < 0.0 {
                        *movement = -1;
                    }
                    result.col_value[j] = match *movement {
                        1 => orig.col_lb[j],
                        -1 => orig.col_ub[j],
                        _ => 0.0,
                    };
                }
            }
        }
        let dual = (export_dual && result.status == LpStatus::Optimal).then(|| vec![0.0; num_row]);
        return (result, dual);
    }

    // Copy & optionally scale problem into unified structural + logical coordinates.
    let ScaledModel {
        scaling,
        a_value,
        orig_bounds,
        orig_cost,
        row_lb,
        row_ub,
    } = prepare_scaled_model(orig, opts.enable_scaling && !unscaled_restart);

    let mut matrix = SparseMatrix::from_csc(
        num_row,
        num_col,
        orig.a_start.clone(),
        orig.a_index.clone(),
        a_value,
    );

    let (mut base_index, mut nonbase_index) = match &warm {
        Some(start) => (
            start.basis.base_index.clone(),
            start.basis.nonbase_index.clone(),
        ),
        None => ((num_col..tot_num).collect(), (0..num_col).collect()),
    };
    let mut inverse_nonbase = vec![-1i32; tot_num];
    for (slot, &j) in nonbase_index.iter().enumerate() {
        inverse_nonbase[j] = slot as i32;
    }
    let row_entries = (0..num_row)
        .map(|r| matrix.unpartitioned_row(r).0.len())
        .collect();
    let pivot_row_work = PivotRowWork::new(row_entries, num_col);
    // The caller chooses both paths using the estimated scatter work.
    matrix.pivot_row_density_thresh = f64::INFINITY;

    // Nonbasic move flags: +1 at lower bound (can increase), -1 at upper bound (can decrease), 0 fixed.
    let mut nonbasic_move = vec![0i8; num_col];
    let mut nonbasic_val = vec![0.0f64; num_col];

    // Working bounds (may be temporarily shifted in Phase 1 to guarantee dual feasibility).
    let mut work_bounds = orig_bounds.clone();
    let mut work_cost = orig_cost.clone();

    // Stable column priorities for ratio ties and delayed cost perturbation.
    let mut rng = opts.seed.max(1);
    let mut tie_priority = vec![0u32; tot_num];
    for p in tie_priority.iter_mut() {
        *p = (xorshift64(&mut rng) >> 32) as u32;
    }

    let mut factor = LuFactor::new(num_row);
    if stable_pivots {
        factor.tighten_pivot_threshold();
    }
    let factor_secs_before_crash = prof.factor_secs;
    let mut crash_factored = false;
    let mut logical_bound = None;
    let mut phase = 2;
    if let Some(start) = &warm {
        nonbasic_move.copy_from_slice(&start.basis.nonbasic_move);
        for (slot, &j) in nonbase_index.iter().enumerate() {
            let b = work_bounds[j];
            nonbasic_val[slot] = value_on_side(b.lb, b.ub, nonbasic_move[slot]);
        }
    } else {
        align_nonbasics(
            &nonbase_index,
            &work_cost[..num_col],
            &work_bounds,
            &mut nonbasic_move,
            &mut nonbasic_val,
        );
        // A structural cold basis needs both FTRAN and pricing on its actual
        // basic costs. Keep identity startup cheap on small or inequality LPs.
        if !unscaled_restart
            && num_row >= 1024
            && row_lb
                .iter()
                .zip(&row_ub)
                .filter(|(lo, hi)| lo == hi)
                .count()
                >= num_row.div_ceil(8)
        {
            logical_bound =
                starting_dual_bound(&nonbase_index, &work_cost[..num_col], &orig_bounds);
            crash_factored = crash_start_basis(
                &matrix,
                &mut factor,
                &mut base_index,
                &mut nonbase_index,
                &mut inverse_nonbase,
                &orig_bounds,
                &orig_cost,
                &mut nonbasic_move,
                &mut nonbasic_val,
                opts,
                &mut prof,
            );
        }
        if !crash_factored && dual_violation(&nonbasic_move, &work_cost[..num_col]) > opts.dual_tol
        {
            phase = 1;
            // Phase 1 optimizes the original objective on a bounded section of the recession cone.
            for j in 0..tot_num {
                let b = orig_bounds[j];
                work_bounds[j] = Bounds::new(
                    if b.has_lb() { 0.0 } else { -1.0 },
                    if b.has_ub() { 0.0 } else { 1.0 },
                );
            }
            align_nonbasics(
                &nonbase_index,
                &work_cost[..num_col],
                &work_bounds,
                &mut nonbasic_move,
                &mut nonbasic_val,
            );
        }
    }

    let mut dual_row = DualRow::new(num_col);
    dual_row.dual_tol = opts.dual_tol;
    let mut dual_rhs = DualRhs::new(num_row, num_col, opts.seed);
    dual_rhs.primal_tol = opts.primal_tol;

    let mut basic_primal = vec![0.0f64; num_row];
    let mut work_dual = work_cost[..num_col].to_vec();
    let mut pi_vec = SparseVec::new(num_row);
    let mut rho_vec = SparseVec::new(num_row);
    let mut btran_u_ep = SparseVec::new(num_row);
    let mut aq_vec = SparseVec::new(num_row);
    let mut aq_mid = SparseVec::new(num_row);
    let mut dse_vec = SparseVec::new(num_row);
    let mut alphar = SparseVec::new(num_col);
    let mut flip_rhs = SparseVec::new(num_row);
    let mut flip_sums = Vec::new();
    let mut dense_buf = vec![0.0f64; num_row];

    if crash_factored {
        compute_dual(
            &matrix,
            &mut factor,
            &base_index,
            &nonbase_index,
            &work_cost,
            &mut work_dual,
            &mut pi_vec,
            &mut dense_buf,
        );
        // For Ax+s=0, inf_x (c-Aᵀy)ᵀx over the original box is a dual
        // lower bound. Replacing a good logical price vector can force long
        // bound repairs even when the triangular factor itself is stable.
        if let Some(old) = logical_bound
            && starting_dual_bound(&nonbase_index, &work_dual, &orig_bounds)
                .is_none_or(|new| new < old - opts.dual_tol * old.abs().max(1.))
        {
            restore_logical_basis(&mut base_index, &mut nonbase_index, &mut inverse_nonbase);
            work_dual.copy_from_slice(&work_cost[..num_col]);
            align_nonbasics(
                &nonbase_index,
                &work_dual,
                &work_bounds,
                &mut nonbasic_move,
                &mut nonbasic_val,
            );
            // Nonzero-cost crash pivots shifted y = B^-T c_B and degraded
            // the starting dual bound. Retry restricting crash pivots to
            // zero-cost structural columns so c_B == 0 => y == 0 and the
            // logical dual bound is preserved identically.
            crash_factored = crash_start_basis_zero_cost(
                &matrix,
                &mut factor,
                &mut base_index,
                &mut nonbase_index,
                &mut inverse_nonbase,
                &orig_bounds,
                &orig_cost,
                &mut nonbasic_move,
                &mut nonbasic_val,
                opts,
                &mut prof,
            );
            if crash_factored {
                debug_assert!(base_index.iter().all(|&j| work_cost[j] == 0.0));
                for (slot, &j) in nonbase_index.iter().enumerate() {
                    work_dual[slot] = work_cost[j];
                }
            }
        }
    }

    matrix.rebuild_partition(&inverse_nonbase);

    let mut history_density_ftran = 0.01f64;
    let mut history_density_btran = 0.01f64;
    let mut last_ftran_support = 1;
    let mut last_btran_support = 1;
    let mut history_density_bfrt = 0.01f64;
    let mut history_density_dse = 0.01f64;
    let mut last_dse_support = 1;
    let mut density_switch = DseDensitySwitch::default();
    let mut drift = DseDrift::new();
    let mut devex: Option<DualDevex> = None;
    let start_iterations = iterations;

    // Helper closures are awkward with multiple mut borrows, so use inline functions/blocks.
    let t_fac = Instant::now();
    let build_failed = !crash_factored
        && build_simplex_basis(
            &mut factor,
            &mut matrix,
            &mut base_index,
            &mut nonbase_index,
            &mut inverse_nonbase,
            &mut nonbasic_move,
            &mut nonbasic_val,
            &work_bounds,
            warm.is_some(),
            opts.deadline,
            &mut prof,
        )
        .is_err();
    prof.factor_secs += t_fac.elapsed().as_secs_f64();
    let initial_factor_secs = prof.factor_secs - factor_secs_before_crash;
    if build_failed {
        let st = if opts.deadline.is_some_and(|end| Instant::now() >= end) {
            LpStatus::TimeLimit
        } else {
            LpStatus::NumericalError
        };
        return (
            failed_solve_result(st, num_col, iterations, prof, t_all),
            None,
        );
    }

    let mut reinversion = ReinversionWork::new(&factor, opts.refactor_freq);
    let mut updates_since_refactor = 0usize;
    let mut status = LpStatus::MaxIterations;
    let mut costs_shifted = false;
    let mut cleanup_pricing: Option<(PrimalPricing, Vec<f64>)> = None;
    let cert_dual_tol = opts.dual_tol.min(CERTIFICATE_TOL);
    let mut cleanup_tol = opts.dual_tol;
    let cleanup_obj_scale = orig_cost.iter().map(|c| c.abs()).fold(1.0_f64, f64::max);
    let mut cleanup_stall = CleanupStall::new(num_row, warm.is_some() || stall_bailout.is_some());
    let mut cleanup_reentries = 0usize;
    let mut phase1_cleaned = false;
    let mut stall = DualStall::new(num_row);
    let mut plateau = WarmDualPlateau::default();
    let mut window: Option<StallWindow> = None;

    macro_rules! refresh_primal {
        () => {{
            compute_primal(
                &matrix,
                &mut factor,
                &nonbase_index,
                &nonbasic_val,
                &mut basic_primal,
                &mut dense_buf,
                &mut aq_vec,
            );
            dual_rhs.recompute_infeas(&basic_primal, &base_index, &work_bounds);
            dual_rhs.set_infeas_list(history_density_ftran);
            dual_rhs.use_complete_list_if_sparse();
        }};
    }

    macro_rules! refresh_dual {
        () => {{
            if let Some((pricing, _)) = &mut cleanup_pricing {
                pricing.invalidate_all();
            }
            compute_dual(
                &matrix,
                &mut factor,
                &base_index,
                &nonbase_index,
                &work_cost,
                &mut work_dual,
                &mut pi_vec,
                &mut dense_buf,
            );
        }};
    }

    macro_rules! flip_boxes {
        ($tol:expr) => {{
            let mut remaining = 0.0_f64;
            for (i, &j) in nonbase_index.iter().enumerate() {
                let violation = dual_infeasibility(nonbasic_move[i], work_dual[i]);
                let b = work_bounds[j];
                if violation > $tol && b.is_boxed() {
                    nonbasic_move[i] = -nonbasic_move[i];
                    nonbasic_val[i] = if nonbasic_move[i] > 0 { b.lb } else { b.ub };
                } else {
                    remaining = remaining.max(violation);
                }
            }
            remaining
        }};
    }

    macro_rules! correct_dual {
        ($tol:expr) => {{
            if flip_boxes!($tol) > $tol {
                for (i, &j) in nonbase_index.iter().enumerate() {
                    let movement = nonbasic_move[i];
                    let cost = work_dual[i];
                    if dual_infeasibility(movement, cost) <= $tol {
                        continue;
                    }
                    if phase == 1 {
                        // Cap just this improving recession direction. Zero
                        // stays feasible and the supplied basic costs stay intact.
                        if cost < 0.0 {
                            work_bounds[j].ub = 1.0;
                            nonbasic_move[i] = -1;
                            nonbasic_val[i] = 1.0;
                        } else {
                            work_bounds[j].lb = -1.0;
                            nonbasic_move[i] = 1;
                            nonbasic_val[i] = -1.0;
                        }
                    } else {
                        let feasible = if movement == NONBASIC_MOVE_FREE {
                            0.0
                        } else {
                            f64::from(movement) * opts.dual_tol * 1.5
                        };
                        work_cost[j] += feasible - cost;
                        window = None;
                        work_dual[i] = feasible;
                        costs_shifted = true;
                    }
                }
            }
        }};
        () => {
            correct_dual!(opts.dual_tol)
        };
    }

    let profile_warm = warm.is_some() && std::env::var_os("ZLP_CROSSOVER_PROFILE").is_some();
    let mut retry = PivotRetry::default();
    macro_rules! rebuild {
        () => {{
            let tf = Instant::now();
            let build = build_simplex_basis(
                &mut factor,
                &mut matrix,
                &mut base_index,
                &mut nonbase_index,
                &mut inverse_nonbase,
                &mut nonbasic_move,
                &mut nonbasic_val,
                &work_bounds,
                warm.is_some(),
                opts.deadline,
                &mut prof,
            );
            prof.factor_secs += tf.elapsed().as_secs_f64();
            let Ok(replacements) = build else {
                let st = if opts.deadline.is_some_and(|end| Instant::now() >= end) {
                    LpStatus::TimeLimit
                } else {
                    LpStatus::NumericalError
                };
                return (
                    failed_solve_result(st, num_col, iterations, prof, t_all),
                    None,
                );
            };
            reinversion = ReinversionWork::new(&factor, opts.refactor_freq);
            updates_since_refactor = 0;
            if !replacements.is_empty() {
                retry.record_repairs(iterations, num_col, &replacements);
                devex = None;
                dual_rhs.reset_weights();
                cleanup_pricing = None;
                window = None;
                refresh_dual!();
                correct_dual!();
                refresh_primal!();
                continue;
            }
        }};
    }

    // Retry a suspect basis once with stronger threshold pivoting. Repricing
    // after the rebuild uses fresh primal values, reduced costs and DSE weights.
    let mut flipped_since_refresh = false;
    macro_rules! recover_basis {
        ($candidate:expr, $reason:literal) => {{
            if warm.is_some() {
                if profile_warm {
                    eprintln!("crossover dual recovery: iter={iterations} phase={phase} updates={updates_since_refactor} reason={}", $reason);
                }
                if retry.already_rebuilt(iterations) {
                    if let Some(candidate) = $candidate {
                        retry.rejected.insert(candidate);
                        continue;
                    }
                    status = LpStatus::NumericalError;
                    break;
                }
            } else {
                if stable_pivots {
                    status = LpStatus::NumericalError;
                    break;
                }
                stable_pivots = true;
            }
            factor.tighten_pivot_threshold();
            rebuild!();
            if let Some(framework) = &mut devex {
                framework.reset(&base_index, &mut dual_rhs);
            } else {
                dual_rhs.reset_weights();
            }
            refresh_dual!();
            if cleanup_pricing.is_none() {
                correct_dual!();
            }
            refresh_primal!();
            continue;
        }};
    }

    let mut warm_box_sides = Vec::new();
    if crash_factored || warm.is_some() {
        // A vertex may be primal feasible, dual feasible, or neither. Price
        // its actual basic costs before deciding whether any repair is needed.
        if !crash_factored {
            refresh_dual!();
        }
        if profile_warm {
            refresh_primal!();
            prof.record_warm_infeasibilities(
                "dual",
                dual_rhs.work_infeas.iter().filter(|&&v| v > 0.).count(),
                count_dual_infeasibilities(&nonbasic_move, &work_dual, opts.dual_tol),
            );
        }
        // Boxed violations can use their opposite side immediately. A
        // one-sided or free violation needs a change of basis on the true costs.
        if flip_boxes!(opts.dual_tol) > opts.dual_tol {
            phase = 1;
            warm_box_sides.resize(tot_num, 0);
            // Work in recession directions from the supplied partition.
            // Finite endpoints become zero and feasible nonbasics stay at
            // zero. Only an improving unbounded direction starts at a unit cap.
            for j in 0..tot_num {
                let ob = orig_bounds[j];
                if ob.has_lb() {
                    work_bounds[j].lb = 0.0;
                }
                if ob.has_ub() {
                    work_bounds[j].ub = 0.0;
                }
            }
            nonbasic_val.fill(0.0);
            for (i, &j) in nonbase_index.iter().enumerate() {
                if work_bounds[j].is_fixed() {
                    warm_box_sides[j] = nonbasic_move[i];
                    nonbasic_move[i] = 0;
                }
            }
            correct_dual!(opts.dual_tol);
        }
        refresh_primal!();
        // HiGHS uses Devex for a near-optimal structural basis. Preserve
        // adaptive DSE for a snapped vertex with substantial primal repair:
        // enabling DualDevex unconditionally on snapped bases (commit 5f80fca)
        // caused cont1's cleanup_dual to hit stall=true after 331 pivots and
        // hand 63,438 primal infeasibilities to cleanup_primal (regressing
        // cont1 from 597.8s Optimal in 697b7d3 to SlowFail). The per-pivot
        // MAX_DRIFT_REJECTIONS cap in the DSE loop already prevents unbounded
        // unit-weight BTRAN rejection storms without sacrificing DSE quality.
        if phase == 2
            && base_index.iter().any(|&j| j < num_col)
            && dual_rhs.work_infeas.iter().all(|&sq| sq < 1e-6)
            && dual_rhs
                .work_infeas
                .iter()
                .filter(|&&sq| sq > 0.)
                .take(1000)
                .count()
                < 1000
        {
            devex = Some(DualDevex::new(&base_index, &mut dual_rhs));
        }
    } else {
        // For the initial identity basis x_B = -A_N x_N directly.
        for (col, &value) in nonbasic_val.iter().enumerate() {
            if value != 0.0 {
                matrix.axpy_col(col, -value, &mut basic_primal);
            }
        }
        dual_rhs.recompute_infeas(&basic_primal, &base_index, &work_bounds);
        dual_rhs.set_infeas_list(history_density_ftran);
        dual_rhs.use_complete_list_if_sparse();
    }
    prof.setup_secs += t_setup.elapsed().as_secs_f64() - initial_factor_secs;
    let mut stop = StopCheck::new(opts.deadline, warm.as_ref().and_then(|start| start.cancel));

    let mut consecutive_drift_rejects = 0usize;
    let mut loop_steps = 0usize;
    let mut locality_sampler = zlp_telemetry::LocalitySampler::new();
    while iterations < opts.max_iter {
        if stop.is_stopped() {
            status = LpStatus::TimeLimit;
            break;
        }
        let sample_time = (loop_steps & 63) == 0;
        let time_scale = if loop_steps >= 64 { 64.0 } else { 1.0 };
        loop_steps += 1;
        if warm.is_some() {
            stable_pivots = retry.advance(iterations) || unscaled_restart;
        }
        if let Some((pricing, weights)) = &mut cleanup_pricing {
            if dual_rhs.choose_out().is_some() {
                if updates_since_refactor > 0 || flipped_since_refresh {
                    flipped_since_refresh = false;
                    if updates_since_refactor > 0 {
                        rebuild!();
                    }
                    refresh_primal!();
                    refresh_dual!();
                    continue;
                }
                cleanup_pricing = None;
                recover_basis!(None, "primal cleanup lost feasibility");
            }
            let Some((nb, direction)) =
                pricing.choose(&work_dual, &nonbasic_move, weights, cleanup_tol)
            else {
                if updates_since_refactor > 0 || flipped_since_refresh {
                    flipped_since_refresh = false;
                    if updates_since_refactor > 0 {
                        rebuild!();
                    }
                    refresh_primal!();
                    refresh_dual!();
                    continue;
                }
                if let Some(tighter_tol) = cleanup_pricing_tolerance(
                    &nonbase_index,
                    &nonbasic_move,
                    &work_dual,
                    &work_bounds,
                    num_col,
                    &scaling,
                    opts.dual_tol,
                    cert_dual_tol,
                    warm.is_none() && prof.cost_perturbations > 0,
                    warm.is_none(),
                ) && tighter_tol < cleanup_tol
                {
                    cleanup_tol = tighter_tol;
                    continue;
                }
                status = LpStatus::Optimal;
                break;
            };

            let (nb, direction) = if retry.rejected.contains(&nb) {
                let Some(alt) = alternate_entering(&work_dual, &nonbasic_move, cleanup_tol, &retry)
                else {
                    status = LpStatus::NumericalError;
                    break;
                };
                alt
            } else {
                (nb, direction)
            };
            if !work_dual[nb].is_finite() {
                recover_basis!(Some(nb), "nonfinite cleanup reduced cost");
            }
            let entering = nonbase_index[nb];
            matrix.collect_col(entering, &mut aq_vec);
            let input_count = aq_vec.count;
            factor.ftran_save_mid(&mut aq_vec, &mut aq_mid, history_density_ftran);
            reinversion.record_solve(&factor, input_count, aq_mid.count.max(aq_vec.count));
            let entering_bound = if direction > 0.0 {
                work_bounds[entering].ub
            } else {
                work_bounds[entering].lb
            };
            let entering_step = direction * (entering_bound - nonbasic_val[nb]);
            let step = primal_ratio_test(
                &aq_vec,
                direction,
                entering_step,
                &basic_primal,
                &base_index,
                &work_bounds,
                opts.primal_tol,
                if stable_pivots && updates_since_refactor == 0 {
                    1e-10
                } else {
                    1e-9
                },
            );
            // Verify a possible ray against the freshly factorized basis.
            if matches!(step, PrimalStep::Ray | PrimalStep::Unstable)
                && (updates_since_refactor > 0 || flipped_since_refresh)
            {
                flipped_since_refresh = false;
                if updates_since_refactor > 0 {
                    rebuild!();
                }
                refresh_primal!();
                refresh_dual!();
                continue;
            }
            let stalled = match step {
                PrimalStep::Pivot {
                    row,
                    bound,
                    movement,
                } => {
                    rho_vec.set_unit(row);
                    factor.btran_save_u(&mut rho_vec, &mut btran_u_ep, history_density_btran);
                    reinversion.record_solve(&factor, 1, btran_u_ep.count.max(rho_vec.count));
                    matrix.collect_nonbasic_row(
                        &rho_vec,
                        &inverse_nonbase,
                        &mut alphar,
                        pivot_row_work.dense(&rho_vec),
                    );
                    let alpha = aq_vec.array[row];
                    let alpha_row = alphar.array[nb];
                    if !consistent_pivot(alpha, alpha_row) {
                        if updates_since_refactor == 0 {
                            recover_basis!(Some(nb), "inconsistent cleanup tableau pivot");
                        }
                        rebuild!();
                        refresh_primal!();
                        refresh_dual!();
                        continue;
                    }
                    let entering_dual = work_dual[nb];
                    let theta = entering_dual / alpha;
                    for &i in &alphar.index[..alphar.count] {
                        work_dual[i] -= theta * alphar.array[i];
                        pricing.changed(i);
                    }
                    work_dual[nb] = -theta;
                    pricing.changed(nb);

                    let primal_step = (basic_primal[row] - bound) / alpha;
                    prof.basis_pivots += 1;
                    if primal_step.abs() <= 1e-12 {
                        prof.degenerate_pivots += 1;
                    }
                    let stalled =
                        cleanup_stall.record_pivot(primal_step, entering_dual, cleanup_obj_scale);
                    for &r in &aq_vec.index[..aq_vec.count] {
                        basic_primal[r] -= primal_step * aq_vec.array[r];
                    }
                    basic_primal[row] = nonbasic_val[nb] + primal_step;
                    swap_basis_slot(
                        &mut matrix,
                        &mut base_index,
                        &mut nonbase_index,
                        &mut inverse_nonbase,
                        &mut nonbasic_val,
                        &mut nonbasic_move,
                        &work_bounds,
                        row,
                        nb,
                        bound,
                        movement,
                    );
                    dual_rhs.update_infeas_and_list(
                        &aq_vec,
                        &basic_primal,
                        &base_index,
                        &work_bounds,
                    );
                    iterations += 1;
                    updates_since_refactor += 1;
                    let ft_failed = factor
                        .update_precomputed(&aq_mid, &btran_u_ep, row)
                        .is_err();
                    if ft_failed && warm.is_some() {
                        factor.tighten_pivot_threshold();
                    }
                    let need_refactor = reinversion.should_rebuild(&factor, updates_since_refactor);
                    if ft_failed || need_refactor {
                        rebuild!();
                        refresh_primal!();
                        refresh_dual!();
                    }
                    stalled
                }
                PrimalStep::Flip => {
                    iterations += 1;
                    flipped_since_refresh = true;
                    let stalled =
                        cleanup_stall.record_flip(entering_step, work_dual[nb], cleanup_obj_scale);
                    for &r in &aq_vec.index[..aq_vec.count] {
                        basic_primal[r] -= direction * entering_step * aq_vec.array[r];
                    }
                    dual_rhs.update_infeas_and_list(
                        &aq_vec,
                        &basic_primal,
                        &base_index,
                        &work_bounds,
                    );
                    pricing.changed(nb);
                    nonbasic_val[nb] = entering_bound;
                    nonbasic_move[nb] = -nonbasic_move[nb];
                    stalled
                }
                PrimalStep::Ray => {
                    // A dropped FTRAN entry can hide a blocking bound.
                    // Check the proposed direction against the original CSC.
                    if certifies_entering_ray(
                        orig,
                        &scaling,
                        &base_index,
                        entering,
                        direction,
                        &aq_vec,
                    ) {
                        status = LpStatus::Unbounded;
                        break;
                    }
                    recover_basis!(Some(nb), "uncertified cleanup ray");
                }
                PrimalStep::Unstable => {
                    recover_basis!(Some(nb), "no stable cleanup blocker");
                }
            };
            if stalled {
                if updates_since_refactor > 0 || flipped_since_refresh {
                    flipped_since_refresh = false;
                    if updates_since_refactor > 0 {
                        rebuild!();
                    }
                    refresh_primal!();
                    refresh_dual!();
                }
                if dual_rhs.choose_out().is_none()
                    && cleanup_pricing_tolerance(
                        &nonbase_index,
                        &nonbasic_move,
                        &work_dual,
                        &work_bounds,
                        num_col,
                        &scaling,
                        opts.dual_tol,
                        cert_dual_tol,
                        false,
                        false,
                    )
                    .is_none()
                {
                    status = LpStatus::Optimal;
                    break;
                }
                if warm.is_some() || stall_bailout.is_some() {
                    prof.stall_bailout = true;
                    break;
                }
                cleanup_pricing = None;
                if cleanup_reentries < 2 {
                    let _ = flip_boxes!(opts.dual_tol);
                    refresh_primal!();
                    if dual_rhs.choose_out().is_some() {
                        cleanup_reentries += 1;
                        continue;
                    }
                }
                status = LpStatus::NumericalError;
                break;
            }
            continue;
        }

        // 1. Price the leaving row. Keep density history and costly-iteration
        // counts local to this attempt, including after numerical restarts.
        let t0 = sample_time.then(Instant::now);
        if devex.is_none() && density_switch.should_switch(iterations - start_iterations, tot_num) {
            devex = Some(DualDevex::new(&base_index, &mut dual_rhs));
        }
        let row_out = match dual_rhs.choose_out() {
            Some(r) if retry.rejected.contains(&(num_col + base_index[r])) => {
                // Another violated row can change the basis and unblock this
                // one. Never hide the original violation at a terminal check.
                let alternative = dual_rhs
                    .work_infeas
                    .iter()
                    .enumerate()
                    .filter(|&(row, &v)| {
                        v > opts.primal_tol.powi(2)
                            && !retry.rejected.contains(&(num_col + base_index[row]))
                    })
                    .max_by(|&(r, a), &(s, b)| {
                        (a / dual_rhs.work_weight[r]).total_cmp(&(b / dual_rhs.work_weight[s]))
                    });
                let Some((row, _)) = alternative else {
                    status = LpStatus::NumericalError;
                    break;
                };
                row
            }
            Some(r) => r,
            None => {
                // Cleanup and phase transitions may replace costs or bounds.
                window = None;
                if let Some(t0) = t0 {
                    prof.dual_rhs_secs += t0.elapsed().as_secs_f64() * time_scale;
                }
                if updates_since_refactor > 0 || flipped_since_refresh {
                    flipped_since_refresh = false;
                    if updates_since_refactor > 0 {
                        rebuild!();
                    }
                    refresh_primal!();
                    if phase == 2 && costs_shifted && dual_rhs.work_infeas.iter().all(|&v| v == 0.0)
                    {
                        // The rebuilt primal is feasible: price the true costs directly
                        // and keep this LU and basis for any primal cleanup pivots.
                        work_cost.copy_from_slice(&orig_cost);
                        costs_shifted = false;
                        stall.pending = false;
                    }
                    refresh_dual!();
                    continue;
                }

                if basic_primal.iter().any(|value| !value.is_finite()) {
                    recover_basis!(None, "nonfinite basic value");
                }
                if phase == 1 {
                    if !phase1_cleaned
                        && (costs_shifted
                            || dual_violation(&nonbasic_move, &work_dual) > opts.dual_tol)
                    {
                        stall.disable();
                        phase1_cleaned = true;
                        if costs_shifted {
                            work_cost.copy_from_slice(&orig_cost);
                            costs_shifted = false;
                            refresh_dual!();
                        }
                        // Reoptimize with the original costs on the Phase 1 bounds
                        // before testing feasibility on the original problem.
                        correct_dual!();
                        refresh_primal!();
                        if dual_rhs.choose_out().is_some() {
                            continue;
                        }
                    }
                    phase = 2;
                    plateau = WarmDualPlateau::default();
                    stall.reset();
                    work_bounds.copy_from_slice(&orig_bounds);
                    if costs_shifted {
                        costs_shifted = false;
                        work_cost.copy_from_slice(&orig_cost);
                        refresh_dual!();
                    }
                    align_nonbasics(
                        &nonbase_index,
                        &work_dual,
                        &work_bounds,
                        &mut nonbasic_move,
                        &mut nonbasic_val,
                    );

                    // The recession LP fixes original boxes at zero. Preserve
                    // their handoff side whenever the new dual still supports it.
                    if !warm_box_sides.is_empty() {
                        for (i, &j) in nonbase_index.iter().enumerate() {
                            let movement = warm_box_sides[j];
                            if movement != 0
                                && dual_infeasibility(movement, work_dual[i]) <= opts.dual_tol
                            {
                                nonbasic_move[i] = movement;
                                let ob = orig_bounds[j];
                                nonbasic_val[i] = if movement > 0 { ob.lb } else { ob.ub };
                            }
                        }
                    }

                    // A perturbed Phase 1 basis can violate dual feasibility on the true
                    // problem. Shift only the offending reduced costs to start Phase 2.
                    // The shifts are removed once there is a feasible primal solution.
                    correct_dual!();
                    refresh_primal!();
                    continue;
                }

                if costs_shifted {
                    costs_shifted = false;
                    work_cost.copy_from_slice(&orig_cost);
                    refresh_dual!();
                }

                if let Some(tol) = cleanup_pricing_tolerance(
                    &nonbase_index,
                    &nonbasic_move,
                    &work_dual,
                    &work_bounds,
                    num_col,
                    &scaling,
                    opts.dual_tol,
                    cert_dual_tol,
                    warm.is_none() && prof.cost_perturbations > 0,
                    warm.is_none(),
                ) {
                    // A numerical repair during cleanup can resume dual pivots.
                    // Keep adaptive perturbations disabled on that basis.
                    stall.disable();
                    // Start Dantzig pricing on the restored objective. Reuse
                    // the group cache across pivots and box flips.
                    cleanup_tol = tol;
                    cleanup_stall.reset();
                    cleanup_pricing =
                        Some((PrimalPricing::new(num_col, num_row), vec![1.; num_col]));
                    continue;
                }

                status = LpStatus::Optimal;
                break;
            }
        };
        if let Some(t0) = t0 {
            prof.dual_rhs_secs += t0.elapsed().as_secs_f64() * time_scale;
        }

        let out_col = base_index[row_out];
        let pivot_primal = basic_primal[row_out];
        let out_b = work_bounds[out_col];
        if pivot_primal < out_b.lb {
            dual_row.move_dir = -1;
            dual_row.work_delta = out_b.lb - pivot_primal;
        } else if pivot_primal > out_b.ub {
            dual_row.move_dir = 1;
            dual_row.work_delta = pivot_primal - out_b.ub;
        } else {
            dual_rhs.work_infeas[row_out] = 0.0;
            dual_rhs.mark_row_dirty(row_out);
            continue;
        }

        if let Some(multiplier) = stall.take_multiplier() {
            // A repeated plateau can outlive the useful numerical accuracy
            // of an FT chain. Share the normal rebuild if it just ran.
            let refactor = stall.level > 1 && updates_since_refactor >= 24;
            if refactor {
                rebuild!();
            }
            let reprice = costs_shifted || refactor;
            costs_shifted = true;
            window = None;
            if reprice {
                // Earlier shifts may now belong to basic variables. Restore
                // c_B as well, then realign bounds before perturbing anew.
                work_cost.copy_from_slice(&orig_cost);
                refresh_dual!();
                correct_dual!();
                refresh_primal!();
            }
            perturb_nonbasic_costs(
                &nonbase_index,
                &nonbasic_move,
                &orig_cost,
                &tie_priority,
                xorshift64(&mut rng) as u32,
                opts.dual_tol * multiplier,
                &mut work_cost,
                &mut work_dual,
            );
            prof.cost_perturbations += 1;
            if reprice {
                continue;
            }
        }

        // With Ax + s = 0 the working dual objective (apart from its constant
        // offset) is the sum of nonbasic reduced costs times their bound values.
        // Sample only when the outer Step-0 stall guard is enabled so normal
        // `solve_lp` / `solve_dual_from_basis` execute zero wall-clock branches.
        if let Some(policy) = stall_bailout.as_ref() {
            if window
                .as_ref()
                .is_none_or(|prev| iterations - prev.iteration >= policy.min_pivots.max(1))
                && StallWindow::observe(
                    &mut window,
                    policy,
                    iterations,
                    t0.unwrap_or_else(Instant::now),
                    || {
                        work_dual
                            .iter()
                            .zip(&nonbasic_val)
                            .map(|(d, x)| d * x)
                            .sum()
                    },
                    &mut prof,
                )
            {
                prof.stall_bailout = true;
                break;
            }

            // Online hyper-sparse Simplex micro-probe (#5): once past initial LU setup
            // (>= 250 pivots and >= 0.15s), measure real observed pivot throughput R_obs
            // and BTRAN density to calibrate total Simplex wall time online, and bail out
            // early if a non-hypersparse LP is projecting >1.8x slower than Step-0 IPM.
            if policy.online_est_pivots > 0.0 && iterations >= 250 && (iterations & 127) == 0 {
                let elapsed = t_all.elapsed().as_secs_f64();
                if elapsed >= 0.15 {
                    let pivot_secs = (elapsed - prof.setup_secs).max(0.02);
                    let rate = (iterations as f64) / pivot_secs;
                    let est_total = prof.setup_secs + policy.online_est_pivots / rate.max(1e-3);
                    if prof.online_calibrated_secs == 0.0 {
                        prof.online_calibrated_secs = est_total;
                        prof.observed_btran_density = history_density_btran;
                    }
                    if policy.online_ipm_price_secs > 0.0
                        && elapsed >= 0.30
                        && history_density_btran > 0.03
                        && est_total > 1.8 * policy.online_ipm_price_secs
                    {
                        prof.online_calibrated_secs = est_total;
                        prof.observed_btran_density = history_density_btran;
                        prof.stall_bailout = true;
                        break;
                    }
                }
            }
        }

        // 2. BTRAN for pivot row: B^T rho = e_{row_out}, also saving U^-T e_p for FT update.
        let t1 = sample_time.then(Instant::now);
        rho_vec.set_unit(row_out);
        let btran_hint = pivot_solve_history(num_row, 1, last_btran_support, history_density_btran);
        factor.btran_save_u(&mut rho_vec, &mut btran_u_ep, btran_hint);
        last_btran_support = btran_u_ep.count.max(rho_vec.count);
        reinversion.record_solve(&factor, 1, last_btran_support);
        DseDensitySwitch::smooth(&mut density_switch.btran_density, rho_vec.density());
        history_density_btran = 0.95 * history_density_btran + 0.05 * rho_vec.density();
        if let Some(t1) = t1 {
            prof.btran_secs += t1.elapsed().as_secs_f64() * time_scale;
        }

        let t2 = sample_time.then(Instant::now);
        let exact_weight = if devex.is_none() {
            // A warm basis starts with unit estimates. Price the selected
            // row with its exact norm and reselect on a large underestimate,
            // capped per pivot so a reset basis cannot stall doing BTRANs.
            const MAX_DRIFT_REJECTIONS: usize = 8;
            let exact = rho_vec.norm2();
            if exact.is_finite()
                && exact > 0.0
                && drift.correct(&mut dual_rhs, row_out, exact, iterations)
                && consecutive_drift_rejects < MAX_DRIFT_REJECTIONS
            {
                consecutive_drift_rejects += 1;
                if let Some(t2) = t2 {
                    prof.pivot_row_secs += t2.elapsed().as_secs_f64() * time_scale;
                }
                continue;
            }
            consecutive_drift_rejects = 0;
            exact
        } else {
            0.0
        };
        // 3. Collect pivot row: alphar = rho^T A_N.
        matrix.collect_nonbasic_row(
            &rho_vec,
            &inverse_nonbase,
            &mut alphar,
            pivot_row_work.dense(&rho_vec),
        );
        DseDensitySwitch::smooth(&mut density_switch.pivot_row_density, alphar.density());
        let pivot_weight = match &devex {
            Some(framework) => framework.pivot_weight(out_col, &nonbase_index, &alphar),
            None => exact_weight,
        };
        if let Some(t2) = t2 {
            prof.pivot_row_secs += t2.elapsed().as_secs_f64() * time_scale;
        }
        if !pivot_weight.is_finite() || (devex.is_none() && pivot_weight == 0.0) {
            if updates_since_refactor == 0 {
                recover_basis!(Some(num_col + base_index[row_out]), "invalid edge weight");
            }
            rebuild!();
            refresh_dual!();
            correct_dual!();
            refresh_primal!();
            continue;
        }

        // 4. BFRT Dual Ratio Test (choose entering column + bound flips).
        let t3 = sample_time.then(Instant::now);
        let pivot_tol = if stable_pivots { 1e-7 } else { 1e-8 };
        let (col_in_opt, accepted_pivot_tol) = {
            let mut choose_column = |tolerance| {
                dual_row.choose_possible(&alphar, &nonbasic_move, &work_dual, tolerance);
                dual_row.choose_final(
                    &alphar,
                    &nonbasic_move,
                    &nonbase_index,
                    &work_dual,
                    &work_bounds,
                    &tie_priority,
                )
            };
            match choose_column(pivot_tol) {
                None if updates_since_refactor == 0 => (choose_column(1e-10), 1e-10),
                choice => (choice, pivot_tol),
            }
        };
        if let Some(t3) = t3 {
            prof.dual_row_secs += t3.elapsed().as_secs_f64() * time_scale;
        }

        let col_in_nb = match col_in_opt {
            Some(c) => c,
            None => {
                // If we had updates since refactor, refactor once before declaring infeasible.
                if updates_since_refactor > 0 {
                    rebuild!();
                    refresh_primal!();
                    refresh_dual!();
                    continue;
                }
                // A rejected pivot only demonstrates infeasibility when
                // even the full nonbasic travel cannot reach the violated bound.
                let mut reachable = 0.0;
                for &i in &alphar.index[..alphar.count] {
                    let coefficient = alphar.array[i] * f64::from(dual_row.move_dir);
                    let movement = nonbasic_move[i];
                    if movement == NONBASIC_MOVE_FREE && coefficient != 0.0 {
                        reachable = f64::INFINITY;
                        break;
                    }
                    let rate = coefficient * f64::from(movement);
                    if rate > 0.0 {
                        let b = work_bounds[nonbase_index[i]];
                        if !b.is_boxed() {
                            reachable = f64::INFINITY;
                            break;
                        }
                        reachable += rate * (b.ub - b.lb);
                    }
                }
                if phase == 2 && reachable + opts.primal_tol < dual_row.work_delta {
                    // Price the full unscaled matrix: a coefficient omitted
                    // from alphar can have arbitrarily large nonbasic travel.
                    for ((y, rho), scale) in dense_buf
                        .iter_mut()
                        .zip(&rho_vec.array)
                        .zip(&scaling.row_scale)
                    {
                        *y = f64::from(dual_row.move_dir) * rho * scale;
                    }
                    if certifies_infeasibility(orig, &matrix.a_index, &dense_buf) {
                        status = LpStatus::Infeasible;
                        break;
                    }
                }
                recover_basis!(
                    Some(num_col + base_index[row_out]),
                    "no stable dual ratio candidate or infeasibility proof"
                );
            }
        };

        let entering_col = nonbase_index[col_in_nb];
        let alpha_q_row_out = alphar.array[col_in_nb];

        // 5. FTRAN for entering column: B * aq = a_{entering_col}, saving mid for FT update.
        let t4 = sample_time.then(Instant::now);
        matrix.collect_col(entering_col, &mut aq_vec);
        let input_count = aq_vec.count;
        let ftran_hint = pivot_solve_history(
            num_row,
            input_count,
            last_ftran_support,
            history_density_ftran,
        );
        factor.ftran_save_mid(&mut aq_vec, &mut aq_mid, ftran_hint);
        last_ftran_support = aq_mid.count.max(aq_vec.count);
        reinversion.record_solve(&factor, input_count, last_ftran_support);
        DseDensitySwitch::smooth(&mut density_switch.ftran_density, aq_vec.density());
        history_density_ftran = 0.95 * history_density_ftran + 0.05 * aq_vec.density();

        if let Some(t4) = t4 {
            prof.ftran_secs += t4.elapsed().as_secs_f64() * time_scale;
        }

        let alpha_p = aq_vec.array[row_out];

        // Numerical stability check: compare alpha_p from FTRAN vs alpha_q_row_out from BTRAN.
        if alpha_p.abs() < accepted_pivot_tol || !consistent_pivot(alpha_p, alpha_q_row_out) {
            if updates_since_refactor == 0 {
                recover_basis!(
                    Some(num_col + base_index[row_out]),
                    "small or inconsistent tableau pivot"
                );
            }
            rebuild!();
            refresh_primal!();
            refresh_dual!();
            continue;
        }

        // A singleton pivot column changes no other edge weights, so the
        // second FTRAN has no consumers. The pivot weight uses only rho and alpha.
        let mut full_dse_density = 0.0;
        // B^-1 rho equals rho if its support consists of in-place logical
        // basis columns. Borrow rho directly, including after FT updates.
        let identity_dse = devex.is_none()
            && aq_vec.count > 1
            && rho_vec.count <= 16
            && !needs_ftran(&rho_vec, &base_index, num_col);
        let mut dse_unpermuted_dense = false;
        if devex.is_none() && aq_vec.count > 1 && !identity_dse {
            let tdse = sample_time.then(Instant::now);
            dse_vec.clear();
            let use_partial = num_row >= 5000
                && aq_vec.count <= 16
                && (aq_vec.count - 1) as f64 * history_density_btran < 0.2 * history_density_dse
                && iterations % 32 != 0;
            if use_partial {
                // The DSE update only reads (B^-1 rho) at rows changed by
                // the pivot. When those rows are very sparse, form each
                // required entry as (B^-T e_i)^T rho over the shorter vector.
                for &r in &aq_vec.index[..aq_vec.count] {
                    if r == row_out {
                        continue;
                    }
                    pi_vec.set_unit(r);
                    factor.btran(&mut pi_vec, btran_hint);
                    reinversion.record_solve(&factor, 1, pi_vec.count);
                    let value = sparse_dot(&pi_vec, &rho_vec);
                    dse_vec.array[r] = value;
                    dse_vec.index[dse_vec.count] = r;
                    dse_vec.count += 1;
                }
            } else {
                copy_sparse(&rho_vec, &mut dse_vec);
                let input_count = dse_vec.count;
                let hint = pivot_solve_history(
                    num_row,
                    input_count,
                    last_dse_support,
                    history_density_dse,
                );
                dse_unpermuted_dense = factor.ftran_dse(&mut dse_vec, hint);
                last_dse_support = dse_vec.count;
                reinversion.record_solve(&factor, input_count, dse_vec.count);
                full_dse_density = dse_vec.density();
                prof.dse_ftrans += 1;
                history_density_dse = 0.95 * history_density_dse + 0.05 * dse_vec.density();
            }
            if let Some(tdse) = tdse {
                let elapsed = tdse.elapsed().as_secs_f64() * time_scale;
                prof.dse_secs += elapsed;
                prof.ftran_secs += elapsed;
            }
        }

        if devex.is_none() {
            // Partial BTRAN dot products and singleton columns do not perform
            // a dense DSE FTRAN. Do not charge a stale full-vector density.
            DseDensitySwitch::smooth(&mut density_switch.dse_density, full_dse_density);
        }

        // 6. Apply bound flips, update primal, dual, DSE weights, basis, and LU factor.
        let t5 = sample_time.then(Instant::now);
        let theta_dual = dual_row.work_theta;

        // At a zero breakpoint, either side of an exactly zero-cost box is
        // dual feasible. Use these ties when the entrant alone would cross
        // its opposite bound and immediately become a new infeasible basic.
        let entering_b = work_bounds[entering_col];
        if theta_dual == 0.0 && work_dual[col_in_nb] == 0.0 && entering_b.is_boxed() {
            let capacity = alpha_p.abs() * (entering_b.ub - entering_b.lb);
            let mut remaining = dual_row.work_delta;
            if remaining > capacity {
                debug_assert!(dual_row.flip_vars.is_empty());
                for &slot in &alphar.index[..alphar.count] {
                    let b = work_bounds[nonbase_index[slot]];
                    if slot == col_in_nb
                        || work_dual[slot] != 0.0
                        || !matches!(nonbasic_move[slot], -1 | 1)
                        || !b.is_boxed()
                    {
                        continue;
                    }
                    let rate =
                        alphar.array[slot] * f64::from(dual_row.move_dir * nonbasic_move[slot]);
                    let travel = rate * (b.ub - b.lb);
                    if rate > accepted_pivot_tol && travel > 0.0 && travel <= remaining {
                        dual_row.flip_vars.push(slot);
                        remaining -= travel;
                        if remaining <= capacity {
                            break;
                        }
                    }
                }
            }
        }

        // 6a. Accumulate all flips before transforming the combined RHS.
        if !dual_row.flip_vars.is_empty() {
            if !collect_bound_flips(
                &matrix,
                &dual_row.flip_vars,
                &nonbase_index,
                &mut nonbasic_move,
                &mut nonbasic_val,
                &work_bounds,
                &mut flip_sums,
                &mut flip_rhs,
            ) {
                recover_basis!(
                    Some(num_col + base_index[row_out]),
                    "nonfinite flip displacement"
                );
            }
            let input_count = flip_rhs.count;
            if needs_ftran(&flip_rhs, &base_index, num_col) {
                factor.ftran(&mut flip_rhs, history_density_bfrt);
                reinversion.record_solve(&factor, input_count, flip_rhs.count);
                DseDensitySwitch::smooth(&mut history_density_bfrt, flip_rhs.density());
                prof.bfrt_ftrans += 1;
            }
            for k in 0..flip_rhs.count {
                let r = flip_rhs.index[k];
                basic_primal[r] -= flip_rhs.array[r];
            }
            dual_rhs.update_infeas_and_list(&flip_rhs, &basic_primal, &base_index, &work_bounds);
        }

        // 6b. Update dual values: d_N <- d_N - theta_dual * alphar.
        if theta_dual != 0.0 {
            let a_idx = &alphar.index[..alphar.count];
            let a_arr = &alphar.array[..num_col];
            let wd = &mut work_dual[..num_col];
            let (chunks, rem) = a_idx.as_chunks::<4>();
            // SAFETY: `alphar.index[..alphar.count]` contains distinct slots `< num_col == wd.len() == a_arr.len()`.
            unsafe {
                let wd_ptr = wd.as_mut_ptr();
                let a_ptr = a_arr.as_ptr();
                for chunk in chunks {
                    let (i0, i1, i2, i3) = (chunk[0], chunk[1], chunk[2], chunk[3]);
                    let d0 = *wd_ptr.add(i0) - theta_dual * *a_ptr.add(i0);
                    let d1 = *wd_ptr.add(i1) - theta_dual * *a_ptr.add(i1);
                    let d2 = *wd_ptr.add(i2) - theta_dual * *a_ptr.add(i2);
                    let d3 = *wd_ptr.add(i3) - theta_dual * *a_ptr.add(i3);
                    *wd_ptr.add(i0) = d0;
                    *wd_ptr.add(i1) = d1;
                    *wd_ptr.add(i2) = d2;
                    *wd_ptr.add(i3) = d3;
                }
                for &nb_pos in rem {
                    *wd_ptr.add(nb_pos) -= theta_dual * *a_ptr.add(nb_pos);
                }
            }
        } else if work_dual[col_in_nb] != 0.0 {
            // Harris can clip a slightly backwards dual step to zero. Make
            // the entrant stationary in the working objective before it is
            // basic. The normal cleanup reprices the original costs.
            work_cost[entering_col] -= work_dual[col_in_nb];
            costs_shifted = true;
            window = None;
        }
        // New nonbasic variable (the leaving basic variable) gets dual = -theta_dual.
        work_dual[col_in_nb] = -theta_dual;
        locality_sampler.maybe_sample(
            iterations as u64,
            &[
                zlp_telemetry::SliceSpan::of(&work_bounds),
                zlp_telemetry::SliceSpan::of(&work_dual),
            ],
            &alphar.index[..alphar.count],
        );

        // 6c. Update primal values for the pivot step.
        let out_bound = if dual_row.move_dir == -1 {
            out_b.lb
        } else {
            out_b.ub
        };
        let delta_primal_out = basic_primal[row_out] - out_bound;
        let theta_primal = delta_primal_out / alpha_p;

        let entering_value = nonbasic_val[col_in_nb] + theta_primal;

        // 6d. Swap basis & update CSR partition.
        swap_basis_slot(
            &mut matrix,
            &mut base_index,
            &mut nonbase_index,
            &mut inverse_nonbase,
            &mut nonbasic_val,
            &mut nonbasic_move,
            &work_bounds,
            row_out,
            col_in_nb,
            out_bound,
            if dual_row.move_dir == -1 { 1 } else { -1 },
        );

        // Update basic values and weights while the pivot column is hot.
        // The following infeasibility update also dirties their pricing blocks.
        if let Some(framework) = &mut devex {
            for &r in &aq_vec.index[..aq_vec.count] {
                basic_primal[r] -= theta_primal * aq_vec.array[r];
            }
            framework.update(&mut dual_rhs, &base_index, &aq_vec, row_out, pivot_weight);
            prof.devex_pivots += 1;
        } else {
            let cross = if identity_dse {
                &rho_vec.array
            } else {
                &dse_vec.array
            };
            let perm = (dse_unpermuted_dense && factor.has_col_perm()).then(|| factor.col_to_row());
            apply_dse_weights(
                &aq_vec,
                row_out,
                1.0 / alpha_p,
                pivot_weight,
                cross,
                perm,
                &mut dual_rhs.work_weight,
                Some((&mut basic_primal, theta_primal)),
            );
            if dse_unpermuted_dense {
                dse_vec.array[..num_row].fill(0.0);
                dse_vec.count = 0;
            }
        }

        basic_primal[row_out] = entering_value;

        // Update primal infeasibilities for rows touched by aq_vec.
        dual_rhs.update_infeas_and_list(&aq_vec, &basic_primal, &base_index, &work_bounds);

        // 6f. Update the FT representation, then compare accumulated solve
        // work with fresh LU work while retaining numerical/storage limits.
        updates_since_refactor += 1;
        iterations += 1;

        prof.basis_pivots += 1;
        prof.dual_phase1_pivots += usize::from(phase == 1);

        // |theta| * initial violation bounds the dual objective gain:
        // each preceding BFRT flip reduces the remaining violation.
        let stationary = theta_dual.abs() * dual_row.work_delta.max(1.0) <= opts.dual_tol;
        prof.degenerate_pivots += usize::from(stationary);
        stall.record(iterations, row_out, stationary, warm.is_some());

        let ft_failed = factor
            .update_precomputed(&aq_mid, &btran_u_ep, row_out)
            .is_err();
        if ft_failed && warm.is_some() {
            factor.tighten_pivot_threshold();
        }
        let need_refactor = reinversion.should_rebuild(&factor, updates_since_refactor);
        if let Some(t5) = t5 {
            prof.update_secs += t5.elapsed().as_secs_f64() * time_scale;
        }
        // A rebuild uses aq_vec as scratch for primal recomputation.
        let sample = if devex.is_none() {
            drift.sample_row(iterations, &aq_vec, row_out)
        } else {
            None
        };
        if need_refactor || ft_failed {
            rebuild!();
            refresh_dual!();
            correct_dual!();
            refresh_primal!();
        }
        if warm.is_some() && plateau.stalled(stationary, &dual_rhs.work_infeas) {
            prof.stall_bailout = true;
            break;
        }
        if let Some(row) = sample {
            let tdse = Instant::now();
            pi_vec.set_unit(row);
            factor.btran(&mut pi_vec, btran_hint);
            reinversion.record_solve(&factor, 1, pi_vec.count);
            let exact = pi_vec.norm2();
            prof.dse_weight_checks += 1;
            prof.dse_secs += tdse.elapsed().as_secs_f64();
            if !exact.is_finite() || exact == 0.0 {
                recover_basis!(None, "invalid sampled DSE weight");
            }
            drift.correct(&mut dual_rhs, row, exact, iterations);
        }
    }

    zlp_telemetry::record_locality(locality_sampler.snapshot());

    // Reconstruct unscaled primal solution, certify primal & dual residuals, and export duals.
    let (mut result, dual) = finalize_simplex_solution(
        orig,
        &matrix,
        &scaling,
        &mut factor,
        &base_index,
        &nonbase_index,
        &inverse_nonbase,
        &nonbasic_move,
        &nonbasic_val,
        &basic_primal,
        &orig_cost,
        &mut pi_vec,
        &mut dense_buf,
        opts,
        status,
        iterations,
        prof,
        t_all,
        export_dual,
        false,
        profile_warm,
        "dual",
        dual_violation(&nonbasic_move, &work_dual),
    );
    if let Some(start) = warm
        && (result.status == LpStatus::Optimal
            || (result.status == LpStatus::MaxIterations
                && result.profile.stall_bailout
                && phase == 2))
    {
        start.basis.base_index = base_index;
        start.basis.nonbase_index = nonbase_index;
        start.basis.nonbasic_move = nonbasic_move;
    }
    result.profile.observed_btran_density = history_density_btran;
    if let Some(policy) = stall_bailout.as_ref()
        && result.profile.online_calibrated_secs == 0.0
        && policy.online_est_pivots > 0.0
        && iterations >= 10
    {
        let pivot_secs = (result.profile.total_secs - result.profile.setup_secs).max(0.005);
        let rate = (iterations as f64) / pivot_secs;
        result.profile.online_calibrated_secs =
            result.profile.setup_secs + policy.online_est_pivots / rate.max(1e-3);
    }
    (result, dual)
}

/// Reconstruct the unscaled primal solution, certify primal/dual residuals in original units
/// with iterative refinement, and optionally export unscaled row multipliers.
#[allow(clippy::too_many_arguments)]
pub(crate) fn finalize_simplex_solution(
    orig: &LpModel,
    matrix: &SparseMatrix,
    scaling: &Scaling,
    factor: &mut LuFactor,
    base_index: &[usize],
    nonbase_index: &[usize],
    inverse_nonbase: &[i32],
    nonbasic_move: &[i8],
    nonbasic_val: &[f64],
    basic_primal: &[f64],
    orig_cost: &[f64],
    pi_vec: &mut SparseVec,
    dense_buf: &mut [f64],
    opts: &DualSimplexOptions,
    mut status: LpStatus,
    iterations: usize,
    mut prof: SimplexProfile,
    t_all: Instant,
    export_dual: bool,
    warm_stalled: bool,
    profile_warm: bool,
    method_label: &str,
    fallback_dual_residual: f64,
) -> (SolveResult, Option<Vec<f64>>) {
    let (num_row, num_col) = (orig.num_row, orig.num_col);
    let mut all_x = vec![0.0f64; num_row + num_col];
    for i in 0..num_col {
        all_x[nonbase_index[i]] = nonbasic_val[i];
    }
    for r in 0..num_row {
        all_x[base_index[r]] = basic_primal[r];
    }
    let mut col_value = vec![0.0f64; num_col];
    let mut objective = orig.obj_offset;
    for c in 0..num_col {
        let v = all_x[c] * scaling.col_scale[c];
        col_value[c] = v;
        objective += orig.col_cost[c] * v;
    }

    // Compute unscaled primal residual (max violation of row bounds & col bounds).
    let certifying = matches!(status, LpStatus::Optimal | LpStatus::Unbounded);
    let primal_tol = opts.primal_tol.min(CERTIFICATE_TOL);
    let (primal_residual, primal_ok) = if certifying {
        original_primal_certificate(orig, &col_value, primal_tol)
    } else {
        (original_primal_residual(orig, &col_value, None), true)
    };
    if certifying && (!primal_ok || !objective.is_finite()) {
        if profile_warm {
            eprintln!(
                "crossover {method_label} certificate: iter={iterations} primal={primal_residual:e} objective={objective:e}"
            );
        }
        status = LpStatus::NumericalError;
    }

    let dual_residual = if status == LpStatus::Optimal || warm_stalled {
        compute_multipliers(factor, base_index, orig_cost, pi_vec, dense_buf);
        refine_multipliers(matrix, factor, base_index, orig_cost, pi_vec, dense_buf);
        let cert_dual_tol = opts.dual_tol.min(CERTIFICATE_TOL);
        let (stationarity, residual, dual_ok) = certify_row_prices(
            orig,
            scaling,
            inverse_nonbase,
            nonbasic_move,
            &mut pi_vec.array,
            cert_dual_tol,
        );
        let certificate_residual = stationarity.max(residual);
        if warm_stalled {
            certificate_residual
        } else if !stationarity.is_finite() || !residual.is_finite() || !dual_ok {
            if profile_warm {
                eprintln!(
                    "crossover {method_label} certificate: iter={iterations} stationarity={stationarity:e} dual={residual:e}"
                );
            }
            status = LpStatus::NumericalError;
            certificate_residual
        } else {
            // Preserve the result's reduced-cost feasibility diagnostic; basic
            // stationarity is a separate prerequisite for accepting Optimal.
            residual
        }
    } else {
        fallback_dual_residual
    };

    let dual = (export_dual && status == LpStatus::Optimal).then(|| {
        pi_vec
            .array
            .iter()
            .zip(&scaling.row_scale)
            .map(|(pi, scale)| pi * scale)
            .collect()
    });
    prof.total_secs = t_all.elapsed().as_secs_f64();
    (
        SolveResult {
            status,
            objective,
            iterations,
            primal_residual,
            dual_residual,
            col_value,
            profile: prof,
        },
        dual,
    )
}

/// Empty LPs still require every bound to be consistent before an unbounded
/// column can determine the status. Inverted intervals are never clamped.
pub(crate) fn solve_empty_model(
    model: &LpModel,
    opts: &DualSimplexOptions,
    iterations: usize,
    mut profile: SimplexProfile,
    start: Instant,
) -> SolveResult {
    debug_assert!(model.num_row == 0 || model.num_col == 0);
    let mut residual = 0.0_f64;
    for (&lo, &hi) in model.col_lb.iter().zip(&model.col_ub) {
        residual = residual.max(lo - hi);
    }
    for (&lo, &hi) in model.row_lb.iter().zip(&model.row_ub) {
        residual = residual.max(lo - hi);
    }
    let inverted_bounds = residual > 0.0;
    if model.num_col == 0 {
        for (&lo, &hi) in model.row_lb.iter().zip(&model.row_ub) {
            residual = residual.max(lo).max(-hi);
        }
    }
    let mut status = if inverted_bounds || residual > opts.primal_tol.min(CERTIFICATE_TOL) {
        LpStatus::Infeasible
    } else {
        LpStatus::Optimal
    };
    let mut col_value = vec![0.0; model.num_col];
    let mut objective = model.obj_offset;
    if status == LpStatus::Optimal {
        for (c, x) in col_value.iter_mut().enumerate() {
            let cost = model.col_cost[c];
            let lo = model.col_lb[c];
            let hi = model.col_ub[c];
            if (cost > 0.0 && lo <= -INF * 0.5) || (cost < 0.0 && hi >= INF * 0.5) {
                status = LpStatus::Unbounded;
                break;
            }
            *x = if cost > 0.0 {
                lo
            } else if cost < 0.0 {
                hi
            } else {
                0.0_f64.clamp(lo, hi)
            };
            objective += cost * *x;
        }
    }
    objective = match status {
        LpStatus::Infeasible => f64::INFINITY,
        LpStatus::Unbounded => f64::NEG_INFINITY,
        _ => objective,
    };
    profile.total_secs = start.elapsed().as_secs_f64();
    SolveResult {
        status,
        objective,
        iterations,
        primal_residual: residual,
        dual_residual: 0.0,
        col_value,
        profile,
    }
}

/// Preserve the CSC-order diagnostic used by callers. A terminal certificate
/// also checks exact product sums, subtracting the row sides before rounding.
pub(crate) fn original_primal_residual(
    lp: &LpModel,
    x: &[f64],
    certificate_tol: Option<f64>,
) -> f64 {
    let mut activity = vec![0.0; lp.num_row];
    let mut exact = certificate_tol.map(|_| vec![ProductSum::default(); lp.num_row]);
    let mut residual = 0.0_f64;
    for (c, &value) in x.iter().enumerate() {
        if !value.is_finite() {
            return f64::INFINITY;
        }
        residual = residual.max(lp.col_lb[c] - value).max(value - lp.col_ub[c]);
        if value != 0.0 {
            for k in lp.a_start[c]..lp.a_start[c + 1] {
                let r = lp.a_index[k];
                activity[r] += lp.a_value[k] * value;
                if let Some(sums) = &mut exact {
                    sums[r].add_product(lp.a_value[k], value);
                }
            }
        }
    }
    for (r, &v) in activity.iter().enumerate() {
        if !v.is_finite() {
            return f64::INFINITY;
        }
        residual = residual.max(lp.row_lb[r] - v).max(v - lp.row_ub[r]);
    }
    if let (Some(sums), Some(tol)) = (exact, certificate_tol) {
        for (r, sum) in sums.iter().enumerate() {
            let error = sum.bound_violation(lp.row_lb[r], lp.row_ub[r]);
            if error > tol {
                residual = residual.max(error);
            }
        }
    }
    residual
}

/// Terminal primal certificate in original units using per-column and per-row
/// scale-aware tolerances (`scaled_certificate_tol`), returning both the raw
/// maximum absolute residual (for diagnostics) and whether every bound/row passed.
pub(crate) fn original_primal_certificate(lp: &LpModel, x: &[f64], base_tol: f64) -> (f64, bool) {
    let mut activity = vec![0.0; lp.num_row];
    let mut row_abs_sum = vec![0.0; lp.num_row];
    let mut exact = vec![ProductSum::default(); lp.num_row];
    let mut residual = 0.0_f64;
    let mut ok = true;
    for (c, &value) in x.iter().enumerate() {
        if !value.is_finite() {
            return (f64::INFINITY, false);
        }
        let col_err = (lp.col_lb[c] - value).max(value - lp.col_ub[c]).max(0.0);
        residual = residual.max(col_err);
        if col_err > scaled_certificate_tol(base_tol, value.abs()) {
            ok = false;
        }
        if value != 0.0 {
            for k in lp.a_start[c]..lp.a_start[c + 1] {
                let r = lp.a_index[k];
                let prod = lp.a_value[k] * value;
                activity[r] += prod;
                row_abs_sum[r] += prod.abs();
                exact[r].add_product(lp.a_value[k], value);
            }
        }
    }
    for (r, &v) in activity.iter().enumerate() {
        if !v.is_finite() {
            return (f64::INFINITY, false);
        }
        let exact_v = exact[r].value();
        let act_err = (lp.row_lb[r] - v).max(v - lp.row_ub[r]).max(0.0);
        let exact_err = exact[r].bound_violation(lp.row_lb[r], lp.row_ub[r]);
        let bound_scale = if exact_v < lp.row_lb[r] {
            lp.row_lb[r].abs()
        } else if exact_v > lp.row_ub[r] {
            lp.row_ub[r].abs()
        } else {
            0.0
        };
        let row_scale = exact_v.abs().max(if bound_scale < 0.5 * INF {
            bound_scale
        } else {
            0.0
        });
        // Allow bounded cancellation noise (capped at 1e-6) on large-term rows
        // (e.g. balance rows with ~1e8 terms cancelling to 0), without ever
        // accepting O(1) catastrophic cancellation errors.
        let cancel_tol =
            scaled_certificate_tol(base_tol, row_abs_sum[r]).min(1e-6_f64.max(base_tol));
        let row_tol = scaled_certificate_tol(base_tol, row_scale).max(cancel_tol);
        residual = residual.max(act_err);
        if !exact_err.is_finite() || exact_err > row_tol {
            residual = residual.max(exact_err);
            ok = false;
        }
    }
    (residual, ok)
}

fn structural_reduced_cost_and_scale(
    model: &LpModel,
    scaling: &Scaling,
    pi: &[f64],
    col: usize,
) -> (f64, f64) {
    let mut sum = ProductSum::default();
    let mut scale = model.col_cost[col].abs();
    sum.add_product(model.col_cost[col], 1.0);
    for k in model.a_start[col]..model.a_start[col + 1] {
        let r = model.a_index[k];
        let y = pi[r] * scaling.row_scale[r];
        scale += (model.a_value[k] * y).abs();
        sum.add_product(-model.a_value[k], y);
    }
    (sum.value(), scale)
}

/// With cancelling products a one-ulp change in a price can exceed the entire
/// absolute stationarity tolerance. Try neighboring representable prices for
/// the two dominant terms, then check every original column and row sign again.
pub(crate) fn certify_row_prices(
    model: &LpModel,
    scaling: &Scaling,
    inverse: &[i32],
    moves: &[i8],
    pi: &mut [f64],
    tol: f64,
) -> (f64, f64, bool) {
    let initial = original_dual_residuals_scaled(model, scaling, inverse, moves, pi, tol);
    if initial.2 || !initial.0.is_finite() || !initial.1.is_finite() {
        return initial;
    }
    let mut trial = pi.to_vec();
    for (col, &slot) in inverse[..model.num_col].iter().enumerate() {
        if slot >= 0 {
            continue;
        }
        let (residual, col_scale) = structural_reduced_cost_and_scale(model, scaling, &trial, col);
        if residual.abs() <= scaled_certificate_tol(tol, col_scale) {
            continue;
        }
        let mut first = (0.0, 0, 0.0);
        let mut second = first;
        for k in model.a_start[col]..model.a_start[col + 1] {
            let r = model.a_index[k];
            let a = model.a_value[k];
            let term = ((trial[r] * scaling.row_scale[r] * a).abs(), r, a);
            if term.0 > first.0 {
                second = first;
                first = term;
            } else if term.0 > second.0 {
                second = term;
            }
        }
        if first.1 == second.1 || second.0 == 0.0 || residual.abs() > 8.0 * f64::EPSILON * first.0 {
            continue;
        }
        let (_, r, a) = first;
        let (_, q, b) = second;
        let (old_r, old_q) = (trial[r], trial[q]);
        let mut best = residual.abs();
        let (mut down, mut up) = (old_r, old_r);
        for _ in 0..4 {
            for v in [down, up] {
                let dr = v * scaling.row_scale[r] - old_r * scaling.row_scale[r];
                let rem = (-a).mul_add(dr, residual);
                let w = old_q + (rem / b) / scaling.row_scale[q];
                let dq = w * scaling.row_scale[q] - old_q * scaling.row_scale[q];
                let error = (-b).mul_add(dq, rem).abs();
                if error < best && w.is_finite() {
                    trial[r] = v;
                    trial[q] = w;
                    best = error;
                }
            }
            down = down.next_down();
            up = up.next_up();
        }
    }
    let checked = original_dual_residuals_scaled(model, scaling, inverse, moves, &trial, tol);
    if checked.2 {
        pi.copy_from_slice(&trial);
        checked
    } else {
        initial
    }
}

/// Check stationarity of basic columns and feasible reduced-cost signs of
/// nonbasics in original units, using every original matrix coefficient.
/// A small scaled residual cannot certify a large original reduced cost.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn original_dual_residuals(
    model: &LpModel,
    scaling: &Scaling,
    inverse_nonbase: &[i32],
    moves: &[i8],
    scaled_pi: &[f64],
) -> (f64, f64) {
    let (stationarity, reduced_cost, _) = original_dual_residuals_scaled(
        model,
        scaling,
        inverse_nonbase,
        moves,
        scaled_pi,
        CERTIFICATE_TOL,
    );
    (stationarity, reduced_cost)
}

fn original_dual_residuals_scaled(
    model: &LpModel,
    scaling: &Scaling,
    inverse_nonbase: &[i32],
    moves: &[i8],
    scaled_pi: &[f64],
    base_tol: f64,
) -> (f64, f64, bool) {
    let mut stationarity = 0.0_f64;
    let mut reduced_cost = 0.0_f64;
    let mut ok = true;
    for (col, &slot) in inverse_nonbase.iter().enumerate() {
        let (cost, scale, lo, hi) = if col < model.num_col {
            let (rc, s) = structural_reduced_cost_and_scale(model, scaling, scaled_pi, col);
            (rc, s, model.col_lb[col], model.col_ub[col])
        } else {
            let row = col - model.num_col;
            let rc = -scaled_pi[row] * scaling.row_scale[row];
            (rc, rc.abs(), -model.row_ub[row], -model.row_lb[row])
        };
        if !cost.is_finite() {
            return (f64::INFINITY, f64::INFINITY, false);
        }
        let col_tol = scaled_certificate_tol(base_tol, scale);
        if slot < 0 {
            let err = cost.abs();
            stationarity = stationarity.max(err);
            if err > col_tol {
                ok = false;
            }
            continue;
        }
        let violation = if lo == hi {
            0.0
        } else if moves[slot as usize] == 0 {
            cost.abs()
        } else {
            dual_infeasibility(moves[slot as usize], cost)
        };
        reduced_cost = reduced_cost.max(violation);
        if violation > col_tol {
            ok = false;
        }
    }
    (stationarity, reduced_cost, ok)
}

/// Map the entering column and basic directions back to original column units.
pub(crate) fn certifies_entering_ray(
    model: &LpModel,
    scaling: &Scaling,
    basis: &[usize],
    entering: usize,
    direction: f64,
    column: &SparseVec,
) -> bool {
    let mut ray = vec![0.0; model.num_col];
    if entering < model.num_col {
        ray[entering] = direction * scaling.col_scale[entering];
    }
    for &row in &column.index[..column.count] {
        let col = basis[row];
        if col < model.num_col {
            ray[col] = -direction * column.array[row] * scaling.col_scale[col];
        }
    }
    certifies_primal_ray(model, &ray)
}

/// A bad pivot is local to the current vertex. Rebuild once before setting
/// it aside, and reconsider all candidates after a pivot or a bound flip.
#[derive(Default)]
pub(crate) struct PivotRetry {
    iteration: Option<usize>,
    pub(crate) rejected: std::collections::BTreeSet<usize>,
}

impl PivotRetry {
    pub(crate) fn advance(&mut self, iteration: usize) -> bool {
        if self.iteration.is_some_and(|i| i != iteration) {
            self.iteration = None;
            self.rejected.clear();
        }
        self.iteration.is_some()
    }

    /// Slots identify entering nonbasics. Offset variable IDs identify leaving
    /// basics, even when a permuted logical is in a different basis position.
    pub(crate) fn record_repairs(
        &mut self,
        iteration: usize,
        cols: usize,
        swaps: &[(usize, usize)],
    ) {
        self.iteration = Some(iteration);
        self.rejected.clear();
        for &(slot, logical) in swaps {
            self.rejected.insert(slot);
            self.rejected.insert(cols + logical);
        }
    }

    pub(crate) fn already_rebuilt(&mut self, iteration: usize) -> bool {
        self.iteration.replace(iteration) == Some(iteration)
    }
}

/// LU reports rank repairs by exchanging an unpivoted column with a row logical.
/// Moves and values belong to variables, although simplex stores them by slot.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_simplex_basis(
    factor: &mut LuFactor,
    matrix: &mut SparseMatrix,
    basic: &mut [usize],
    nonbasic: &mut [usize],
    inverse: &mut [i32],
    moves: &mut [i8],
    values: &mut [f64],
    bounds: &[Bounds],
    allow_repair: bool,
    deadline: Option<Instant>,
    profile: &mut SimplexProfile,
) -> Result<Vec<(usize, usize)>, String> {
    let mut repaired_slots: Vec<(usize, usize)> = Vec::new();
    let mut last_structural_count = None;
    loop {
        profile.refactor_count += 1;
        if factor.build_with_deadline(matrix, basic, nonbasic, inverse, deadline)? == 0 {
            break;
        }
        if !allow_repair {
            return Err("Singular basis".into());
        }
        for &(slot, previous) in factor.singular_replacements() {
            if !repaired_slots.iter().any(|&(s, _)| s == slot) {
                repaired_slots.push((slot, previous));
            }
        }
        // Independently factor the repaired partition. If even that build
        // needs repair, require progress before trying another inversion.
        let structural_count = basic.iter().filter(|&&j| j < matrix.num_col).count();
        if last_structural_count.is_some_and(|previous| structural_count >= previous) {
            return Err("Repeated singular basis repair without rank progress".into());
        }
        last_structural_count = Some(structural_count);
        factor.tighten_pivot_threshold();
    }
    let mut replacements = Vec::new();
    if last_structural_count.is_some() {
        repaired_slots.sort_unstable_by_key(|&(slot, _)| slot);
        for (slot, previous) in repaired_slots {
            let j = nonbasic[slot];
            if previous != j {
                replacements.push((slot, previous));
                let b = bounds[j];
                (moves[slot], values[slot]) = initial_bound(b.lb, b.ub);
            }
        }
        matrix.rebuild_partition(inverse);
    }
    Ok(replacements)
}

pub(crate) fn initial_bound(lo: f64, hi: f64) -> (i8, f64) {
    if hi == lo {
        (0, lo)
    } else if lo > -INF * 0.5 && (hi >= INF * 0.5 || lo.abs() <= hi.abs()) {
        (1, lo)
    } else if hi < INF * 0.5 {
        (-1, hi)
    } else {
        (NONBASIC_MOVE_FREE, 0.0)
    }
}

#[inline]
pub fn consistent_pivot(column: f64, row: f64) -> bool {
    column.is_finite()
        && row.is_finite()
        && (column - row).abs() <= 1e-6 * column.abs().max(row.abs())
}

pub(crate) fn compute_primal(
    matrix: &SparseMatrix,
    factor: &mut LuFactor,
    nonbase_index: &[usize],
    nonbasic_val: &[f64],
    basic_primal: &mut [f64],
    _dense_buf: &mut [f64],
    rhs: &mut SparseVec,
) {
    let m = rhs.size;
    rhs.array[..m].fill(0.0);
    for (&col, &v) in nonbase_index.iter().zip(nonbasic_val) {
        if v != 0.0 {
            matrix.axpy_col(col, -v, &mut rhs.array[..m]);
        }
    }
    let mut count = 0usize;
    let rhs_idx = &mut rhs.index[..m];
    for (row, &val) in rhs.array[..m].iter().enumerate() {
        if val != 0.0 {
            rhs_idx[count] = row;
            count += 1;
        }
    }
    rhs.count = count;
    rhs.packed = false;
    factor.ftran(rhs, 1.0);
    basic_primal.copy_from_slice(&rhs.array[..m]);
}

/// Recompute B^-T c_B without dropping small costs or multipliers.
pub(crate) fn compute_multipliers(
    factor: &mut LuFactor,
    base_index: &[usize],
    work_cost: &[f64],
    pi: &mut SparseVec,
    _dense_buf: &mut [f64],
) {
    let m = base_index.len();
    let pi_arr = &mut pi.array[..m];
    let pi_idx = &mut pi.index[..m];
    let mut count = 0usize;
    for (r, (&col, dst)) in base_index.iter().zip(pi_arr.iter_mut()).enumerate() {
        let c = work_cost[col];
        *dst = c;
        if c != 0.0 {
            pi_idx[count] = r;
            count += 1;
        }
    }
    pi.count = count;
    pi.packed = false;
    factor.btran(pi, 1.0);
}

/// Apply up to 2 steps of iterative refinement to `B^T pi = c_B` in the
/// certificate path so ill-conditioned bases do not fail stationarity checks.
pub(crate) fn refine_multipliers(
    matrix: &SparseMatrix,
    factor: &mut LuFactor,
    base_index: &[usize],
    work_cost: &[f64],
    pi: &mut SparseVec,
    dense_buf: &mut [f64],
) {
    if std::env::var_os("ZLP_NO_2STEP_IR").is_some_and(|v| v != "0") {
        return;
    }
    let m = base_index.len();
    let mut delta = SparseVec::new(m);
    let mut prev_max = f64::INFINITY;
    for _ in 0..2 {
        let mut max_res = 0.0_f64;
        for (r, &col) in base_index.iter().enumerate() {
            let mut sum = ProductSum::default();
            sum.add_product(work_cost[col], 1.0);
            if col < matrix.num_col {
                for k in matrix.a_start[col]..matrix.a_start[col + 1] {
                    sum.add_product(-matrix.a_value[k], pi.array[matrix.a_index[k] as usize]);
                }
            } else {
                sum.add_product(-1.0, pi.array[col - matrix.num_col]);
            }
            let res = sum.value();
            if !res.is_finite() {
                return;
            }
            dense_buf[r] = res;
            max_res = max_res.max(res.abs());
        }
        if max_res <= 1e-13 || max_res >= prev_max * 0.5 {
            break;
        }
        prev_max = max_res;
        copy_solve_rhs(&mut delta, dense_buf);
        factor.btran(&mut delta, 1.0);
        if delta.array.iter().any(|v| !v.is_finite()) {
            break;
        }
        for r in 0..m {
            pi.array[r] += delta.array[r];
        }
    }
}

/// Recompute `work_dual = c_N - A_N^T pi` after solving `B^T pi = c_B` via `btran`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_dual_with_btran(
    matrix: &SparseMatrix,
    base_index: &[usize],
    nonbase_index: &[usize],
    work_cost: &[f64],
    work_dual: &mut [f64],
    pi: &mut SparseVec,
    drop_tiny: bool,
    mut btran: impl FnMut(&mut SparseVec),
) {
    let m = base_index.len();
    pi.count = 0;
    pi.packed = false;
    for (r, (&col, dst)) in base_index.iter().zip(&mut pi.array[..m]).enumerate() {
        let c = work_cost[col];
        let keep = if drop_tiny {
            c.abs() > crate::vector::TINY
        } else {
            c != 0.0
        };
        if keep {
            *dst = c;
            pi.index[pi.count] = r;
            pi.count += 1;
        } else {
            *dst = 0.0;
        }
    }
    btran(pi);
    if pi.count == 0 {
        for (dual_out, &col) in work_dual.iter_mut().zip(nonbase_index) {
            *dual_out = work_cost[col];
        }
        return;
    }
    let pi_arr = &pi.array[..matrix.num_row];
    for (dual_out, &col) in work_dual.iter_mut().zip(nonbase_index) {
        *dual_out = work_cost[col] - column_dot(matrix, col, pi_arr);
    }
}

/// Recompute reduced costs `c_N - A_N^T B^-T c_B` using `factor`.
pub(crate) fn compute_dual(
    matrix: &SparseMatrix,
    factor: &mut LuFactor,
    base_index: &[usize],
    nonbase_index: &[usize],
    work_cost: &[f64],
    work_dual: &mut [f64],
    pi: &mut SparseVec,
    _dense_buf: &mut [f64],
) {
    compute_dual_with_btran(
        matrix,
        base_index,
        nonbase_index,
        work_cost,
        work_dual,
        pi,
        false,
        |v| factor.btran(v, 1.0),
    );
}

/// Compare starting price vectors only. Basic reduced costs vanish, and the
/// objective offset is common to both bounds. A missing endpoint gives −∞.
fn starting_dual_bound(nonbasic: &[usize], dual: &[f64], bounds: &[Bounds]) -> Option<f64> {
    let mut bound = 0.;
    for (&j, &d) in nonbasic.iter().zip(dual) {
        if d == 0. {
            continue;
        }
        let b = bounds[j];
        let side = if d > 0. { b.lb } else { b.ub };
        if side.abs() >= 0.5 * INF {
            return None;
        }
        bound += d * side;
    }
    bound.is_finite().then_some(bound)
}

/// Position nonbasics at the allowed bound preferred by their reduced cost.
pub(crate) fn align_nonbasics(
    nonbase_index: &[usize],
    dual: &[f64],
    bounds: &[Bounds],
    moves: &mut [i8],
    values: &mut [f64],
) {
    for (i, &col) in nonbase_index.iter().enumerate() {
        let b = bounds[col];
        (moves[i], values[i]) = if b.is_fixed() {
            (0, b.lb)
        } else if b.has_lb() && (dual[i] >= 0.0 || !b.has_ub()) {
            (1, b.lb)
        } else if b.has_ub() {
            (-1, b.ub)
        } else {
            (NONBASIC_MOVE_FREE, 0.0)
        };
    }
}

pub(crate) fn dual_infeasibility(movement: i8, reduced_cost: f64) -> f64 {
    if !reduced_cost.is_finite() {
        return f64::INFINITY;
    }
    match movement {
        1 => (-reduced_cost).max(0.0),
        -1 => reduced_cost.max(0.0),
        NONBASIC_MOVE_FREE => reduced_cost.abs(),
        _ => 0.0,
    }
}

pub(crate) fn count_dual_infeasibilities(moves: &[i8], dual: &[f64], tol: f64) -> usize {
    moves
        .iter()
        .zip(dual)
        .filter(|&(m, d)| dual_infeasibility(*m, *d) > tol)
        .count()
}

pub(crate) fn dual_violation(moves: &[i8], dual: &[f64]) -> f64 {
    moves
        .iter()
        .zip(dual)
        .fold(0.0_f64, |largest, (&movement, &cost)| {
            largest.max(dual_infeasibility(movement, cost))
        })
}

fn unscaled_dual_violation(
    nonbase_index: &[usize],
    nonbasic_move: &[i8],
    work_dual: &[f64],
    num_col: usize,
    scaling: &Scaling,
    tol: f64,
) -> (f64, f64) {
    let mut max_unscaled = 0.0_f64;
    let mut min_offending_scaled = f64::INFINITY;
    for (i, &col) in nonbase_index.iter().enumerate() {
        let viol = dual_infeasibility(nonbasic_move[i], work_dual[i]);
        if viol == 0.0 {
            continue;
        }
        let unscaled = if !scaling.scaled {
            viol
        } else if col < num_col {
            viol / scaling.col_scale[col]
        } else {
            viol * scaling.row_scale[col - num_col]
        };
        max_unscaled = max_unscaled.max(unscaled);
        if unscaled > tol && viol.is_finite() {
            min_offending_scaled = min_offending_scaled.min(viol);
        }
    }
    (max_unscaled, min_offending_scaled)
}

#[allow(clippy::too_many_arguments)]
fn cleanup_pricing_tolerance(
    nonbase_index: &[usize],
    nonbasic_move: &[i8],
    work_dual: &[f64],
    work_bounds: &[Bounds],
    num_col: usize,
    scaling: &Scaling,
    dual_tol: f64,
    cert_dual_tol: f64,
    polish_perturbed_cold: bool,
    check_unbounded_rays: bool,
) -> Option<f64> {
    let scaled_viol = dual_violation(nonbasic_move, work_dual);
    let (unscaled_viol, min_offending_scaled) = unscaled_dual_violation(
        nonbase_index,
        nonbasic_move,
        work_dual,
        num_col,
        scaling,
        cert_dual_tol,
    );
    if scaled_viol > dual_tol {
        return Some(dual_tol);
    }
    if unscaled_viol > cert_dual_tol {
        return if !scaling.scaled {
            Some(cert_dual_tol)
        } else if min_offending_scaled.is_finite() && min_offending_scaled > 0.0 {
            Some(
                dual_tol
                    .min(min_offending_scaled * 0.5)
                    .max(f64::MIN_POSITIVE),
            )
        } else {
            Some(dual_tol)
        };
    }
    let polish_tol = dual_tol * 0.01;
    if polish_perturbed_cold && scaled_viol > polish_tol {
        return Some(polish_tol);
    }
    if check_unbounded_rays {
        let has_unbounded_violation =
            nonbase_index
                .iter()
                .zip(nonbasic_move)
                .zip(work_dual)
                .any(|((&col, &mv), &d)| {
                    let viol = dual_infeasibility(mv, d);
                    if viol <= polish_tol {
                        return false;
                    }
                    let b = work_bounds[col];
                    (mv == 1 && !b.has_ub())
                        || (mv == -1 && !b.has_lb())
                        || mv == NONBASIC_MOVE_FREE
                });
        if has_unbounded_violation {
            return Some(polish_tol);
        }
    }
    None
}

pub(crate) enum PrimalStep {
    Pivot {
        row: usize,
        bound: f64,
        movement: i8,
    },
    Flip,
    Ray,
    Unstable,
}

/// Harris' two-pass ratio test for cleanup from a feasible primal basis.
#[allow(clippy::too_many_arguments)]
pub(crate) fn primal_ratio_test(
    column: &SparseVec,
    direction: f64,
    entering_step: f64,
    primal: &[f64],
    basis: &[usize],
    work_bounds: &[Bounds],
    tolerance: f64,
    pivot_tol: f64,
) -> PrimalStep {
    let mut limit = entering_step;
    let mut blockers = false;
    let bounds = column.index[..column.count].iter().filter_map(|&row| {
        let delta = -direction * column.array[row];
        let b = work_bounds[basis[row]];
        if delta > 0.0 && b.has_ub() {
            Some((row, b.ub, -1, b.ub - primal[row], delta))
        } else if delta < 0.0 && b.has_lb() {
            Some((row, b.lb, 1, primal[row] - b.lb, -delta))
        } else {
            None
        }
    });
    for (_, _, _, distance, rate) in bounds.clone() {
        blockers = true;
        limit = limit.min((distance.max(0.0) + 0.5 * tolerance) / rate);
    }
    let mut largest = pivot_tol;
    let mut best = None;
    for (row, bound, movement, distance, rate) in bounds {
        if rate > largest && distance.max(0.0) / rate <= limit {
            largest = rate;
            best = Some(PrimalStep::Pivot {
                row,
                bound,
                movement,
            });
        }
    }
    best.unwrap_or(if entering_step < INF * 0.5 && entering_step <= limit {
        PrimalStep::Flip
    } else if blockers {
        PrimalStep::Unstable
    } else {
        PrimalStep::Ray
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn degenerate_dual_chain_yields_only_with_an_enabled_stall_guard() {
        // Feasibility propagates by one row per pivot, at constant objective.
        let mut lp = chain_model(32, false);
        lp.col_cost.fill(0.0);
        let opts = DualSimplexOptions {
            refactor_freq: 1,
            ..Default::default()
        };
        let complete = solve_lp(&lp, &opts);
        assert_eq!(complete.status, LpStatus::Optimal);
        assert_eq!(complete.profile.degenerate_pivots, 32);
        assert!(!complete.profile.stall_bailout);

        let policy = StallBailoutOptions {
            min_pivots: 4,
            min_secs: 0.0,
            // Require a measured rebuild, independent of machine speed.
            min_refactor_fraction: 0.0,
            ..Default::default()
        };
        let (stopped, dual) = opts.solve_with_stall_bailout(&lp, policy);
        assert_eq!(stopped.status, LpStatus::MaxIterations);
        assert!(stopped.profile.stall_bailout);
        assert_eq!(stopped.iterations, 4);
        assert_eq!(stopped.profile.degenerate_pivots, 4);
        assert_eq!(stopped.profile.stalled_windows, 1);
        assert!(dual.is_none());

        lp.col_cost.fill(1.0);
        lp.obj_offset = 1e15;
        let (progressing, _) = opts.solve_with_stall_bailout(&lp, policy);
        assert_eq!(progressing.status, LpStatus::Optimal);
        assert_eq!(progressing.profile.stalled_windows, 0);
    }

    #[test]
    fn stall_windows_require_both_minima_and_local_refactor_dominance() {
        let policy = StallBailoutOptions {
            min_pivots: 5,
            min_secs: 2.0,
            min_refactor_fraction: 0.5,
            ..Default::default()
        };
        let start = Instant::now();
        let mut window: Option<StallWindow> = None;
        let mut profile = SimplexProfile::default();
        let mut observe = |pivots, seconds, factor_secs, objective| {
            profile.factor_secs = factor_secs;
            let bailout = StallWindow::observe(
                &mut window,
                &policy,
                pivots,
                start + std::time::Duration::from_secs(seconds),
                || objective,
                &mut profile,
            );
            (bailout, profile.stalled_windows)
        };
        assert_eq!(observe(0, 0, 40.0, 5.0), (false, 0));
        assert_eq!(observe(5, 1, 40.0, 5.0), (false, 0)); // Too little time.
        assert_eq!(observe(5, 2, 40.1, 5.0), (false, 1)); // Cheap rebuilds.
        assert_eq!(observe(9, 4, 42.0, 5.0), (false, 1)); // Too few pivots.
        assert_eq!(observe(10, 5, 42.5, 8.0), (false, 1)); // Objective improved.
        assert_eq!(observe(15, 7, 44.0, 8.0), (true, 2));
    }

    #[test]
    fn warm_basis_rejects_bad_partitions_and_statuses() {
        let mut lp = chain_model(2, false);
        lp.a_value.fill(0.);
        let valid = BasisSnapshot {
            num_row: 2,
            base_index: vec![2, 3],
            nonbase_index: vec![0, 1],
            nonbasic_move: vec![1, 1],
        };
        let opts = DualSimplexOptions::default();
        for (bases, nonbases, moves) in [
            ([2, 3], [0, 2], [1, 1]),  // duplicate logical
            ([2, 3], [0, 1], [1, -1]), // infinite upper side
        ] {
            let mut snapshot = BasisSnapshot {
                base_index: bases.to_vec(),
                nonbase_index: nonbases.to_vec(),
                nonbasic_move: moves.to_vec(),
                ..valid.clone()
            };
            let (result, dual) = solve_dual_from_basis(&lp, &mut snapshot, &opts, None);
            assert_eq!(result.status, LpStatus::NumericalError);
            assert!(dual.is_none());
            assert_eq!(snapshot.base_index, bases);
            assert_eq!(snapshot.nonbase_index, nonbases);
            assert_eq!(snapshot.nonbasic_move, moves);
        }
    }

    #[test]
    fn dual_simplex_warm_reprices_after_tiny_blocker() {
        // The most violated row has only a subthreshold pivot. The other
        // rows force y >= 1/4 and x >= 2^38 y, which satisfies it.
        let lp = LpModel {
            name: "tiny-redundant-row".into(),
            num_row: 3,
            num_col: 2,
            obj_offset: 0.,
            col_cost: vec![0., 1.],
            col_lb: vec![0.; 2],
            col_ub: vec![INF; 2],
            col_is_int: vec![false; 2],
            row_lb: vec![1., 0.25, 0.],
            row_ub: vec![INF; 3],
            a_start: vec![0, 2, 4],
            a_index: vec![0, 2, 1, 2],
            a_value: vec![2f64.powi(-35), 1., 1., -2f64.powi(38)],
        };
        let mut basis = BasisSnapshot {
            num_row: 3,
            base_index: vec![2, 3, 4],
            nonbase_index: vec![0, 1],
            nonbasic_move: vec![1, 1],
        };
        let opts = DualSimplexOptions {
            enable_scaling: false,
            ..Default::default()
        };
        let (result, prices) = solve_dual_from_basis(&lp, &mut basis, &opts, None);
        assert_eq!(result.status, LpStatus::Optimal);
        assert_eq!(result.col_value, [2f64.powi(36), 0.25]);
        assert_eq!(prices.unwrap(), [0., 1., 0.]);
        assert_eq!(result.objective, 0.25);
        assert!(result.primal_residual <= 1e-8 && result.dual_residual <= 1e-8);
    }

    #[test]
    fn warm_boxed_reduced_cost_violations_flip_without_a_pivot() {
        // The structural basic prices every column at 2. Two boxed columns
        // have the wrong side, while the third has zero reduced cost at upper.
        let lp = LpModel {
            name: "warm-box-flips".into(),
            num_row: 1,
            num_col: 4,
            obj_offset: 0.0,
            col_cost: vec![2., 1., 3., 2.],
            col_lb: vec![0.; 4],
            col_ub: vec![INF, 2., 3., 4.],
            col_is_int: vec![false; 4],
            row_lb: vec![10.],
            row_ub: vec![10.],
            a_start: vec![0, 1, 2, 3, 4],
            a_index: vec![0; 4],
            a_value: vec![1.; 4],
        };
        let mut basis = BasisSnapshot {
            num_row: 1,
            base_index: vec![0],
            nonbase_index: vec![4, 2, 3, 1],
            nonbasic_move: vec![0, -1, -1, 1],
        };
        let opts = DualSimplexOptions {
            max_iter: 1,
            ..Default::default()
        };
        let (result, dual) = solve_dual_from_basis(&lp, &mut basis, &opts, None);
        assert_eq!(result.status, LpStatus::Optimal);
        assert_eq!(
            (result.profile.dual_phase1_pivots, result.iterations),
            (0, 0)
        );
        assert_eq!(basis.base_index, [0]);
        assert_eq!(basis.nonbasic_move, [0, 1, -1, -1]);
        assert_eq!(result.col_value, [4., 2., 0., 4.]);
        assert_eq!(dual.unwrap(), [2.]);
        assert_eq!(result.objective, 18.);
    }

    #[test]
    fn warm_phase_one_repairs_one_sided_and_free_columns_on_the_supplied_basis() {
        // x + y = b, with y basic and just x having an improving infinite
        // direction. The disconnected boxed column must keep its upper side.
        for (direction, movement) in [
            (1., 1),
            (-1., -1),
            (1., NONBASIC_MOVE_FREE),
            (-1., NONBASIC_MOVE_FREE),
        ] {
            let b = 4. * direction;
            let cx = 2. - direction;
            let lp = LpModel {
                name: "warm-one-bad-dual".into(),
                num_row: 1,
                num_col: 3,
                obj_offset: 0.,
                col_cost: vec![cx, 2., 0.],
                col_lb: vec![
                    if movement == 1 { 0. } else { -INF },
                    if direction > 0. { 0. } else { -INF },
                    0.,
                ],
                col_ub: vec![
                    if movement == -1 { 0. } else { INF },
                    if direction < 0. { 0. } else { INF },
                    7.,
                ],
                col_is_int: vec![false; 3],
                row_lb: vec![b],
                row_ub: vec![b],
                a_start: vec![0, 1, 2, 2],
                a_index: vec![0, 0],
                a_value: vec![1., 1.],
            };
            let mut basis = BasisSnapshot {
                num_row: 1,
                base_index: vec![1],
                nonbase_index: vec![3, 0, 2],
                nonbasic_move: vec![0, movement, -1],
            };
            let opts = DualSimplexOptions {
                max_iter: 2,
                ..Default::default()
            };
            let (result, dual) = solve_dual_from_basis(&lp, &mut basis, &opts, None);
            assert_eq!(result.status, LpStatus::Optimal);
            assert_eq!(
                (result.profile.dual_phase1_pivots, result.iterations),
                (1, 1)
            );
            assert_eq!(basis.base_index, [0]);
            assert_eq!(result.col_value, [b, 0., 7.]);
            assert_eq!(dual.unwrap(), [cx]);
            assert_eq!(result.objective, b * cx);
        }
    }

    #[test]
    fn warm_phase_one_breaks_a_zero_step_chain_before_restoring_original_bounds() {
        // min -x[n-1] with 0 <= x[n-1] <= ... <= x[0] <= 1. Only the
        // last column needs an artificial cap. All other structural columns
        // have zero reduced cost until the first row blocks the direction.
        let n = 25;
        let mut lp = chain_model(n, false);
        lp.row_lb.fill(-INF);
        lp.row_ub.fill(0.);
        lp.row_ub[0] = 1.;
        lp.col_cost.fill(0.);
        lp.col_cost[n - 1] = -1.;
        let mut basis = BasisSnapshot {
            num_row: n,
            base_index: (n..2 * n).collect(),
            nonbase_index: (0..n).collect(),
            nonbasic_move: vec![1; n],
        };
        std::mem::swap(
            &mut basis.base_index[n - 1],
            &mut basis.nonbase_index[n - 2],
        );
        let opts = DualSimplexOptions {
            max_iter: 2 * n,
            ..Default::default()
        };
        let (result, dual) = solve_dual_from_basis(&lp, &mut basis, &opts, None);
        assert_eq!(result.status, LpStatus::Optimal);
        assert!(result.profile.dual_phase1_pivots >= 16);
        assert!(result.profile.cost_perturbations > 0);
        assert_eq!(result.col_value, vec![1.; n]);
        assert_eq!(dual.unwrap(), vec![-1.; n]);
        assert_eq!(result.objective, -1.);
        assert_eq!((result.primal_residual, result.dual_residual), (0., 0.));
    }

    #[test]
    fn warm_degenerate_chain_perturbs_and_certifies_the_original_row_duals() {
        // Row 0 is already basic at the crossover vertex. The violation
        // propagates through distinct rows, all at zero dual step initially.
        let n = 25;
        let mut lp = chain_model(n, false);
        lp.col_cost.fill(0.);
        lp.col_cost[0] = 3.;
        let mut basis = BasisSnapshot {
            num_row: n,
            base_index: std::iter::once(0).chain(n + 1..2 * n).collect(),
            nonbase_index: std::iter::once(n).chain(1..n).collect(),
            nonbasic_move: vec![1; n],
        };
        basis.nonbasic_move[0] = -1;
        let opts = DualSimplexOptions {
            max_iter: n,
            ..Default::default()
        };
        let (result, dual) = solve_dual_from_basis(&lp, &mut basis, &opts, None);
        assert_eq!(result.status, LpStatus::Optimal);
        assert_eq!(
            (result.profile.dual_phase1_pivots, result.iterations),
            (0, n - 1)
        );
        assert_eq!(result.profile.cost_perturbations, 1);
        assert_eq!(result.col_value, vec![1.; n]);
        let y = dual.unwrap();
        assert_eq!(y, lp.col_cost);
        assert_eq!(result.objective, y[0] * lp.row_lb[0]);
        assert_eq!((result.primal_residual, result.dual_residual), (0., 0.));
    }

    #[test]
    fn native_row_duals_reproduce_the_original_bounded_objective() {
        let lp = LpModel {
            name: "scaled-row-duals".into(),
            num_row: 2,
            num_col: 3,
            obj_offset: 7.0,
            col_cost: vec![3.0, -2.0, -1.0],
            col_lb: vec![0.0; 3],
            col_ub: vec![INF, 5.0, 3.0],
            col_is_int: vec![false; 3],
            row_lb: vec![32.0, -INF],
            row_ub: vec![INF, 8.0],
            a_start: vec![0, 1, 2, 2],
            a_index: vec![0, 1],
            a_value: vec![16.0, 4.0],
        };
        for enable_scaling in [true, false] {
            let opts = DualSimplexOptions {
                enable_scaling,
                ..Default::default()
            };
            let (result, dual) = solve_lp_with_dual(&lp, &opts);
            assert_eq!(result.status, LpStatus::Optimal);
            let dual = dual.unwrap();
            assert_eq!(dual, [3.0 / 16.0, -0.5]);
            let dual_obj = lp.obj_offset
                + lp.row_lb[0] * dual[0]
                + lp.row_ub[1] * dual[1]
                + lp.col_ub[2] * lp.col_cost[2];
            assert_eq!(dual_obj, 6.0);
            assert_eq!(result.objective, dual_obj);
        }
    }

    #[test]
    fn dual_of_beales_cycling_lp_reaches_the_original_optimum() {
        // Dual of Beale's cycling example. Two of its three costs are zero.
        let lp = LpModel {
            name: "dual-beale".into(),
            num_row: 4,
            num_col: 3,
            obj_offset: 0.0,
            col_cost: vec![0.0, 0.0, 1.0],
            col_lb: vec![0.0; 3],
            col_ub: vec![INF; 3],
            col_is_int: vec![false; 3],
            row_lb: vec![10.0, -57.0, -9.0, -24.0],
            row_ub: vec![INF; 4],
            a_start: vec![0, 4, 8, 9],
            a_index: vec![0, 1, 2, 3, 0, 1, 2, 3, 0],
            a_value: vec![0.5, -5.5, -2.5, 9.0, 0.5, -1.5, -0.5, 1.0, 1.0],
        };
        for enable_scaling in [false, true] {
            let opts = DualSimplexOptions {
                max_iter: 64,
                enable_scaling,
                ..Default::default()
            };
            let result = solve_lp(&lp, &opts);
            assert_eq!(result.status, LpStatus::Optimal);
            assert!((result.objective - 1.0).abs() <= opts.dual_tol);
            assert!(result.primal_residual <= opts.primal_tol);
            assert!(result.dual_residual <= opts.dual_tol);
        }
    }

    #[test]
    fn warm_dual_stall_hands_phase_two_exchanges_to_primal() {
        // A unit equality violation travels down a free chain while the
        // objective stays zero. No nonbasic is eligible for a cost shift.
        let n = 64;
        let mut lp = chain_model(n, false);
        lp.col_cost.fill(0.);
        lp.col_lb.fill(-INF);
        lp.row_ub.copy_from_slice(&lp.row_lb);
        let mut basis = BasisSnapshot {
            num_row: n,
            base_index: (n..2 * n).collect(),
            nonbase_index: (0..n).collect(),
            nonbasic_move: vec![NONBASIC_MOVE_FREE; n],
        };
        let opts = DualSimplexOptions::default();
        let (stalled, prices) = solve_dual_from_basis(&lp, &mut basis, &opts, None);
        assert_eq!(stalled.status, LpStatus::MaxIterations);
        assert!(stalled.profile.stall_bailout);
        assert_eq!(stalled.profile.basis_pivots, 32);
        assert_eq!(basis.base_index.iter().filter(|&&j| j < n).count(), 32);
        assert!(prices.is_none());
        let (result, prices) = crate::primal::solve_primal_from_basis(&lp, &mut basis, &opts, None);
        assert_eq!(result.status, LpStatus::Optimal);
        assert_eq!(result.col_value, vec![1.; n]);
        assert_eq!(prices.unwrap(), vec![0.; n]);
    }

    #[test]
    fn warm_dual_plateau_distinguishes_flat_cost_from_stalled_bound_repair() {
        let mut plateau = WarmDualPlateau::default();
        for _ in 0..16 {
            assert!(!plateau.stalled(true, &[4., 1.]));
        }
        for _ in 0..16 {
            assert!(!plateau.stalled(true, &[1., 0.]));
        }
        for _ in 0..15 {
            assert!(!plateau.stalled(true, &[1., 0.]));
        }
        assert!(plateau.stalled(true, &[1., 0.]));
        assert!(!plateau.stalled(false, &[1., 0.]));
        for _ in 0..32 {
            assert!(!plateau.stalled(true, &[0., 0.]));
        }
    }

    #[test]
    fn zero_steps_need_basis_churn_before_costs_are_perturbed() {
        let mut stall = DualStall::new(51);
        for i in 1..=50 {
            stall.record(i, i, true, false);
            assert_eq!(stall.take_multiplier(), None);
        }
        stall.record(51, 1, false, false);
        for i in 52..59 {
            stall.record(i, 1, true, false);
            assert_eq!(stall.take_multiplier(), None);
        }
        stall.record(59, 1, true, false);
        assert_eq!(stall.take_multiplier(), Some(5.0));
        assert_eq!(stall.take_multiplier(), None);
    }

    #[test]
    fn perturbation_respects_cost_units_and_nonbasic_directions() {
        for (largest, magnitude) in [(0.01, 0.01), (1.0, 1.0), (1e8, 100.0)] {
            let original = [0.0, 0.0, 0.0, 0.0, largest];
            let mut cost = original;
            let mut dual = [0.0; 4];
            perturb_nonbasic_costs(
                &[0, 1, 2, 3],
                &[1, -1, 0, NONBASIC_MOVE_FREE],
                &original,
                &[0; 5],
                0,
                5e-7,
                &mut cost,
                &mut dual,
            );
            assert_eq!(dual, [5e-7 * magnitude, -5e-7 * magnitude, 0.0, 0.0]);
            assert_eq!(&cost[..4], &dual);
            assert_eq!(cost[4], largest);
        }
    }

    #[test]
    fn perturbed_boxed_bases_clean_up_on_the_original_objective() {
        // Each row initially admits the stronger boxed pivot x, then has
        // to replace it with y. On the true objective y alone is optimal.
        let n = 160;
        let mut lp = chain_model(n, false);
        lp.num_col = 2 * n + 1;
        lp.col_is_int = vec![false; lp.num_col];
        lp.row_lb.fill(2.0);
        lp.a_index = (0..n).flat_map(|r| [r, r]).collect();
        lp.a_value = (0..n).flat_map(|_| [1.0, 0.25]).collect();
        lp.a_start = (0..=2 * n).chain([2 * n]).collect();
        lp.col_lb = vec![0.0; lp.num_col];
        lp.col_ub = (0..n).flat_map(|_| [1.0, INF]).chain([0.0]).collect();
        lp.col_cost = (0..n).flat_map(|_| [2e-8, 0.0]).chain([1.0]).collect();
        let opts = DualSimplexOptions {
            enable_scaling: false,
            ..Default::default()
        };
        for (scale, min_perturbations) in [(1.0, 1), (0.001, 2)] {
            lp.col_cost[2 * n] = scale;
            if min_perturbations == 2 {
                // Resolve one block before the other. Each block replaces
                // its boxed basics, so basis churn recurs after the reseed.
                lp.row_lb[..n / 2].fill(8.0);
                for pair in lp.col_cost[..2 * n].chunks_exact_mut(2) {
                    pair[0] = 2e-9;
                }
            }
            let result = solve_attempt(
                &lp,
                &opts,
                false,
                0,
                SimplexProfile::default(),
                Instant::now(),
            );
            assert_eq!(result.status, LpStatus::Optimal);
            assert!(
                result.profile.cost_perturbations >= min_perturbations,
                "{:?}",
                result.profile
            );
            assert_eq!(result.objective, 0.0);
            assert!(
                result.col_value[..2 * n]
                    .chunks_exact(2)
                    .zip(&lp.row_lb)
                    .all(|(xy, lower)| xy == [0.0, 4.0 * lower])
            );
            assert_eq!((result.primal_residual, result.dual_residual), (0.0, 0.0));
        }
    }

    #[test]
    fn zero_cost_boxes_cover_a_dual_violation_in_one_pivot() {
        let n = 128;
        let lp = LpModel {
            name: "tied boxed breakpoints".into(),
            num_row: 1,
            num_col: n,
            col_is_int: vec![false; n],
            obj_offset: 3.0,
            col_cost: vec![0.0; n],
            col_lb: vec![0.0; n],
            col_ub: vec![1.0; n],
            row_lb: vec![95.5],
            row_ub: vec![95.5],
            a_start: (0..=n).collect(),
            a_index: vec![0; n],
            a_value: vec![1.0; n],
        };
        let opts = DualSimplexOptions {
            primal_tol: 1e-9,
            dual_tol: 1e-9,
            ..Default::default()
        };
        let mut basis = BasisSnapshot {
            num_row: 1,
            base_index: vec![n],
            nonbase_index: (0..n).collect(),
            nonbasic_move: vec![1; n],
        };
        for (result, dual) in [
            solve_lp_with_dual(&lp, &opts),
            solve_dual_from_basis(&lp, &mut basis, &opts, None),
        ] {
            assert_eq!((result.status, result.iterations), (LpStatus::Optimal, 1));
            assert_eq!(result.objective, 3.0);
            assert_eq!(result.col_value.iter().sum::<f64>(), 95.5);
            assert_eq!((result.primal_residual, result.dual_residual), (0., 0.));
            assert_eq!(dual.unwrap(), [0.0]);
        }
        assert_eq!(
            solve_dual_from_basis(&lp, &mut basis, &opts, None)
                .0
                .iterations,
            0
        );
    }

    #[test]
    fn bfrt_opposite_bound_flips_use_one_solve_only_when_needed() {
        // First make 2z basic. The next pivot flips x up to 1 and y down
        // to -2 before w enters. Their effects on the first row may cancel.
        for a in [2.0, 3.0] {
            let lp = LpModel {
                name: "multi-flip".into(),
                num_row: 2,
                num_col: 4,
                obj_offset: 0.0,
                col_cost: vec![0.0, 1.0, -2.0, 3.0],
                col_lb: vec![0.0, 0.0, -2.0, 0.0],
                col_ub: vec![INF, 1.0, 0.0, INF],
                col_is_int: vec![false; 4],
                row_lb: vec![100.0, 4.0],
                row_ub: vec![INF; 2],
                a_start: vec![0, 1, 3, 5, 6],
                a_index: vec![0, 0, 1, 0, 1, 1],
                a_value: vec![2.0, a, 1.0, 1.0, -1.0, 1.0],
            };
            let opts = DualSimplexOptions {
                enable_scaling: false,
                ..Default::default()
            };
            let result = solve_lp(&lp, &opts);
            assert_eq!(result.status, LpStatus::Optimal);
            assert_eq!(result.iterations, 2);
            assert_eq!(result.profile.bfrt_ftrans, usize::from(a != 2.0));
            assert_eq!(result.col_value, [(102.0 - a) / 2.0, 1.0, -2.0, 1.0]);
            assert_eq!(result.objective, 8.0);
            assert_eq!((result.primal_residual, result.dual_residual), (0.0, 0.0));
        }
    }

    #[test]
    fn mixed_structural_and_logical_flips_reuse_sparse_scratch() {
        // The logical flip cancels row 0. Reuse the same sparse RHS on
        // the return trip, including a completely cancelling sparse batch.
        let matrix =
            SparseMatrix::from_csc(12, 2, vec![0, 1, 5], vec![0, 1, 2, 3, 4], vec![1.0; 5]);
        let nb = [0, 1, 2];
        let mut moves = [1, 1, -1];
        let mut values = [0.0, 0.0, 1.0];
        let mut rhs = SparseVec::new(12);
        let mut sums = Vec::new();
        for (flips, expected) in [
            (&[0, 1, 2][..], vec![0.0, 1.0, 1.0, 1.0, 1.0]),
            (&[2, 0][..], vec![0.0; 5]),
            (&[1][..], vec![0.0, -1.0, -1.0, -1.0, -1.0]),
        ] {
            assert!(collect_bound_flips(
                &matrix,
                flips,
                &nb,
                &mut moves,
                &mut values,
                &[Bounds::new(0.0, 1.0); 3],
                &mut sums,
                &mut rhs,
            ));
            assert_eq!(&rhs.array[..5], &expected);
            assert_eq!(rhs.count, expected.iter().filter(|&&v| v != 0.0).count());
            assert!(rhs.marks.iter().all(|&v| v == 0));
        }
        assert_eq!(moves, [1, 1, -1]);
        assert_eq!(values, [0.0, 0.0, 1.0]);
    }

    #[test]
    fn pivot_row_mode_accounts_for_the_width_of_selected_rows() {
        let mut rho = SparseVec::new(100);
        let mut entries = [1; 100];
        entries[7] = 9000;
        rho.set_unit(7);
        assert!(PivotRowWork::new(entries.to_vec(), 10000).dense(&rho));
        rho.copy_from_slice(&[1.0; 100]);
        entries[7] = 1;
        assert!(!PivotRowWork::new(entries.to_vec(), 10000).dense(&rho));
    }

    #[test]
    fn original_primal_certificate_catches_a_cancelled_row_violation() {
        let mut lp = chain_model(3, false);
        lp.num_row = 1;
        lp.row_lb = vec![0.];
        lp.row_ub = vec![0.];
        lp.a_start = vec![0, 1, 2, 3];
        lp.a_index = vec![0; 3];
        let large = 2.0_f64.powi(54);
        lp.a_value = vec![large, 1., -large];
        assert_eq!(original_primal_residual(&lp, &[1.; 3], None), 0.);
        assert_eq!(original_primal_residual(&lp, &[1.; 3], Some(1e-8)), 1.);
    }

    #[test]
    fn warm_methods_polish_small_original_violations_before_exporting_the_basis() {
        let mut lp = chain_model(1, false);
        lp.row_lb[0] = 5e-8;
        let opts = DualSimplexOptions::default();
        for primal in [false, true] {
            let mut basis = BasisSnapshot {
                num_row: 1,
                base_index: vec![1],
                nonbase_index: vec![0],
                nonbasic_move: vec![1],
            };
            let (result, y) = if primal {
                crate::primal::solve_primal_from_basis(&lp, &mut basis, &opts, None)
            } else {
                solve_dual_from_basis(&lp, &mut basis, &opts, None)
            };
            assert_eq!(result.status, LpStatus::Optimal);
            assert_eq!(result.col_value, [5e-8]);
            assert_eq!(result.objective, 5e-8);
            assert_eq!((result.primal_residual, result.dual_residual), (0., 0.));
            assert_eq!(y.unwrap(), [1.]);
            assert_eq!(basis.base_index, [0]);
        }
    }

    #[test]
    fn audit_original_units_check_basic_stationarity_and_nonbasic_signs() {
        let mut model = LpModel {
            name: "original-dual-residual".into(),
            num_row: 1,
            num_col: 2,
            obj_offset: 0.0,
            col_cost: vec![-0.01, 0.0],
            col_lb: vec![0.0; 2],
            col_ub: vec![INF; 2],
            col_is_int: vec![false; 2],
            row_lb: vec![-INF],
            row_ub: vec![1.0],
            a_start: vec![0, 1, 2],
            a_index: vec![0, 0],
            a_value: vec![1e12, -1e12],
        };
        let scaling = Scaling {
            row_scale: vec![1e-6],
            col_scale: vec![1e-6; 2],
            scaled: true,
        };
        // x is basic. The small multiplier makes its stationarity exact but
        // exposes z's original reduced cost of -0.01, even after scaling.
        let (stationarity, residual) =
            original_dual_residuals(&model, &scaling, &[-1, 0, 1], &[1, 1], &[-1e-8]);
        assert!(stationarity < 1e-17);
        assert!((residual - 0.01).abs() < 1e-17);
        let (stationarity, residual) =
            original_dual_residuals(&model, &scaling, &[-1, 0, 1], &[1, 1], &[0.0]);
        assert_eq!(stationarity, 0.01);
        assert_eq!(residual, 0.0);
        // At the upper bound a negative reduced cost is feasible; a free
        // column needs zero reduced cost and a fixed column has no sign rule.
        assert_eq!(
            original_dual_residuals(&model, &scaling, &[-1, 0, 1], &[-1, 1], &[-1e-8]).1,
            0.0
        );
        assert!(
            original_dual_residuals(
                &model,
                &scaling,
                &[-1, 0, 1],
                &[NONBASIC_MOVE_FREE, 1],
                &[-1e-8]
            )
            .1 > 0.009
        );
        model.col_ub[1] = 0.0;
        assert_eq!(
            original_dual_residuals(&model, &scaling, &[-1, 0, 1], &[0, 1], &[-1e-8]).1,
            0.0
        );
        assert_eq!(
            original_dual_residuals(&model, &scaling, &[-1, 0, 1], &[0, 1], &[f64::NAN]),
            (f64::INFINITY, f64::INFINITY)
        );
    }

    /// Two equalities uniquely fix x=16, y=0 in both method-selection shapes.
    fn fallback_model(primary: SimplexMethod) -> LpModel {
        let large = -2.0_f64.powi(32);
        let small = -2.0_f64.powi(-18);
        let (a, b, n) = match primary {
            SimplexMethod::Dual => (large, small, 2),
            SimplexMethod::Primal => (small, large, 128),
            SimplexMethod::Auto => unreachable!(),
        };
        let mut model = LpModel {
            name: "two-equalities".into(),
            num_row: 2,
            num_col: n,
            obj_offset: 2.0,
            col_cost: vec![0.0; n],
            col_lb: vec![0.0; n],
            col_ub: vec![INF; n],
            col_is_int: vec![false; n],
            row_lb: vec![16.0 * a, 16.0 * b],
            row_ub: vec![16.0 * a, 16.0 * b],
            a_start: vec![4; n + 1],
            a_index: vec![0, 1, 0, 1],
            a_value: vec![a, b, large, large],
        };
        model.a_start[..2].copy_from_slice(&[0, 2]);
        model.col_cost[0] = 1.0;
        model.col_cost[1] = f64::from(primary == SimplexMethod::Dual);
        model
    }

    #[test]
    fn original_equalities_are_certified_by_the_selected_method() {
        for method in [SimplexMethod::Dual, SimplexMethod::Primal] {
            let model = fallback_model(method);
            let opts = DualSimplexOptions {
                method,
                ..Default::default()
            };
            let result = solve_lp(&model, &opts);
            assert_eq!(result.status, LpStatus::Optimal);
            assert_eq!(result.col_value[..2], [16.0, 0.0]);
            assert_eq!((result.objective, result.primal_residual), (18.0, 0.0));
            assert!(result.dual_residual <= opts.dual_tol);
            assert_eq!(result.profile.cost_perturbations, 0);
        }
    }

    #[test]
    fn auto_recovers_in_both_directions_in_original_units() {
        for primary in [SimplexMethod::Dual, SimplexMethod::Primal] {
            let mut model = fallback_model(primary);
            // Both equalities still fix x=16, y=0. These coefficient ranges
            // exercise actual primary-method failures on unperturbed costs.
            let (a, b, c, d, y_cost) = match primary {
                SimplexMethod::Dual => (24.0, 1.125, 1.5 * 2f64.powi(32), 2f64.powi(29), 1.0),
                SimplexMethod::Primal => (2f64.powi(47), 1.125 * 2f64.powi(47), -24.0, -24.0, -1.0),
                SimplexMethod::Auto => unreachable!(),
            };
            model.a_value.copy_from_slice(&[a, b, c, d]);
            model.row_lb.copy_from_slice(&[16.0 * a, 16.0 * b]);
            model.row_ub.copy_from_slice(&model.row_lb);
            model.col_cost[1] = y_cost;
            assert_eq!(select_method(&model), primary);
            let mut opts = DualSimplexOptions {
                method: primary,
                ..Default::default()
            };
            let failed = solve_lp(&model, &opts);
            assert!(
                matches!(failed.status, LpStatus::NumericalError | LpStatus::Optimal),
                "{primary:?}: {:?}",
                failed.status
            );
            opts.method = if primary == SimplexMethod::Dual {
                SimplexMethod::Primal
            } else {
                SimplexMethod::Dual
            };
            let alternate = solve_lp(&model, &opts);
            opts.method = SimplexMethod::Auto;
            let result = solve_lp(&model, &opts);
            assert_eq!(result.status, LpStatus::Optimal, "{primary:?}");
            assert!((result.objective - 18.0).abs() < 1e-6, "{primary:?}");
            if failed.status == LpStatus::NumericalError {
                assert_eq!(result.iterations, failed.iterations + alternate.iterations);
                assert_eq!(
                    result.profile.refactor_count,
                    failed.profile.refactor_count + alternate.profile.refactor_count
                );
            }
            assert_eq!(result.col_value, alternate.col_value);
            assert_eq!(result.col_value[..2], [16.0, 0.0]);
            assert_eq!((result.objective, result.primal_residual), (18.0, 0.0));
            opts.max_iter = result.iterations;
            let limited = solve_lp(&model, &opts);
            assert_eq!(
                (limited.status, limited.iterations),
                (LpStatus::MaxIterations, opts.max_iter)
            );
        }
    }

    #[test]
    fn auto_uses_primal_for_very_wide_boxed_inequalities() {
        for (m, n, expected) in [
            (14_500, 364_000, SimplexMethod::Primal),
            (9_800, 196_000, SimplexMethod::Primal),
            (150, 3_600, SimplexMethod::Primal),
            (12_500, 50_000, SimplexMethod::Primal),
            (12_501, 50_000, SimplexMethod::Dual),
            (1_000, 4_000, SimplexMethod::Dual),
        ] {
            let model = LpModel {
                name: "boxed-inequalities".into(),
                num_row: m,
                num_col: n,
                col_cost: vec![1.0; n],
                col_lb: vec![0.0; n],
                col_ub: vec![1.0; n],
                col_is_int: vec![false; n],
                row_lb: vec![-INF; m],
                row_ub: vec![1.0; m],
                a_start: vec![0; n + 1],
                a_index: vec![],
                a_value: vec![],
                obj_offset: 0.0,
            };
            assert_eq!(select_method(&model), expected, "{m} x {n}");
        }
    }

    #[test]
    fn dse_density_switch_uses_smoothed_relative_cost() {
        let mut policy = DseDensitySwitch::default();
        for iteration in 1..=1000 {
            DseDensitySwitch::smooth(&mut policy.btran_density, 0.0001);
            DseDensitySwitch::smooth(&mut policy.ftran_density, 0.0002);
            DseDensitySwitch::smooth(&mut policy.pivot_row_density, 0.0001);
            DseDensitySwitch::smooth(&mut policy.dse_density, 0.005);
            assert!(!policy.should_switch(iteration, 200));
        }
        // A dense DSE vector alone is insufficient: the ordinary solves or
        // the priced row may already be comparably dense.
        for dense_operation in 0..3 {
            let mut policy = DseDensitySwitch {
                dse_density: 1.0,
                ftran_density: 0.0001,
                btran_density: 0.0001,
                pivot_row_density: 0.0001,
                ..Default::default()
            };
            match dense_operation {
                0 => policy.ftran_density = 0.1,
                1 => policy.btran_density = 0.1,
                _ => policy.pivot_row_density = 0.1,
            }
            for iteration in 1..=1000 {
                assert!(!policy.should_switch(iteration, 200));
            }
        }
        let mut policy = DseDensitySwitch::default();
        for iteration in 1..=41 {
            DseDensitySwitch::smooth(&mut policy.btran_density, 0.001);
            DseDensitySwitch::smooth(&mut policy.ftran_density, 0.002);
            DseDensitySwitch::smooth(&mut policy.pivot_row_density, 0.001);
            DseDensitySwitch::smooth(&mut policy.dse_density, 0.8);
            assert_eq!(policy.should_switch(iteration, 400), iteration == 41);
        }
        assert!((policy.dse_density - 0.8 * (1.0 - 0.95_f64.powi(41))).abs() < 1e-14);
    }

    #[test]
    fn large_model_switches_after_sustained_expensive_dse_solves() {
        let mut policy = DseDensitySwitch {
            btran_density: 0.0005,
            dse_density: 0.1,
            ..Default::default()
        };
        for iteration in 1..2048 {
            assert!(!policy.should_switch(iteration, 1_400_000));
        }
        assert!(policy.should_switch(2048, 1_400_000));
    }

    #[test]
    fn dse_density_switch_obeys_strict_thresholds_and_costly_fraction() {
        let mut policy = DseDensitySwitch {
            dse_density: 0.01,
            ftran_density: 0.00001,
            ..Default::default()
        };
        assert!(!policy.should_switch(1, 1)); // Strictly above 1%.
        policy.dse_density = 0.5;
        policy.ftran_density = 0.02; // Squared ratio is only 625.
        assert!(!policy.should_switch(2, 1));
        policy.ftran_density = 0.001;
        // Five costly iterations out of 100 are insufficient; six suffice.
        policy.costly_iterations = 4;
        assert!(!policy.should_switch(100, 100));
        assert!(!policy.should_switch(100, 100)); // Rebuild/retry is not a sample.
        assert_eq!(policy.costly_iterations, 5);
        assert!(policy.should_switch(101, 100));
        // No denominator means there is no measured relative cost.
        policy.ftran_density = 0.0;
        assert!(!policy.should_switch(102, 100));
    }

    fn chain_model(n: usize, arrow: bool) -> LpModel {
        let mut model = LpModel {
            name: if arrow { "arrow-chain" } else { "chain" }.into(),
            num_row: n,
            num_col: n,
            obj_offset: 0.0,
            col_cost: vec![1.0; n],
            col_lb: vec![0.0; n],
            col_ub: vec![INF; n],
            col_is_int: vec![false; n],
            row_lb: vec![0.0; n],
            row_ub: vec![INF; n],
            a_start: vec![0],
            a_index: vec![],
            a_value: vec![],
        };
        model.row_lb[0] = 1.0;
        for j in 0..n {
            model.a_index.push(j);
            model.a_value.push(1.0);
            if arrow && j == 0 {
                for r in 1..n {
                    model.a_index.push(r);
                    model.a_value.push(-1.0);
                }
            } else if arrow {
                // Disjoint leaf pairs keep ordinary BTRAN sparse, even
                // after many pivots; a long chain would densify BTRAN too.
                let other = if j % 2 == 1 { j + 1 } else { j - 1 };
                if other < n {
                    model.a_index.push(other);
                    model.a_value.push(-0.125);
                }
            } else if j + 1 < n {
                model.a_index.push(j + 1);
                model.a_value.push(-1.0);
            }
            model.a_start.push(model.a_index.len());
        }
        model
    }

    fn solve_verified(model: &LpModel, opts: &DualSimplexOptions) -> SolveResult {
        let adaptive = solve_lp(model, opts);
        assert_eq!(adaptive.status, LpStatus::Optimal);
        assert!(adaptive.primal_residual <= opts.primal_tol);
        assert!(adaptive.dual_residual <= opts.dual_tol);
        adaptive
    }

    #[test]
    fn density_switch_keeps_dse_when_ordinary_vectors_are_also_dense() {
        let model = chain_model(600, false);
        let adaptive = solve_verified(&model, &DualSimplexOptions::default());
        assert_eq!(adaptive.objective, 600.0);
        assert_eq!(adaptive.profile.devex_pivots, 0);
        // The initial logical basis leaves the first DSE RHS unchanged.
        assert_eq!(adaptive.profile.dse_ftrans, 598);
    }

    #[test]
    fn dse_drift_reprices_and_refreshes_affected_rows_on_long_runs() {
        let mut rhs = DualRhs::new(2048, 2, 1);
        rhs.work_infeas.fill(1.0);
        rhs.work_infeas[9] = 2.0;
        rhs.work_weight[7] = 0.125;
        rhs.set_infeas_list(0.1);
        assert_eq!(rhs.choose_out(), Some(7));
        let mut drift = DseDrift::new();
        assert!(drift.correct(&mut rhs, 7, 1.0, 500_000));
        assert_eq!(rhs.choose_out(), Some(9));
        assert!(!drift.correct(&mut rhs, 7, 1.0, 500_000));

        let mut aq = SparseVec::new(2048);
        aq.index[..3].copy_from_slice(&[7, 9, 11]);
        aq.count = 3;
        assert_eq!(drift.sample_row(500_000, &aq, 7), Some(9));
        // An overestimate can hide an infeasible row. A sampled BTRAN
        // restores its merit and invalidates the cached block winner.
        rhs.work_weight[11] = 16.0;
        assert_eq!(drift.sample_row(500_015, &aq, 7), None);
        let row = drift.sample_row(500_016, &aq, 7).unwrap();
        assert_eq!(row, 11);
        assert!(!drift.correct(&mut rhs, row, 0.25, 500_016));
        assert_eq!(rhs.choose_out(), Some(11));
        assert_eq!(drift.sample_row(500_032, &aq, 7), Some(9));
        assert!(drift.sample_row(500_300, &aq, 7).is_some());
        assert_eq!(drift.sample_row(500_555, &aq, 7), None);
        assert!(drift.sample_row(500_556, &aq, 7).is_some());
    }

    #[test]
    fn sparse_dual_pivots_match_full_dse_across_refactors() {
        let n = 4096;
        let pairs = 300;
        let mut lp = chain_model(n, false);
        lp.a_start.clear();
        lp.a_index.clear();
        lp.a_value.clear();
        for col in 0..n {
            lp.a_start.push(lp.a_index.len());
            lp.a_index.push(col);
            lp.a_value.push(1.0);
            if col < 2 * pairs && col % 2 == 0 {
                lp.row_lb[col] = 1.0;
                lp.a_index.push(col + 1);
                lp.a_value.push(-1.0);
            }
        }
        lp.a_start.push(lp.a_index.len());
        let opts = DualSimplexOptions {
            refactor_freq: 32,
            ..Default::default()
        };
        let adaptive = solve_verified(&lp, &opts);
        assert_eq!(adaptive.objective, (2 * pairs) as f64);
        assert_eq!(adaptive.iterations, 2 * pairs);
        assert_eq!(adaptive.profile.dse_ftrans, 0);
        assert!(adaptive.profile.dse_weight_checks > 0);
    }

    #[test]
    fn sparse_solve_hint_requires_small_rhs_and_small_recent_reach() {
        assert_eq!(pivot_solve_history(8192, 1, 32, 0.3), 32.0 / 8192.0);
        assert_eq!(pivot_solve_history(8192, 33, 32, 0.3), 0.3);
        assert_eq!(pivot_solve_history(8192, 1, 129, 0.3), 0.3);
        assert_eq!(pivot_solve_history(128, 1, 1, 0.3), 0.3);
    }

    #[test]
    fn sparse_pivot_solves_preserve_ft_intermediates_after_dense_history() {
        let n = 4096;
        let mut factor = identity_factor(n);
        // Replace the first unit column with (2, -1, 0, ...).
        let mut entering = SparseVec::new(n);
        entering.set_unit(0);
        entering.array[0] = 2.0;
        entering.array[1] = -1.0;
        entering.index[1] = 1;
        entering.count = 2;
        factor.update(&mut entering, 0).unwrap();

        let solve = |mut factor: LuFactor, hint| {
            let mut rhs = SparseVec::new(n);
            let mut mid = SparseVec::new(n);
            rhs.set_unit(0);
            factor.ftran_save_mid(&mut rhs, &mut mid, hint);
            let mut rho = SparseVec::new(n);
            let mut u_ep = SparseVec::new(n);
            rho.set_unit(1);
            factor.btran_save_u(&mut rho, &mut u_ep, hint);
            assert_eq!(&rhs.array[..2], &[0.5, 0.5]);
            assert_eq!(&rho.array[..2], &[0.5, 1.0]);
            factor.update_precomputed(&mid, &u_ep, 1).unwrap();
            let mut after = SparseVec::new(n);
            after.set_unit(1);
            factor.btran(&mut after, hint);
            assert_eq!(&after.array[..2], &[1.0, 2.0]);
            [rhs.array, mid.array, rho.array, u_ep.array, after.array]
        };
        let mean = 0.3;
        assert_eq!(
            solve(factor.clone(), pivot_solve_history(n, 1, 2, mean)),
            solve(factor, mean)
        );
    }

    #[test]
    fn density_switch_reaches_devex_when_extra_dse_solve_dominates() {
        // An arrow column makes B^-1 rho dense while ordinary BTRAN,
        // entering FTRAN and PRICE remain sparse on the leaf rows.
        let model = chain_model(801, true);
        let adaptive = solve_verified(&model, &DualSimplexOptions::default());
        assert!((adaptive.objective - (1.0 + 800.0 * 8.0 / 7.0)).abs() < 1e-10);
        assert!(
            adaptive.profile.devex_pivots > 500,
            "{:?}",
            adaptive.profile
        );
        assert!(adaptive.profile.dse_ftrans < 300);
    }

    fn identity_factor(n: usize) -> LuFactor {
        let matrix = SparseMatrix::from_csc(n, 0, vec![0], vec![], vec![]);
        let mut factor = LuFactor::new(n);
        factor
            .build(&matrix, &mut (0..n).collect::<Vec<_>>(), &mut [], &mut [])
            .unwrap();
        factor
    }

    #[test]
    fn reinversion_work_counts_repeated_eta_visits_and_minimum_updates() {
        let mut factor = identity_factor(1000);
        let mut cheap = ReinversionWork::new(&factor, 100);
        for _ in 0..100 {
            cheap.record_solve(&factor, 1, 1);
        }
        assert!(!cheap.should_rebuild(&factor, 100));
        assert!(!cheap.should_rebuild(&factor, 749));
        assert!(cheap.should_rebuild(&factor, 750));
        // Identical iteration count, but a long dense ETA now dominates.
        factor.pf_pivot_index.resize(49, 0);
        factor.pf_index.resize(1000, 0);
        let mut expensive = ReinversionWork::new(&identity_factor(1000), 100);
        for _ in 0..50 {
            expensive.record_solve(&factor, 1, 1);
        }
        assert!(!expensive.should_rebuild(&factor, 49));
        assert!(expensive.should_rebuild(&factor, 50));
        assert!(expensive.solve_ticks > cheap.solve_ticks * 100.0);
        let reset = ReinversionWork::new(&identity_factor(1000), 100);
        assert_eq!(reset.solve_ticks, 0.0);
        assert!(!reset.should_rebuild(&factor, 50));
        assert!(ReinversionWork::new(&factor, 2).should_rebuild(&factor, 2));
        factor.pf_index.resize(4097, 0);
        assert!(reset.should_rebuild(&factor, 1)); // Storage safety bypasses warmup.
    }

    #[test]
    fn reinversion_budget_scales_with_fresh_lu_elimination_work() {
        let mut factor = identity_factor(100);
        let identity = ReinversionWork::new(&factor, 100);
        factor.l_index.resize(1000, 0);
        factor.u_index.resize(1000, 0);
        for k in 0..100 {
            factor.l_start[k + 1] = (k + 1) * 10;
            factor.ur_start[k] = k * 10;
            factor.ur_lastp[k] = (k + 1) * 10;
        }
        let filled = ReinversionWork::new(&factor, 100);
        assert!(filled.build_ticks > identity.build_ticks * 50.0);
        let mut equal_work = identity;
        equal_work.solve_ticks = equal_work.build_ticks;
        assert!(equal_work.should_rebuild(&factor, 50));
        let mut below_work = filled;
        below_work.solve_ticks = equal_work.solve_ticks;
        assert!(!below_work.should_rebuild(&factor, 50));
    }

    #[test]
    fn work_reinversion_preserves_objective_and_extends_cheap_update_chains() {
        let n = 200;
        let mut model = chain_model(n, false);
        // Independent unit columns incur no DSE solve or FT row-ETA fill.
        model.a_start = (0..=n).collect();
        model.a_index = (0..n).collect();
        model.a_value = vec![1.0; n];
        model.row_lb.fill(1.0);
        let adaptive = solve_verified(&model, &DualSimplexOptions::default());
        assert_eq!(adaptive.objective, n as f64);
        assert_eq!(adaptive.iterations, n);
        // A forced numerical safety limit preserves the same optimum too.
        let forced = solve_verified(
            &model,
            &DualSimplexOptions {
                refactor_freq: 3,
                ..Default::default()
            },
        );
        assert_eq!(forced.objective, adaptive.objective);
        assert!(forced.profile.refactor_count > adaptive.profile.refactor_count);
    }

    #[test]
    fn auto_accounts_for_free_boxed_and_fixed_columns() {
        let mut model = fallback_model(SimplexMethod::Primal);
        model.num_row = 48;
        model.row_lb.resize(48, 1.0);
        model.row_ub.resize(48, 1.0);
        assert_eq!(select_method(&model), SimplexMethod::Primal);
        model.col_ub.fill(1.0);
        assert_eq!(select_method(&model), SimplexMethod::Dual);
        model.row_lb.fill(-INF);
        model.col_ub.fill(INF);
        assert_eq!(select_method(&model), SimplexMethod::Dual);
        model.col_lb[..32].fill(-INF);
        assert_eq!(select_method(&model), SimplexMethod::Primal);
        model.col_ub[32..].fill(0.0);
        assert_eq!(select_method(&model), SimplexMethod::Dual);
    }

    #[test]
    fn expired_deadline_starts_no_factorizations() {
        let model = fallback_model(SimplexMethod::Primal);
        for method in [
            SimplexMethod::Primal,
            SimplexMethod::Dual,
            SimplexMethod::Auto,
        ] {
            let opts = DualSimplexOptions {
                method,
                deadline: Some(Instant::now()),
                ..Default::default()
            };
            let result = solve_lp(&model, &opts);
            assert_eq!((result.status, result.iterations), (LpStatus::TimeLimit, 0));
            assert_eq!(result.profile.refactor_count, 0);
        }
    }

    #[test]
    fn each_iteration_loop_honors_the_same_expired_deadline() {
        let model = fallback_model(SimplexMethod::Dual);
        let start = Instant::now();
        let opts = DualSimplexOptions {
            deadline: Some(start),
            ..Default::default()
        };
        for attempt in [solve_attempt, crate::primal::solve_attempt] {
            let result = attempt(&model, &opts, false, 7, SimplexProfile::default(), start);
            assert_eq!((result.status, result.iterations), (LpStatus::TimeLimit, 7));
        }
    }

    #[test]
    fn freshly_factored_cleanup_resolves_small_blocking_pivot() {
        // Maximizing x on two identical binding inequalities gives a degenerate
        // vertex. Phase 1 can meet its feasibility tolerance with the slack basis.
        let coefficient = 2.0_f64.powi(-31);
        let model = LpModel {
            name: "degenerate-cleanup".into(),
            num_row: 2,
            num_col: 1,
            obj_offset: 0.0,
            col_cost: vec![-1.0],
            col_lb: vec![0.0],
            col_ub: vec![INF],
            col_is_int: vec![false],
            row_lb: vec![-INF; 2],
            row_ub: vec![1.0; 2],
            a_start: vec![0, 2],
            a_index: vec![0, 1],
            a_value: vec![coefficient; 2],
        };
        let opts = DualSimplexOptions {
            enable_scaling: false,
            ..Default::default()
        };
        let result = solve_attempt(
            &model,
            &opts,
            false,
            0,
            SimplexProfile::default(),
            Instant::now(),
        );
        assert_eq!(result.status, LpStatus::Optimal);
        assert_eq!(result.col_value, [1.0 / coefficient]);
        assert_eq!(result.objective, -1.0 / coefficient);
        assert_eq!((result.primal_residual, result.dual_residual), (0.0, 0.0));
        assert!(result.profile.refactor_count >= 3);
    }

    fn badly_scaled_model() -> LpModel {
        // Large, inactive coefficients in the same row and column shrink the
        // only useful coefficient below the scaled BFRT pivot floor.
        let small = 2.0_f64.powi(-15);
        let large = 2.0_f64.powi(26);
        LpModel {
            name: "unscaled-pivot".into(),
            num_row: 2,
            num_col: 2,
            obj_offset: 0.0,
            col_cost: vec![1.0, 0.0],
            col_lb: vec![0.0; 2],
            col_ub: vec![INF, 0.0],
            col_is_int: vec![false; 2],
            row_lb: vec![1.0, -INF],
            row_ub: vec![1.0, INF],
            a_start: vec![0, 2, 3],
            a_index: vec![0, 1, 0],
            a_value: vec![small, large, large],
        }
    }

    #[test]
    fn unscaled_restart_recovers_a_pivot_hidden_by_equilibration() {
        let model = badly_scaled_model();
        let small = model.a_value[0];
        let opts = DualSimplexOptions::default();
        let scaled = solve_attempt(
            &model,
            &opts,
            false,
            0,
            SimplexProfile::default(),
            Instant::now(),
        );
        assert_eq!(scaled.status, LpStatus::NumericalError);
        assert_eq!(scaled.profile.refactor_count, 2);
        let result = solve_lp(&model, &opts);
        assert_eq!(result.status, LpStatus::Optimal);
        assert_eq!(result.col_value, [1.0 / small, 0.0]);
        assert_eq!(result.objective, 1.0 / small);
        assert_eq!((result.primal_residual, result.dual_residual), (0.0, 0.0));
    }

    #[test]
    fn recovery_shares_the_iteration_budget() {
        let mut model = badly_scaled_model();
        // One independent row pivots before the scaled solve stalls, so the
        // unscaled restart has already spent one iteration of the budget.
        model.num_row += 1;
        model.num_col += 1;
        model.col_cost.push(1.0);
        model.col_lb.push(0.0);
        model.col_ub.push(INF);
        model.col_is_int.push(false);
        model.row_lb.push(10.0);
        model.row_ub.push(INF);
        model.a_index.push(2);
        model.a_value.push(1.0);
        model.a_start.push(4);
        let opts = DualSimplexOptions {
            max_iter: 3,
            ..Default::default()
        };
        let result = solve_lp(&model, &opts);
        assert_eq!(
            (result.status, result.iterations),
            (LpStatus::MaxIterations, 3)
        );
        let result = solve_lp(&model, &DualSimplexOptions::default());
        assert_eq!((result.status, result.iterations), (LpStatus::Optimal, 3));
        assert_eq!(result.objective, 10.0 + 1.0 / model.a_value[0]);
    }

    #[test]
    fn a_dropped_coefficient_cannot_prove_infeasibility_or_an_improving_ray() {
        let mut model = badly_scaled_model();
        model.a_value[0] = 2.0_f64.powi(-50);
        model.row_lb[1] = -INF;
        model.row_ub[1] = INF;
        let opts = DualSimplexOptions {
            enable_scaling: false,
            ..Default::default()
        };
        // The equality fixes x at 2^50, but its coefficient is below TINY.
        assert_eq!(solve_lp(&model, &opts).status, LpStatus::NumericalError);
        // Maximizing x with the same upper row bound has a finite optimum.
        model.col_cost[0] = -1.0;
        model.row_lb[0] = -INF;
        assert_eq!(solve_lp(&model, &opts).status, LpStatus::NumericalError);
    }

    #[test]
    fn scaled_optimum_must_meet_the_original_row_tolerance() {
        let mut model = badly_scaled_model();
        model.row_lb[0] = 2.0_f64.powi(-14);
        model.row_ub[0] = model.row_lb[0];
        model.a_value[0] = 2.0_f64.powi(30);
        let result = solve_lp(&model, &DualSimplexOptions::default());
        assert_eq!(result.status, LpStatus::Optimal);
        assert_eq!(result.col_value[0], model.row_lb[0] / model.a_value[0]);
        assert_eq!(result.primal_residual, 0.0);
    }

    #[test]
    fn dual_stall_escalates_progressively_under_intermittent_degeneracy() {
        // Intermittent degenerate bursts (every 3rd pivot non-stationary) keep
        // `consecutive` <= 2, yet ~67% of pivots are degenerate. Windowed
        // tracking must still escalate through all progressive multiplier levels.
        let mut stall = DualStall::new(16);
        let mut fired = Vec::new();
        for iter in 1..=1200 {
            let stationary = iter % 3 != 0;
            stall.record(iter, iter % 8, stationary, true);
            if let Some(m) = stall.take_multiplier() {
                fired.push(m);
            }
        }
        assert_eq!(fired, DualStall::MULTIPLIERS);
        assert_eq!(stall.take_multiplier(), None);
    }

    #[test]
    fn dual_progressive_perturbation_breaks_heavy_degeneracy_and_unperturbs_cleanly() {
        // Warm-start multi-block degenerate LP with tiny cost differences:
        // requires multiple cost-perturbation escalations and clean unperturbation
        // back to the exact unperturbed optimum.
        let n = 192;
        let mut lp = chain_model(n, false);
        lp.num_col = 2 * n + 1;
        lp.col_is_int = vec![false; lp.num_col];
        lp.row_lb.fill(2.0);
        lp.row_lb[..n / 2].fill(8.0);
        lp.a_index = (0..n).flat_map(|r| [r, r]).collect();
        lp.a_value = (0..n).flat_map(|_| [1.0, 0.25]).collect();
        lp.a_start = (0..=2 * n).chain([2 * n]).collect();
        lp.col_lb = vec![0.0; lp.num_col];
        lp.col_ub = (0..n).flat_map(|_| [1.0, INF]).chain([0.0]).collect();
        lp.col_cost = (0..n).flat_map(|_| [2e-9, 0.0]).chain([1e-3]).collect();
        let opts = DualSimplexOptions {
            enable_scaling: false,
            ..Default::default()
        };
        let result = solve_lp(&lp, &opts);
        assert_eq!(result.status, LpStatus::Optimal, "{:?}", result.profile);
        assert!(
            result.profile.cost_perturbations >= 2,
            "expected progressive escalation, got {:?}",
            result.profile
        );
        assert!(result.objective.abs() <= 1e-7);
        assert!(result.primal_residual <= 1e-7);
        assert!(result.dual_residual <= 1e-7);
    }

    #[test]
    fn cleanup_pricing_tolerance_skips_within_dual_tol_and_respects_scaling() {
        let nonbase = [0usize];
        let moves = [1i8];
        let bounds = [Bounds::new(0.0, 1.0); 2];
        let dual_tol = 1e-7;
        let cert_tol = CERTIFICATE_TOL;

        // Unscaled violation 5e-9 <= cert_tol <= dual_tol: skip cleanup_pricing.
        let unscaled = Scaling::identity(1, 1);
        assert_eq!(
            cleanup_pricing_tolerance(
                &nonbase,
                &moves,
                &[-5e-9],
                &bounds,
                1,
                &unscaled,
                dual_tol,
                cert_tol,
                false,
                false,
            ),
            None
        );

        // Scaled violation 3e-8 <= dual_tol with col_scale = 10 -> unscaled 3e-9 <= cert_tol: skip.
        let shrinking = Scaling {
            row_scale: vec![1.0],
            col_scale: vec![10.0],
            scaled: true,
        };
        assert_eq!(
            cleanup_pricing_tolerance(
                &nonbase,
                &moves,
                &[-3e-8],
                &bounds,
                1,
                &shrinking,
                dual_tol,
                cert_tol,
                false,
                false,
            ),
            None
        );

        // Scaled violation 3e-8 <= dual_tol with col_scale = 0.1 -> unscaled 3e-7 > cert_tol:
        // must enter cleanup_pricing with a tolerance below 3e-8 so pricing selects the column.
        let magnifying = Scaling {
            row_scale: vec![1.0],
            col_scale: vec![0.1],
            scaled: true,
        };
        let tol = cleanup_pricing_tolerance(
            &nonbase,
            &moves,
            &[-3e-8],
            &bounds,
            1,
            &magnifying,
            dual_tol,
            cert_tol,
            false,
            false,
        )
        .expect("magnified unscaled violation must trigger cleanup");
        assert!(tol > 0.0 && tol < 3e-8, "got tol={tol:e}");

        // Scaled violation > dual_tol uses dual_tol (not dual_tol * 0.01).
        assert_eq!(
            cleanup_pricing_tolerance(
                &nonbase,
                &moves,
                &[-1e-4],
                &bounds,
                1,
                &shrinking,
                dual_tol,
                cert_tol,
                false,
                false,
            ),
            Some(dual_tol)
        );
    }

    #[test]
    fn warm_basis_within_dual_tol_certifies_without_cleanup_pricing() {
        // Warm-start primal-feasible basis with a 5e-9 dual violation (> dual_tol * 0.01 = 1e-9,
        // but <= CERTIFICATE_TOL = 1e-8 <= dual_tol = 1e-7). Must certify Optimal in 0 pivots.
        let lp = LpModel {
            name: "sub-tol-warm-basis".into(),
            num_row: 1,
            num_col: 2,
            col_is_int: vec![false; 2],
            obj_offset: 0.0,
            col_cost: vec![-5e-9, 0.0],
            col_lb: vec![0.0, 0.0],
            col_ub: vec![1.0, 1.0],
            row_lb: vec![0.5],
            row_ub: vec![0.5],
            a_start: vec![0, 1, 2],
            a_index: vec![0, 0],
            a_value: vec![1.0, 1.0],
        };
        let mut basis = BasisSnapshot {
            num_row: 1,
            base_index: vec![1],
            nonbase_index: vec![0, 2],
            nonbasic_move: vec![1, 0],
        };
        let opts = DualSimplexOptions {
            enable_scaling: false,
            ..Default::default()
        };
        let (result, dual) = solve_dual_from_basis(&lp, &mut basis, &opts, None);
        assert_eq!(result.status, LpStatus::Optimal);
        assert_eq!(result.iterations, 0);
        assert_eq!(result.profile.basis_pivots, 0);
        assert!(result.dual_residual <= CERTIFICATE_TOL);
        assert!(dual.is_some());
    }

    #[test]
    fn cleanup_stall_catches_intermittent_degeneracy_and_flat_objective() {
        // 1. Intermittent degeneracy (1/3 degenerate pivots resets consecutive_zero every 2 pivots,
        //    matching the fome13 failure mode): must stall at exactly WINDOW_LEN (128) pivots.
        let mut stall = CleanupStall::new(3800, true);
        let mut tripped_at = None;
        for i in 1..=256 {
            let step = if i % 3 == 0 { 0.0 } else { 1e-4 };
            if stall.record_pivot(step, 1e-4, 1.0) {
                tripped_at = Some(i);
                break;
            }
        }
        assert_eq!(tripped_at, Some(CleanupStall::WINDOW_LEN));

        // 2. Flat objective (zero exact-degenerate steps, microscopic objective gain):
        //    must stall at WINDOW_LEN (128) pivots.
        let mut flat = CleanupStall::new(3800, true);
        let mut flat_at = None;
        for i in 1..=256 {
            if flat.record_pivot(1e-11, 1e-8, 1.0) {
                flat_at = Some(i);
                break;
            }
        }
        assert_eq!(flat_at, Some(CleanupStall::WINDOW_LEN));

        // 3. Productive cleanup (< 25% degeneracy, real objective gain) does not stall early,
        //    and still respects the hard max_pivots cap.
        let mut prod = CleanupStall::new(600, true);
        let mut prod_at = None;
        for i in 1..=512 {
            let step = if i % 10 == 0 { 0.0 } else { 1.0 };
            if prod.record_pivot(step, 1e-3, 1.0) {
                prod_at = Some(i);
                break;
            }
        }
        assert_eq!(prod_at, Some(300));
    }

    #[test]
    fn degenerate_cleanup_pricing_stall_exits_cleanly() {
        // Construct a primal-feasible warm basis with one-sided dual violations of 5e-8
        // (<= dual_tol = 1e-7 so Phase 2 starts directly, > CERTIFICATE_TOL = 1e-8 so
        // cleanup_pricing is entered). Every entering variable is blocked at step 0 by
        // a tight zero-RHS row, so unperturbed cleanup must bail out cleanly at 32 pivots.
        let n = 48;
        let lp = LpModel {
            name: "degenerate-cleanup-stall".into(),
            num_row: n,
            num_col: n,
            col_is_int: vec![false; n],
            obj_offset: 0.0,
            col_cost: vec![-5e-8; n],
            col_lb: vec![0.0; n],
            col_ub: vec![INF; n],
            row_lb: vec![-INF; n],
            row_ub: vec![0.0; n],
            a_start: (0..=n).collect(),
            a_index: (0..n).collect(),
            a_value: vec![1.0; n],
        };
        let mut basis = BasisSnapshot {
            num_row: n,
            base_index: (n..2 * n).collect(),
            nonbase_index: (0..n).collect(),
            nonbasic_move: vec![1; n],
        };
        let opts = DualSimplexOptions {
            enable_scaling: false,
            ..Default::default()
        };
        let (result, dual) = solve_dual_from_basis(&lp, &mut basis, &opts, None);
        assert_eq!(result.status, LpStatus::MaxIterations);
        assert!(result.profile.stall_bailout);
        assert_eq!(result.profile.dse_ftrans, 0);
        assert_eq!(result.profile.basis_pivots, 32);
        assert_eq!(result.profile.degenerate_pivots, 32);
        assert!(dual.is_none());
    }

    #[test]
    fn huge_cost_and_large_balance_row_pass_scale_aware_certificate() {
        // 1. Huge cost (5e11): 1 ULP is ~6.1e-5, so a 2e-5 dual residual is sub-ULP (~4e-17 relative)
        //    and must certify Optimal instead of failing an impossible absolute 1e-8 check.
        let lp_cost = LpModel {
            name: "huge-cost-cert".into(),
            num_row: 1,
            num_col: 2,
            col_is_int: vec![false; 2],
            obj_offset: 0.0,
            col_cost: vec![5.0e11, 5.0e11 * 1.1],
            col_lb: vec![0.0, 0.0],
            col_ub: vec![INF, INF],
            row_lb: vec![1.0],
            row_ub: vec![INF],
            a_start: vec![0, 1, 2],
            a_index: vec![0, 0],
            a_value: vec![1.0, 1.0],
        };
        let opts = DualSimplexOptions::default();
        let res = solve_lp(&lp_cost, &opts);
        assert_eq!(res.status, LpStatus::Optimal);
        assert!((res.objective - 5.0e11).abs() <= 1e-6 * 5.0e11);

        // 2. Large-term balance row (1e8 * x0 - 1e8 * x1 = 0) with 2e-8 rounding residual passes,
        //    while O(1) catastrophic cancellation (a = 2^30, x = 2^24, residual = 1.0) is still rejected.
        let lp_bal = LpModel {
            name: "large-balance".into(),
            num_row: 1,
            num_col: 2,
            col_is_int: vec![false; 2],
            obj_offset: 0.0,
            col_cost: vec![0.0, 0.0],
            col_lb: vec![0.0, 0.0],
            col_ub: vec![INF, INF],
            row_lb: vec![0.0],
            row_ub: vec![0.0],
            a_start: vec![0, 1, 2],
            a_index: vec![0, 0],
            a_value: vec![1.0e8, -1.0e8],
        };
        let (resid, ok) =
            original_primal_certificate(&lp_bal, &[1.0 + 2e-16, 1.0], CERTIFICATE_TOL);
        assert!(
            ok,
            "2e-8 rounding residual on 1e8 balance row should pass (resid={resid:e})"
        );
        let (_, bad_ok) = original_primal_certificate(&lp_bal, &[1.0 + 1e-5, 1.0], CERTIFICATE_TOL);
        assert!(!bad_ok, "1e3 residual on 1e8 balance row must be rejected");
    }

    #[test]
    fn cold_distinct_row_zero_step_chain_does_not_prematurely_perturb() {
        // Cold distinct-row zero-step face traversal is normal degeneracy,
        // not cycling; only repeated leaving rows (or warm crossover plateaus)
        // should escalate cost perturbation.
        let mut stall = DualStall::new(300);
        for i in 1..=256 {
            stall.record(i, i, true, false);
            assert_eq!(
                stall.take_multiplier(),
                None,
                "cold distinct-row zero-step chain should not perturb at iter {i}"
            );
        }
        // Revisiting an already-seen row during the same plateau triggers level 0.
        stall.record(257, 250, true, false);
        assert_eq!(stall.take_multiplier(), Some(5.0));
        assert_eq!(stall.take_multiplier(), None);
    }

    #[test]
    fn zero_cost_crash_preserves_dual_bound_when_mixed_crash_degrades_it() {
        // Two equality rows:
        //   row 0: x0 + x1 = 1  (x0 has cost 100 and degree 1, x1 has cost 0 and degree 2)
        //   row 1: x1 + x2 = 2  (x2 has cost 0 and degree 1)
        // General crash picks x0 (degree 1, cost 100) for row 0, shifting y0 = 100
        // and driving x1's reduced cost negative (degrading the starting dual bound).
        // Zero-cost crash skips x0 and selects zero-cost structural columns instead,
        // keeping c_B == 0 and preserving the exact logical dual bound.
        let matrix = SparseMatrix::from_csc(
            2,
            3,
            vec![0, 1, 3, 4],
            vec![0, 0, 1, 1],
            vec![1.0, 1.0, 1.0, 1.0],
        );
        let orig_bounds = vec![
            Bounds::new(0.0, 10.0),
            Bounds::new(0.0, 10.0),
            Bounds::new(0.0, 10.0),
            Bounds::new(-1.0, -1.0),
            Bounds::new(-2.0, -2.0),
        ];
        let orig_cost = vec![100.0, 0.0, 0.0, 0.0, 0.0];
        let mut base = vec![3, 4];
        let mut nonbase = vec![0, 1, 2];
        let mut inv = vec![0, 1, 2, -1, -1];
        let mut moves = vec![1i8; 3];
        let mut vals = vec![0.0; 3];
        let mut factor = LuFactor::new(2);
        let mut prof = SimplexProfile::default();
        let opts = DualSimplexOptions::default();

        assert!(crash_start_basis_zero_cost(
            &matrix,
            &mut factor,
            &mut base,
            &mut nonbase,
            &mut inv,
            &orig_bounds,
            &orig_cost,
            &mut moves,
            &mut vals,
            &opts,
            &mut prof,
        ));
        assert!(base.iter().all(|&j| orig_cost[j] == 0.0));
        assert!(base.iter().any(|&j| j < 3));
    }

    #[cfg(not(feature = "mem-telemetry"))]
    #[test]
    fn telemetry_sampler_is_zero_sized_by_default() {
        assert_eq!(std::mem::size_of::<zlp_telemetry::LocalitySampler>(), 0);
        assert_eq!(std::mem::size_of::<zlp_telemetry::SliceSpan>(), 0);
    }

    #[cfg(feature = "mem-telemetry")]
    #[test]
    fn dual_simplex_records_cold_path_locality_telemetry() {
        // Simple 2-row, 3-column LP requiring at least one dual pivot (step 0 triggers sampling).
        // min  x0 + 2*x1 + 3*x2
        // s.t. x0 + x1      >= 2
        //           x1 + x2 >= 3
        //      x >= 0
        let lp = LpModel {
            name: "telemetry_smoke".into(),
            num_row: 2,
            num_col: 3,
            a_start: vec![0, 1, 3, 4],
            a_index: vec![0, 0, 1, 1],
            a_value: vec![1.0, 1.0, 1.0, 1.0],
            col_cost: vec![1.0, 2.0, 3.0],
            col_lb: vec![0.0; 3],
            col_ub: vec![INF; 3],
            row_lb: vec![2.0, 3.0],
            row_ub: vec![INF; 2],
            obj_offset: 0.0,
            col_is_int: vec![false; 3],
        };
        zlp_telemetry::reset_global_locality();
        let res = solve_lp(&lp, &DualSimplexOptions::default());
        assert_eq!(res.status, LpStatus::Optimal);
        assert!(res.iterations >= 1);
        let snap = zlp_telemetry::global_locality_snapshot();
        assert!(
            snap.ws_pages > 0,
            "expected nonzero working-set pages, got {snap:?}"
        );
        assert!(
            snap.samples > 0,
            "expected nonzero sampled lookups on pivot 0, got {snap:?}"
        );
    }
}
