// Copyright (c) 2026 Liyan Zhao <i@zly2006.me>
//
// Selected crossover and basis-repair algorithms in this file are Rust ports
// adapted from HiGHS (IPX, MIT License, Copyright (c) ERGO-Code).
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

//! IPX-style complementary dropping, dual push, and primal push.
//!
//! Pushes use original simplex coordinates: `[A I] x = 0`,
//! with logical bounds `[-row_ub, -row_lb]`. A restricted feasibility solve can
//! complete a large complementary face. The full LP supplies the final basis,
//! objective and optimality checks.

use std::collections::VecDeque;
use std::hash::Hasher;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use super::api::{BasicSolution, Control, CrossoverSeed, Tolerances};
use rayon::prelude::*;
use rustc_hash::FxHasher;
use zlp_simplex::dual_row::{INF, NONBASIC_MOVE_FREE};
use zlp_simplex::factor::{LuFactor, copy_solve_rhs};
use zlp_simplex::incremental::BasisSnapshot;
use zlp_simplex::matrix::SparseMatrix;
use zlp_simplex::mps::LpModel;
use zlp_simplex::primal::solve_primal_from_basis;
use zlp_simplex::scaling::Scaling;
use zlp_simplex::simplex::{
    DualSimplexOptions, LpStatus, SimplexMethod, consistent_pivot, solve_dual_from_basis,
};
use zlp_simplex::vector::{Bounds, SparseVec, TINY};

const PIVOT_ZERO_TOL: f64 = 1e-5;
const RETRY_PIVOT_TOL: f64 = 1e-8;
const CLEANUP_PIVOT_TOL: f64 = 1e-10;
const PUSH_PIVOT_LEVELS: [f64; 3] = [PIVOT_ZERO_TOL, RETRY_PIVOT_TOL, CLEANUP_PIVOT_TOL];
/// These cutoffs apply to tableau coefficients. A small entry of B^-1 A
/// can still replace a large basis column with a well-conditioned one.
const CLEANUP_PIVOT_LEVELS: [f64; 4] = [CLEANUP_PIVOT_TOL, 1e-11, 1e-12, 1e-13];
/// Relative cancellation and inverse-growth floor applied when push pivots fall
/// below `PIVOT_ZERO_TOL`, preventing near-singular exchanges from blowing up `B^-1`.
const PUSH_REL_PIVOT_TOL: f64 = 1e-7;
/// Relative pivot floor applied in `quick_cleanup` when a pivot falls below `PIVOT_ZERO_TOL`.
const CLEANUP_REL_PIVOT_TOL: f64 = 1e-8;
const SUPPORT_PRICING_TOL: f64 = 1e-10;
/// Refactorization interval on small bases and minimum batch for joint pushes.
const UPDATE_WINDOW: usize = 192;
const LARGE_BASIS_ROWS: usize = 4096;
/// Minimum vector length to engage Rayon parallelism when `ctl.threads > 1`.
const PARALLEL_SCAN_MIN: usize = 16_384;
/// Minimum nonbasic column count to enable the fused wide Column-CSC `dual_push` kernel.
const WIDE_DUAL_PUSH_MIN_COLS: usize = 32_768;
/// Minimum CSR nonbasic row work (`sum_{r in rho} ar_ncount[r]`) before switching
/// from sparse CSR scatter to fused wide Column-CSC in `dual_push`.
const WIDE_DUAL_PUSH_MIN_WORK: usize = 16_384;
/// Engage fused wide Column-CSC when `row_work * ratio >= total_nnz` and `rho` fits in L2/L3.
const WIDE_DUAL_PUSH_WORK_RATIO: usize = 48;
/// Maximum row count (`rho` <= 1 MiB) for the L2/L3-resident wide Column-CSC ratio.
const WIDE_DUAL_PUSH_MAX_L2_ROWS: usize = 131_072;
/// Disjoint nonbasic slot chunk size for fused wide Column-CSC `dual_push` tasks.
const WIDE_DUAL_PUSH_CHUNK: usize = 8_192;
/// Minimum batch size for adaptive joint primal push chunks.
const MIN_JOINT_PRIMAL_BATCH: usize = 8;
/// Minimum batch size to attempt BTRAN blocker-peeling in joint primal push.
const MIN_JOINT_PRIMAL_PEEL: usize = 32;
/// Maximum chunk size for AIMD adaptive joint primal push sweeping.
const MAX_JOINT_PRIMAL_CHUNK: usize = 8_192;
/// Base FTRAN probe budget for adaptive joint primal push sweeping.
const BASE_JOINT_PRIMAL_PROBES: usize = 96;
/// Hard cap on FTRAN probes in adaptive joint primal push sweeping.
const MAX_JOINT_PRIMAL_PROBES: usize = 512;
/// Maximum simultaneously violated basic rows for which BTRAN blocker-peeling runs.
const MAX_PEEL_VIOLATED_ROWS: usize = 48;
/// Maximum consecutive blocked minimum-size chunks before advancing region or stopping.
const MAX_JOINT_PRIMAL_SKIPS: usize = 8;
/// Maximum strided regions probed across a wide pending queue in `joint_primal_push_batches`.
const MAX_JOINT_PRIMAL_REGIONS: usize = 4;
/// Maximum AIMD micro-batch size for free-push stretches during serial Pass-1 `primal_push`.
const MAX_SERIAL_PRIMAL_MICRO_BATCH: usize = 128;
const MAX_JOINT_PROBES: usize = 64;
const JOINT_MAGNITUDE_BANDS: [f64; 3] = [1e-6, 1e-4, 1e-2];
/// Progressive bound-displacement bands tested before adaptive chunking in `joint_primal_push`.
const JOINT_PRIMAL_BANDS: [f64; 4] = [1e-6, 1e-4, 1e-2, 1e-1];
/// Deterministic iteration allowance for optional strict-tolerance polishing.
const POLISH_ITER_LIMIT: usize = 2000;
/// Deterministic iteration bounds for restricted-face feasibility simplex.
const FACE_MAX_ITER_MIN: usize = 2_000;
const FACE_MAX_ITER_MAX: usize = 20_000;
/// Deterministic per-method warm cleanup iteration bounds.
const MIN_CLEANUP_BUDGET: usize = 2_000;
const MAX_CLEANUP_BUDGET: usize = 25_000;
/// Maximum large-basis FT update count before forcing a fresh LU factorization.
const LARGE_BASIS_MAX_UPDATES: usize = 2048;
/// Maximum ETA nonzero safety ceiling before forcing a fresh LU factorization on large bases.
const LARGE_BASIS_MAX_PF_NNZ: usize = 4_194_304;
/// Maximum acceptable `||B^-1||_max` entry before Higham-Relton targeted basis repair (`ipx/basis.h`).
const BASIS_REPAIR_THRESHOLD: f64 = 1e5;
/// Deterministic cap on single-column basis repairs via `inverse_search` (`ipx/basis.h`).
const MAX_BASIS_REPAIR: usize = 200;
/// Maximum alternating FTRAN/BTRAN rook steps in `inverse_search`.
const MAX_INVERSE_SEARCH_STEPS: usize = 10;
/// Non-fixed tableau row cutoff below which a basic fixed equality slack is linearly dependent (`ipx`).
const DEPENDENCY_TOL: f64 = 1e-6;
/// Standard absolute pivot threshold for crossover LU factorizations.
const LU_ABS_PIVOT_TOL: f64 = 1e-10;
/// Progressive Markowitz relative pivot tolerance ladder on unstable FT updates (`ipx/basis.cc`).
const LU_PIVOT_TOL_LADDER: [f64; 4] = [0.0625, 0.1, 0.3, 0.9];
/// Tighter warm cleanup budget when a vertex remains moderately degraded after pruning.
const DEGRADED_CLEANUP_BUDGET_MIN: usize = 500;
const DEGRADED_CLEANUP_BUDGET_MAX: usize = 2_000;
/// Conditioning magnification factors relative to the initial IPM seed scale.
const COND_DEGRADED_FACTOR: f64 = 1e4;
const COND_CATASTROPHIC_FACTOR: f64 = 1e6;
const MAX_PUSH_PASSES: usize = 4;
const MAX_DUAL_RETRIES_AFTER_PRIMAL: usize = 2;
const QUICK_CLEANUP_LIMIT: usize = 500;
const LARGE_QUICK_CLEANUP_LIMIT: usize = 64;
const CERTIFICATE_TOL: f64 = 1e-8_f64.next_down();

fn xo_profile() -> bool {
    std::env::var_os("ZLP_CROSSOVER_PROFILE").is_some()
}

fn lower_bound(v: f64) -> f64 {
    if v <= -0.5 * INF {
        f64::NEG_INFINITY
    } else {
        v
    }
}

fn upper_bound(v: f64) -> f64 {
    if v >= 0.5 * INF { f64::INFINITY } else { v }
}

fn check_control(ctl: &Control<'_>) -> Result<(), String> {
    if ctl.is_stopped() {
        Err("Crossover interrupted".into())
    } else {
        Ok(())
    }
}

/// Baseline primal/dual magnitudes captured from the initial IPM seed so
/// post-push conditioning checks remain scale-invariant across LP units.
#[derive(Clone, Copy, Debug, Default)]
struct SeedScale {
    /// Maximum initial primal bound violation.
    primal_max: f64,
    /// Maximum initial primal coordinate magnitude.
    x_max: f64,
    /// Maximum initial reduced-cost magnitude.
    dual_max: f64,
    /// Maximum initial row-multiplier magnitude.
    y_max: f64,
    /// Maximum original cost magnitude.
    cost_max: f64,
}

/// Conditioning status of the vertex produced by crash, push, and quick cleanup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum VertexCondition {
    /// Vertex primal/dual magnitudes remain commensurate with the IPM seed.
    Healthy,
    /// Vertex exhibits elevated residual amplification; bound warm cleanup tightly.
    Degraded,
    /// Vertex suffered catastrophic conditioning blowup even after numerical pruning.
    Catastrophic,
}

fn shifted_price_from(matrix: &SparseMatrix, j: usize, price: f64, dy: &[f64]) -> f64 {
    if j >= matrix.num_col {
        return price - dy[j - matrix.num_col];
    }
    let beg = matrix.a_start[j];
    let end = matrix.a_start[j + 1];
    let mut acc = price;
    let mut abs_sum = price.abs();
    for k in beg..end {
        let d = dy[matrix.a_index[k] as usize];
        if d != 0.0 {
            let prod = matrix.a_value[k] * d;
            acc -= prod;
            abs_sum += prod.abs();
        }
    }
    // Use compensated ProductSum only when cancellation or non-finiteness could
    // affect the sign or near-tolerance value of the shifted reduced cost.
    if acc.is_finite() && acc.abs() > 1e-11 * abs_sum {
        return acc;
    }
    super::form::reduced_cost_sum(
        price,
        (beg..end).map(|k| (matrix.a_value[k], dy[matrix.a_index[k] as usize])),
    )
    .value()
}

fn dual_violation_for(lower: f64, upper: f64, x: f64, price: f64) -> f64 {
    if !price.is_finite() {
        return f64::INFINITY;
    }
    if lower == upper {
        0.0
    } else if x == lower {
        (-price).max(0.0)
    } else if x == upper {
        price.max(0.0)
    } else {
        price.abs()
    }
}

/// Compute a fast deterministic `FxHasher` signature and active-row count for column `j`.
fn col_active_sig_hash(
    a_start: &[usize],
    a_index: &[u32],
    a_value: &[f64],
    row_active: &[bool],
    j: usize,
) -> (u64, u32) {
    let mut hasher = FxHasher::default();
    let mut count = 0u32;
    for a in a_start[j]..a_start[j + 1] {
        let r = a_index[a];
        if row_active[r as usize] {
            hasher.write_u32(r);
            hasher.write_u64(a_value[a].to_bits());
            count += 1;
        }
    }
    (hasher.finish(), count)
}

fn col_active_sig_eq(
    a_start: &[usize],
    a_index: &[u32],
    a_value: &[f64],
    row_active: &[bool],
    j1: usize,
    j2: usize,
) -> bool {
    let iter1 = (a_start[j1]..a_start[j1 + 1]).filter_map(|a| {
        let r = a_index[a];
        row_active[r as usize].then_some((r, a_value[a].to_bits()))
    });
    let iter2 = (a_start[j2]..a_start[j2 + 1]).filter_map(|a| {
        let r = a_index[a];
        row_active[r as usize].then_some((r, a_value[a].to_bits()))
    });
    iter1.eq(iter2)
}

fn sparse_max_abs(vec: &SparseVec) -> f64 {
    vec.index[..vec.count]
        .iter()
        .fold(0.0_f64, |acc, &i| acc.max(vec.array[i].abs()))
}

fn warm_cleanup_budget(num_row: usize, degraded_vertex: bool) -> usize {
    if degraded_vertex {
        num_row.clamp(DEGRADED_CLEANUP_BUDGET_MIN, DEGRADED_CLEANUP_BUDGET_MAX)
    } else {
        num_row
            .saturating_mul(4)
            .clamp(MIN_CLEANUP_BUDGET, MAX_CLEANUP_BUDGET)
    }
}

/// Detect warm simplex attempts thrashing on near-singular basis recoveries
/// (e.g. hitting `small or inconsistent tableau pivot` every few hundred pivots).
fn is_refactor_thrashing(result: &zlp_simplex::simplex::SolveResult) -> bool {
    let refactors = result.profile.refactor_count;
    result.status != LpStatus::Optimal
        && ((refactors >= 12 && result.iterations <= refactors.saturating_mul(100))
            || (refactors >= 24 && result.iterations <= refactors.saturating_mul(400)))
}

#[derive(Debug, PartialEq)]
enum CleanupStep {
    Advanced { refactored: bool },
    Blocked(&'static str),
}

#[derive(Debug, PartialEq)]
enum QuickCleanup {
    Candidate(usize),
    Handoff(usize),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CleanupMethod {
    Primal,
    Dual,
    /// Continue dual Phase 2 from each exported plateau basis.
    DualPhaseTwo,
}

#[derive(Default)]
struct VertexResiduals {
    primal_max: f64,
    dual_max: f64,
    primal_count: usize,
    dual_count: usize,
}

#[derive(Debug)]
struct SmallPivot;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PrimalPushStatus {
    Pushed,
    BlockedSmallPivot,
    BlockedLockedBasic,
}

/// Outcome of targeted Higham-Relton `inverse_search` basis repair.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BasisRepairOutcome {
    /// Basis satisfies `||B^-1||_max < BASIS_REPAIR_THRESHOLD` after `repairs` swaps.
    Clean { repairs: usize },
    /// Repair failed (nonfinite solve, basic slack collision, budget exceeded, or LU failure).
    Failed,
}

/// Outcome of a stability-checked basis exchange (`exchange_if_stable`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ExchangeOutcome {
    /// Exchange succeeded; `repaired` indicates singular replacements during any due refactor.
    Exchanged { repaired: usize },
    /// FT update failed; old basis was refactored (possibly with tighter LU pivot tol) — retry.
    RefactoredRetry { repaired: usize },
    /// FT update failed even on a fresh LU at the tightest pivot tolerance (`0.9`).
    TooIllConditioned,
}

/// Outcome of attempting to commit a primal push basis exchange.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CommitPrimalPivot {
    /// Exchange succeeded and primal values were updated.
    Committed,
    /// Pivot failed consistency/relative checks (no LU mutation).
    Rejected,
    /// FT update failed numerically (may recover after refactor / pivot-tol tightening).
    FtUnstable,
}

/// Direction or lock constraint that blocked a joint primal push batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PrimalBlockerKind {
    /// A basic variable with nonzero reduced cost (`z[base[p]] != 0`) cannot move.
    LockedPriced,
    /// A basic variable exceeded its finite upper bound (`d[p] > 0`).
    UpperBound,
    /// A basic variable fell below its finite lower bound (`d[p] < 0`).
    LowerBound,
}

/// Outcome of a single FTRAN probe in `joint_primal_push_batches`.
#[derive(Clone, Copy, Debug)]
enum JointPrimalOutcome {
    /// Every nonbasic variable in the batch moved cleanly to its nearest bound.
    Committed,
    /// At least one basic variable violated bounds or a locked reduced-cost constraint.
    Blocked {
        /// Maximum feasible fraction `alpha in [0.0, 1.0)` before the first blocker.
        alpha: f64,
        /// Number of violated basic rows observed in this probe.
        violated_count: usize,
        /// Highest-priority blocking basic row `(basic_pos, kind)` for BTRAN peeling.
        worst_blocker: Option<(usize, PrimalBlockerKind)>,
    },
}

/// Per-chunk reusable scratch for fused wide Column-CSC `dual_push` scans and updates.
#[derive(Default)]
struct WideDualChunk {
    /// Chunk-local slot offsets (`slot - chunk_start`) with `|a| > TINY`.
    nz_local: Vec<u32>,
    /// Tableau coefficients `a = rho^T A_{nonbase[slot]}` matching `nz_local`.
    nz_val: Vec<f64>,
    /// Harris-admissible entering candidates `(var_id, slot, a, exact_ratio)`
    /// that passed the chunk-local step limit.
    candidates: Vec<(usize, usize, f64, f64)>,
    /// Maximum `|a|` observed in this chunk.
    row_max: f64,
    /// Tightest relaxed Harris step limit observed in this chunk.
    limit: f64,
    /// Whether any eligible slot in this chunk tightened `limit < |desired|`.
    blocked: bool,
}

/// Pure geometry predicate selecting the fused wide Column-CSC `dual_push` kernel.
///
/// Intentionally independent of `threads` so `1T` and multi-thread runs execute the
/// exact same ascending-CSC summation order and produce bit-identical pivots.
#[inline]
fn should_use_wide_dual_csc(
    num_nonbase: usize,
    num_row: usize,
    total_nnz: usize,
    row_work: usize,
) -> bool {
    if num_nonbase < WIDE_DUAL_PUSH_MIN_COLS || row_work < WIDE_DUAL_PUSH_MIN_WORK {
        return false;
    }
    let ratio = if num_row <= WIDE_DUAL_PUSH_MAX_L2_ROWS {
        WIDE_DUAL_PUSH_WORK_RATIO
    } else {
        16
    };
    row_work.saturating_mul(ratio) >= total_nnz
}

/// Compute `rho^T col(j)` in ascending CSC row order (or unit lookup for logical columns).
#[inline]
fn csc_col_dot(
    num_col: usize,
    a_start: &[usize],
    a_index: &[u32],
    a_value: &[f64],
    rho: &[f64],
    col: usize,
) -> f64 {
    if col < num_col {
        let beg = a_start[col];
        let end = a_start[col + 1];
        let mut sum = 0.0_f64;
        for (&r, &v) in a_index[beg..end].iter().zip(&a_value[beg..end]) {
            sum += rho[r as usize] * v;
        }
        sum
    } else {
        rho[col - num_col]
    }
}

/// Fused Column-CSC dot product and Harris dual ratio-test scan on one disjoint slot chunk.
#[allow(clippy::too_many_arguments)]
fn scan_wide_dual_chunk(
    chunk_start: usize,
    nonbase_chunk: &[usize],
    signs_chunk: &[u8],
    z_chunk: &[f64],
    num_col: usize,
    a_start: &[usize],
    a_index: &[u32],
    a_value: &[f64],
    rho: &[f64],
    desired_abs: f64,
    direction: f64,
    pivot_tol: f64,
    tol: f64,
    ch: &mut WideDualChunk,
) {
    ch.nz_local.clear();
    ch.nz_val.clear();
    ch.candidates.clear();
    let mut row_max = 0.0_f64;
    let mut limit = desired_abs;
    let mut blocked = false;
    for (local_slot, &col) in nonbase_chunk.iter().enumerate() {
        let a = csc_col_dot(num_col, a_start, a_index, a_value, rho, col);
        let a_abs = a.abs();
        if !(a_abs > TINY) {
            continue;
        }
        ch.nz_local.push(local_slot as u32);
        ch.nz_val.push(a);
        row_max = row_max.max(a_abs);
        let da = direction * a;
        let s = signs_chunk[local_slot];
        if !((s & 1 != 0 && da > 0.0) || (s & 2 != 0 && da < 0.0)) {
            continue;
        }
        let zk = z_chunk[local_slot];
        let zk_abs = zk.abs();
        if zk_abs > limit * a_abs * (1.0 + 1e-12) {
            continue;
        }
        let unsupported = (da > 0.0 && s & 4 != 0) || (da < 0.0 && s & 8 != 0);
        let allowance = if unsupported && a_abs > pivot_tol {
            0.0
        } else {
            tol
        };
        let relaxed = (zk_abs + allowance) / a_abs;
        if relaxed < limit {
            limit = relaxed;
            blocked = true;
        }
        if a_abs > pivot_tol {
            let exact_ratio = (zk / a).abs();
            if exact_ratio <= limit {
                ch.candidates
                    .push((col, chunk_start + local_slot, a, exact_ratio));
            }
        }
    }
    ch.row_max = row_max;
    ch.limit = limit;
    ch.blocked = blocked;
}

/// Apply `z_nb[slot] -= step * a` with sign projection across one disjoint chunk's nonzeros.
#[inline]
fn apply_wide_dual_z_update(
    z_chunk: &mut [f64],
    signs_chunk: &[u8],
    nz_local: &[u32],
    nz_val: &[f64],
    step: f64,
) {
    for (&local_slot, &a) in nz_local.iter().zip(nz_val.iter()) {
        let idx = local_slot as usize;
        let mut zk = z_chunk[idx] - step * a;
        let s = signs_chunk[idx];
        if s & 1 != 0 && zk < 0.0 {
            zk = 0.0;
        }
        if s & 2 != 0 && zk > 0.0 {
            zk = 0.0;
        }
        z_chunk[idx] = zk;
    }
}

struct Crossover {
    matrix: SparseMatrix,
    factor: LuFactor,
    base: Vec<usize>,
    nonbase: Vec<usize>,
    inverse: Vec<i32>,
    /// Cache-aligned 16-byte `[lb, ub]` bound pairs for all structural and logical variables.
    bounds: Vec<Bounds>,
    cost: Vec<f64>,
    x: Vec<f64>,
    y: Vec<f64>,
    z: Vec<f64>,
    weight: Vec<f64>,
    /// FTRAN column or BTRAN unit row.
    direction: SparseVec,
    /// Tableau coefficients in nonbasic slot order.
    row: SparseVec,
    /// Entering column consumed by the FT update.
    raw: SparseVec,
    ftran_density: f64,
    btran_density: f64,
    updates: usize,
    update_work: usize,
    rebuild_work: usize,
    large_rebuild_work: usize,
    pf_limit: usize,
    lu_builds: usize,
    /// Index into `LU_PIVOT_TOL_LADDER` (`0.0625 -> 0.1 -> 0.3 -> 0.9`).
    lu_pivot_tol_idx: usize,
    /// Marks linearly dependent equality rows whose fixed logical slacks stay basic as implied-free.
    dependent_eq_rows: Vec<bool>,
    partition_dirty: bool,
    threads: usize,
    seed_scale: SeedScale,
    last_vertex_residuals: VertexResiduals,
    last_vertex_condition: VertexCondition,
    #[cfg(test)]
    full_primal_solves: usize,
    #[cfg(test)]
    full_dual_solves: usize,
    #[cfg(test)]
    wide_dual_steps: usize,
}

impl Crossover {
    fn new(lp: &LpModel, seed: &CrossoverSeed, ctl: &Control<'_>) -> Result<Self, String> {
        check_control(ctl)?;
        let total = validate_crossover_input(lp, seed)?;
        let (m, n) = (lp.num_row, lp.num_col);
        // Admission covers the owned matrix, vectors, and a sparse initial LU.
        // Numeric LU fill is data dependent and remains subject to allocator limits.
        let required = total
            .checked_mul(240)
            .and_then(|v| {
                lp.a_value
                    .len()
                    .checked_mul(64)
                    .and_then(|nnz| v.checked_add(nnz))
            })
            .ok_or("Crossover workspace size overflow")?;
        if required > ctl.max_bytes {
            return Err(format!(
                "Crossover workspace needs at least {required} bytes"
            ));
        }
        let mut bounds: Vec<Bounds> = Vec::with_capacity(total);
        bounds.extend(
            lp.col_lb
                .iter()
                .zip(&lp.col_ub)
                .map(|(&lo, &hi)| Bounds::new(lower_bound(lo), upper_bound(hi))),
        );
        bounds.extend(
            lp.row_ub
                .iter()
                .zip(&lp.row_lb)
                .map(|(&hi, &lo)| Bounds::new(-upper_bound(hi), -lower_bound(lo))),
        );
        if bounds.iter().any(|b| {
            b.lb.is_nan()
                || b.ub.is_nan()
                || b.lb > b.ub
                || b.lb == f64::INFINITY
                || b.ub == f64::NEG_INFINITY
        }) {
            return Err("Invalid crossover variable bounds".into());
        }
        let mut cost = lp.col_cost.clone();
        cost.resize(total, 0.0);
        let seed_scale = SeedScale {
            primal_max: seed
                .primal
                .iter()
                .enumerate()
                .map(|(j, &v)| {
                    let b = bounds[j];
                    (b.lb - v).max(v - b.ub).max(0.0)
                })
                .fold(0.0_f64, f64::max),
            x_max: seed.primal.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs())),
            dual_max: seed
                .reduced_cost
                .iter()
                .fold(0.0_f64, |acc, &v| acc.max(v.abs())),
            y_max: seed
                .row_dual
                .iter()
                .fold(0.0_f64, |acc, &v| acc.max(v.abs())),
            cost_max: cost.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs())),
        };
        let mut state = Self {
            matrix: SparseMatrix::from_csc(
                m,
                n,
                lp.a_start.clone(),
                lp.a_index.clone(),
                lp.a_value.clone(),
            ),
            factor: LuFactor::new(m),
            base: (n..total).collect(),
            nonbase: (0..n).collect(),
            inverse: (0..total)
                .map(|j| if j < n { j as i32 } else { -1 })
                .collect(),
            bounds,
            cost,
            x: seed.primal.clone(),
            y: seed.row_dual.clone(),
            z: seed.reduced_cost.clone(),
            weight: seed.col_weight.clone(),
            direction: SparseVec::new(m),
            row: SparseVec::new(n),
            raw: SparseVec::new(m),
            ftran_density: 0.0,
            btran_density: 0.0,
            updates: 0,
            update_work: 0,
            rebuild_work: 0,
            large_rebuild_work: 0,
            pf_limit: 4096,
            lu_builds: 0,
            lu_pivot_tol_idx: 0,
            dependent_eq_rows: vec![false; m],
            partition_dirty: false,
            threads: ctl.threads.max(1),
            seed_scale,
            last_vertex_residuals: VertexResiduals::default(),
            last_vertex_condition: VertexCondition::Healthy,
            #[cfg(test)]
            full_primal_solves: 0,
            #[cfg(test)]
            full_dual_solves: 0,
            #[cfg(test)]
            wide_dual_steps: 0,
        };
        state.drop_complementarity();
        state.matrix.rebuild_partition(&state.inverse);
        state.profile_phase("initial", |s| s.refactor(ctl))?;
        Ok(state)
    }

    fn structural_basic_count(&self) -> usize {
        self.base
            .iter()
            .filter(|&&j| j < self.matrix.num_col)
            .count()
    }

    fn is_free(&self, j: usize) -> bool {
        let b = self.bounds[j];
        !b.lb.is_finite() && !b.ub.is_finite()
    }

    fn at_bound(&self, j: usize) -> bool {
        let b = self.bounds[j];
        let x = self.x[j];
        x == b.lb || x == b.ub || (!b.lb.is_finite() && !b.ub.is_finite() && x == 0.0)
    }

    fn nearest_bound(&self, j: usize) -> f64 {
        let b = self.bounds[j];
        if b.lb.is_finite() && (!b.ub.is_finite() || self.x[j] - b.lb <= b.ub - self.x[j]) {
            b.lb
        } else if b.ub.is_finite() {
            b.ub
        } else {
            0.0
        }
    }

    fn drop_complementarity(&mut self) {
        // The seed exposes signed multipliers, rather than the two barrier
        // multipliers. Their positive/negative parts supply the active side.
        for j in 0..self.x.len() {
            let b = self.bounds[j];
            self.x[j] = self.x[j].clamp(b.lb, b.ub);
            if b.lb == b.ub
                || (b.lb.is_finite() && self.z[j] > 0.0 && self.z[j] >= self.x[j] - b.lb)
            {
                self.x[j] = b.lb;
            } else if b.ub.is_finite() && self.z[j] < 0.0 && -self.z[j] >= b.ub - self.x[j] {
                self.x[j] = b.ub;
            } else {
                self.z[j] = 0.0;
            }
        }
    }

    fn movement(&self, j: usize) -> i8 {
        let b = self.bounds[j];
        if b.lb == b.ub {
            0
        } else if self.x[j] == b.lb {
            1
        } else if self.x[j] == b.ub {
            -1
        } else {
            NONBASIC_MOVE_FREE
        }
    }

    fn profile_phase<T>(&mut self, phase: &str, run: impl FnOnce(&mut Self) -> T) -> T {
        if !xo_profile() {
            return run(self);
        }
        let (before, start) = (self.lu_builds, Instant::now());
        let result = run(self);
        eprintln!(
            "crossover {phase}: LU builds={}, elapsed={:.3}s",
            self.lu_builds - before,
            start.elapsed().as_secs_f64()
        );
        result
    }

    fn build_basis(&mut self, ctl: &Control<'_>) -> Result<usize, String> {
        self.lu_builds += 1;
        self.factor.build_with_deadline(
            &self.matrix,
            &mut self.base,
            &mut self.nonbase,
            &mut self.inverse,
            ctl.deadline,
        )
    }

    #[inline]
    fn lu_pivot_tol(&self) -> f64 {
        LU_PIVOT_TOL_LADDER[self.lu_pivot_tol_idx]
    }

    /// Advance the Markowitz LU pivot tolerance along `0.0625 -> 0.1 -> 0.3 -> 0.9`
    /// (`ipx/basis.cc:498-513`). Returns `true` if tightened, or `false` if already at `0.9`.
    fn tighten_lu_pivot_tol(&mut self) -> bool {
        if self.lu_pivot_tol_idx + 1 < LU_PIVOT_TOL_LADDER.len() {
            self.lu_pivot_tol_idx += 1;
            self.factor
                .set_pivot_thresholds(LU_ABS_PIVOT_TOL, self.lu_pivot_tol());
            if xo_profile() {
                eprintln!(
                    "crossover LU pivot tolerance tightened to {}",
                    self.lu_pivot_tol()
                );
            }
            true
        } else {
            false
        }
    }

    #[inline]
    fn is_dependent_eq_logical(&self, j: usize) -> bool {
        j >= self.matrix.num_col && self.dependent_eq_rows[j - self.matrix.num_col]
    }

    fn refactor(&mut self, ctl: &Control<'_>) -> Result<usize, String> {
        self.refactor_inner(None, ctl)
    }

    /// Refactor using strict `(init_abs_tol, rel_tol)` on the initial pruning pass,
    /// then relax absolute tolerance to `verify_abs_tol` (keeping `rel_tol`) for
    /// any verification rebuild so borderline pivots do not cascade into many builds.
    fn refactor_with_initial_thresholds(
        &mut self,
        init_abs_tol: f64,
        rel_tol: f64,
        verify_abs_tol: f64,
        ctl: &Control<'_>,
    ) -> Result<usize, String> {
        let res = self.refactor_inner(Some((init_abs_tol, rel_tol, verify_abs_tol)), ctl);
        self.factor
            .set_pivot_thresholds(LU_ABS_PIVOT_TOL, self.lu_pivot_tol());
        res
    }

    fn refactor_inner(
        &mut self,
        initial_thresholds: Option<(f64, f64, f64)>,
        ctl: &Control<'_>,
    ) -> Result<usize, String> {
        check_control(ctl)?;
        let base_rel = self.lu_pivot_tol();
        if let Some((init_abs, rel, _)) = initial_thresholds {
            self.factor
                .set_pivot_thresholds(init_abs, rel.max(base_rel));
        } else {
            self.factor.set_pivot_thresholds(LU_ABS_PIVOT_TOL, base_rel);
        }
        let mut repaired = self.build_basis(ctl)?;
        // A repaired column may have been a superbasic. Associate values and
        // statuses with variable IDs, never with the old nonbasic slot.
        if repaired != 0 {
            // Verify the replacement columns as an actual basis, independently
            // of the elimination in which logical pivots were substituted.
            let mut structural = self.structural_basic_count();
            let mut verify_pass = 0usize;
            loop {
                verify_pass += 1;
                // Keep the strict threshold for two full pruning passes so
                // genuine near-singularities are removed, mildly relax to
                // `verify_abs` on pass 3, and fall back to standard numerical
                // thresholds from pass 4 onward to prevent long borderline
                // rebuild cascades on large rank-deficient bases.
                if verify_pass == 3 {
                    if let Some((_, rel, verify_abs)) = initial_thresholds {
                        self.factor
                            .set_pivot_thresholds(verify_abs, rel.max(base_rel));
                    }
                } else if verify_pass >= 4 && initial_thresholds.is_some() {
                    self.factor.set_pivot_thresholds(LU_ABS_PIVOT_TOL, base_rel);
                }
                let additional = self.build_basis(ctl)?;
                if additional == 0 {
                    break;
                }
                let remaining = self.structural_basic_count();
                if remaining >= structural {
                    return Err("Crossover basis remains singular after logical repair".into());
                }
                repaired += additional;
                structural = remaining;
                check_control(ctl)?;
            }
            self.matrix.rebuild_partition(&self.inverse);
            self.partition_dirty = false;
        }
        // A fresh elimination visits the factors and the outer product
        // of each off-diagonal L column with the corresponding U row.
        let triangular = self.factor.l_index.len() + self.factor.u_index.len();
        let elim = (0..self.base.len()).fold(0usize, |acc, k| {
            let below = self.factor.l_start[k + 1] - self.factor.l_start[k];
            let right = self.factor.ur_lastp[k] - self.factor.ur_start[k];
            acc.saturating_add(below.saturating_mul(right))
        });
        let m = self.base.len();
        self.rebuild_work = m.saturating_add(triangular).saturating_add(elim);
        // Match simplex ReinversionWork's build-vs-ETA-scan calibration
        // (32*m + 12*(L+U) + 16*elim vs 1*pf_nnz) on large bases so push phases
        // scale cleanly with factor fill instead of forcing premature LU rebuilds.
        self.large_rebuild_work = m
            .saturating_mul(32)
            .saturating_add(triangular.saturating_mul(12))
            .saturating_add(elim.saturating_mul(16));
        // Scale-invariant FT storage budget with a high ceiling so hyper-sparse
        // solves stay bounded without prematurely refactoring huge high-fill LUs.
        self.pf_limit = triangular.clamp(4096, LARGE_BASIS_MAX_PF_NNZ);
        (self.update_work, self.updates) = (0, 0);
        check_control(ctl)?;
        Ok(repaired)
    }

    fn column(&mut self, j: usize) {
        self.matrix.collect_col(j, &mut self.direction);
        self.factor.ftran(&mut self.direction, self.ftran_density);
        self.ftran_density += 0.05 * (self.direction.density() - self.ftran_density);
        self.update_work = self.update_work.saturating_add(self.factor.pf_index.len());
    }

    fn tableau_row(&mut self, p: usize) {
        if self.partition_dirty {
            self.matrix.rebuild_partition(&self.inverse);
            self.partition_dirty = false;
        }
        self.direction.set_unit(p);
        self.factor.btran(&mut self.direction, self.btran_density);
        self.btran_density += 0.05 * (self.direction.density() - self.btran_density);
        self.matrix
            .collect_nonbasic_row(&self.direction, &self.inverse, &mut self.row, false);
        self.update_work = self.update_work.saturating_add(self.factor.pf_index.len());
    }

    fn large_partition(&self) -> bool {
        self.base.len().max(self.nonbase.len()) >= LARGE_BASIS_ROWS
    }

    fn exchange(&mut self, p: usize, slot: usize) {
        let (entering, leaving) = (self.nonbase[slot], self.base[p]);
        (self.base[p], self.nonbase[slot]) = (entering, leaving);
        (self.inverse[entering], self.inverse[leaving]) = (-1, slot as i32);
    }

    fn is_refactor_due(&self) -> bool {
        // Empty row-ETAs add no work to subsequent triangular solves. Allow a
        // longer sequence on large bases, but bound U storage and ETA fill even
        // if every exchange is a permutation.
        if !self.large_partition() {
            self.updates >= UPDATE_WINDOW
                || (self.updates != 0 && self.update_work >= self.rebuild_work)
        } else {
            let limit = (self.base.len() / 8).clamp(UPDATE_WINDOW, LARGE_BASIS_MAX_UPDATES);
            self.updates >= limit
                || (self.updates >= UPDATE_WINDOW / 2
                    && (self.update_work >= self.large_rebuild_work
                        || self.factor.pf_index.len() > self.pf_limit))
        }
    }

    fn refactor_if_due(&mut self, ctl: &Control<'_>) -> Result<usize, String> {
        if self.is_refactor_due() {
            self.refactor(ctl)
        } else {
            Ok(0)
        }
    }

    fn pivot(&mut self, p: usize, j: usize, ctl: &Control<'_>) -> Result<(), String> {
        check_control(ctl)?;
        let slot =
            usize::try_from(self.inverse[j]).map_err(|_| "Crossover entering variable is basic")?;
        self.matrix.collect_col(j, &mut self.raw);
        if self.factor.update(&mut self.raw, p).is_err() {
            let leaving = self.base[p];
            self.exchange(p, slot);
            self.matrix.update_partition(slot, j, leaving);
            self.refactor(ctl)?;
            return Ok(());
        }
        self.finish_exchange(p, slot, ctl)
    }

    fn finish_exchange(&mut self, p: usize, slot: usize, ctl: &Control<'_>) -> Result<(), String> {
        let (j, leaving) = (self.nonbase[slot], self.base[p]);
        self.exchange(p, slot);
        if !self.partition_dirty {
            self.matrix.update_partition(slot, j, leaving);
        }
        self.updates += 1;
        // The update transforms the spike through the old ETAs and writes
        // the new ETA. Subsequent solves pay again for the retained entries.
        self.update_work = self
            .update_work
            .saturating_add(self.raw.count + self.factor.pf_index.len());
        self.refactor_if_due(ctl)?;
        Ok(())
    }

    fn restore_partition(&mut self, base: &[usize], nonbase: &[usize]) {
        self.base.copy_from_slice(base);
        self.nonbase.copy_from_slice(nonbase);
        self.inverse.fill(-1);
        for (slot, &j) in nonbase.iter().enumerate() {
            self.inverse[j] = slot as i32;
        }
        self.matrix.rebuild_partition(&self.inverse);
        self.partition_dirty = false;
    }

    /// Reset to the all-logical slack basis and rebuild the identity LU factor.
    fn set_to_slack_basis(&mut self, ctl: &Control<'_>) -> Result<(), String> {
        let (m, n) = (self.base.len(), self.matrix.num_col);
        for p in 0..m {
            self.base[p] = n + p;
        }
        for j in 0..n {
            self.nonbase[j] = j;
            self.inverse[j] = j as i32;
        }
        for p in 0..m {
            self.inverse[n + p] = -1;
        }
        self.dependent_eq_rows.fill(false);
        self.matrix.rebuild_partition(&self.inverse);
        self.partition_dirty = false;
        self.refactor(ctl)?;
        Ok(())
    }

    /// Perform a stability-checked basis exchange (`ipx/basis.cc:286-322`):
    /// if the FT update fails, refactor the old basis — tightening `lu_pivot_tol`
    /// (`0.0625 -> 0.1 -> 0.3 -> 0.9`) when the factorization was already fresh.
    fn exchange_if_stable(
        &mut self,
        p: usize,
        slot: usize,
        ctl: &Control<'_>,
    ) -> Result<ExchangeOutcome, String> {
        check_control(ctl)?;
        let j = self.nonbase[slot];
        self.matrix.collect_col(j, &mut self.raw);
        if self.factor.update(&mut self.raw, p).is_err() {
            if self.updates == 0 && !self.tighten_lu_pivot_tol() {
                return Ok(ExchangeOutcome::TooIllConditioned);
            }
            let repaired = self.refactor(ctl)?;
            return Ok(ExchangeOutcome::RefactoredRetry { repaired });
        }
        let leaving = self.base[p];
        self.exchange(p, slot);
        if !self.partition_dirty {
            self.matrix.update_partition(slot, j, leaving);
        }
        self.updates += 1;
        self.update_work = self
            .update_work
            .saturating_add(self.raw.count + self.factor.pf_index.len());
        let repaired = self.refactor_if_due(ctl)?;
        Ok(ExchangeOutcome::Exchanged { repaired })
    }

    /// Higham-Relton alternating FTRAN/BTRAN rook search for the largest entry
    /// of `B^-1` (`ipx/basis.cc:554-581`).
    ///
    /// Returns `Some((pmax, imax, entry))` where `entry = (B^-1)_{pmax, imax}`,
    /// `pmax` is a basic column position, and `imax` is a matrix row index.
    /// Returns `None` if an intermediate solve overflows or produces nonfinite values.
    fn inverse_search(&mut self) -> Option<(usize, usize, f64)> {
        let m = self.base.len();
        if m == 0 {
            return Some((0, 0, 0.0));
        }
        let work: Vec<f64> = (0..m).map(|i| 1.0 / (i + 1) as f64).collect();
        copy_solve_rhs(&mut self.direction, &work);
        let mut inverse_max = 0.0_f64;
        for step in 0..MAX_INVERSE_SEARCH_STEPS {
            self.factor.ftran(&mut self.direction, 1.0);
            let mut pmax = 0usize;
            let mut max_p = -1.0_f64;
            for (p, &v) in self.direction.array[..m].iter().enumerate() {
                if !v.is_finite() {
                    self.direction.array.fill(0.0);
                    self.direction.count = 0;
                    return None;
                }
                let a = v.abs();
                if a > max_p {
                    max_p = a;
                    pmax = p;
                }
            }
            self.direction.set_unit(pmax);
            self.factor.btran(&mut self.direction, 1.0);
            let mut imax = 0usize;
            let mut max_i = -1.0_f64;
            for (i, &v) in self.direction.array[..m].iter().enumerate() {
                if !v.is_finite() {
                    self.direction.array.fill(0.0);
                    self.direction.count = 0;
                    return None;
                }
                let a = v.abs();
                if a > max_i {
                    max_i = a;
                    imax = i;
                }
            }
            let inverse_entry = self.direction.array[imax];
            let entry_abs = inverse_entry.abs();
            if !entry_abs.is_finite() {
                self.direction.array.fill(0.0);
                self.direction.count = 0;
                return None;
            }
            if entry_abs <= 2.0 * inverse_max || step + 1 == MAX_INVERSE_SEARCH_STEPS {
                return Some((pmax, imax, inverse_entry));
            }
            inverse_max = entry_abs;
            self.direction.set_unit(imax);
        }
        None
    }

    /// Targeted IPX `Basis::Repair` (`ipx/basis.cc:583-621`): while
    /// `inverse_search` finds `|(B^-1)_{pmax, imax}| >= BASIS_REPAIR_THRESHOLD`,
    /// swap ONLY that bad basic column `base[pmax]` with logical slack `n + imax`.
    fn repair_basis_inverse(&mut self, ctl: &Control<'_>) -> Result<BasisRepairOutcome, String> {
        let (m, n) = (self.base.len(), self.matrix.num_col);
        if m == 0 {
            return Ok(BasisRepairOutcome::Clean { repairs: 0 });
        }
        let mut repairs = 0usize;
        let mut refactors_on_collision = 0usize;
        loop {
            check_control(ctl)?;
            let Some((pmax, imax, pivot)) = self.inverse_search() else {
                return Ok(BasisRepairOutcome::Failed);
            };
            if pivot.abs() < BASIS_REPAIR_THRESHOLD {
                if repairs > 0 && xo_profile() {
                    eprintln!(
                        "crossover basis_repair: repaired={repairs}, max_inv={:.3e}",
                        pivot.abs()
                    );
                }
                return Ok(BasisRepairOutcome::Clean { repairs });
            }
            let jn = n + imax;
            let Ok(slot) = usize::try_from(self.inverse[jn]) else {
                // Accumulated FT drift can briefly misreport a basic slack entry;
                // refresh the LU once before declaring repair failure.
                if self.updates != 0 && refactors_on_collision == 0 {
                    refactors_on_collision += 1;
                    if self.refactor(ctl).is_err() {
                        check_control(ctl)?;
                        return Ok(BasisRepairOutcome::Failed);
                    }
                    continue;
                }
                return Ok(BasisRepairOutcome::Failed);
            };
            if repairs >= MAX_BASIS_REPAIR {
                return Ok(BasisRepairOutcome::Failed);
            }
            self.matrix.collect_col(jn, &mut self.raw);
            let update_ok = self.factor.update(&mut self.raw, pmax).is_ok();
            let leaving = self.base[pmax];
            self.exchange(pmax, slot);
            if !self.partition_dirty {
                self.matrix.update_partition(slot, jn, leaving);
            }
            if update_ok {
                self.updates += 1;
                self.update_work = self
                    .update_work
                    .saturating_add(self.raw.count + self.factor.pf_index.len());
                if self.is_refactor_due() && self.refactor(ctl).is_err() {
                    check_control(ctl)?;
                    return Ok(BasisRepairOutcome::Failed);
                }
            } else if self.refactor(ctl).is_err() {
                check_control(ctl)?;
                return Ok(BasisRepairOutcome::Failed);
            }
            repairs += 1;
        }
    }

    /// Pivot remaining fixed equality logical slacks out of the starting basis
    /// using stable max-volume pivots (`|r_j| >= 0.1 * rmax_nonfixed` maximizing
    /// `|r_j| * weight[j]`), and postprocess any linearly dependent equality rows
    /// (`rmax_nonfixed <= DEPENDENCY_TOL`) (`ipx/basis.cc:819-956`, `starting_basis.cc:86-125`).
    ///
    /// Returns the number of linearly dependent equality rows detected.
    fn pivot_fixed_variables_out(&mut self, ctl: &Control<'_>) -> Result<usize, String> {
        let (m, n) = (self.base.len(), self.matrix.num_col);
        self.dependent_eq_rows.fill(false);
        let mut remaining: Vec<usize> = Vec::new();
        for &jb in &self.base {
            if jb >= n && self.bounds[jb].is_fixed() {
                remaining.push(jb);
            }
        }
        if remaining.is_empty() {
            return Ok(0);
        }
        let mut basic_pos = vec![-1i32; n + m];
        for (p, &j) in self.base.iter().enumerate() {
            basic_pos[j] = p as i32;
        }
        let refresh_basic_pos = |base: &[usize], pos: &mut [i32]| {
            pos.fill(-1);
            for (p, &j) in base.iter().enumerate() {
                pos[j] = p as i32;
            }
        };
        let max_stability_pivots = remaining.len().saturating_mul(4).max(64);
        let mut stability_pivots = 0usize;
        let mut dependent_rows: Vec<(usize, usize)> = Vec::new();
        let mut pivoted_out = 0usize;
        let mut last_retried: Option<(usize, usize)> = None;
        const MAX_EXCHANGE_RETRIES: usize = 5;

        while let Some(jb) = remaining.pop() {
            check_control(ctl)?;
            let pos = basic_pos[jb];
            if pos < 0 {
                continue;
            }
            let p = pos as usize;
            if self.base[p] != jb || jb < n || !self.bounds[jb].is_fixed() {
                continue;
            }
            self.tableau_row(p);
            let mut rmax = 0.0_f64;
            let mut best_all: Option<(usize, usize)> = None;
            let mut rmax_nonfixed = 0.0_f64;
            for &slot in &self.row.index[..self.row.count] {
                let j = self.nonbase[slot];
                // Ignore fixed structural columns (`colweights[j] == 0.0` in IPX).
                if j < n && self.bounds[j].is_fixed() {
                    continue;
                }
                let r = self.row.array[slot].abs();
                if r > rmax || (r == rmax && best_all.is_some_and(|(o, _)| j < o)) {
                    rmax = r;
                    best_all = Some((j, slot));
                }
                if !self.bounds[j].is_fixed() && r > rmax_nonfixed {
                    rmax_nonfixed = r;
                }
            }
            if rmax > 4.0
                && rmax_nonfixed < 1.0
                && stability_pivots < max_stability_pivots
                && let Some((jmax, slot_max)) = best_all
                && jmax >= n
                && self.bounds[jmax].is_fixed()
            {
                match self.exchange_if_stable(p, slot_max, ctl)? {
                    ExchangeOutcome::Exchanged { repaired } => {
                        if repaired > 0 {
                            refresh_basic_pos(&self.base, &mut basic_pos);
                        } else {
                            basic_pos[jmax] = p as i32;
                            basic_pos[jb] = -1;
                        }
                        remaining.push(jmax);
                        stability_pivots += 1;
                        last_retried = None;
                    }
                    ExchangeOutcome::RefactoredRetry { repaired } => {
                        if repaired > 0 {
                            refresh_basic_pos(&self.base, &mut basic_pos);
                        }
                        let count = match last_retried {
                            Some((prev, c)) if prev == jb => c + 1,
                            _ => 1,
                        };
                        last_retried = Some((jb, count));
                        if count < MAX_EXCHANGE_RETRIES {
                            remaining.push(jb);
                        }
                    }
                    ExchangeOutcome::TooIllConditioned => {
                        last_retried = None;
                    }
                }
                continue;
            }
            if rmax_nonfixed <= DEPENDENCY_TOL {
                let row_idx = jb - n;
                self.dependent_eq_rows[row_idx] = true;
                dependent_rows.push((p, row_idx));
                last_retried = None;
                continue;
            }
            // Choose a numerically stable non-fixed entering column maximizing
            // basis volume (`|r_j| >= 0.1 * rmax_nonfixed`, maximizing `|r_j| * weight[j]`).
            let cutoff = 0.1 * rmax_nonfixed;
            let mut best_enter: Option<(usize, usize, bool, f64, f64)> = None;
            for &slot in &self.row.index[..self.row.count] {
                let j = self.nonbase[slot];
                if self.bounds[j].is_fixed() {
                    continue;
                }
                let r = self.row.array[slot].abs();
                if r < cutoff {
                    continue;
                }
                let free = self.is_free(j);
                let scaled = r * self.weight[j];
                let better = match best_enter {
                    None => true,
                    Some((bj, _, bfree, bscaled, br)) => free
                        .cmp(&bfree)
                        .then_with(|| scaled.total_cmp(&bscaled))
                        .then_with(|| r.total_cmp(&br))
                        .then_with(|| bj.cmp(&j))
                        .is_gt(),
                };
                if better {
                    best_enter = Some((j, slot, free, scaled, r));
                }
            }
            let Some((j_enter, slot_enter, _, _, _)) = best_enter else {
                continue;
            };
            match self.exchange_if_stable(p, slot_enter, ctl)? {
                ExchangeOutcome::Exchanged { repaired } => {
                    if repaired > 0 {
                        refresh_basic_pos(&self.base, &mut basic_pos);
                    } else {
                        basic_pos[j_enter] = p as i32;
                        basic_pos[jb] = -1;
                    }
                    pivoted_out += 1;
                    last_retried = None;
                }
                ExchangeOutcome::RefactoredRetry { repaired } => {
                    if repaired > 0 {
                        refresh_basic_pos(&self.base, &mut basic_pos);
                    }
                    let count = match last_retried {
                        Some((prev, c)) if prev == jb => c + 1,
                        _ => 1,
                    };
                    last_retried = Some((jb, count));
                    if count < MAX_EXCHANGE_RETRIES {
                        remaining.push(jb);
                    }
                }
                ExchangeOutcome::TooIllConditioned => {
                    last_retried = None;
                }
            }
        }
        if !dependent_rows.is_empty() {
            self.postprocess_dependent_equalities(&dependent_rows);
        }
        if xo_profile() && (pivoted_out > 0 || !dependent_rows.is_empty() || stability_pivots > 0) {
            eprintln!(
                "crossover pivot_fixed: pivoted_out={pivoted_out}, dependent_eq={}, stability_pivots={stability_pivots}",
                dependent_rows.len()
            );
        }
        Ok(dependent_rows.len())
    }

    /// Zero the dual multipliers `y_i` of linearly dependent basic equality rows
    /// via `B^T dy = d` (`d_p = -y_i`) without altering `A^T y + z = c`
    /// (`ipx/starting_basis.cc:86-125`), and clear `z[n + i] = 0` so neither
    /// `dual_push` nor `primal_push` stalls on redundant equalities.
    fn postprocess_dependent_equalities(&mut self, dependent_rows: &[(usize, usize)]) {
        let (m, n) = (self.base.len(), self.matrix.num_col);
        let active: Vec<(usize, usize)> = dependent_rows
            .iter()
            .copied()
            .filter(|&(p, i)| p < m && self.base[p] == n + i && self.dependent_eq_rows[i])
            .collect();
        if active.is_empty() {
            return;
        }
        self.direction.clear();
        for &(p, i) in &active {
            let yi = self.y[i];
            if yi != 0.0 {
                self.direction.index[self.direction.count] = p;
                self.direction.count += 1;
                self.direction.array[p] = -yi;
            }
        }
        if self.direction.count > 0 {
            self.factor.btran(&mut self.direction, 1.0);
            let dy = &self.direction.array[..m];
            if dy.iter().all(|v| v.is_finite()) {
                let updated_z: Option<Vec<f64>> =
                    if self.threads > 1 && self.nonbase.len() >= PARALLEL_SCAN_MIN {
                        let (matrix, z, bounds, x) = (&self.matrix, &self.z, &self.bounds, &self.x);
                        self.nonbase
                            .par_iter()
                            .map(|&k| {
                                let z_old = z[k];
                                let mut v = shifted_price_from(matrix, k, z_old, dy);
                                if !v.is_finite() {
                                    return None;
                                }
                                let b = bounds[k];
                                if !b.is_fixed() {
                                    if x[k] != b.ub && z_old >= 0.0 && v < 0.0 {
                                        v = 0.0;
                                    }
                                    if x[k] != b.lb && z_old <= 0.0 && v > 0.0 {
                                        v = 0.0;
                                    }
                                }
                                Some(v)
                            })
                            .collect()
                    } else {
                        let mut out = Vec::with_capacity(self.nonbase.len());
                        let mut ok = true;
                        for &k in &self.nonbase {
                            let z_old = self.z[k];
                            let mut v = shifted_price_from(&self.matrix, k, z_old, dy);
                            if !v.is_finite() {
                                ok = false;
                                break;
                            }
                            let b = self.bounds[k];
                            if !b.is_fixed() {
                                if self.x[k] != b.ub && z_old >= 0.0 && v < 0.0 {
                                    v = 0.0;
                                }
                                if self.x[k] != b.lb && z_old <= 0.0 && v > 0.0 {
                                    v = 0.0;
                                }
                            }
                            out.push(v);
                        }
                        ok.then_some(out)
                    };
                if let Some(updated_z) = updated_z {
                    for r in 0..m {
                        self.y[r] += self.direction.array[r];
                    }
                    for (&k, v) in self.nonbase.iter().zip(updated_z) {
                        self.z[k] = v;
                    }
                }
            }
        }
        for &(_, i) in &active {
            self.y[i] = 0.0;
            self.z[n + i] = 0.0;
        }
    }

    /// Classify a basic logical row by how desirable it is to displace:
    /// 0 = equality row (must leave basis),
    /// 1 = priced inequality logical (should leave basis to avoid dual push),
    /// 2 = unpriced at-bound logical (leaving creates no superbasic),
    /// 3 = unpriced interior slack (not protected by `keep_logical`),
    /// 4 = competitive interior slack (`keep_logical`, only for free columns).
    #[inline]
    fn logical_row_tier(&self, row: usize, keep_logical: &[bool]) -> u8 {
        let lid = self.matrix.num_col + row;
        if self.bounds[lid].is_fixed() {
            0
        } else if self.z[lid] != 0.0 {
            1
        } else if self.at_bound(lid) {
            2
        } else if !keep_logical[row] {
            3
        } else {
            4
        }
    }

    /// A complementary drop can snap an interior seed to its bound. Its barrier
    /// weight still ranks it against the logical column it would displace.
    /// A priced bound-snapped column (`z[j] != 0`) should never replace an
    /// unpriced inequality logical, as that would needlessly create a priced basic.
    fn crash_eligible_in_row(&self, j: usize, row: usize) -> bool {
        if self.is_free(j) || !self.at_bound(j) {
            return true;
        }
        let lid = self.matrix.num_col + row;
        if self.z[j] != 0.0 && !self.bounds[lid].is_fixed() && self.z[lid] == 0.0 {
            return false;
        }
        self.weight[j] > self.weight[lid]
    }

    #[allow(clippy::too_many_arguments)]
    fn select_crash_column(
        &mut self,
        j: usize,
        row_degree: &[usize],
        row_abs_max: &[f64],
        keep_logical: &[bool],
        covered: &mut [bool],
        triangular: bool,
        max_row_tier: u8,
        min_rel_pivot: f64,
        require_dominant: bool,
    ) -> bool {
        let range = self.matrix.a_start[j]..self.matrix.a_start[j + 1];
        let scale = self.matrix.a_value[range.clone()]
            .iter()
            .fold(0.0_f64, |v, a| v.max(a.abs()));
        let effective_max_tier = if self.z[j] != 0.0 && self.at_bound(j) {
            max_row_tier.min(1)
        } else if self.is_free(j) {
            max_row_tier
        } else {
            max_row_tier.min(3)
        };
        let abs_floor = (PIVOT_ZERO_TOL * scale.max(1.)).max(min_rel_pivot * scale);
        let strong_floor = 0.1 * scale;
        let col_dom_floor = 0.5 * scale;
        let pivot = range
            .clone()
            .filter(|&k| {
                let (p, a) = (
                    self.matrix.a_index[k] as usize,
                    self.matrix.a_value[k].abs(),
                );
                self.base[p] == self.matrix.num_col + p
                    && self.logical_row_tier(p, keep_logical) <= effective_max_tier
                    && self.crash_eligible_in_row(j, p)
                    && a > abs_floor
                    && (!triangular || (!covered[p] && a >= col_dom_floor))
                    && (!require_dominant || (a >= col_dom_floor && a >= 0.5 * row_abs_max[p]))
            })
            .min_by_key(|&k| {
                let (p, a) = (
                    self.matrix.a_index[k] as usize,
                    self.matrix.a_value[k].abs(),
                );
                let not_col_dom = a < col_dom_floor;
                let not_row_dom = a < 0.5 * row_abs_max[p];
                let weak = a < strong_floor;
                (
                    not_col_dom,
                    not_row_dom,
                    weak,
                    self.logical_row_tier(p, keep_logical),
                    row_degree[p],
                    p,
                )
            })
            .map(|k| self.matrix.a_index[k] as usize);
        let Some(p) = pivot else { return false };
        self.exchange(p, self.inverse[j] as usize);
        for k in range {
            covered[self.matrix.a_index[k] as usize] = true;
        }
        true
    }

    /// Extend the structural matching through already occupied rows. A direct
    /// match can miss an independent column whose only neighbor was selected
    /// for an earlier column with another eligible row. LU checks numeric rank.
    fn augment_crash_matching(
        &mut self,
        unmatched: &[usize],
        keep_logical: &[bool],
        max_row_tier: u8,
        min_rel_pivot: f64,
        edge_visits: &mut usize,
        ctl: &Control<'_>,
    ) -> Result<usize, String> {
        let (n, m) = (self.matrix.num_col, self.base.len());
        let (mut visited, mut parent, mut queue, mut added) =
            (vec![usize::MAX; m], vec![m; m], Vec::new(), 0);
        // Deterministic work bound so augmenting-path BFS stays O(nnz) on huge
        // 100k-1.4M variable LPs instead of going quadratic across deep matches.
        let max_edge_visits = self.matrix.a_value.len().saturating_mul(16).max(2_000_000);
        for (root_idx, &root) in unmatched.iter().enumerate() {
            if (root_idx & 255) == 0 {
                check_control(ctl)?;
            }
            if *edge_visits >= max_edge_visits {
                break;
            }
            if self.inverse[root] < 0 {
                continue;
            }
            queue.clear();
            // The sentinel denotes the incoming column before the first row.
            queue.push(m);
            let (mut next, mut matched) = (0, false);
            while next < queue.len() && !matched {
                if next.is_multiple_of(256) {
                    check_control(ctl)?;
                }
                let from = queue[next];
                next += 1;
                let j = if from == m { root } else { self.base[from] };
                let entries = self.matrix.a_start[j]..self.matrix.a_start[j + 1];
                *edge_visits = edge_visits.saturating_add(entries.len());
                let scale = self.matrix.a_value[entries.clone()]
                    .iter()
                    .fold(1.0_f64, |v, a| v.max(a.abs()));
                let col_max = self.matrix.a_value[entries.clone()]
                    .iter()
                    .fold(0.0_f64, |v, a| v.max(a.abs()));
                let edge_floor = (scale * PIVOT_ZERO_TOL).max(col_max * min_rel_pivot);
                let j_max_tier = if self.z[j] != 0.0 && self.at_bound(j) {
                    max_row_tier.min(1)
                } else if self.is_free(j) {
                    max_row_tier
                } else {
                    max_row_tier.min(3)
                };
                for k in entries {
                    let r = self.matrix.a_index[k] as usize;
                    if visited[r] == root
                        || visited[r] == n
                        || self.matrix.a_value[k].abs() <= edge_floor
                    {
                        continue;
                    }
                    if self.base[r] < n {
                        (visited[r], parent[r]) = (root, from);
                        queue.push(r);
                    } else if self.base[r] == n + r
                        && self.logical_row_tier(r, keep_logical) <= j_max_tier
                        && self.crash_eligible_in_row(j, r)
                    {
                        // The only change in membership is root for this
                        // logical; rotate basic IDs back along the path.
                        self.exchange(r, self.inverse[root] as usize);
                        let (mut dest, mut prev) = (r, from);
                        while prev != m {
                            self.base.swap(dest, prev);
                            (dest, prev) = (prev, parent[prev]);
                        }
                        matched = true;
                        added += 1;
                        break;
                    }
                }
            }
            // For interior roots all admissible unused logicals were eligible.
            // Future augmentations cannot open an exit from this closed set.
            if !matched && (self.is_free(root) || !self.at_bound(root)) {
                for &r in &queue[1..] {
                    visited[r] = n;
                }
            }
        }
        Ok(added)
    }

    /// Move mass between two interior columns with identical coefficients in
    /// the priced and fixed rows. The only other variables that move are
    /// unpriced logicals. Their original bounds give the step interval.
    fn push_pair(&mut self, j: usize, k: usize) -> usize {
        let (bj, bk) = (self.bounds[j], self.bounds[k]);
        let forward = (bj.ub - self.x[j]).min(self.x[k] - bk.lb);
        let backward = (self.x[j] - bj.lb).min(bk.ub - self.x[k]);
        let (mut pos, mut neg) = (forward, backward);
        self.matrix.collect_col(k, &mut self.raw);
        for a in self.matrix.a_start[j]..self.matrix.a_start[j + 1] {
            let r = self.matrix.a_index[a] as usize;
            // The canonical CSC has no duplicates or explicit zeros.
            if self.raw.array[r] == 0. {
                self.raw.index[self.raw.count] = r;
                self.raw.count += 1;
            }
            self.raw.array[r] -= self.matrix.a_value[a];
        }
        let support = &self.raw.index[..self.raw.count];
        for &r in support {
            let rate = self.raw.array[r];
            if rate == 0. {
                continue;
            }
            if !rate.is_finite() {
                return 0;
            }
            let id = self.matrix.num_col + r;
            let b = self.bounds[id];
            let (lo, hi) = ((b.lb - self.x[id]) / rate, (b.ub - self.x[id]) / rate);
            (pos, neg) = (pos.min(lo.max(hi)), neg.min(-lo.min(hi)));
            if pos <= 0.0 && neg <= 0.0 {
                return 0;
            }
        }
        // Prefer a step that eliminates a structural superbasic. For a
        // partial step concentrate the two values instead of averaging them.
        let step = if pos == forward && pos > 0. && pos.is_finite() {
            pos
        } else if neg == backward && neg > 0. && neg.is_finite() {
            -neg
        } else if self.x[j] > self.x[k] {
            pos
        } else {
            -neg
        };
        if step == 0.
            || !step.is_finite()
            || !(self.x[j] + step).is_finite()
            || !(self.x[k] - step).is_finite()
            || support
                .iter()
                .any(|&r| !(self.x[self.matrix.num_col + r] + step * self.raw.array[r]).is_finite())
        {
            return 0;
        }
        for &r in support {
            let id = self.matrix.num_col + r;
            let b = self.bounds[id];
            self.x[id] = (self.x[id] + step * self.raw.array[r]).clamp(b.lb, b.ub);
        }
        for (id, delta) in [(j, step), (k, -step)] {
            let b = self.bounds[id];
            let bound = if delta > 0. { b.ub } else { b.lb };
            self.x[id] = if delta == bound - self.x[id] {
                bound
            } else {
                (self.x[id] + delta).clamp(b.lb, b.ub)
            };
        }
        usize::from(self.at_bound(j)) + usize::from(self.at_bound(k))
    }

    fn push_parallel_columns(&mut self, ctl: &Control<'_>) -> Result<usize, String> {
        let (n, m) = (self.matrix.num_col, self.base.len());
        if (0..n)
            .filter(|&j| !self.at_bound(j))
            .nth(LARGE_BASIS_ROWS - 1)
            .is_none()
        {
            return Ok(0);
        }
        check_control(ctl)?;
        // Only priced or fixed rows must cancel exactly; the ratio test can move
        // an unpriced logical away from a bound. Precompute the row mask once and
        // hash-sort columns flat to avoid per-column Vec/BTreeMap churn on 1M+ LPs.
        let row_active: Vec<bool> = (0..m)
            .map(|r| {
                let id = n + r;
                self.z[id] != 0. || self.bounds[id].is_fixed()
            })
            .collect();
        let mut keyed: Vec<(u64, u32, usize)> = if self.threads > 1 && n >= PARALLEL_SCAN_MIN {
            let (a_start, a_index, a_value) = (
                &self.matrix.a_start,
                &self.matrix.a_index,
                &self.matrix.a_value,
            );
            let (x, bounds) = (&self.x, &self.bounds);
            (0..n)
                .into_par_iter()
                .filter_map(|j| {
                    let b = bounds[j];
                    let free = !b.lb.is_finite() && !b.ub.is_finite();
                    if free || x[j] == b.lb || x[j] == b.ub {
                        return None;
                    }
                    let (h, cnt) = col_active_sig_hash(a_start, a_index, a_value, &row_active, j);
                    Some((h, cnt, j))
                })
                .collect()
        } else {
            let mut out = Vec::new();
            for j in 0..n {
                if (j & 1023) == 0 {
                    check_control(ctl)?;
                }
                if self.at_bound(j) || self.is_free(j) {
                    continue;
                }
                let (h, cnt) = col_active_sig_hash(
                    &self.matrix.a_start,
                    &self.matrix.a_index,
                    &self.matrix.a_value,
                    &row_active,
                    j,
                );
                out.push((h, cnt, j));
            }
            out
        };
        check_control(ctl)?;
        if keyed.len() < 2 {
            return Ok(0);
        }
        if self.threads > 1 && keyed.len() >= PARALLEL_SCAN_MIN {
            keyed.par_sort_unstable();
        } else {
            keyed.sort_unstable();
        }
        // Build exact groups only for non-singleton `(hash, active_count)` runs.
        let mut groups: Vec<Vec<usize>> = Vec::new();
        let mut run_start = 0usize;
        while run_start < keyed.len() {
            let (h, cnt, _) = keyed[run_start];
            let mut run_end = run_start + 1;
            while run_end < keyed.len() && keyed[run_end].0 == h && keyed[run_end].1 == cnt {
                run_end += 1;
            }
            if run_end - run_start >= 2 {
                let first_group_idx = groups.len();
                for &(_, _, j) in &keyed[run_start..run_end] {
                    if let Some(g) = groups[first_group_idx..].iter_mut().find(|g| {
                        col_active_sig_eq(
                            &self.matrix.a_start,
                            &self.matrix.a_index,
                            &self.matrix.a_value,
                            &row_active,
                            g[0],
                            j,
                        )
                    }) {
                        g.push(j);
                    } else {
                        groups.push(vec![j]);
                    }
                }
                groups.retain(|g| g.len() >= 2);
            }
            run_start = run_end;
        }
        if groups.is_empty() {
            return Ok(0);
        }
        let (mut random, mut total) = (77u64, 0);
        // Bound the cost on a wide face with many mutually blocked partners.
        const MAX_SWEEPS: usize = 12;
        const PARTNERS: usize = 32;
        const MAX_STALE_PARTNERS: usize = 6;
        let max_pair_ops = self.matrix.a_value.len().saturating_mul(16).max(2_000_000);
        let mut pair_ops = 0usize;
        for sweep in 0..MAX_SWEEPS {
            if pair_ops >= max_pair_ops {
                break;
            }
            let mut closed = 0;
            let mut sweep_pairs = 0usize;
            for group in &mut groups {
                if pair_ops >= max_pair_ops {
                    break;
                }
                check_control(ctl)?;
                group.retain(|&j| !self.at_bound(j));
                if group.len() < 2 {
                    continue;
                }
                // Vary the partner order deterministically so rows that
                // limited an earlier pair need not block the next pass.
                for i in 1..group.len() {
                    random ^= random << 13;
                    random ^= random >> 7;
                    random ^= random << 17;
                    group.swap(i, random as usize % (i + 1));
                }
                for (i, &j) in group.iter().enumerate() {
                    if (i & 255) == 0 {
                        check_control(ctl)?;
                    }
                    if pair_ops >= max_pair_ops {
                        break;
                    }
                    if self.at_bound(j) {
                        continue;
                    }
                    let j_len = self.matrix.a_start[j + 1] - self.matrix.a_start[j];
                    let mut stale = 0usize;
                    for &k in group.iter().skip(i + 1).take(PARTNERS) {
                        if self.at_bound(j) || pair_ops >= max_pair_ops {
                            break;
                        }
                        if !self.at_bound(k) {
                            let k_len = self.matrix.a_start[k + 1] - self.matrix.a_start[k];
                            pair_ops = pair_ops.saturating_add(j_len + k_len + 1);
                            sweep_pairs += 1;
                            let hit = self.push_pair(j, k);
                            closed += hit;
                            if hit == 0 {
                                stale += 1;
                                if stale >= MAX_STALE_PARTNERS {
                                    break;
                                }
                            } else {
                                stale = 0;
                            }
                        }
                    }
                }
            }
            groups.retain(|g| g.len() >= 2);
            total += closed;
            if groups.is_empty()
                || closed <= n / 4096
                || (sweep > 0 && closed.saturating_mul(64) < sweep_pairs)
            {
                break;
            }
        }
        if total >= LARGE_BASIS_ROWS {
            // A previously interior variable that reached a bound no longer
            // needs the barrier's preference for an interior basic column.
            for j in 0..self.x.len() {
                if self.at_bound(j) && self.z[j] == 0. {
                    self.weight[j] = 0.;
                }
            }
        }
        Ok(total)
    }

    /// The paired pushes preserve the seed residuals. Fix their endpoints
    /// and the priced logicals, then find a feasible point on
    /// that face. Its auxiliary objective is constant. Only the subsequent
    /// full-model crossover and original-cost certificate can accept a result.
    fn solve_restricted_face(&mut self, lp: &LpModel, tol: &Tolerances, ctl: &Control<'_>) -> bool {
        use zlp_simplex::presolve::{PresolveStatus, presolve_with_deadline};
        let (n, m) = (lp.num_col, lp.num_row);
        let workspace = self
            .x
            .len()
            .saturating_mul(1024 + 240)
            .saturating_add(lp.a_value.len().saturating_mul(128 + 64));
        if workspace > ctl.max_bytes
            || ctl.is_stopped()
            || !lp
                .a_index
                .iter()
                .copied()
                .eq(self.matrix.a_index.iter().map(|&r| r as usize))
        {
            return false;
        }
        let now = xo_profile().then(Instant::now);
        let mut face = lp.clone();
        face.col_is_int.resize(n, false);
        face.obj_offset = 0.;
        face.col_cost.fill(0.);
        for j in 0..n {
            if self.at_bound(j) {
                (face.col_lb[j], face.col_ub[j]) = (self.x[j], self.x[j]);
            }
        }
        for r in 0..m {
            let j = n + r;
            if self.z[j] != 0. && self.at_bound(j) {
                (face.row_lb[r], face.row_ub[r]) = (-self.x[j], -self.x[j]);
            }
        }
        let Some(pre) = presolve_with_deadline(&face, ctl.deadline) else {
            return false;
        };
        drop(face);
        let reduced = &pre.reduced_model;
        if let Some(start) = now {
            eprintln!(
                "crossover restricted face: rows={} cols={} nnz={} presolve={:.3}s",
                reduced.num_row,
                reduced.num_col,
                reduced.a_value.len(),
                start.elapsed().as_secs_f64()
            );
        }
        let mut point = match pre.status {
            PresolveStatus::EmptyOptimal => pre.postsolve.recover_primal(&[]),
            PresolveStatus::Reduced if reduced.a_value.len() < lp.a_value.len() / 2 => {
                let face_max_iter = reduced
                    .num_row
                    .saturating_add(reduced.num_col)
                    .saturating_mul(2)
                    .clamp(FACE_MAX_ITER_MIN, FACE_MAX_ITER_MAX);
                let opts = DualSimplexOptions {
                    max_iter: face_max_iter,
                    deadline: ctl.deadline,
                    ..Default::default()
                };
                let (sol, _) = super::solve_simplex_with_dual(reduced, &opts, ctl);
                if xo_profile() {
                    eprintln!(
                        "crossover restricted simplex: status={:?}, pivots={}, iterations={}, refactors={}, factor={:.3}s, elapsed={:.3}s",
                        sol.status,
                        sol.profile.basis_pivots,
                        sol.iterations,
                        sol.profile.refactor_count,
                        sol.profile.factor_secs,
                        sol.profile.total_secs
                    );
                }
                if sol.status != LpStatus::Optimal {
                    return false;
                }
                pre.postsolve.recover_primal(&sol.col_value)
            }
            _ => return false,
        };
        point.extend(
            super::form::original_activities(lp, &point)
                .into_iter()
                .map(|a| -a),
        );
        // Postsolve may split duplicate columns or reconstruct a bound with
        // roundoff. Validate first so a failed face solve leaves the seed intact.
        for (j, &v) in point.iter().enumerate() {
            let b = self.bounds[j];
            if !v.is_finite()
                || b.lb - v > tol.primal_tol
                || v - b.ub > tol.primal_tol
                || (self.z[j] != 0. && (self.x[j] - v).abs() > tol.primal_tol)
            {
                return false;
            }
        }
        for (j, v) in point.into_iter().enumerate() {
            let bound = self.nearest_bound(j);
            let dist = (v - bound).abs();
            (self.x[j], self.weight[j]) = if dist <= tol.primal_tol {
                (bound, 0.)
            } else {
                (v, dist)
            };
        }
        true
    }

    fn crash(&mut self, ctl: &Control<'_>) -> Result<(), String> {
        let n = self.matrix.num_col;
        let mut candidates: Vec<_> = if self.threads > 1 && n >= PARALLEL_SCAN_MIN {
            let (a_start, a_index) = (&self.matrix.a_start, &self.matrix.a_index);
            let (bounds, x, weight) = (&self.bounds, &self.x, &self.weight);
            (0..n)
                .into_par_iter()
                .filter(|&j| {
                    let b = bounds[j];
                    if b.is_fixed() {
                        return false;
                    }
                    let free = !b.lb.is_finite() && !b.ub.is_finite();
                    let at_bnd = x[j] == b.lb || x[j] == b.ub || (free && x[j] == 0.0);
                    let wj = weight[j];
                    a_index[a_start[j]..a_start[j + 1]]
                        .iter()
                        .any(|&r| free || !at_bnd || wj > weight[n + r as usize])
                })
                .collect()
        } else {
            (0..n)
                .filter(|&j| {
                    !self.bounds[j].is_fixed()
                        && self.matrix.a_index[self.matrix.a_start[j]..self.matrix.a_start[j + 1]]
                            .iter()
                            .any(|&r| self.crash_eligible_in_row(j, r as usize))
                })
                .collect()
        };
        if candidates.is_empty() {
            return check_control(ctl);
        }
        let (mut row_degree, mut row_max, mut row_abs_max) = (
            vec![0usize; self.base.len()],
            vec![0.0_f64; self.base.len()],
            vec![0.0_f64; self.base.len()],
        );
        for (idx, &j) in candidates.iter().enumerate() {
            if (idx & 1023) == 0 {
                check_control(ctl)?;
            }
            for k in self.matrix.a_start[j]..self.matrix.a_start[j + 1] {
                let r = self.matrix.a_index[k] as usize;
                let a = self.matrix.a_value[k].abs();
                row_degree[r] += 1;
                row_abs_max[r] = row_abs_max[r].max(a);
                row_max[r] = row_max[r].max(self.weight[j] * a);
            }
        }
        // IPX gives a singleton priority when its weighted entry is within
        // a factor of two of the strongest eligible coefficient in its row.
        let mut singleton = vec![false; n];
        for &j in &candidates {
            let k = self.matrix.a_start[j];
            if self.matrix.a_start[j + 1] == k + 1 {
                let w = self.weight[j] * self.matrix.a_value[k].abs();
                singleton[j] = w > 0.0 && w >= 0.5 * row_max[self.matrix.a_index[k] as usize];
            }
        }
        // Logical columns are singletons too. On large matched bases, keep a
        // competitive slack in its row instead of turning it into a superbasic.
        let keep_logical: Vec<_> = row_max
            .iter()
            .enumerate()
            .map(|(r, &largest)| {
                let j = n + r;
                self.base.len().max(candidates.len()) >= LARGE_BASIS_ROWS
                    && !self.bounds[j].is_fixed()
                    && !self.at_bound(j)
                    && self.weight[j] > 0.
                    && self.weight[j] >= 0.5 * largest
            })
            .collect();
        let cmp_candidate = |&a: &usize, &b: &usize| {
            let free_a = self.is_free(a);
            let free_b = self.is_free(b);
            let priced_a = self.z[a] != 0.0;
            let priced_b = self.z[b] != 0.0;
            free_b
                .cmp(&free_a)
                .then_with(|| priced_a.cmp(&priced_b))
                .then_with(|| singleton[b].cmp(&singleton[a]))
                .then_with(|| self.weight[b].total_cmp(&self.weight[a]))
                .then_with(|| {
                    (self.matrix.a_start[a + 1] - self.matrix.a_start[a])
                        .cmp(&(self.matrix.a_start[b + 1] - self.matrix.a_start[b]))
                })
                .then(a.cmp(&b))
        };
        if self.threads > 1 && candidates.len() >= PARALLEL_SCAN_MIN {
            candidates.par_sort_unstable_by(cmp_candidate);
        } else {
            candidates.sort_unstable_by(cmp_candidate);
        }
        // Finish free columns, including those requiring numerical elimination,
        // before bounded columns can occupy any of their independent rows.
        let free = candidates.partition_point(|&j| self.is_free(j));
        let (mut covered, mut structural) = (vec![false; self.base.len()], 0);
        let large_crash = self.base.len().max(candidates.len()) >= LARGE_BASIS_ROWS;
        let groups = [&candidates[..free], &candidates[free..]];
        let mut pending_factor = false;
        let mut pending_matched = false;
        let mut saved_tri: Option<(Vec<usize>, Vec<usize>)> = None;
        for (group_idx, group) in groups.into_iter().enumerate() {
            if group.is_empty() || structural == self.base.len() {
                continue;
            }
            let large_match = self.base.len().max(group.len()) >= LARGE_BASIS_ROWS;
            let (mut deferred, mut added) = (Vec::new(), false);
            // Prioritize equality rows (tier 0) and priced inequality rows (tier 1)
            // before unpriced at-bound (tier 2) and interior slack rows (tier 3/4),
            // preferring well-scaled pivots so diagonally dominant equations absorb
            // structural columns without displacing inactive slacks or picking tiny
            // off-scale inequality entries.
            for (idx, &j) in group.iter().enumerate() {
                if (idx & 1023) == 0 {
                    check_control(ctl)?;
                }
                if structural == self.base.len() {
                    break;
                }
                // An untouched pivot row extends the triangular block without fill.
                if self.select_crash_column(
                    j,
                    &row_degree,
                    &row_abs_max,
                    &keep_logical,
                    &mut covered,
                    true,
                    1,
                    0.0,
                    large_match,
                ) {
                    structural += 1;
                    added = true;
                } else {
                    deferred.push(j);
                }
            }
            if !large_match && structural < self.base.len() && !deferred.is_empty() {
                let mut still_deferred = Vec::new();
                for (idx, j) in deferred.into_iter().enumerate() {
                    if (idx & 1023) == 0 {
                        check_control(ctl)?;
                    }
                    if structural == self.base.len() {
                        break;
                    }
                    if self.select_crash_column(
                        j,
                        &row_degree,
                        &row_abs_max,
                        &keep_logical,
                        &mut covered,
                        true,
                        4,
                        0.0,
                        false,
                    ) {
                        structural += 1;
                        added = true;
                    } else {
                        still_deferred.push(j);
                    }
                }
                deferred = still_deferred;
            }
            // For large bases, match the remainder against unused logical rows
            // tier-by-tier (equality -> priced inequality -> at-bound -> interior slack),
            // locking in row-and-column dominant pivots first so diagonally dominant
            // equations (e.g. PDE stencils / conservation rows) are not stolen by
            // weak off-diagonal boundary entries. Save the triangular selection so a
            // failed/timed-out speculative LU can hand simplex a cheaper basis.
            if large_match && structural < self.base.len() && !deferred.is_empty() {
                // If no dominant tier-0/1 rows were matched in the triangular pass,
                // build a general triangular block first so the fallback basis is non-trivial.
                if !added {
                    let mut still_deferred = Vec::new();
                    for (idx, j) in deferred.into_iter().enumerate() {
                        if (idx & 1023) == 0 {
                            check_control(ctl)?;
                        }
                        if structural == self.base.len() {
                            break;
                        }
                        if self.select_crash_column(
                            j,
                            &row_degree,
                            &row_abs_max,
                            &keep_logical,
                            &mut covered,
                            true,
                            4,
                            0.0,
                            false,
                        ) {
                            structural += 1;
                            added = true;
                        } else {
                            still_deferred.push(j);
                        }
                    }
                    deferred = still_deferred;
                }
                let (tri_base, tri_nonbase) = saved_tri
                    .take()
                    .unwrap_or_else(|| (self.base.clone(), self.nonbase.clone()));
                let mut matched = pending_matched;
                let mut remaining = deferred;
                let mut aug_edge_visits = 0usize;
                // Pass schedule: (max_tier, min_rel_pivot, require_dominant).
                // 1. Row-and-column dominant pivots on equality (0) then priced inequality (1).
                // 2. General strong pivots (+ augmenting BFS) on equality (0), priced inequality (1),
                //    weak fallback on active/equality rows (1, 0.0), then at-bound (2) & slacks (4).
                for (max_tier, min_rel, req_dom) in [
                    (0u8, 0.05_f64, true),
                    (1u8, 0.05, true),
                    (0u8, 0.05, false),
                    (1u8, 0.05, false),
                    (1u8, 0.0, false),
                    (2u8, 0.05, false),
                    (4u8, 0.0, false),
                ] {
                    if structural == self.base.len() || remaining.is_empty() {
                        break;
                    }
                    let has_unused_in_tier = (0..self.base.len()).any(|r| {
                        self.base[r] == n + r && self.logical_row_tier(r, &keep_logical) <= max_tier
                    });
                    if !has_unused_in_tier {
                        continue;
                    }
                    if max_tier > 1 {
                        let mut next_rem = Vec::new();
                        for (idx, j) in remaining.into_iter().enumerate() {
                            if (idx & 1023) == 0 {
                                check_control(ctl).inspect_err(|_| {
                                    self.restore_partition(&tri_base, &tri_nonbase)
                                })?;
                            }
                            if structural == self.base.len() {
                                break;
                            }
                            if self.select_crash_column(
                                j,
                                &row_degree,
                                &row_abs_max,
                                &keep_logical,
                                &mut covered,
                                true,
                                max_tier,
                                min_rel,
                                false,
                            ) {
                                structural += 1;
                                matched = true;
                            } else {
                                next_rem.push(j);
                            }
                        }
                        remaining = next_rem;
                    }
                    if structural == self.base.len() || remaining.is_empty() {
                        break;
                    }
                    let (mut unmatched_aug, mut next_rem) = (Vec::new(), Vec::new());
                    for (idx, j) in remaining.into_iter().enumerate() {
                        if (idx & 1023) == 0 {
                            check_control(ctl)
                                .inspect_err(|_| self.restore_partition(&tri_base, &tri_nonbase))?;
                        }
                        if self.select_crash_column(
                            j,
                            &row_degree,
                            &row_abs_max,
                            &keep_logical,
                            &mut covered,
                            false,
                            max_tier,
                            min_rel,
                            req_dom,
                        ) {
                            structural += 1;
                            matched = true;
                            if structural == self.base.len() {
                                break;
                            }
                        } else {
                            if !req_dom && (self.is_free(j) || !self.at_bound(j)) {
                                unmatched_aug.push(j);
                            }
                            if max_tier < 4
                                && (req_dom || max_tier <= 1 || self.is_free(j) || self.z[j] == 0.0)
                            {
                                next_rem.push(j);
                            }
                        }
                    }
                    if !req_dom && structural < self.base.len() && !unmatched_aug.is_empty() {
                        let extra = self
                            .augment_crash_matching(
                                &unmatched_aug,
                                &keep_logical,
                                max_tier,
                                min_rel,
                                &mut aug_edge_visits,
                                ctl,
                            )
                            .inspect_err(|_| self.restore_partition(&tri_base, &tri_nonbase))?;
                        structural += extra;
                        matched |= extra != 0;
                        if extra != 0 && !next_rem.is_empty() {
                            next_rem.retain(|&j| self.inverse[j] >= 0);
                        }
                    }
                    remaining = next_rem;
                }
                // When both free and bounded groups are present on a large basis,
                // structural matching in group 1 does not read the LU factor; defer
                // the single speculative LU build until after group 1 finishes.
                if large_crash
                    && group_idx == 0
                    && structural < self.base.len()
                    && !groups[1].is_empty()
                {
                    if added || matched {
                        pending_factor = true;
                        pending_matched |= matched;
                        saved_tri = Some((tri_base, tri_nonbase));
                    }
                    continue;
                }
                if added || matched || pending_factor {
                    pending_factor = false;
                    pending_matched = false;
                    let (pre_p, pre_d, pre_y, pre_c) = if matched {
                        let pre_p = self
                            .x
                            .iter()
                            .enumerate()
                            .map(|(j, &v)| {
                                let b = self.bounds[j];
                                (b.lb - v).max(v - b.ub).max(0.0)
                            })
                            .fold(0.0_f64, f64::max);
                        let pre_d = if self.threads > 1 && self.x.len() >= PARALLEL_SCAN_MIN {
                            let (matrix, bounds, x, cost, y) =
                                (&self.matrix, &self.bounds, &self.x, &self.cost, &self.y);
                            (0..x.len())
                                .into_par_iter()
                                .map(|j| {
                                    let b = bounds[j];
                                    dual_violation_for(
                                        b.lb,
                                        b.ub,
                                        x[j],
                                        shifted_price_from(matrix, j, cost[j], y),
                                    )
                                })
                                .reduce(|| 0.0_f64, f64::max)
                        } else {
                            (0..self.x.len())
                                .map(|j| {
                                    self.dual_violation_at(
                                        j,
                                        self.shifted_price(j, self.cost[j], &self.y),
                                    )
                                })
                                .fold(0.0_f64, f64::max)
                        };
                        let pre_y = self.y.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
                        let pre_c = self.cost.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
                        (pre_p, pre_d, pre_y, pre_c)
                    } else {
                        (0.0, 0.0, 0.0, 0.0)
                    };
                    let matched_snap = matched.then(|| (self.base.clone(), self.nonbase.clone()));
                    let (primal_lim, y_lim) = (
                        1.0e4_f64.max(1.0e4 * pre_p),
                        1.0e4_f64.max(1.0e4 * pre_y.max(pre_c)),
                    );
                    let check_cond = |me: &mut Self| {
                        let base_z = me
                            .base
                            .iter()
                            .map(|&j| me.z[j].abs())
                            .fold(0.0_f64, f64::max);
                        let dual_lim = 1.0e4_f64.max(1.0e4 * pre_d.max(base_z));
                        let (pp, pd, py) = me.eval_crash_conditioning();
                        let ok = pp.is_finite()
                            && pp <= primal_lim
                            && pd.is_finite()
                            && pd <= dual_lim
                            && py.is_finite()
                            && py <= y_lim;
                        (ok, pp, pd, py)
                    };
                    self.matrix.rebuild_partition(&self.inverse);
                    let mut bad_matching = false;
                    // On large equilibrated/O(1)-scale speculative crash matchings,
                    // apply IPX-style strict crash pivot thresholds during the initial
                    // factorization so near-dependent matched columns are pruned to
                    // logicals immediately instead of causing dense Schur-complement
                    // fill-in and 1e16 condition blowups.
                    let well_scaled_crash = matched
                        && row_abs_max
                            .iter()
                            .copied()
                            .filter(|&v| v > 0.0)
                            .fold(f64::INFINITY, f64::min)
                            >= 1e-1;
                    let mut used_strict_crash = false;
                    let refactor_res = if well_scaled_crash {
                        used_strict_crash = true;
                        self.refactor_with_initial_thresholds(1e-2, 0.25, 2.5e-3, ctl)
                    } else {
                        self.refactor(ctl)
                    };
                    if let Err(err) = refactor_res {
                        if ctl.is_stopped() || !matched {
                            self.restore_partition(&tri_base, &tri_nonbase);
                            return Err(err);
                        }
                        bad_matching = true;
                    } else {
                        // Targeted Higham-Relton `InverseSearch` repair runs unconditionally
                        // after crash LU so zero-objective (`c = 0`) LPs with explosive
                        // `||B^-1||` are caught even when residual-only checks see `y = 0`.
                        match self.repair_basis_inverse(ctl)? {
                            BasisRepairOutcome::Clean { repairs } => {
                                if matched {
                                    // Verify the speculative structurally-matched basis is
                                    // numerically well-conditioned in BOTH primal
                                    // (`B x_B = -N x_N`) and dual (`B^T y = c_B`,
                                    // `z_N = c_N - N^T y`) solves before accepting it.
                                    let (ok, pp, pd, py) = check_cond(self);
                                    if !ok {
                                        if xo_profile() {
                                            eprintln!(
                                                "crossover crash: ill-conditioned matching after {repairs} inverse repairs (primal_max={pp:.3e} vs pre={pre_p:.3e}, dual_max={pd:.3e} vs pre={pre_d:.3e}, y_max={py:.3e}); trying IPX-style numerical pruning"
                                            );
                                        }
                                        bad_matching = true;
                                    }
                                }
                            }
                            BasisRepairOutcome::Failed => {
                                if xo_profile() {
                                    eprintln!(
                                        "crossover crash: inverse basis repair exceeded cap or failed; trying fallback"
                                    );
                                }
                                bad_matching = true;
                            }
                        }
                    }
                    // IPX-style numerical crash pruning: instead of discarding all
                    // matched interior columns when 1-2 columns are near-dependent,
                    // re-factor the matched basis with strict absolute+relative
                    // pivot thresholds so LuFactor replaces ONLY the near-singular
                    // columns with logical slacks while keeping the well-conditioned
                    // interior basis intact.
                    if bad_matching
                        && !ctl.is_stopped()
                        && let Some((mb, mnb)) = matched_snap
                    {
                        let prune_tols: &[f64] = if used_strict_crash {
                            &[1e-2, 5e-2]
                        } else {
                            &[1e-4, 1e-2]
                        };
                        for &abs_tol in prune_tols {
                            if ctl.is_stopped() {
                                break;
                            }
                            self.restore_partition(&mb, &mnb);
                            let res = self.refactor_with_initial_thresholds(
                                abs_tol,
                                0.5,
                                0.25 * abs_tol,
                                ctl,
                            );
                            if res.is_ok()
                                && matches!(
                                    self.repair_basis_inverse(ctl)?,
                                    BasisRepairOutcome::Clean { .. }
                                )
                            {
                                let (ok, pp, pd, py) = check_cond(self);
                                if ok {
                                    if xo_profile() {
                                        eprintln!(
                                            "crossover crash: numerical pruning accepted (abs_tol={abs_tol:.0e}, primal_max={pp:.3e}, dual_max={pd:.3e}, y_max={py:.3e})"
                                        );
                                    }
                                    bad_matching = false;
                                    break;
                                }
                            }
                        }
                    }
                    if bad_matching {
                        if matched {
                            if xo_profile() {
                                eprintln!("crossover crash: reverting to triangular basis");
                            }
                            self.restore_partition(&tri_base, &tri_nonbase);
                            self.refactor(ctl)?;
                            if matches!(self.repair_basis_inverse(ctl)?, BasisRepairOutcome::Failed)
                            {
                                if xo_profile() {
                                    eprintln!(
                                        "crossover crash: triangular basis failed inverse repair; falling back to slack basis"
                                    );
                                }
                                self.set_to_slack_basis(ctl)?;
                            }
                        } else {
                            if xo_profile() {
                                eprintln!(
                                    "crossover crash: discarding ill-conditioned crash basis for slack basis"
                                );
                            }
                            self.set_to_slack_basis(ctl)?;
                        }
                    }
                    structural = self.structural_basic_count();
                }
                continue;
            }
            if added || pending_factor {
                pending_factor = false;
                pending_matched = false;
                saved_tri = None;
                self.matrix.rebuild_partition(&self.inverse);
                self.refactor(ctl)?;
                structural = self.structural_basic_count();
            }
            // A column with no fresh row may still be independent. Use the
            // numerical tableau for this remainder only.
            for j in deferred {
                check_control(ctl)?;
                if structural == self.base.len() {
                    break;
                }
                self.column(j);
                let support = &self.direction.index[..self.direction.count];
                let mag = |p: usize| self.direction.array[p].abs();
                let scale = support.iter().fold(1.0_f64, |v, &p| v.max(mag(p)));
                let pivot = support
                    .iter()
                    .copied()
                    .filter(|&p| {
                        self.base[p] >= n
                            && self.crash_eligible_in_row(j, self.base[p] - n)
                            && mag(p) > PIVOT_ZERO_TOL * scale
                    })
                    .max_by(|&a, &b| {
                        let tier_a = self.logical_row_tier(self.base[a] - n, &keep_logical);
                        let tier_b = self.logical_row_tier(self.base[b] - n, &keep_logical);
                        tier_b
                            .cmp(&tier_a)
                            .then_with(|| mag(a).total_cmp(&mag(b)))
                            .then(a.cmp(&b))
                    });
                if let Some(p) = pivot {
                    self.pivot(p, j, ctl)?;
                    for k in self.matrix.a_start[j]..self.matrix.a_start[j + 1] {
                        covered[self.matrix.a_index[k] as usize] = true;
                    }
                    structural = if self.updates == 0 {
                        self.structural_basic_count()
                    } else {
                        structural + 1
                    };
                }
            }
        }
        if pending_factor {
            self.matrix.rebuild_partition(&self.inverse);
            self.refactor(ctl)?;
        }
        // Final targeted `InverseSearch` repair on small/medium or deferred crash
        // bases so no explosive `||B^-1||` ever enters push phases.
        if self.structural_basic_count() > 0
            && matches!(self.repair_basis_inverse(ctl)?, BasisRepairOutcome::Failed)
        {
            if xo_profile() {
                eprintln!(
                    "crossover crash: discarding ill-conditioned crash basis for slack basis"
                );
            }
            self.set_to_slack_basis(ctl)?;
        }
        Ok(())
    }

    fn dual_violation_at(&self, j: usize, price: f64) -> f64 {
        let b = self.bounds[j];
        dual_violation_for(b.lb, b.ub, self.x[j], price)
    }

    fn solve_basic_primal(&mut self) {
        let mut rhs = vec![0.0; self.base.len()];
        for &j in &self.nonbase {
            let xj = self.x[j];
            if xj != 0.0 {
                self.matrix.axpy_col(j, -xj, &mut rhs);
            }
        }
        copy_solve_rhs(&mut self.direction, &rhs);
        self.factor.ftran(&mut self.direction, 1.0);
    }

    fn solve_basic_dual(&mut self) {
        let c_b: Vec<f64> = self.base.iter().map(|&j| self.cost[j]).collect();
        copy_solve_rhs(&mut self.direction, &c_b);
        self.factor.btran(&mut self.direction, 1.0);
    }

    /// Evaluate both primal (`B x_B = -N x_N`) and dual (`B^T y = c_B`,
    /// `z_N = c_N - N^T y`) conditioning of the current basis factor during
    /// crash matching and numerical pruning.
    fn eval_crash_conditioning(&mut self) -> (f64, f64, f64) {
        self.solve_basic_primal();
        let mut post_primal_max = 0.0_f64;
        for (p, &j) in self.base.iter().enumerate() {
            let v = self.direction.array[p];
            if !v.is_finite() {
                return (f64::INFINITY, f64::INFINITY, f64::INFINITY);
            }
            let b = self.bounds[j];
            post_primal_max = post_primal_max.max((b.lb - v).max(v - b.ub).max(0.0));
        }
        self.solve_basic_dual();
        let mut post_y_max = 0.0_f64;
        for &v in &self.direction.array {
            if !v.is_finite() {
                return (post_primal_max, f64::INFINITY, f64::INFINITY);
            }
            post_y_max = post_y_max.max(v.abs());
        }
        let post_dual_max = if self.threads > 1 && self.nonbase.len() >= PARALLEL_SCAN_MIN {
            let (matrix, bounds, x, cost, dy) = (
                &self.matrix,
                &self.bounds,
                &self.x,
                &self.cost,
                &self.direction.array,
            );
            self.nonbase
                .par_iter()
                .map(|&j| {
                    let b = bounds[j];
                    let viol = dual_violation_for(
                        b.lb,
                        b.ub,
                        x[j],
                        shifted_price_from(matrix, j, cost[j], dy),
                    );
                    if viol.is_finite() {
                        viol
                    } else {
                        f64::INFINITY
                    }
                })
                .reduce(|| 0.0_f64, f64::max)
        } else {
            let mut acc = 0.0_f64;
            for &j in &self.nonbase {
                let viol = self.dual_violation_at(
                    j,
                    self.shifted_price(j, self.cost[j], &self.direction.array),
                );
                if !viol.is_finite() {
                    return (post_primal_max, f64::INFINITY, post_y_max);
                }
                acc = acc.max(viol);
            }
            acc
        };
        (post_primal_max, post_dual_max, post_y_max)
    }

    fn shifted_price(&self, j: usize, price: f64, dy: &[f64]) -> f64 {
        shifted_price_from(&self.matrix, j, price, dy)
    }

    #[cfg(test)]
    fn try_joint_dual_push(&mut self, pending: &[(usize, usize)], tol: f64) -> bool {
        let mut last_blocker = None;
        let mut prices_buf = Vec::new();
        self.try_joint_dual_push_with_cache(pending, tol, &[], &mut last_blocker, &mut prices_buf)
    }

    /// Remove all basic prices with one transposed solve when their joint
    /// direction stays on the complementary face. On dependent equalities
    /// individual tableau rows may be large even when their sum cancels.
    fn try_joint_dual_push_with_cache(
        &mut self,
        pending: &[(usize, usize)],
        tol: f64,
        tight_nonbase: &[usize],
        last_blocker: &mut Option<usize>,
        prices_buf: &mut Vec<f64>,
    ) -> bool {
        self.direction.clear();
        for &(p, j) in pending {
            if self.base[p] == j && self.z[j] != 0.0 {
                self.direction.index[self.direction.count] = p;
                self.direction.count += 1;
                self.direction.array[p] = self.z[j];
            }
        }
        if self.direction.count == 0 {
            return true;
        }
        self.factor.btran(&mut self.direction, self.btran_density);
        if self.direction.index[..self.direction.count]
            .iter()
            .any(|&i| !(self.y[i] + self.direction.array[i]).is_finite())
        {
            return false;
        }
        let use_sparse = self.nonbase.len() >= LARGE_BASIS_ROWS
            && !self.partition_dirty
            && tol >= 1e-11
            && self.direction.count.saturating_mul(8) < self.base.len();
        if use_sparse {
            self.matrix
                .collect_nonbasic_row(&self.direction, &self.inverse, &mut self.row, false);
        }
        // Compute all candidate prices in original units. In particular a
        // tiny coefficient on a free column cannot be filtered from this test.
        // Verify feasibility before mutating or allocating large dense buffers
        // so rejected BFS probes short-circuit without O(n) heap churn.
        let (matrix, x, bounds, z, dy) = (
            &self.matrix,
            &self.x,
            &self.bounds,
            &self.z,
            &self.direction.array,
        );
        let eval_price = |j: usize| -> Option<f64> {
            let price = shifted_price_from(matrix, j, z[j], dy);
            let b = bounds[j];
            let off_face = (price < 0. && x[j] != b.ub) || (price > 0. && x[j] != b.lb);
            if !price.is_finite() || (off_face && price.abs() > tol) {
                None
            } else {
                Some(if off_face { 0. } else { price })
            }
        };
        if use_sparse {
            let mut updates = Vec::with_capacity(self.row.count);
            for &slot in &self.row.index[..self.row.count] {
                let j = self.nonbase[slot];
                let Some(price) = eval_price(j) else {
                    *last_blocker = Some(j);
                    return false;
                };
                updates.push((j, price));
            }
            for &i in &self.direction.index[..self.direction.count] {
                self.y[i] += self.direction.array[i];
            }
            for (j, price) in updates {
                self.z[j] = price;
            }
        } else {
            // Fast rejection screen on dense BTRAN probes: test the previous
            // failing nonbasic first (O(1)), then the compact subset of tight /
            // near-zero-price nonbasics before scanning all `nonbase` columns.
            if let Some(b) = *last_blocker
                && self.inverse[b] >= 0
                && eval_price(b).is_none()
            {
                return false;
            }
            for &j in tight_nonbase {
                if eval_price(j).is_none() {
                    *last_blocker = Some(j);
                    return false;
                }
            }
            if self.threads > 1 && self.nonbase.len() >= PARALLEL_SCAN_MIN {
                prices_buf.resize(self.nonbase.len(), 0.0);
                let aborted = AtomicBool::new(false);
                const CHUNK: usize = 4096;
                let nonbase = &self.nonbase;
                prices_buf
                    .par_chunks_mut(CHUNK)
                    .enumerate()
                    .for_each(|(ci, out_chunk)| {
                        if aborted.load(Ordering::Relaxed) {
                            return;
                        }
                        let start = ci * CHUNK;
                        for (off, dst) in out_chunk.iter_mut().enumerate() {
                            if (off & 127) == 0 && aborted.load(Ordering::Relaxed) {
                                return;
                            }
                            let j = nonbase[start + off];
                            match eval_price(j) {
                                Some(p) => *dst = p,
                                None => {
                                    aborted.store(true, Ordering::Relaxed);
                                    return;
                                }
                            }
                        }
                    });
                if aborted.load(Ordering::Relaxed) {
                    return false;
                }
                for &i in &self.direction.index[..self.direction.count] {
                    self.y[i] += self.direction.array[i];
                }
                for (&j, &price) in self.nonbase.iter().zip(prices_buf.iter()) {
                    self.z[j] = price;
                }
            } else {
                prices_buf.clear();
                prices_buf.reserve(self.nonbase.len());
                for &j in &self.nonbase {
                    let Some(price) = eval_price(j) else {
                        *last_blocker = Some(j);
                        return false;
                    };
                    prices_buf.push(price);
                }
                for &i in &self.direction.index[..self.direction.count] {
                    self.y[i] += self.direction.array[i];
                }
                for (&j, &price) in self.nonbase.iter().zip(prices_buf.iter()) {
                    self.z[j] = price;
                }
            }
        }
        for &(_, j) in pending {
            self.z[j] = 0.;
        }
        true
    }

    /// Price combined displacements in progressive magnitude bands, then bisect
    /// remaining blocks with bounded BFS probes before entering serial exchanges.
    #[allow(clippy::too_many_arguments)]
    fn joint_push_batches<T: Copy>(
        &mut self,
        pending: &mut Vec<T>,
        tol: f64,
        max_probes: usize,
        ctl: &Control<'_>,
        push_ctl: &Control<'_>,
        magnitude: impl Fn(&Self, T) -> f64,
        is_pending: impl Fn(&Self, T) -> bool,
        mut try_batch: impl FnMut(&mut Self, &[T], f64) -> bool,
    ) -> Result<(), String> {
        if pending.len() < UPDATE_WINDOW {
            return Ok(());
        }
        check_control(ctl)?;
        if try_batch(self, pending, tol) {
            pending.clear();
            return Ok(());
        }
        let mut shrank = false;
        for band_tol in std::iter::once(tol).chain(JOINT_MAGNITUDE_BANDS) {
            if pending.len() < UPDATE_WINDOW || push_ctl.is_stopped() {
                break;
            }
            check_control(ctl)?;
            let near: Vec<_> = pending
                .iter()
                .copied()
                .filter(|&item| magnitude(self, item) <= band_tol)
                .collect();
            if near.len() >= UPDATE_WINDOW
                && near.len() < pending.len()
                && try_batch(self, &near, tol)
            {
                pending.retain(|&item| is_pending(self, item));
                shrank = true;
            }
        }
        if pending.len() < UPDATE_WINDOW || push_ctl.is_stopped() {
            return Ok(());
        }
        let mut queue = VecDeque::new();
        if shrank {
            queue.push_back((0, pending.len()));
        } else if pending.len() >= 2 * UPDATE_WINDOW {
            let mid = pending.len() / 2;
            queue.push_back((0, mid));
            queue.push_back((mid, pending.len()));
        }
        let mut probes = 0usize;
        while let Some((start, end)) = queue.pop_front() {
            if end - start < UPDATE_WINDOW || probes >= max_probes || push_ctl.is_stopped() {
                break;
            }
            check_control(ctl)?;
            probes += 1;
            if !try_batch(self, &pending[start..end], tol) && end - start >= 2 * UPDATE_WINDOW {
                let mid = start.midpoint(end);
                queue.push_back((start, mid));
                queue.push_back((mid, end));
            }
        }
        pending.retain(|&item| is_pending(self, item));
        Ok(())
    }

    fn stalled_push_pass(deferred: usize, attempted: usize, pivot_tol: f64, pass: usize) -> bool {
        // Always try the first relaxed threshold. Cap retry sweeps at each
        // relaxed threshold and bail whenever a retry pass retires fewer than
        // half of a non-trivial queue, avoiding quadratic work on degenerate or
        // poorly conditioned faces.
        pivot_tol <= RETRY_PIVOT_TOL
            && (deferred == attempted
                || pass >= MAX_PUSH_PASSES
                || (deferred >= 16 && deferred > attempted / 2))
    }

    /// Advance the push pass / pivot relaxation state machine. Returns `true` to continue.
    fn advance_push_level(
        &mut self,
        deferred_len: usize,
        count: usize,
        pivot_level: &mut usize,
        pass: &mut usize,
        final_refactored: &mut bool,
        ctl: &Control<'_>,
        push_ctl: &Control<'_>,
    ) -> Result<bool, String> {
        if deferred_len == 0 {
            return Ok(false);
        }
        let pivot_tol = PUSH_PIVOT_LEVELS[*pivot_level];
        *pass += 1;
        if *pivot_level == 0 {
            if self.large_partition() && self.updates != 0 && !push_ctl.is_stopped() {
                self.refactor(ctl)?;
            }
            (*pivot_level, *pass) = (1, 0);
        } else if Self::stalled_push_pass(deferred_len, count, pivot_tol, *pass) {
            if *pivot_level + 1 < PUSH_PIVOT_LEVELS.len() {
                if self.updates != 0 && !push_ctl.is_stopped() {
                    self.refactor(ctl)?;
                }
                *pivot_level += 1;
                *pass = 0;
            } else if self.updates != 0 && !*final_refactored && !push_ctl.is_stopped() {
                *final_refactored = true;
                self.refactor(ctl)?;
                *pass = 0;
            } else {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Run joint dual-push magnitude bands and bounded BFS bisection on pending basic rows.
    fn joint_dual_push_batches(
        &mut self,
        pending: &mut Vec<(usize, usize)>,
        tol: f64,
        ctl: &Control<'_>,
        push_ctl: &Control<'_>,
    ) -> Result<(), String> {
        let tight_nonbase: Vec<usize> = self
            .nonbase
            .iter()
            .copied()
            .filter(|&j| self.z[j].abs() <= 1e-2 || !self.at_bound(j) || self.is_free(j))
            .collect();
        let max_probes = if self.nonbase.len() >= 100_000
            && self.nonbase.len() > self.base.len().saturating_mul(4)
        {
            16
        } else {
            MAX_JOINT_PROBES
        };
        let mut last_blocker: Option<usize> = None;
        let mut prices_buf: Vec<f64> = Vec::new();
        self.joint_push_batches(
            pending,
            tol,
            max_probes,
            ctl,
            push_ctl,
            |s, (_, j)| s.z[j].abs(),
            |s, (_, j)| s.z[j] != 0.0,
            |s, batch, t| {
                s.try_joint_dual_push_with_cache(
                    batch,
                    t,
                    &tight_nonbase,
                    &mut last_blocker,
                    &mut prices_buf,
                )
            },
        )
    }

    #[cfg(test)]
    fn dual_push(&mut self, tol: f64, ctl: &Control<'_>) -> Result<(), String> {
        self.dual_push_with_budget(tol, ctl, ctl)
    }

    fn dual_push_with_budget(
        &mut self,
        tol: f64,
        ctl: &Control<'_>,
        push_ctl: &Control<'_>,
    ) -> Result<(), String> {
        check_control(ctl)?;
        if push_ctl.is_stopped() {
            return Ok(());
        }
        let mut pending: Vec<_> = self
            .base
            .iter()
            .copied()
            .enumerate()
            .filter(|&(_, j)| self.z[j] != 0.0)
            .collect();
        if xo_profile() {
            let n = self.matrix.num_col;
            let mut n_struct = 0usize;
            let mut n_log_eq = 0usize;
            let mut n_log_ineq = 0usize;
            let mut n_small_z = 0usize;
            for &(_, j) in &pending {
                if j < n {
                    n_struct += 1;
                } else if self.bounds[j].is_fixed() {
                    n_log_eq += 1;
                } else {
                    n_log_ineq += 1;
                }
                if self.z[j].abs() <= 1e-6 {
                    n_small_z += 1;
                }
            }
            let struct_basics = self.structural_basic_count();
            let int_nonbasics = self.nonbase.iter().filter(|&&j| !self.at_bound(j)).count();
            eprintln!(
                "crossover dual_push: priced_basics={} (struct={n_struct}, log_eq={n_log_eq}, log_ineq={n_log_ineq}, |z|<=1e-6={n_small_z}; struct_basics={struct_basics}/{}, int_nb={int_nonbasics})",
                pending.len(),
                self.base.len(),
            );
        }
        if pending.is_empty() {
            return check_control(ctl);
        }
        let cmp_asc = |&(_, a): &(usize, usize), &(_, b): &(usize, usize)| {
            self.z[a]
                .abs()
                .total_cmp(&self.z[b].abs())
                .then_with(|| self.weight[a].total_cmp(&self.weight[b]))
                .then(a.cmp(&b))
        };
        if self.threads > 1 && pending.len() >= PARALLEL_SCAN_MIN {
            pending.par_sort_unstable_by(cmp_asc);
        } else {
            pending.sort_unstable_by(cmp_asc);
        }
        let init_pending = pending.len();
        let t_joint = xo_profile().then(Instant::now);
        self.joint_dual_push_batches(&mut pending, tol, ctl, push_ctl)?;
        if let Some(t0) = t_joint {
            eprintln!(
                "crossover dual_push joint: retired={}/{}, elapsed={:.3}s",
                init_pending - pending.len(),
                init_pending,
                t0.elapsed().as_secs_f64()
            );
        }
        if pending.is_empty() {
            return check_control(ctl);
        }
        let cmp_pending = |&(_, a): &(usize, usize), &(_, b): &(usize, usize)| {
            self.z[b]
                .abs()
                .total_cmp(&self.z[a].abs())
                .then_with(|| self.weight[a].total_cmp(&self.weight[b]))
                .then(a.cmp(&b))
        };
        if self.threads > 1 && pending.len() >= PARALLEL_SCAN_MIN {
            pending.par_sort_unstable_by(cmp_pending);
        } else {
            pending.sort_unstable_by(cmp_pending);
        }
        // Sign restrictions and bound finiteness remain attached to the dropped
        // primal point. Packing both into one byte avoids touching `upper`/`lower`
        // inside the wide inner scan of `dual_push`.
        // Bit 0: x != upper (z >= 0), Bit 1: x != lower (z <= 0),
        // Bit 2: !upper.is_finite(),  Bit 3: !lower.is_finite().
        let signs: Vec<u8> = (0..self.x.len())
            .map(|j| {
                let b = self.bounds[j];
                u8::from(self.x[j] != b.ub)
                    | (u8::from(self.x[j] != b.lb) << 1)
                    | (u8::from(!b.ub.is_finite()) << 2)
                    | (u8::from(!b.lb.is_finite()) << 3)
            })
            .collect();
        // Keep slot-indexed nonbasic prices and sign flags contiguous to avoid
        // random `self.z[nonbase[slot]]` / `signs[nonbase[slot]]` gathers inside
        // wide dense ratio-test scans and price updates.
        let mut z_nb: Vec<f64> = self.nonbase.iter().map(|&k| self.z[k]).collect();
        let mut signs_nb: Vec<u8> = self.nonbase.iter().map(|&k| signs[k]).collect();
        let mut wide_chunks: Vec<WideDualChunk> = Vec::new();
        let sync_z_nb_to_z = |nonbase: &[usize], z_nb: &[f64], z: &mut [f64]| {
            for (&k, &v) in nonbase.iter().zip(z_nb.iter()) {
                z[k] = v;
            }
        };
        let (mut candidates, mut pivot_level, mut pass, mut final_refactored) =
            (Vec::new(), 0usize, 0usize, false);
        let (mut t_btran, mut t_collect, mut t_scan, mut t_ft, mut t_upd, mut t_ref) =
            (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let (
            mut n_steps,
            mut n_wide,
            mut n_exch,
            mut n_free,
            mut n_def,
            mut sum_row_cnt,
            mut sum_pf,
        ) = (0usize, 0usize, 0usize, 0usize, 0usize, 0usize, 0usize);
        let prof = xo_profile();
        loop {
            let (pivot_tol, count, mut deferred) =
                (PUSH_PIVOT_LEVELS[pivot_level], pending.len(), Vec::new());
            for (step_idx, (p, j)) in pending.into_iter().enumerate() {
                if (step_idx & 63) == 0 && (ctl.is_stopped() || push_ctl.is_stopped()) {
                    sync_z_nb_to_z(&self.nonbase, &z_nb, &mut self.z);
                    if prof {
                        eprintln!(
                            "crossover dual_push partial: steps={n_steps} wide={n_wide} exch={n_exch} free={n_free} def={n_def} avg_row={:.1} avg_pf={:.0} btran={t_btran:.3}s collect={t_collect:.3}s scan={t_scan:.3}s ft={t_ft:.3}s upd={t_upd:.3}s ref={t_ref:.3}s",
                            sum_row_cnt as f64 / n_steps.max(1) as f64,
                            sum_pf as f64 / n_steps.max(1) as f64,
                        );
                    }
                    check_control(ctl)?;
                    if prof {
                        eprintln!(
                            "crossover dual_push: budget exhausted; handing off to warm simplex"
                        );
                    }
                    return Ok(());
                }
                if self.base[p] != j || self.z[j] == 0.0 {
                    continue;
                }
                n_steps += 1;
                sum_pf += self.factor.pf_index.len();
                if self.partition_dirty {
                    self.matrix.rebuild_partition(&self.inverse);
                    self.partition_dirty = false;
                }
                let t0 = prof.then(Instant::now);
                self.direction.set_unit(p);
                self.factor.btran(&mut self.direction, self.btran_density);
                self.btran_density += 0.05 * (self.direction.density() - self.btran_density);
                if let Some(t) = t0 {
                    t_btran += t.elapsed().as_secs_f64();
                }
                self.update_work = self.update_work.saturating_add(self.factor.pf_index.len());
                let (desired, direction) = (self.z[j], self.z[j].signum());
                let row_work = if self.nonbase.len() >= WIDE_DUAL_PUSH_MIN_COLS {
                    self.matrix.nonbasic_row_work(&self.direction)
                } else {
                    0
                };
                let use_wide_csc = should_use_wide_dual_csc(
                    self.nonbase.len(),
                    self.matrix.num_row,
                    self.matrix.a_value.len(),
                    row_work,
                );
                let (blocker, blocked, row_max): (Option<(usize, usize, f64)>, bool, f64) =
                    if use_wide_csc {
                        n_wide += 1;
                        #[cfg(test)]
                        {
                            self.wide_dual_steps += 1;
                        }
                        let t1 = prof.then(Instant::now);
                        let num_chunks = self.nonbase.len().div_ceil(WIDE_DUAL_PUSH_CHUNK);
                        if wide_chunks.len() != num_chunks {
                            wide_chunks.resize_with(num_chunks, WideDualChunk::default);
                        }
                        let num_col = self.matrix.num_col;
                        let a_start = &self.matrix.a_start;
                        let a_index = &self.matrix.a_index;
                        let a_value = &self.matrix.a_value;
                        let rho = &self.direction.array[..self.matrix.num_row];
                        let nonbase = &self.nonbase;
                        let desired_abs = desired.abs();
                        if self.threads > 1 {
                            wide_chunks
                                .par_iter_mut()
                                .enumerate()
                                .zip(nonbase.par_chunks(WIDE_DUAL_PUSH_CHUNK))
                                .zip(signs_nb.par_chunks(WIDE_DUAL_PUSH_CHUNK))
                                .zip(z_nb.par_chunks(WIDE_DUAL_PUSH_CHUNK))
                                .for_each(|((((ci, ch), nb_c), s_c), z_c)| {
                                    scan_wide_dual_chunk(
                                        ci * WIDE_DUAL_PUSH_CHUNK,
                                        nb_c,
                                        s_c,
                                        z_c,
                                        num_col,
                                        a_start,
                                        a_index,
                                        a_value,
                                        rho,
                                        desired_abs,
                                        direction,
                                        pivot_tol,
                                        tol,
                                        ch,
                                    );
                                });
                        } else {
                            for ((((ci, ch), nb_c), s_c), z_c) in wide_chunks
                                .iter_mut()
                                .enumerate()
                                .zip(nonbase.chunks(WIDE_DUAL_PUSH_CHUNK))
                                .zip(signs_nb.chunks(WIDE_DUAL_PUSH_CHUNK))
                                .zip(z_nb.chunks(WIDE_DUAL_PUSH_CHUNK))
                            {
                                scan_wide_dual_chunk(
                                    ci * WIDE_DUAL_PUSH_CHUNK,
                                    nb_c,
                                    s_c,
                                    z_c,
                                    num_col,
                                    a_start,
                                    a_index,
                                    a_value,
                                    rho,
                                    desired_abs,
                                    direction,
                                    pivot_tol,
                                    tol,
                                    ch,
                                );
                            }
                        }
                        let mut row_max = 0.0_f64;
                        let mut limit = desired_abs;
                        let mut blocked = false;
                        let mut row_cnt = 0usize;
                        for ch in &wide_chunks {
                            row_cnt += ch.nz_local.len();
                            row_max = row_max.max(ch.row_max);
                            if ch.limit < limit {
                                limit = ch.limit;
                            }
                            blocked |= ch.blocked;
                        }
                        let (mut blocker, mut largest) = (None::<(usize, usize, f64)>, pivot_tol);
                        if blocked {
                            for ch in &wide_chunks {
                                for &(k, slot, a, exact_ratio) in &ch.candidates {
                                    let a_abs = a.abs();
                                    if exact_ratio <= limit
                                        && (a_abs > largest
                                            || (a_abs == largest
                                                && blocker.is_some_and(|(o, _, _)| k < o)))
                                    {
                                        blocker = Some((k, slot, a));
                                        largest = a_abs;
                                    }
                                }
                            }
                        }
                        if let Some(t) = t1 {
                            t_collect += t.elapsed().as_secs_f64();
                            sum_row_cnt += row_cnt;
                        }
                        (blocker, blocked, row_max)
                    } else {
                        let t1 = prof.then(Instant::now);
                        self.matrix.collect_nonbasic_row(
                            &self.direction,
                            &self.inverse,
                            &mut self.row,
                            false,
                        );
                        if let Some(t) = t1 {
                            t_collect += t.elapsed().as_secs_f64();
                            sum_row_cnt += self.row.count;
                        }
                        let t_s = prof.then(Instant::now);
                        let (row_idx, row_arr, nonbase) = (
                            &self.row.index[..self.row.count],
                            &self.row.array,
                            &self.nonbase,
                        );
                        let (mut limit, mut blocked, mut row_max) = (desired.abs(), false, 0.0_f64);
                        candidates.clear();
                        for &slot in row_idx {
                            let a = row_arr[slot];
                            if a == 0.0 {
                                continue;
                            }
                            let a_abs = a.abs();
                            row_max = row_max.max(a_abs);
                            let da = direction * a;
                            let s = signs_nb[slot];
                            if !((s & 1 != 0 && da > 0.0) || (s & 2 != 0 && da < 0.0)) {
                                continue;
                            }
                            let zk = z_nb[slot];
                            let zk_abs = zk.abs();
                            if zk_abs > limit * a_abs * (1.0 + 1e-12) {
                                continue;
                            }
                            // Prefer an exact sign when a stable exchange can
                            // preserve it. A coefficient below the pivot cutoff
                            // cannot enter on this pass; allow its roundoff-sized
                            // price change and project it in the update below.
                            let unsupported = (da > 0.0 && s & 4 != 0) || (da < 0.0 && s & 8 != 0);
                            let allowance = if unsupported && a_abs > pivot_tol {
                                0.0
                            } else {
                                tol
                            };
                            let relaxed = (zk_abs + allowance) / a_abs;
                            if relaxed < limit {
                                (limit, blocked) = (relaxed, true);
                            }
                            // Since `limit` only decreases during this pass, any slot
                            // with `|z[k] / a| <= final_limit` satisfies `<= limit` now.
                            if a_abs > pivot_tol {
                                let exact_ratio = (zk / a).abs();
                                if exact_ratio <= limit {
                                    candidates.push((nonbase[slot], slot, a, exact_ratio));
                                }
                            }
                        }
                        let (mut blocker, mut largest) = (None::<(usize, usize, f64)>, pivot_tol);
                        if blocked {
                            for &(k, slot, a, exact_ratio) in &candidates {
                                let a_abs = a.abs();
                                if exact_ratio <= limit
                                    && (a_abs > largest
                                        || (a_abs == largest
                                            && blocker.is_some_and(|(o, _, _)| k < o)))
                                {
                                    (blocker, largest) = (Some((k, slot, a)), a_abs);
                                }
                            }
                        }
                        if let Some(t0) = t_s {
                            t_scan += t0.elapsed().as_secs_f64();
                        }
                        (blocker, blocked, row_max)
                    };
                // FT checks its numerical pivot before mutating the factors. Do
                // this while the old partition still names the tableau entries.
                // For weak pivots (`|a| <= PIVOT_ZERO_TOL`), reject near-singular
                // exchanges whose tableau entry suffered catastrophic cancellation
                // relative to the tableau row or `||rho||_inf * ||a_k||_inf`.
                let t_f = prof.then(Instant::now);
                let mut ft_failed = false;
                let unstable = match blocker {
                    Some((k, slot, pivot_a)) => {
                        let a_abs = pivot_a.abs();
                        let step_ok = (z_nb[slot] / pivot_a).is_finite();
                        if !step_ok
                            || (a_abs <= PIVOT_ZERO_TOL && a_abs < PUSH_REL_PIVOT_TOL * row_max)
                        {
                            true
                        } else {
                            self.matrix.collect_col(k, &mut self.raw);
                            let rel_ok = if a_abs <= PIVOT_ZERO_TOL {
                                let rho_max = sparse_max_abs(&self.direction);
                                let col_max = sparse_max_abs(&self.raw);
                                a_abs >= PUSH_REL_PIVOT_TOL * rho_max * col_max
                            } else {
                                true
                            };
                            if !rel_ok {
                                true
                            } else if self.factor.update(&mut self.raw, p).is_err() {
                                ft_failed = true;
                                true
                            } else {
                                false
                            }
                        }
                    }
                    None => blocked,
                };
                if let Some(t0) = t_f {
                    t_ft += t0.elapsed().as_secs_f64();
                }
                let t_u = prof.then(Instant::now);
                let lu_before = self.lu_builds;
                if unstable {
                    n_def += 1;
                    // On an unstable FT update, refactor the old basis (and tighten
                    // the LU pivot tolerance 0.0625 -> 0.1 -> 0.3 -> 0.9 if the LU
                    // was already fresh) so numerical drift never accumulates.
                    let should_refactor = if ft_failed {
                        self.updates != 0 || self.tighten_lu_pivot_tol()
                    } else {
                        self.updates != 0 && !self.large_partition()
                    };
                    if should_refactor {
                        sync_z_nb_to_z(&self.nonbase, &z_nb, &mut self.z);
                        if self.refactor(ctl)? != 0 {
                            for (s, &nb) in self.nonbase.iter().enumerate() {
                                z_nb[s] = self.z[nb];
                                signs_nb[s] = signs[nb];
                            }
                        }
                    }
                    deferred.push((p, j));
                    continue;
                }
                let step = blocker.map_or(desired, |(_, slot, pivot_a)| z_nb[slot] / pivot_a);
                if step != 0.0 {
                    for &i in &self.direction.index[..self.direction.count] {
                        self.y[i] += step * self.direction.array[i];
                    }
                    if use_wide_csc {
                        if self.threads > 1 {
                            z_nb.par_chunks_mut(WIDE_DUAL_PUSH_CHUNK)
                                .zip(signs_nb.par_chunks(WIDE_DUAL_PUSH_CHUNK))
                                .zip(wide_chunks.par_iter())
                                .for_each(|((z_c, s_c), ch)| {
                                    apply_wide_dual_z_update(
                                        z_c,
                                        s_c,
                                        &ch.nz_local,
                                        &ch.nz_val,
                                        step,
                                    );
                                });
                        } else {
                            for ((z_c, s_c), ch) in z_nb
                                .chunks_mut(WIDE_DUAL_PUSH_CHUNK)
                                .zip(signs_nb.chunks(WIDE_DUAL_PUSH_CHUNK))
                                .zip(wide_chunks.iter())
                            {
                                apply_wide_dual_z_update(z_c, s_c, &ch.nz_local, &ch.nz_val, step);
                            }
                        }
                    } else {
                        let row_arr = &self.row.array;
                        for &slot in &self.row.index[..self.row.count] {
                            let mut zk = z_nb[slot] - step * row_arr[slot];
                            let s = signs_nb[slot];
                            if s & 1 != 0 && zk < 0.0 {
                                zk = 0.0;
                            }
                            if s & 2 != 0 && zk > 0.0 {
                                zk = 0.0;
                            }
                            z_nb[slot] = zk;
                        }
                    }
                    self.z[j] -= step;
                }
                if let Some((k, slot, _)) = blocker {
                    n_exch += 1;
                    let leaving = self.base[p];
                    self.z[k] = 0.0;
                    self.exchange(p, slot);
                    if !self.partition_dirty {
                        self.matrix.update_partition(slot, k, leaving);
                    }
                    z_nb[slot] = self.z[leaving];
                    signs_nb[slot] = signs[leaving];
                    self.updates += 1;
                    self.update_work = self
                        .update_work
                        .saturating_add(self.raw.count + self.factor.pf_index.len());
                    if self.is_refactor_due() {
                        sync_z_nb_to_z(&self.nonbase, &z_nb, &mut self.z);
                        if self.refactor(ctl)? != 0 {
                            for (s, &nb) in self.nonbase.iter().enumerate() {
                                z_nb[s] = self.z[nb];
                                signs_nb[s] = signs[nb];
                            }
                        }
                    }
                } else {
                    n_free += 1;
                    self.z[j] = 0.0;
                    if self.is_refactor_due() {
                        sync_z_nb_to_z(&self.nonbase, &z_nb, &mut self.z);
                        if self.refactor(ctl)? != 0 {
                            for (s, &nb) in self.nonbase.iter().enumerate() {
                                z_nb[s] = self.z[nb];
                                signs_nb[s] = signs[nb];
                            }
                        }
                    }
                }
                if let Some(t0) = t_u {
                    let dt = t0.elapsed().as_secs_f64();
                    if self.lu_builds > lu_before {
                        t_ref += dt;
                    } else {
                        t_upd += dt;
                    }
                }
            }
            sync_z_nb_to_z(&self.nonbase, &z_nb, &mut self.z);
            let lu_before_adv = self.lu_builds;
            if !self.advance_push_level(
                deferred.len(),
                count,
                &mut pivot_level,
                &mut pass,
                &mut final_refactored,
                ctl,
                push_ctl,
            )? {
                break;
            }
            if self.lu_builds != lu_before_adv {
                for (s, &nb) in self.nonbase.iter().enumerate() {
                    z_nb[s] = self.z[nb];
                    signs_nb[s] = signs[nb];
                }
            }
            pending = deferred;
        }
        sync_z_nb_to_z(&self.nonbase, &z_nb, &mut self.z);
        if prof {
            eprintln!(
                "crossover dual_push detail: steps={n_steps} wide={n_wide} exch={n_exch} free={n_free} def={n_def} avg_row={:.1} avg_pf={:.0} btran={t_btran:.3}s collect={t_collect:.3}s scan={t_scan:.3}s ft={t_ft:.3}s upd={t_upd:.3}s ref={t_ref:.3}s",
                sum_row_cnt as f64 / n_steps.max(1) as f64,
                sum_pf as f64 / n_steps.max(1) as f64,
            );
        }
        Ok(())
    }

    fn primal_ratio_step(&self, p: usize, direction: f64) -> Option<(f64, f64, f64)> {
        let j = self.base[p];
        let rate = -direction * self.direction.array[p];
        let rate_abs = rate.abs();
        if !(rate_abs > TINY) {
            return None;
        }
        // A basic slack of a linearly dependent equality row is implied-free
        // during crossover pushes (`ipx/starting_basis.cc:86-125`): tiny roundoff
        // entries along that redundant row must never collapse the Harris ratio
        // test and force `snap_nonbasics`.
        if self.is_dependent_eq_logical(j) && rate_abs <= 1e-4 {
            return None;
        }
        let b = self.bounds[j];
        let target = if rate > 0.0 { b.ub } else { b.lb };
        target
            .is_finite()
            .then(|| (target, (target - self.x[j]) / rate, rate_abs))
    }

    fn harris_primal_limit(&self, direction: f64, max_step: f64, tol: f64, pivot_tol: f64) -> f64 {
        self.direction.index[..self.direction.count]
            .iter()
            .filter_map(|&p| self.primal_ratio_step(p, direction))
            .fold(max_step, |limit, (_, step, rate)| {
                // Earlier relaxed Harris steps can leave a basic variable a few
                // tolerances past its bound. For eligible pivots (`rate > pivot_tol`)
                // keep the exact signed `step` so Harris violations never accumulate;
                // only for non-pivot entries (`rate <= pivot_tol`) floor a small
                // drift (`<= 16 * tol`) at 0 so tiny coefficients do not collapse
                // `limit` to 0 and trigger false `SmallPivot` failures.
                let base_step = if rate <= pivot_tol && step < 0.0 && -step * rate <= 16.0 * tol {
                    0.0
                } else {
                    step
                };
                (base_step + tol / rate).clamp(0.0, limit)
            })
    }

    /// Two-pass Harris ratio test. `dx_B = -direction * B^-1 a_j`.
    fn primal_blocker(
        &self,
        direction: f64,
        max_step: f64,
        tol: f64,
        pivot_tol: f64,
        bland: bool,
    ) -> Result<Option<(usize, f64)>, SmallPivot> {
        let limit = self.harris_primal_limit(direction, max_step, tol, pivot_tol);
        // A full push that only meets another bound at its endpoint needs no exchange.
        if limit == max_step && max_step.is_finite() {
            return Ok(None);
        }
        let blocker = self.direction.index[..self.direction.count]
            .iter()
            .filter_map(|&p| {
                let (target, step, rate) = self.primal_ratio_step(p, direction)?;
                (step <= limit && rate > pivot_tol).then_some((p, target, step, rate))
            })
            .max_by(|a, b| {
                let priority = if bland {
                    // At a degenerate vertex, use the minimum forward ratio,
                    // then the smallest leaving variable ID (Bland's rule).
                    b.2.max(0.0).total_cmp(&a.2.max(0.0))
                } else {
                    a.3.total_cmp(&b.3)
                };
                priority.then_with(|| self.base[b.0].cmp(&self.base[a.0]))
            })
            .map(|(p, target, _, _)| (p, target));
        if blocker.is_none() && max_step > limit {
            return Err(SmallPivot);
        }
        Ok(blocker)
    }

    fn move_primal(&mut self, j: usize, delta: f64) {
        if delta == 0.0 {
            return;
        }
        for &p in &self.direction.index[..self.direction.count] {
            self.x[self.base[p]] -= delta * self.direction.array[p];
        }
        self.x[j] += delta;
    }

    fn try_commit_primal_pivot(
        &mut self,
        j: usize,
        p: usize,
        bound: f64,
        direction: f64,
        ctl: &Control<'_>,
    ) -> Result<CommitPrimalPivot, String> {
        let leaving = self.base[p];
        let col_pivot = self.direction.array[p];
        let step = (self.x[leaving] - bound) / col_pivot;
        let actual_delta = direction * (direction * step).max(0.0);
        if !actual_delta.is_finite() || !(self.x[j] + actual_delta).is_finite() {
            return Ok(CommitPrimalPivot::Rejected);
        }
        // A tableau pivot can pass Harris while its new U diagonal is
        // singular or near-dependent. For weak pivots, check both FTRAN/BTRAN
        // consistency and relative cancellation/inverse-growth before mutating.
        let col_abs = col_pivot.abs();
        let (mut stable, mut rho_max) = (col_abs > PIVOT_ZERO_TOL, 0.0_f64);
        if !stable {
            let dir_max = sparse_max_abs(&self.direction);
            if col_abs >= PUSH_REL_PIVOT_TOL * dir_max {
                self.raw.set_unit(p);
                self.factor.btran(&mut self.raw, self.btran_density);
                rho_max = sparse_max_abs(&self.raw);
                let row_pivot = -self.shifted_price(j, 0., &self.raw.array);
                stable = consistent_pivot(col_pivot, row_pivot);
            }
        }
        if !stable {
            return Ok(CommitPrimalPivot::Rejected);
        }
        self.matrix.collect_col(j, &mut self.raw);
        if col_abs <= PIVOT_ZERO_TOL {
            let col_max = sparse_max_abs(&self.raw);
            if col_abs < PUSH_REL_PIVOT_TOL * rho_max * col_max {
                return Ok(CommitPrimalPivot::Rejected);
            }
        }
        if self.factor.update(&mut self.raw, p).is_err() {
            return Ok(CommitPrimalPivot::FtUnstable);
        }
        // A previous relaxed Harris step can leave a basic just
        // outside its bound. Exchange it without stepping backwards.
        self.move_primal(j, actual_delta);
        self.x[leaving] = bound;
        self.finish_exchange(p, self.inverse[j] as usize, ctl)?;
        Ok(CommitPrimalPivot::Committed)
    }

    #[allow(clippy::too_many_arguments)]
    fn try_primal_push_direction(
        &mut self,
        j: usize,
        direction: f64,
        target: f64,
        tol: f64,
        pivot_tol: f64,
        ft_unstable: &mut bool,
        ctl: &Control<'_>,
    ) -> Result<bool, String> {
        let max_step = if target.is_finite() {
            (target - self.x[j]).abs()
        } else {
            f64::INFINITY
        };
        match self.primal_blocker(direction, max_step, tol, pivot_tol, false) {
            Ok(Some((p, bound))) => {
                match self.try_commit_primal_pivot(j, p, bound, direction, ctl)? {
                    CommitPrimalPivot::Committed => return Ok(true),
                    CommitPrimalPivot::FtUnstable => {
                        *ft_unstable = true;
                        // If refactor/tightening is available, let `try_primal_push`
                        // refresh the LU immediately rather than pivoting on a weaker
                        // fallback blocker with a drifted factor.
                        if self.updates != 0
                            || self.lu_pivot_tol_idx + 1 < LU_PIVOT_TOL_LADDER.len()
                        {
                            return Ok(false);
                        }
                    }
                    CommitPrimalPivot::Rejected => {}
                }
                // On a fresh or large basis, if the strongest Harris blocker
                // fails pivot consistency or FT update, try other Harris-admissible
                // blockers before giving up on this direction. Filter weak pivots
                // up front and cap weak-pivot fallbacks to avoid dense BTRAN storms.
                if self.updates == 0 || self.large_partition() {
                    let limit = self.harris_primal_limit(direction, max_step, tol, pivot_tol);
                    let dir_max = sparse_max_abs(&self.direction);
                    let min_rel = PUSH_REL_PIVOT_TOL * dir_max;
                    let max_alts = if self.direction.array[p].abs() > PIVOT_ZERO_TOL {
                        6
                    } else {
                        4
                    };
                    let mut alts: Vec<_> = self.direction.index[..self.direction.count]
                        .iter()
                        .filter_map(|&q| {
                            if q == p {
                                return None;
                            }
                            let (q_bound, step, rate) = self.primal_ratio_step(q, direction)?;
                            (rate > pivot_tol
                                && (rate > PIVOT_ZERO_TOL || rate >= min_rel)
                                && step <= limit)
                                .then_some((q, q_bound, rate))
                        })
                        .collect();
                    alts.sort_unstable_by(|a, b| {
                        b.2.total_cmp(&a.2)
                            .then_with(|| self.base[a.0].cmp(&self.base[b.0]))
                    });
                    for (q, q_bound, _) in alts.into_iter().take(max_alts) {
                        check_control(ctl)?;
                        match self.try_commit_primal_pivot(j, q, q_bound, direction, ctl)? {
                            CommitPrimalPivot::Committed => return Ok(true),
                            CommitPrimalPivot::FtUnstable => *ft_unstable = true,
                            CommitPrimalPivot::Rejected => {}
                        }
                    }
                }
                Ok(false)
            }
            Ok(None) => {
                if !target.is_finite() {
                    return Ok(false);
                }
                self.move_primal(j, target - self.x[j]);
                self.x[j] = target;
                self.refactor_if_due(ctl)?;
                Ok(true)
            }
            Err(SmallPivot) => Ok(false),
        }
    }

    /// A basic with a surviving multiplier must keep its current value. Its
    /// zero-length exchange is legal only if it can leave on a true bound.
    fn try_primal_push(
        &mut self,
        j: usize,
        tol: f64,
        lock_priced_basics: bool,
        pivot_tol: f64,
        ctl: &Control<'_>,
    ) -> Result<PrimalPushStatus, String> {
        let mut retries = 0usize;
        const MAX_FT_RETRIES: usize = LU_PIVOT_TOL_LADDER.len() + 1;
        loop {
            if retries > 0 {
                check_control(ctl)?;
            }
            retries += 1;
            if self.inverse[j] < 0 || self.at_bound(j) {
                return Ok(PrimalPushStatus::Pushed);
            }
            let target = self.nearest_bound(j);
            let delta = target - self.x[j];
            let (direction, max_step) = (delta.signum(), delta.abs());
            self.column(j);
            let priced = lock_priced_basics
                .then(|| {
                    self.direction.index[..self.direction.count]
                        .iter()
                        .copied()
                        .filter(|&p| {
                            let a = self.direction.array[p].abs();
                            self.z[self.base[p]] != 0.
                                && a != 0.
                                && (a > pivot_tol || a * max_step > tol)
                        })
                        .max_by(|&a, &b| {
                            self.direction.array[a]
                                .abs()
                                .total_cmp(&self.direction.array[b].abs())
                        })
                })
                .flatten();
            let mut ft_unstable = false;
            if let Some(p) = priced {
                let leaving = self.base[p];
                let lb_ub = self.bounds[leaving];
                let leaving_at_bound = self.x[leaving] == lb_ub.lb || self.x[leaving] == lb_ub.ub;
                if self.direction.array[p].abs() > pivot_tol && leaving_at_bound {
                    match self.try_commit_primal_pivot(j, p, self.x[leaving], direction, ctl)? {
                        CommitPrimalPivot::Committed => return Ok(PrimalPushStatus::Pushed),
                        CommitPrimalPivot::FtUnstable => ft_unstable = true,
                        CommitPrimalPivot::Rejected => {}
                    }
                }
                if ft_unstable
                    && retries <= MAX_FT_RETRIES
                    && (self.updates != 0 || self.tighten_lu_pivot_tol())
                {
                    self.refactor(ctl)?;
                    continue;
                }
                if self.updates != 0 && !self.large_partition() {
                    self.refactor(ctl)?;
                    continue;
                }
                return Ok(if !leaving_at_bound {
                    PrimalPushStatus::BlockedLockedBasic
                } else {
                    PrimalPushStatus::BlockedSmallPivot
                });
            }
            // On retry passes (`pivot_tol < PIVOT_ZERO_TOL`), first re-check the
            // primary direction at `PIVOT_ZERO_TOL` (later exchanges may have
            // unblocked it), then check the opposite direction at `PIVOT_ZERO_TOL`
            // (preferring a strong opposite pivot over a weak primary pivot), and
            // only then relax primary and opposite to `pivot_tol`.
            if pivot_tol < PIVOT_ZERO_TOL
                && self.try_primal_push_direction(
                    j,
                    direction,
                    target,
                    tol,
                    PIVOT_ZERO_TOL,
                    &mut ft_unstable,
                    ctl,
                )?
            {
                return Ok(PrimalPushStatus::Pushed);
            }
            if ft_unstable
                && retries <= MAX_FT_RETRIES
                && (self.updates != 0 || self.tighten_lu_pivot_tol())
            {
                self.refactor(ctl)?;
                continue;
            }
            let opp_candidate = (pivot_tol < PIVOT_ZERO_TOL).then(|| {
                let opp_dir = -direction;
                let b = self.bounds[j];
                let opp_target = if opp_dir > 0.0 { b.ub } else { b.lb };
                let opp_max = if opp_target.is_finite() {
                    (opp_target - self.x[j]).abs()
                } else {
                    f64::INFINITY
                };
                let opp_blocks_priced = lock_priced_basics
                    && self.direction.index[..self.direction.count]
                        .iter()
                        .any(|&p| {
                            let a = self.direction.array[p].abs();
                            self.z[self.base[p]] != 0.
                                && a != 0.
                                && (!opp_max.is_finite() || a * opp_max > tol)
                        });
                (opp_dir, opp_target, opp_blocks_priced)
            });
            if let Some((opp_dir, opp_target, false)) = opp_candidate
                && self.try_primal_push_direction(
                    j,
                    opp_dir,
                    opp_target,
                    tol,
                    PIVOT_ZERO_TOL,
                    &mut ft_unstable,
                    ctl,
                )?
            {
                return Ok(PrimalPushStatus::Pushed);
            }
            if ft_unstable
                && retries <= MAX_FT_RETRIES
                && (self.updates != 0 || self.tighten_lu_pivot_tol())
            {
                self.refactor(ctl)?;
                continue;
            }
            if self.try_primal_push_direction(
                j,
                direction,
                target,
                tol,
                pivot_tol,
                &mut ft_unstable,
                ctl,
            )? {
                return Ok(PrimalPushStatus::Pushed);
            }
            if ft_unstable
                && retries <= MAX_FT_RETRIES
                && (self.updates != 0 || self.tighten_lu_pivot_tol())
            {
                self.refactor(ctl)?;
                continue;
            }
            if let Some((opp_dir, opp_target, false)) = opp_candidate
                && self.try_primal_push_direction(
                    j,
                    opp_dir,
                    opp_target,
                    tol,
                    pivot_tol,
                    &mut ft_unstable,
                    ctl,
                )?
            {
                return Ok(PrimalPushStatus::Pushed);
            }
            if ft_unstable
                && retries <= MAX_FT_RETRIES
                && (self.updates != 0 || self.tighten_lu_pivot_tol())
            {
                self.refactor(ctl)?;
                continue;
            }
            if self.updates != 0 && !self.large_partition() {
                self.refactor(ctl)?;
                continue;
            }
            return Ok(PrimalPushStatus::BlockedSmallPivot);
        }
    }

    /// Evaluate a combined primal push batch with one FTRAN.
    ///
    /// Commits immediately if every basic variable remains within `[lb - tol, ub + tol]`
    /// and no priced basic moves; otherwise leaves `self.x` untouched and returns the
    /// exact feasible step fraction `alpha` plus the highest-priority blocking basic row.
    fn eval_joint_primal_push(&mut self, variables: &[usize], tol: f64) -> JointPrimalOutcome {
        self.direction.clear();
        for &j in variables {
            let delta = self.x[j] - self.nearest_bound(j);
            let rhs = &mut self.direction;
            let mut add = |r: usize, value: f64| {
                if rhs.marks[r] == 0 {
                    rhs.marks[r] = 1;
                    rhs.index[rhs.count] = r;
                    rhs.count += 1;
                }
                rhs.array[r] += value;
            };
            if j < self.matrix.num_col {
                for k in self.matrix.a_start[j]..self.matrix.a_start[j + 1] {
                    add(
                        self.matrix.a_index[k] as usize,
                        delta * self.matrix.a_value[k],
                    );
                }
            } else {
                add(j - self.matrix.num_col, delta);
            }
        }
        // A row can cancel exactly and then be touched again. Remove zeros
        // and release the markers before the triangular solve reuses them.
        let rhs = &mut self.direction;
        let mut count = 0;
        for i in 0..rhs.count {
            let r = rhs.index[i];
            rhs.marks[r] = 0;
            if rhs.array[r] != 0. {
                rhs.index[count] = r;
                count += 1;
            }
        }
        rhs.count = count;
        self.factor.ftran(&mut self.direction, self.ftran_density);
        let support = &self.direction.index[..self.direction.count];
        let mut alpha = 1.0_f64;
        let mut violated_count = 0usize;
        let mut worst: Option<(u8, f64, usize, PrimalBlockerKind)> = None;
        let mut update_worst = |tier: u8, score: f64, p: usize, kind: PrimalBlockerKind| {
            let better = match worst {
                None => true,
                Some((wt, ws, wp, _)) => {
                    tier > wt
                        || (tier == wt
                            && match score.total_cmp(&ws) {
                                std::cmp::Ordering::Greater => true,
                                std::cmp::Ordering::Equal => p < wp,
                                std::cmp::Ordering::Less => false,
                            })
                }
            };
            if better {
                worst = Some((tier, score, p, kind));
            }
        };
        for &p in support {
            let j = self.base[p];
            let dp = self.direction.array[p];
            let x0 = self.x[j];
            let x1 = x0 + dp;
            let b = self.bounds[j];
            if !x1.is_finite() {
                violated_count += 1;
                alpha = 0.0;
                continue;
            }
            if self.z[j] != 0. && x1 != x0 {
                violated_count += 1;
                alpha = 0.0;
                update_worst(3, dp.abs(), p, PrimalBlockerKind::LockedPriced);
            } else if self.is_dependent_eq_logical(j) {
                // Linearly dependent basic equality slack is implied-free during
                // primal push so numerical cancellation noise never blocks batches.
            } else if x1 - b.ub > tol {
                violated_count += 1;
                let slack = (b.ub - x0).max(0.0);
                let step_alpha = if dp > 0.0 { slack / dp } else { 0.0 };
                alpha = alpha.min(step_alpha);
                let tier = if slack <= tol { 2 } else { 1 };
                update_worst(
                    tier,
                    (x1 - b.ub) / slack.max(tol),
                    p,
                    PrimalBlockerKind::UpperBound,
                );
            } else if b.lb - x1 > tol {
                violated_count += 1;
                let slack = (x0 - b.lb).max(0.0);
                let step_alpha = if dp < 0.0 { slack / (-dp) } else { 0.0 };
                alpha = alpha.min(step_alpha);
                let tier = if slack <= tol { 2 } else { 1 };
                update_worst(
                    tier,
                    (b.lb - x1) / slack.max(tol),
                    p,
                    PrimalBlockerKind::LowerBound,
                );
            }
        }
        if violated_count > 0 {
            return JointPrimalOutcome::Blocked {
                alpha: alpha.clamp(0.0, 1.0),
                violated_count,
                worst_blocker: worst.map(|(_, _, p, kind)| (p, kind)),
            };
        }
        for &p in support {
            self.x[self.base[p]] += self.direction.array[p];
        }
        for &j in variables {
            self.x[j] = self.nearest_bound(j);
        }
        JointPrimalOutcome::Committed
    }

    /// Endpoint moves can cancel in the same row. Try them together before a
    /// serial ratio test pivots on that row. Commit only if the entire segment
    /// is feasible; convexity makes checking its endpoint sufficient.
    #[cfg(test)]
    fn try_joint_primal_push(&mut self, variables: &[usize], tol: f64) -> bool {
        matches!(
            self.eval_joint_primal_push(variables, tol),
            JointPrimalOutcome::Committed
        )
    }

    /// Filter a blocked joint primal push batch using one BTRAN on the worst
    /// blocking basic row `p`, removing nonbasics that violate `p` while keeping
    /// safe nonbasics and (when `slack > tol`) the smallest-contribution subset
    /// that fits inside 90% of `p`'s remaining slack.
    fn peel_joint_primal_batch(
        &mut self,
        batch: &[usize],
        p: usize,
        kind: PrimalBlockerKind,
        tol: f64,
    ) -> Vec<usize> {
        self.direction.set_unit(p);
        self.factor.btran(&mut self.direction, self.btran_density);
        let num_col = self.matrix.num_col;
        let a_start = &self.matrix.a_start;
        let a_index = &self.matrix.a_index;
        let a_value = &self.matrix.a_value;
        let rho = &self.direction.array[..self.matrix.num_row];
        let bounds = &self.bounds;
        let x = &self.x;
        let eval_dot_and_contrib = |j: usize| -> (f64, f64) {
            let dot = csc_col_dot(num_col, a_start, a_index, a_value, rho, j);
            let b = bounds[j];
            let target = if b.lb.is_finite() && (!b.ub.is_finite() || x[j] - b.lb <= b.ub - x[j]) {
                b.lb
            } else if b.ub.is_finite() {
                b.ub
            } else {
                0.0
            };
            (dot, (x[j] - target) * dot)
        };
        let contribs: Vec<(f64, f64)> = if self.threads > 1 && batch.len() >= PARALLEL_SCAN_MIN {
            batch.par_iter().map(|&j| eval_dot_and_contrib(j)).collect()
        } else {
            batch.iter().map(|&j| eval_dot_and_contrib(j)).collect()
        };
        let mut keep = vec![false; batch.len()];
        match kind {
            PrimalBlockerKind::LockedPriced => {
                for (i, &(dot, _)) in contribs.iter().enumerate() {
                    if dot.abs() <= TINY {
                        keep[i] = true;
                    }
                }
            }
            PrimalBlockerKind::UpperBound | PrimalBlockerKind::LowerBound => {
                let basic = self.base[p];
                let b = self.bounds[basic];
                let slack = if kind == PrimalBlockerKind::UpperBound {
                    (b.ub - self.x[basic]).max(0.0)
                } else {
                    (self.x[basic] - b.lb).max(0.0)
                };
                let budget = if slack > tol { 0.9 * slack } else { 0.0 };
                let mut offenders: Vec<(usize, f64, usize)> = Vec::new();
                for (i, &(_, c)) in contribs.iter().enumerate() {
                    let bad = if kind == PrimalBlockerKind::UpperBound {
                        c
                    } else {
                        -c
                    };
                    if bad <= 0.0 {
                        keep[i] = true;
                    } else if budget > 0.0 && bad <= budget {
                        offenders.push((i, bad, batch[i]));
                    }
                }
                if !offenders.is_empty() {
                    offenders
                        .sort_unstable_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.2.cmp(&b.2)));
                    let mut used = 0.0_f64;
                    for (i, bad, _) in offenders {
                        if used + bad <= budget {
                            used += bad;
                            keep[i] = true;
                        }
                    }
                }
            }
        }
        let mut filtered = Vec::with_capacity(batch.len());
        for (i, &j) in batch.iter().enumerate() {
            if keep[i] {
                filtered.push(j);
            }
        }
        filtered
    }

    /// Iteratively peel blocking nonbasics from `initial` via BTRAN sensitivity
    /// until the remaining clean subset commits or hits `max_rounds`.
    /// Returns `(retired_count, rounds_used)`.
    fn try_peel_joint_primal_batch(
        &mut self,
        initial: &[usize],
        first_outcome: JointPrimalOutcome,
        tol: f64,
        max_rounds: usize,
        ctl: &Control<'_>,
    ) -> Result<(usize, usize), String> {
        let JointPrimalOutcome::Blocked {
            violated_count,
            worst_blocker: Some((mut blocker_p, mut blocker_kind)),
            ..
        } = first_outcome
        else {
            return Ok((0, 0));
        };
        if initial.len() < MIN_JOINT_PRIMAL_PEEL
            || violated_count == 0
            || violated_count > MAX_PEEL_VIOLATED_ROWS
            || max_rounds == 0
        {
            return Ok((0, 0));
        }
        let mut cur: Vec<usize> = initial.to_vec();
        let mut rounds = 0usize;
        while rounds < max_rounds {
            check_control(ctl)?;
            rounds += 1;
            let next = self.peel_joint_primal_batch(&cur, blocker_p, blocker_kind, tol);
            if next.len() < MIN_JOINT_PRIMAL_BATCH || next.len() >= cur.len() {
                break;
            }
            match self.eval_joint_primal_push(&next, tol) {
                JointPrimalOutcome::Committed => return Ok((next.len(), rounds)),
                JointPrimalOutcome::Blocked {
                    violated_count: vc,
                    worst_blocker: Some((np, nk)),
                    ..
                } if vc > 0 && vc <= MAX_PEEL_VIOLATED_ROWS => {
                    cur = next;
                    blocker_p = np;
                    blocker_kind = nk;
                }
                JointPrimalOutcome::Blocked { .. } => break,
            }
        }
        Ok((0, rounds))
    }

    /// Retire clean interior nonbasics in batches before serial `primal_push`:
    /// 1. Sort ascending by bound displacement so small-displacement prefixes sit
    ///    contiguously at the front.
    /// 2. Probe full queue and progressive displacement bands, using BTRAN
    ///    blocker-peeling whenever a small set of tight/locked basics blocks a batch.
    /// 3. Sweep remaining nonbasics with `alpha`-guided AIMD chunks down to
    ///    `MIN_JOINT_PRIMAL_BATCH`, avoiding BFS depth starvation on 100k+ wide LPs.
    fn joint_primal_push_batches(
        &mut self,
        pending: &mut Vec<usize>,
        tol: f64,
        ctl: &Control<'_>,
        push_ctl: &Control<'_>,
    ) -> Result<(), String> {
        if pending.len() < UPDATE_WINDOW || push_ctl.is_stopped() {
            return Ok(());
        }
        let cmp_asc = |&a: &usize, &b: &usize| {
            (self.x[a] - self.nearest_bound(a))
                .abs()
                .total_cmp(&(self.x[b] - self.nearest_bound(b)).abs())
                .then_with(|| self.weight[a].total_cmp(&self.weight[b]))
                .then(a.cmp(&b))
        };
        if self.threads > 1 && pending.len() >= PARALLEL_SCAN_MIN {
            pending.par_sort_unstable_by(cmp_asc);
        } else {
            pending.sort_unstable_by(cmp_asc);
        }
        check_control(ctl)?;
        let mut shrank = false;
        let mut full_alpha = match self.eval_joint_primal_push(pending, tol) {
            JointPrimalOutcome::Committed => {
                pending.clear();
                return Ok(());
            }
            outcome @ JointPrimalOutcome::Blocked { alpha, .. } => {
                let (retired, _) =
                    self.try_peel_joint_primal_batch(pending, outcome, tol, 8, ctl)?;
                if retired > 0 {
                    pending.retain(|&j| !self.at_bound(j));
                    shrank = true;
                }
                alpha
            }
        };
        for band_tol in std::iter::once(tol).chain(JOINT_PRIMAL_BANDS) {
            if pending.len() < MIN_JOINT_PRIMAL_BATCH || push_ctl.is_stopped() {
                break;
            }
            check_control(ctl)?;
            let prefix_len =
                pending.partition_point(|&j| (self.x[j] - self.nearest_bound(j)).abs() <= band_tol);
            if prefix_len < MIN_JOINT_PRIMAL_BATCH || prefix_len >= pending.len() {
                continue;
            }
            match self.eval_joint_primal_push(&pending[..prefix_len], tol) {
                JointPrimalOutcome::Committed => {
                    pending.drain(..prefix_len);
                    shrank = true;
                }
                outcome @ JointPrimalOutcome::Blocked { .. } if prefix_len >= UPDATE_WINDOW => {
                    let (retired, _) = self.try_peel_joint_primal_batch(
                        &pending[..prefix_len],
                        outcome,
                        tol,
                        4,
                        ctl,
                    )?;
                    if retired > 0 {
                        pending.retain(|&j| !self.at_bound(j));
                        shrank = true;
                    }
                }
                JointPrimalOutcome::Blocked { .. } => {}
            }
        }
        if pending.len() < MIN_JOINT_PRIMAL_BATCH || push_ctl.is_stopped() {
            return Ok(());
        }
        if shrank {
            check_control(ctl)?;
            match self.eval_joint_primal_push(pending, tol) {
                JointPrimalOutcome::Committed => {
                    pending.clear();
                    return Ok(());
                }
                outcome @ JointPrimalOutcome::Blocked { alpha, .. } => {
                    full_alpha = alpha;
                    let (retired, _) =
                        self.try_peel_joint_primal_batch(pending, outcome, tol, 4, ctl)?;
                    if retired > 0 {
                        pending.retain(|&j| !self.at_bound(j));
                        if pending.len() < MIN_JOINT_PRIMAL_BATCH {
                            return Ok(());
                        }
                    }
                }
            }
        }
        let mut chunk_size = if full_alpha > 0.0 && full_alpha < 1.0 {
            ((pending.len() as f64) * full_alpha * 0.8) as usize
        } else {
            pending.len() / 2
        }
        .clamp(MIN_JOINT_PRIMAL_BATCH, 2048);
        let region_stride = (pending.len() / MAX_JOINT_PRIMAL_REGIONS).max(MIN_JOINT_PRIMAL_BATCH);
        let mut next_region = 1usize;
        let mut cursor = 0usize;
        let mut probes = 0usize;
        let mut probe_budget = BASE_JOINT_PRIMAL_PROBES;
        let mut peel_budget = 16usize;
        let mut consecutive_skips = 0usize;
        let mut retired_in_sweep = 0usize;
        while cursor + MIN_JOINT_PRIMAL_BATCH <= pending.len()
            && probes < probe_budget
            && !push_ctl.is_stopped()
        {
            check_control(ctl)?;
            let end = (cursor + chunk_size).min(pending.len());
            let cur_len = end - cursor;
            probes += 1;
            match self.eval_joint_primal_push(&pending[cursor..end], tol) {
                JointPrimalOutcome::Committed => {
                    retired_in_sweep += cur_len;
                    consecutive_skips = 0;
                    cursor = end;
                    chunk_size = chunk_size.saturating_mul(2).min(MAX_JOINT_PRIMAL_CHUNK);
                    probe_budget = (BASE_JOINT_PRIMAL_PROBES + retired_in_sweep / 64)
                        .min(MAX_JOINT_PRIMAL_PROBES);
                }
                outcome @ JointPrimalOutcome::Blocked {
                    alpha,
                    violated_count,
                    worst_blocker,
                } => {
                    if peel_budget > 0
                        && violated_count <= 8
                        && cur_len >= 64
                        && worst_blocker.is_some()
                    {
                        let rounds_allowed = peel_budget.min(3);
                        let (retired, used) = self.try_peel_joint_primal_batch(
                            &pending[cursor..end],
                            outcome,
                            tol,
                            rounds_allowed,
                            ctl,
                        )?;
                        peel_budget = peel_budget.saturating_sub(used);
                        if retired > 0 {
                            retired_in_sweep += retired;
                            consecutive_skips = 0;
                            cursor = end;
                            probe_budget = (BASE_JOINT_PRIMAL_PROBES + retired_in_sweep / 64)
                                .min(MAX_JOINT_PRIMAL_PROBES);
                            continue;
                        }
                    }
                    if cur_len > MIN_JOINT_PRIMAL_BATCH {
                        let half = cur_len / 2;
                        let guided = if alpha > 0.0 && alpha < 0.5 {
                            ((cur_len as f64) * alpha * 0.8) as usize
                        } else {
                            half
                        };
                        chunk_size =
                            guided.clamp(MIN_JOINT_PRIMAL_BATCH, half.max(MIN_JOINT_PRIMAL_BATCH));
                    } else {
                        cursor = end;
                        consecutive_skips += 1;
                        let skip_cap = if retired_in_sweep == 0 {
                            MAX_JOINT_PRIMAL_SKIPS
                        } else {
                            MAX_JOINT_PRIMAL_SKIPS * 2
                        };
                        if consecutive_skips >= skip_cap {
                            // A localized cluster of tight blockers near the front
                            // of the sorted queue should not hide clean slices
                            // further down a wide queue: advance deterministically
                            // to the next strided region before giving up.
                            let mut jumped = false;
                            while next_region < MAX_JOINT_PRIMAL_REGIONS {
                                let target = next_region.saturating_mul(region_stride);
                                next_region += 1;
                                if target > cursor
                                    && target + MIN_JOINT_PRIMAL_BATCH <= pending.len()
                                {
                                    cursor = target;
                                    consecutive_skips = 0;
                                    chunk_size =
                                        (MIN_JOINT_PRIMAL_BATCH * 4).min(pending.len() - cursor);
                                    jumped = true;
                                    break;
                                }
                            }
                            if !jumped {
                                break;
                            }
                        }
                    }
                }
            }
        }
        pending.retain(|&j| !self.at_bound(j));
        Ok(())
    }

    /// Returns the number of nonbasics snapped for warm simplex repair.
    #[cfg(test)]
    fn primal_push(&mut self, tol: f64, ctl: &Control<'_>) -> Result<usize, String> {
        self.primal_push_with_budget(tol, ctl, ctl)
    }

    /// Returns the number of nonbasics snapped for warm simplex repair.
    fn primal_push_with_budget(
        &mut self,
        tol: f64,
        ctl: &Control<'_>,
        push_ctl: &Control<'_>,
    ) -> Result<usize, String> {
        check_control(ctl)?;
        if push_ctl.is_stopped() {
            return Ok(self.snap_nonbasics());
        }
        let lock_priced_basics = self.base.iter().any(|&j| self.z[j] != 0.);
        let mut pending: Vec<_> = self
            .nonbase
            .iter()
            .copied()
            .filter(|&j| !self.at_bound(j))
            .collect();
        if xo_profile() {
            eprintln!(
                "crossover primal_push: interior_nonbasics={}",
                pending.len()
            );
        }
        // The primal phase uses only CSC. Updating the row partition at each
        // exchange repeatedly searches long linking rows for the old slot.
        // Rebuild once on demand if cleanup subsequently needs a tableau row.
        let init_pending = pending.len();
        let t_joint = xo_profile().then(Instant::now);
        if pending.len() >= UPDATE_WINDOW {
            // Leave half a primal tolerance of Harris headroom on basics moved
            // by upfront joint batches so subsequent serial pushes do not
            // immediately collide with boundary-drifted slacks.
            self.joint_primal_push_batches(&mut pending, 0.5 * tol, ctl, push_ctl)?;
            if let Some(t0) = t_joint {
                eprintln!(
                    "crossover primal_push joint: retired={}/{}, elapsed={:.3}s",
                    init_pending - pending.len(),
                    init_pending,
                    t0.elapsed().as_secs_f64()
                );
            }
            if pending.is_empty() {
                return Ok(0);
            }
            self.partition_dirty = true;
        } else if self.large_partition() && !pending.is_empty() {
            self.partition_dirty = true;
        }
        let col_nnz = |j: usize| -> usize {
            if j < self.matrix.num_col {
                self.matrix.a_start[j + 1] - self.matrix.a_start[j]
            } else {
                1
            }
        };
        let cmp_primal = |&a: &usize, &b: &usize| {
            (self.x[b] - self.nearest_bound(b))
                .abs()
                .total_cmp(&(self.x[a] - self.nearest_bound(a)).abs())
                .then_with(|| self.weight[b].total_cmp(&self.weight[a]))
                .then_with(|| col_nnz(a).cmp(&col_nnz(b)))
                .then(a.cmp(&b))
        };
        if self.threads > 1 && pending.len() >= PARALLEL_SCAN_MIN {
            pending.par_sort_unstable_by(cmp_primal);
        } else {
            pending.sort_unstable_by(cmp_primal);
        }
        let (mut pivot_level, mut pass, mut final_refactored) = (0usize, 0usize, false);
        let prof = xo_profile();
        let (
            mut total_calls,
            mut total_pushed,
            mut total_exch,
            mut total_free,
            mut total_small,
            mut total_locked,
            mut total_passes,
        ) = (0usize, 0usize, 0usize, 0usize, 0usize, 0usize, 0usize);
        let (mut sum_pf, mut sum_dir) = (0usize, 0usize);
        let mut micro_buf: Vec<usize> = Vec::new();
        loop {
            total_passes += 1;
            let (pivot_tol, updates_before, lu_before, count) = (
                PUSH_PIVOT_LEVELS[pivot_level],
                self.updates,
                self.lu_builds,
                pending.len(),
            );
            let t_pass = prof.then(Instant::now);
            let (mut deferred, mut locked_deferred) = (Vec::new(), Vec::new());
            // During Pass 1 on wide queues, exchanges open up tight basic slacks
            // and create long stretches of consecutive free pushes. Retire those
            // stretches via AIMD micro-batches (4..=128 per FTRAN) once two
            // consecutive free pushes confirm a free-push regime.
            let enable_micro_batch = pivot_level == 0 && count >= UPDATE_WINDOW;
            let mut free_streak = 0usize;
            let mut micro_batch_sz = 4usize;
            let mut idx = 0usize;
            while idx < pending.len() {
                if (idx & 63) == 0 {
                    check_control(ctl)?;
                    if push_ctl.is_stopped() {
                        if xo_profile() {
                            eprintln!(
                                "crossover primal_push: budget exhausted; snapping remaining nonbasics"
                            );
                        }
                        return Ok(self.snap_nonbasics());
                    }
                }
                if enable_micro_batch && free_streak >= 4 && pending.len() - idx >= 4 {
                    micro_buf.clear();
                    let mut scan = idx;
                    while scan < pending.len() && micro_buf.len() < micro_batch_sz {
                        let cand = pending[scan];
                        if self.inverse[cand] >= 0 && !self.at_bound(cand) {
                            micro_buf.push(cand);
                        }
                        scan += 1;
                    }
                    if micro_buf.len() >= 2 {
                        total_calls += 1;
                        sum_pf += self.factor.pf_index.len();
                        let outcome = self.eval_joint_primal_push(&micro_buf, tol);
                        sum_dir += self.direction.count;
                        self.update_work =
                            self.update_work.saturating_add(self.factor.pf_index.len());
                        match outcome {
                            JointPrimalOutcome::Committed => {
                                let retired = micro_buf.len();
                                total_pushed += retired;
                                total_free += retired;
                                free_streak = free_streak.saturating_add(retired);
                                micro_batch_sz = micro_batch_sz
                                    .saturating_mul(2)
                                    .min(MAX_SERIAL_PRIMAL_MICRO_BATCH);
                                idx = scan;
                                self.refactor_if_due(ctl)?;
                                continue;
                            }
                            JointPrimalOutcome::Blocked { alpha, .. } => {
                                // If a larger micro-batch overshot positive slack,
                                // test one alpha-guided prefix before dropping back
                                // to serial pivoting on the blocking column.
                                let sub_len =
                                    if micro_buf.len() >= 8 && alpha > 0.0 && alpha < 0.75 {
                                        ((micro_buf.len() as f64) * alpha * 0.8) as usize
                                    } else if micro_buf.len() >= 8 {
                                        micro_buf.len() / 2
                                    } else {
                                        0
                                    }
                                    .min(micro_buf.len() / 2);
                                if sub_len >= 2 {
                                    total_calls += 1;
                                    sum_pf += self.factor.pf_index.len();
                                    let sub_out =
                                        self.eval_joint_primal_push(&micro_buf[..sub_len], tol);
                                    sum_dir += self.direction.count;
                                    self.update_work =
                                        self.update_work.saturating_add(self.factor.pf_index.len());
                                    if matches!(sub_out, JointPrimalOutcome::Committed) {
                                        total_pushed += sub_len;
                                        total_free += sub_len;
                                        // Advance `idx` past the exact committed prefix in `pending`.
                                        let last_committed = micro_buf[sub_len - 1];
                                        while idx < scan {
                                            let done = pending[idx] == last_committed;
                                            idx += 1;
                                            if done {
                                                break;
                                            }
                                        }
                                        micro_batch_sz =
                                            (sub_len * 2).clamp(4, MAX_SERIAL_PRIMAL_MICRO_BATCH);
                                        self.refactor_if_due(ctl)?;
                                        continue;
                                    }
                                }
                                micro_batch_sz = (micro_batch_sz / 2).max(4);
                                free_streak = 0;
                            }
                        }
                    }
                }
                let j = pending[idx];
                idx += 1;
                if self.inverse[j] < 0 || self.at_bound(j) {
                    continue;
                }
                total_calls += 1;
                sum_pf += self.factor.pf_index.len();
                let u_before = self.updates;
                let l_before = self.lu_builds;
                match self.try_primal_push(j, tol, lock_priced_basics, pivot_tol, ctl)? {
                    PrimalPushStatus::Pushed => {
                        total_pushed += 1;
                        if self.updates != u_before || self.lu_builds != l_before {
                            total_exch += 1;
                            free_streak = 0;
                            micro_batch_sz = (micro_batch_sz / 2).max(4);
                        } else {
                            total_free += 1;
                            free_streak += 1;
                        }
                    }
                    PrimalPushStatus::BlockedSmallPivot => {
                        total_small += 1;
                        free_streak = 0;
                        deferred.push(j);
                    }
                    PrimalPushStatus::BlockedLockedBasic => {
                        total_locked += 1;
                        free_streak = 0;
                        locked_deferred.push(j);
                    }
                }
                sum_dir += self.direction.count;
            }
            if let Some(t0) = t_pass {
                eprintln!(
                    "crossover primal_push pass {total_passes} (tol={pivot_tol:.0e}): in={count} exch={total_exch} free={total_free} small={} locked={} updates={} lu={} avg_pf={:.0} avg_dir={:.0} elapsed={:.3}s",
                    deferred.len(),
                    locked_deferred.len(),
                    self.updates,
                    self.lu_builds - lu_before,
                    sum_pf as f64 / total_calls.max(1) as f64,
                    sum_dir as f64 / total_calls.max(1) as f64,
                    t0.elapsed().as_secs_f64()
                );
            }
            if self.updates != updates_before || self.lu_builds != lu_before {
                deferred.extend(locked_deferred);
            }
            // Each successful push removes its variable from the queue.
            // Refresh accumulated FT updates and progressively relax the pivot
            // threshold (1e-5 -> 1e-8 -> 1e-10) before giving up and snapping.
            if !self.advance_push_level(
                deferred.len(),
                count,
                &mut pivot_level,
                &mut pass,
                &mut final_refactored,
                ctl,
                push_ctl,
            )? {
                break;
            }
            pending = deferred;
        }
        if prof {
            eprintln!(
                "crossover primal_push detail: passes={total_passes} calls={total_calls} pushed={total_pushed} exch={total_exch} free={total_free} small={total_small} locked={total_locked} avg_pf={:.0} avg_dir={:.0}",
                sum_pf as f64 / total_calls.max(1) as f64,
                sum_dir as f64 / total_calls.max(1) as f64,
            );
        }
        // Keep the basis. Warm simplex reconstructs the basic values from
        // these nonbasic sides before repairing any primal infeasibility.
        check_control(ctl)?;
        Ok(self.snap_nonbasics())
    }

    fn snap_nonbasics(&mut self) -> usize {
        let mut snapped = 0;
        for &j in &self.nonbase {
            if !self.at_bound(j) {
                self.x[j] = self.nearest_bound(j);
                snapped += 1;
            }
        }
        snapped
    }

    fn recompute_primal(&mut self) {
        #[cfg(test)]
        {
            self.full_primal_solves += 1;
        }
        self.solve_basic_primal();
        for (p, &j) in self.base.iter().enumerate() {
            self.x[j] = self.direction.array[p];
        }
    }

    fn recompute_dual(&mut self) {
        #[cfg(test)]
        {
            self.full_dual_solves += 1;
        }
        self.solve_basic_dual();
        self.y.copy_from_slice(&self.direction.array);
        if self.threads > 1 && self.z.len() >= PARALLEL_SCAN_MIN {
            let (matrix, cost, y) = (&self.matrix, &self.cost, &self.y);
            self.z.par_iter_mut().enumerate().for_each(|(j, zj)| {
                *zj = shifted_price_from(matrix, j, cost[j], y);
            });
        } else {
            for j in 0..self.z.len() {
                self.z[j] = self.shifted_price(j, self.cost[j], &self.y);
            }
        }
    }

    fn vertex_residuals(&self, tol: &Tolerances) -> VertexResiduals {
        let mut result = VertexResiduals::default();
        let mut equality = vec![0.0; self.base.len()];
        for j in 0..self.x.len() {
            let xj = self.x[j];
            if !xj.is_finite() || !self.z[j].is_finite() {
                (result.primal_max, result.dual_max) = (f64::INFINITY, f64::INFINITY);
                continue;
            }
            if xj != 0.0 {
                self.matrix.axpy_col(j, xj, &mut equality);
            }
            let b = self.bounds[j];
            let primal = (b.lb - xj).max(xj - b.ub);
            let basic = self.inverse[j] < 0;
            let dual = if basic {
                self.z[j].abs()
            } else {
                self.dual_violation_at(j, self.z[j])
            };
            // Simplex prices basic bound violations and nonbasic reduced costs.
            // Equality residuals and basic prices also enter the certificate maxima.
            result.primal_count += usize::from(basic && primal > tol.primal_tol);
            result.dual_count += usize::from(!basic && dual > tol.dual_tol);
            result.primal_max = result.primal_max.max(primal);
            result.dual_max = result.dual_max.max(dual);
        }
        for value in equality {
            result.primal_max = if value.is_finite() {
                result.primal_max.max(value.abs())
            } else {
                f64::INFINITY
            };
        }
        result
    }

    /// Validate both solves before moving either point. BTRAN occupies the
    /// FT scratch vector until pivot() collects the entering column there.
    fn finish_cleanup_pivot(
        &mut self,
        p: usize,
        j: usize,
        bound: f64,
        allow_refactor: bool,
        ctl: &Control<'_>,
    ) -> Result<CleanupStep, String> {
        let row_pivot = self.row.array[self.inverse[j] as usize];
        let col_pivot = self.direction.array[p];
        let leaving = self.base[p];
        let (delta, step) = ((self.x[leaving] - bound) / col_pivot, self.z[j] / row_pivot);
        if !allow_refactor {
            let slot = usize::try_from(self.inverse[j])
                .map_err(|_| "Crossover entering variable is basic")?;
            // Preserve `self.raw` (BTRAN vector) until after y update; perform FT
            // update on a scratch copy only after updating y, or check via `raw`
            // after updating y/z? Update `y` first only if FT succeeds — save `y`
            // delta via `self.raw`, check FT update with a clean column first.
            let mut col = SparseVec::new(self.base.len());
            self.matrix.collect_col(j, &mut col);
            if self.factor.update(&mut col, p).is_err() {
                return Ok(CleanupStep::Blocked(
                    "Cleanup exchange rejected without refactor",
                ));
            }
            for &r in &self.raw.index[..self.raw.count] {
                self.y[r] += step * self.raw.array[r];
            }
            for &s in &self.row.index[..self.row.count] {
                self.z[self.nonbase[s]] -= step * self.row.array[s];
            }
            (self.z[leaving], self.z[j]) = (-step, 0.0);
            self.move_primal(j, delta);
            self.x[leaving] = bound;
            self.exchange(p, slot);
            if !self.partition_dirty {
                self.matrix.update_partition(slot, j, leaving);
            }
            self.updates += 1;
            self.update_work = self
                .update_work
                .saturating_add(col.count + self.factor.pf_index.len());
            return Ok(CleanupStep::Advanced { refactored: false });
        }
        for &r in &self.raw.index[..self.raw.count] {
            self.y[r] += step * self.raw.array[r];
        }
        for &slot in &self.row.index[..self.row.count] {
            self.z[self.nonbase[slot]] -= step * self.row.array[slot];
        }
        (self.z[leaving], self.z[j]) = (-step, 0.0);
        self.move_primal(j, delta);
        self.x[leaving] = bound;
        self.pivot(p, j, ctl)?;
        if self.inverse[j] >= 0 {
            return Ok(CleanupStep::Blocked(
                "Cleanup exchange required singular basis repair",
            ));
        }
        Ok(CleanupStep::Advanced {
            refactored: self.updates == 0,
        })
    }

    fn cleanup_leaving(&self, tol: &Tolerances, largest_first: bool) -> Option<usize> {
        let iter = (0..self.base.len()).filter_map(|p| {
            let j = self.base[p];
            let b = self.bounds[j];
            let viol = (b.lb - self.x[j]).max(self.x[j] - b.ub);
            (viol > tol.primal_tol).then_some((p, j, viol))
        });
        if largest_first {
            iter.max_by(|a, b| a.2.total_cmp(&b.2).then_with(|| b.1.cmp(&a.1)))
                .map(|(p, _, _)| p)
        } else {
            iter.min_by_key(|&(_, j, _)| j).map(|(p, _, _)| p)
        }
    }

    fn cleanup_entering(&self, pricing_tol: f64, largest_first: bool) -> Option<usize> {
        let iter = self.nonbase.iter().copied().filter_map(|j| {
            let b = self.bounds[j];
            let viol = if self.x[j] < b.ub && self.z[j] < -pricing_tol {
                -self.z[j]
            } else if self.x[j] > b.lb && self.z[j] > pricing_tol {
                self.z[j]
            } else {
                0.0
            };
            (viol > pricing_tol).then_some((j, viol))
        });
        if largest_first {
            iter.max_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
                .map(|(j, _)| j)
        } else {
            iter.min_by_key(|&(j, _)| j).map(|(j, _)| j)
        }
    }

    fn cleanup_pivot_is_stable(&self, p: usize, j: usize, pivot_tol: f64) -> bool {
        let (row, col) = (
            self.row.array[self.inverse[j] as usize],
            self.direction.array[p],
        );
        let (row_abs, col_abs) = (row.abs(), col.abs());
        if row_abs.min(col_abs) <= pivot_tol || !consistent_pivot(col, row) {
            return false;
        }
        if row_abs.min(col_abs) <= PIVOT_ZERO_TOL {
            let dir_max = sparse_max_abs(&self.direction);
            let row_max = sparse_max_abs(&self.row);
            if col_abs < CLEANUP_REL_PIVOT_TOL * dir_max
                || row_abs < CLEANUP_REL_PIVOT_TOL * row_max
            {
                return false;
            }
        }
        true
    }

    /// With an infeasible true dual, use a zero auxiliary objective. Every
    /// eligible column then ties in the dual ratio test. Keep the true
    /// reduced costs up to date so primal cleanup can resume at feasibility.
    #[allow(clippy::too_many_arguments)]
    fn dual_cleanup_step(
        &mut self,
        p: usize,
        restoration: bool,
        harris_tol: f64,
        pivot_tol: f64,
        allow_refactor: bool,
        ctl: &Control<'_>,
    ) -> Result<CleanupStep, String> {
        let leaving = self.base[p];
        let b = self.bounds[leaving];
        let (bound, sign) = if self.x[leaving] < b.lb {
            (b.lb, 1.0)
        } else {
            (b.ub, -1.0)
        };
        self.tableau_row(p);
        let candidates = self.row.index[..self.row.count].iter().filter_map(|&slot| {
            let (j, a) = (self.nonbase[slot], self.row.array[slot]);
            let movement = self.movement(j);
            if movement == 0
                || a == 0.0
                || (movement != NONBASIC_MOVE_FREE && sign * a * f64::from(movement) >= 0.0)
            {
                return None;
            }
            let ratio = if restoration || movement == NONBASIC_MOVE_FREE {
                0.0
            } else {
                (self.z[j] / (-sign * a)).max(0.0)
            };
            Some((j, ratio, a.abs()))
        });
        // Harris first limits the step using all blockers, then chooses
        // the strongest admissible pivot before that limit.
        let limit = candidates
            .clone()
            .fold(f64::INFINITY, |lim, (_, ratio, a)| {
                lim.min(ratio + harris_tol / a)
            });
        let mut admissible: Vec<_> = candidates
            .filter(|&(_, ratio, a)| a > pivot_tol && ratio <= limit)
            .collect();
        // Try the strongest first. If fresh forward and backward solves
        // disagree, another Harris-admissible column may still be stable.
        admissible.sort_unstable_by(|l, r| r.2.total_cmp(&l.2).then(l.0.cmp(&r.0)));
        std::mem::swap(&mut self.raw, &mut self.direction);
        for (j, _, _) in admissible {
            check_control(ctl)?;
            self.column(j);
            if self.cleanup_pivot_is_stable(p, j, pivot_tol) {
                return self.finish_cleanup_pivot(p, j, bound, allow_refactor, ctl);
            }
            if self.updates != 0 {
                break;
            }
        }
        Ok(CleanupStep::Blocked(
            "Dual crossover cleanup has no stable blocker",
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn primal_cleanup_step(
        &mut self,
        j: usize,
        tol: &Tolerances,
        pivot_tol: f64,
        bland: bool,
        allow_refactor: bool,
        ctl: &Control<'_>,
    ) -> Result<CleanupStep, String> {
        let direction = -self.z[j].signum();
        let b = self.bounds[j];
        let target = if direction > 0.0 { b.ub } else { b.lb };
        self.column(j);
        let blocker = match self.primal_blocker(
            direction,
            (target - self.x[j]).abs(),
            tol.primal_tol * 0.1,
            pivot_tol,
            bland,
        ) {
            Ok(blocker) => blocker,
            Err(SmallPivot) => return Ok(CleanupStep::Blocked("Small primal cleanup pivot")),
        };
        if let Some((p, bound)) = blocker {
            std::mem::swap(&mut self.raw, &mut self.direction);
            self.tableau_row(p);
            std::mem::swap(&mut self.raw, &mut self.direction);
            if !self.cleanup_pivot_is_stable(p, j, pivot_tol) {
                return Ok(CleanupStep::Blocked("Unstable primal cleanup pivot"));
            }
            return self.finish_cleanup_pivot(p, j, bound, allow_refactor, ctl);
        } else if target.is_finite() {
            self.move_primal(j, target - self.x[j]);
            self.x[j] = target;
        } else {
            return Ok(CleanupStep::Blocked(
                "Crossover cleanup has no stable primal blocker",
            ));
        }
        Ok(CleanupStep::Advanced { refactored: false })
    }

    fn refresh_vertex(&mut self) {
        // A singular-column repair may have displaced a superbasic. Restore
        // its bound before solving for the basic values and true prices.
        for &j in &self.nonbase {
            self.x[j] = self.nearest_bound(j);
        }
        self.recompute_primal();
        self.recompute_dual();
    }

    fn vertex_y_max(&self) -> f64 {
        let mut y_max = 0.0_f64;
        for &v in &self.y {
            if !v.is_finite() {
                return f64::INFINITY;
            }
            y_max = y_max.max(v.abs());
        }
        y_max
    }

    /// Classify post-push/post-quick-cleanup basis conditioning relative to the
    /// initial IPM seed so catastrophic dual or primal blowups (such as a
    /// near-singular pivot exploding `original_dual_max` to `1e8+`) are detected
    /// and numerically pruned before entering warm simplex cleanup.
    fn vertex_condition(&self, tol: &Tolerances, v: &VertexResiduals) -> VertexCondition {
        let y_max = self.vertex_y_max();
        if !v.primal_max.is_finite() || !v.dual_max.is_finite() || !y_max.is_finite() {
            return VertexCondition::Catastrophic;
        }
        let dual_ref = 1.0_f64
            .max(self.seed_scale.dual_max)
            .max(self.seed_scale.y_max)
            .max(self.seed_scale.cost_max);
        let primal_ref = 1.0_f64
            .max(self.seed_scale.primal_max)
            .max(self.seed_scale.x_max);
        let dual_infeas = v.dual_max > tol.dual_tol && v.dual_count > 0;
        let primal_infeas = v.primal_max > tol.primal_tol && v.primal_count > 0;
        if (dual_infeas
            && (v.dual_max > COND_CATASTROPHIC_FACTOR * dual_ref
                || y_max > COND_CATASTROPHIC_FACTOR * dual_ref))
            || (primal_infeas && v.primal_max > COND_CATASTROPHIC_FACTOR * primal_ref)
        {
            VertexCondition::Catastrophic
        } else if (dual_infeas
            && (v.dual_max > COND_DEGRADED_FACTOR * dual_ref
                || y_max > COND_DEGRADED_FACTOR * dual_ref))
            || (primal_infeas && v.primal_max > COND_DEGRADED_FACTOR * primal_ref)
        {
            VertexCondition::Degraded
        } else {
            VertexCondition::Healthy
        }
    }

    /// Attempt targeted IPX `InverseSearch` basis repair followed by strict
    /// pivot-threshold numerical pruning on an ill-conditioned post-push vertex:
    /// replaces only the near-singular structural columns with logical slacks
    /// while preserving the rest of the basis.
    fn repair_ill_conditioned_vertex(
        &mut self,
        tol: &Tolerances,
        ctl: &Control<'_>,
        v: &mut VertexResiduals,
    ) -> Result<VertexCondition, String> {
        let orig_cond = self.vertex_condition(tol, v);
        if self.structural_basic_count() == 0 {
            return Ok(orig_cond);
        }
        if orig_cond == VertexCondition::Healthy {
            if v.primal_max <= tol.primal_tol && v.dual_max <= tol.dual_tol {
                return Ok(VertexCondition::Healthy);
            }
            // On zero-objective (`c = 0`) LPs, residual-only checks can report
            // `Healthy` even when `||B^-1|| >= 1e5`. Check with `inverse_search`
            // and apply targeted single-column repair if needed.
            let needs_repair = match self.inverse_search() {
                Some((_, _, pivot)) => pivot.abs() >= BASIS_REPAIR_THRESHOLD,
                None => true,
            };
            if !needs_repair {
                return Ok(VertexCondition::Healthy);
            }
            let orig_base = self.base.clone();
            let orig_nonbase = self.nonbase.clone();
            let orig_x = self.x.clone();
            let orig_y = self.y.clone();
            let orig_z = self.z.clone();
            if matches!(
                self.repair_basis_inverse(ctl)?,
                BasisRepairOutcome::Clean { repairs } if repairs > 0
            ) {
                self.refresh_vertex();
                let repaired_v = self.vertex_residuals(tol);
                if self.vertex_condition(tol, &repaired_v) == VertexCondition::Healthy {
                    *v = repaired_v;
                    return Ok(VertexCondition::Healthy);
                }
            }
            self.restore_partition(&orig_base, &orig_nonbase);
            (self.x, self.y, self.z) = (orig_x, orig_y, orig_z);
            self.refactor(ctl)?;
            return Ok(VertexCondition::Healthy);
        }
        if xo_profile() {
            eprintln!(
                "crossover vertex conditioning: {orig_cond:?} (primal_max={:.3e}, dual_max={:.3e}, y_max={:.3e}); attempting targeted inverse repair & numerical pruning",
                v.primal_max,
                v.dual_max,
                self.vertex_y_max()
            );
        }
        let orig_base = self.base.clone();
        let orig_nonbase = self.nonbase.clone();
        let orig_x = self.x.clone();
        let orig_y = self.y.clone();
        let orig_z = self.z.clone();
        let mut best_cond = orig_cond;
        let mut best_score = v.dual_max.max(v.primal_max).max(self.vertex_y_max());
        let mut best_state: Option<(
            Vec<usize>,
            Vec<usize>,
            Vec<f64>,
            Vec<f64>,
            Vec<f64>,
            VertexResiduals,
        )> = None;
        // Try targeted single-column `InverseSearch` repair before blunt global
        // strict-threshold re-factorization so well-conditioned columns are kept.
        if matches!(
            self.repair_basis_inverse(ctl)?,
            BasisRepairOutcome::Clean { repairs } if repairs > 0
        ) {
            self.refresh_vertex();
            let repaired_v = self.vertex_residuals(tol);
            let repaired_cond = self.vertex_condition(tol, &repaired_v);
            let repaired_score = repaired_v
                .dual_max
                .max(repaired_v.primal_max)
                .max(self.vertex_y_max());
            if repaired_cond == VertexCondition::Healthy {
                if xo_profile() {
                    eprintln!(
                        "crossover vertex inverse repair accepted (primal_max={:.3e}, dual_max={:.3e}, y_max={:.3e})",
                        repaired_v.primal_max,
                        repaired_v.dual_max,
                        self.vertex_y_max()
                    );
                }
                *v = repaired_v;
                return Ok(VertexCondition::Healthy);
            }
            if repaired_score.is_finite() && repaired_score < best_score {
                best_score = repaired_score;
                best_cond = repaired_cond;
                best_state = Some((
                    self.base.clone(),
                    self.nonbase.clone(),
                    self.x.clone(),
                    self.y.clone(),
                    self.z.clone(),
                    repaired_v,
                ));
            }
        }
        for abs_tol in [1e-4, 1e-2] {
            check_control(ctl)?;
            self.restore_partition(&orig_base, &orig_nonbase);
            let res = self.refactor_with_initial_thresholds(abs_tol, 0.5, 0.25 * abs_tol, ctl);
            if res.is_err() {
                continue;
            }
            self.refresh_vertex();
            let pruned_v = self.vertex_residuals(tol);
            let pruned_cond = self.vertex_condition(tol, &pruned_v);
            let pruned_score = pruned_v
                .dual_max
                .max(pruned_v.primal_max)
                .max(self.vertex_y_max());
            if pruned_cond == VertexCondition::Healthy {
                if xo_profile() {
                    eprintln!(
                        "crossover vertex pruning accepted (abs_tol={abs_tol:.0e}, primal_max={:.3e}, dual_max={:.3e}, y_max={:.3e})",
                        pruned_v.primal_max,
                        pruned_v.dual_max,
                        self.vertex_y_max()
                    );
                }
                *v = pruned_v;
                return Ok(VertexCondition::Healthy);
            }
            if pruned_score.is_finite() && pruned_score < best_score {
                best_score = pruned_score;
                best_cond = pruned_cond;
                best_state = Some((
                    self.base.clone(),
                    self.nonbase.clone(),
                    self.x.clone(),
                    self.y.clone(),
                    self.z.clone(),
                    pruned_v,
                ));
            }
        }
        if let Some((b, nb, x, y, z, bv)) = best_state {
            self.restore_partition(&b, &nb);
            (self.x, self.y, self.z) = (x, y, z);
            *v = bv;
            if xo_profile() {
                eprintln!(
                    "crossover vertex pruning improved to {best_cond:?} (primal_max={:.3e}, dual_max={:.3e}, y_max={:.3e})",
                    v.primal_max,
                    v.dual_max,
                    self.vertex_y_max()
                );
            }
        } else {
            self.restore_partition(&orig_base, &orig_nonbase);
            (self.x, self.y, self.z) = (orig_x, orig_y, orig_z);
        }
        Ok(best_cond)
    }

    fn preferred_cleanup(&self, tol: &Tolerances, v: &VertexResiduals) -> CleanupMethod {
        if v.dual_count == 0 && v.primal_count > 100 {
            return CleanupMethod::DualPhaseTwo;
        }
        // If one side is already near-feasible (within 10x tolerance) while the
        // other has large violations (> 100x tolerance), prefer the near-feasible
        // side regardless of tiny sub-10x residual counts (e.g. datt256 had
        // dual_max=1.5e-7 with 34k tiny residuals vs primal_max=3.2e3, so
        // cleanup_dual starts straight in Phase 2 while cleanup_primal stalls).
        if v.dual_max <= 10.0 * tol.dual_tol && v.primal_max > 100.0 * tol.primal_tol {
            return CleanupMethod::Dual;
        }
        if v.primal_max <= 10.0 * tol.primal_tol && v.dual_max > 100.0 * tol.dual_tol {
            return CleanupMethod::Primal;
        }
        if v.dual_count.saturating_mul(4) < v.primal_count
            || (self.base.len() >= LARGE_BASIS_ROWS
                && v.primal_count >= 50
                && v.dual_count.saturating_mul(2) < v.primal_count)
        {
            return CleanupMethod::Dual;
        }
        if v.primal_count.saturating_mul(4) < v.dual_count {
            return CleanupMethod::Primal;
        }
        let primal_first = if v.primal_max > tol.primal_tol || v.dual_max > tol.dual_tol {
            v.primal_max / tol.primal_tol < v.dual_max / tol.dual_tol
        } else {
            (self.matrix.num_col > 0 && self.matrix.num_row / self.matrix.num_col >= 4)
                || self
                    .nonbase
                    .iter()
                    .any(|&j| !self.bounds[j].is_fixed() && self.z[j].abs() <= tol.dual_tol)
        };
        if primal_first {
            CleanupMethod::Primal
        } else {
            CleanupMethod::Dual
        }
    }

    fn handoff_preference(&self, tol: &Tolerances, v: &VertexResiduals) -> CleanupMethod {
        let preferred = self.preferred_cleanup(tol, v);
        if xo_profile() {
            let method = if preferred == CleanupMethod::Primal {
                "primal"
            } else {
                "dual"
            };
            eprintln!(
                "crossover vertex: structural_basics={}/{}, primal_infeas={}, dual_infeas={}, original_primal_max={:.3e}, original_dual_max={:.3e}, preferred_cleanup={method}",
                self.structural_basic_count(),
                self.base.len(),
                v.primal_count,
                v.dual_count,
                v.primal_max,
                v.dual_max
            );
        }
        preferred
    }

    fn prepare_vertex(&mut self, ctl: &Control<'_>) -> Result<(), String> {
        // The large-basis path certifies this vertex immediately or passes
        // the IDs to simplex, which builds its own LU. Use the maintained
        // factors for this last solve instead of rebuilding the same basis twice.
        if self.updates != 0 && self.base.len() < LARGE_BASIS_ROWS {
            self.refactor(ctl)?;
        }
        self.refresh_vertex();
        check_control(ctl)
    }

    fn quick_cleanup_from_vertex(
        &mut self,
        tol: &Tolerances,
        ctl: &Control<'_>,
    ) -> Result<QuickCleanup, String> {
        self.quick_cleanup_with_limits(tol, QUICK_CLEANUP_LIMIT, true, false, ctl)
    }

    fn quick_cleanup_with_limits(
        &mut self,
        tol: &Tolerances,
        max_steps: usize,
        allow_refactor: bool,
        largest_first: bool,
        ctl: &Control<'_>,
    ) -> Result<QuickCleanup, String> {
        let (mut refresh, mut pricing_tol, mut pivot_level, mut degenerate_steps, mut bland) =
            (true, tol.dual_tol, 0, 0, false);
        for step_count in 1..=max_steps {
            check_control(ctl)?;
            if refresh && step_count > 1 {
                self.refresh_vertex();
            }
            let use_largest = largest_first && !bland;
            let leaving = self.cleanup_leaving(tol, use_largest);
            let mut entering = self.cleanup_entering(pricing_tol, use_largest);
            // At an otherwise optimal vertex, reprice an unsupported sign
            // before attempting roundoff repair. Use the tighter pricing
            // through the ensuing pivots, whose effects can reach other columns.
            if refresh
                && leaving.is_none()
                && entering.is_none()
                && pricing_tol > SUPPORT_PRICING_TOL
                && self.nonbase.iter().any(|&j| {
                    let b = self.bounds[j];
                    (!b.ub.is_finite() && self.z[j] < -SUPPORT_PRICING_TOL)
                        || (!b.lb.is_finite() && self.z[j] > SUPPORT_PRICING_TOL)
                })
            {
                pricing_tol = SUPPORT_PRICING_TOL;
                entering = self.cleanup_entering(pricing_tol, use_largest);
            }
            let pivot_tol = CLEANUP_PIVOT_LEVELS[pivot_level];
            let step = if let Some(p) = leaving {
                degenerate_steps = 0;
                if !allow_refactor && self.is_refactor_due() {
                    return Ok(QuickCleanup::Handoff(step_count));
                }
                self.dual_cleanup_step(
                    p,
                    entering.is_some(),
                    tol.dual_tol * 0.1,
                    pivot_tol,
                    allow_refactor,
                    ctl,
                )?
            } else if let Some(j) = entering {
                if !allow_refactor && self.is_refactor_due() {
                    return Ok(QuickCleanup::Handoff(step_count));
                }
                let previous = self.x[j];
                let step =
                    self.primal_cleanup_step(j, tol, pivot_tol, bland, allow_refactor, ctl)?;
                if matches!(step, CleanupStep::Advanced { .. }) {
                    degenerate_steps = if (self.x[j] - previous).abs() <= tol.primal_tol {
                        degenerate_steps + 1
                    } else {
                        0
                    };
                    // Reprice on a fresh LU before continuing a long string
                    // of zero-length primal pivots. Keep Bland pricing on
                    // the recovered basis to break degenerate Harris ties.
                    if degenerate_steps >= UPDATE_WINDOW && !bland {
                        if !allow_refactor {
                            return Ok(QuickCleanup::Handoff(step_count));
                        }
                        self.refactor(ctl)?;
                        (refresh, bland) = (true, true);
                        continue;
                    }
                }
                step
            } else if refresh {
                let mut v = self.vertex_residuals(tol);
                if !allow_refactor
                    && self.updates != 0
                    && v.primal_count == 0
                    && v.dual_count == 0
                    && (v.primal_max > tol.primal_tol || v.dual_max > tol.dual_tol)
                {
                    // All bounds and reduced costs are clean; only accumulated FT
                    // drift remains. One fresh LU resolves equality/dual residuals
                    // without paying for a full warm-simplex handoff.
                    if self
                        .refactor_with_initial_thresholds(1e-10, 0.25, 1e-10, ctl)
                        .is_ok()
                    {
                        self.refresh_vertex();
                        v = self.vertex_residuals(tol);
                    }
                }
                return Ok(
                    if v.primal_max > tol.primal_tol || v.dual_max > tol.dual_tol {
                        QuickCleanup::Handoff(step_count)
                    } else {
                        QuickCleanup::Candidate(step_count)
                    },
                );
            } else {
                if allow_refactor && self.updates != 0 {
                    self.refactor(ctl)?;
                }
                refresh = true;
                continue;
            };
            match step {
                CleanupStep::Advanced { refactored } => refresh = refactored,
                CleanupStep::Blocked(_) => {
                    if !allow_refactor {
                        return Ok(QuickCleanup::Handoff(step_count));
                    }
                    // Retry incremental prices and values at the same cutoff
                    // first. Only a stall on fresh solves admits weaker pivots.
                    // Reprice both sides to select the next cleanup method.
                    if refresh && self.updates == 0 {
                        if pivot_level + 1 == CLEANUP_PIVOT_LEVELS.len() {
                            return Ok(QuickCleanup::Handoff(step_count));
                        }
                        pivot_level += 1;
                    }
                    self.refactor(ctl)?;
                    refresh = true;
                }
            }
        }
        Ok(QuickCleanup::Handoff(max_steps))
    }

    fn recover_vertex(
        lp: &LpModel,
        seed: &CrossoverSeed,
        tol: &Tolerances,
        ctl: &Control<'_>,
    ) -> Result<(Self, QuickCleanup, CleanupMethod), String> {
        let mut state = Crossover::new(lp, seed, ctl)?;
        let closed = state.profile_phase("parallel_push", |s| s.push_parallel_columns(ctl))?;
        let solved_face = if closed >= LARGE_BASIS_ROWS
            && closed >= lp.num_col / 4
            && (0..lp.num_col).any(|j| !state.at_bound(j))
        {
            state.profile_phase("face_cleanup", |s| s.solve_restricted_face(lp, tol, ctl))
        } else {
            false
        };
        if closed > 0 && xo_profile() {
            eprintln!("crossover paired endpoints={closed}, restricted solution={solved_face}");
        }
        let (quick, preferred) = state.crash_and_push(lp, tol, ctl, ctl)?;
        Ok((state, quick, preferred))
    }

    /// Check whether crash already found an optimal partition. On a
    /// degenerate face the interior seed can disagree with this vertex at
    /// thousands of coordinates. Two basis solves can avoid those pushes.
    fn try_crash_vertex(&mut self, lp: &LpModel, tol: &Tolerances) -> bool {
        let costs: Vec<_> = self.base.iter().map(|&j| self.cost[j]).collect();
        copy_solve_rhs(&mut self.direction, &costs);
        self.factor.btran(&mut self.direction, self.btran_density);
        let y = self.direction.array.clone();
        let (mut x, mut rhs, mut z) = (
            vec![0.; self.x.len()],
            vec![0.; self.base.len()],
            vec![0.; self.z.len()],
        );
        if self.threads > 1 && self.nonbase.len() >= PARALLEL_SCAN_MIN {
            let (matrix, cost, bounds, sx) = (&self.matrix, &self.cost, &self.bounds, &self.x);
            let evaluated: Option<Vec<(usize, f64, f64)>> = self
                .nonbase
                .par_iter()
                .map(|&j| {
                    let price = shifted_price_from(matrix, j, cost[j], &y);
                    let b = bounds[j];
                    let xj = if price > tol.dual_tol {
                        b.lb
                    } else if price < -tol.dual_tol {
                        b.ub
                    } else if b.lb.is_finite()
                        && (!b.ub.is_finite() || sx[j] - b.lb <= b.ub - sx[j])
                    {
                        b.lb
                    } else if b.ub.is_finite() {
                        b.ub
                    } else {
                        0.0
                    };
                    (price.is_finite() && xj.is_finite()).then_some((j, price, xj))
                })
                .collect();
            let Some(evaluated) = evaluated else {
                return false;
            };
            for (j, price, xj) in evaluated {
                z[j] = price;
                x[j] = xj;
                if xj != 0. {
                    self.matrix.axpy_col(j, -xj, &mut rhs);
                }
            }
        } else {
            for &j in &self.nonbase {
                let price = self.shifted_price(j, self.cost[j], &y);
                let b = self.bounds[j];
                z[j] = price;
                x[j] = if price > tol.dual_tol {
                    b.lb
                } else if price < -tol.dual_tol {
                    b.ub
                } else {
                    self.nearest_bound(j)
                };
                if !price.is_finite() || !x[j].is_finite() {
                    return false;
                }
                if x[j] != 0. {
                    self.matrix.axpy_col(j, -x[j], &mut rhs);
                }
            }
        }
        copy_solve_rhs(&mut self.direction, &rhs);
        self.factor.ftran(&mut self.direction, self.ftran_density);
        for (p, &j) in self.base.iter().enumerate() {
            x[j] = self.direction.array[p];
            let b = self.bounds[j];
            if !x[j].is_finite() || b.lb - x[j] > tol.primal_tol || x[j] - b.ub > tol.primal_tol {
                return false;
            }
        }
        // Verify against the original matrix before releasing the dropped
        // point. Failure leaves every subsequent push at the original seed.
        let col_value = &x[..lp.num_col];
        if self
            .base
            .iter()
            .any(|&j| j >= lp.num_col && y[j - lp.num_col].abs() > tol.dual_tol)
            || super::form::verify_primal_dual(
                lp,
                col_value,
                &y,
                &z[..lp.num_col],
                super::form::original_objective(lp, col_value),
                tol,
            )
            .is_err()
        {
            return false;
        }
        (self.x, self.y, self.z) = (x, y, z);
        true
    }

    fn crash_and_push(
        &mut self,
        lp: &LpModel,
        tol: &Tolerances,
        ctl: &Control<'_>,
        crash_ctl: &Control<'_>,
    ) -> Result<(QuickCleanup, CleanupMethod), String> {
        if let Err(error) = self.profile_phase("crash", |s| s.crash(crash_ctl)) {
            check_control(ctl)?;
            if !crash_ctl.is_stopped() {
                return Err(error);
            }
            // Crash may have abandoned a speculative factorization. Restore
            // the factor of the retained partition before either sparse push.
            if xo_profile() {
                eprintln!("crossover crash budget exhausted; rebuilding before pushes");
            }
            // Matching updates the column IDs before it rebuilds the row
            // partition. An interrupt can occur between those two operations.
            self.matrix.rebuild_partition(&self.inverse);
            self.refactor(ctl)?;
        }
        // Pivot remaining fixed equality logicals out of the starting basis and
        // postprocess linearly dependent equality rows before push phases.
        self.profile_phase("pivot_fixed", |s| s.pivot_fixed_variables_out(ctl))?;
        if self.large_partition()
            && self
                .base
                .iter()
                .filter(|&&j| self.z[j] != 0.)
                .chain(self.nonbase.iter().filter(|&&j| !self.at_bound(j)))
                .nth(UPDATE_WINDOW - 1)
                .is_some()
        {
            check_control(ctl)?;
            if self.profile_phase("crash_vertex", |s| s.try_crash_vertex(lp, tol)) {
                check_control(ctl)?;
                return Ok((QuickCleanup::Candidate(0), CleanupMethod::Dual));
            }
        }
        // Crash matching is speculative. Once a valid basis exists, every
        // completed push removes a superbasic or a basic price. The caller's
        // deadline covers those pushes, even if crash used its entire slice.
        self.push_vertex(tol, ctl)
    }

    fn push_vertex(
        &mut self,
        tol: &Tolerances,
        ctl: &Control<'_>,
    ) -> Result<(QuickCleanup, CleanupMethod), String> {
        self.profile_phase("dual_push", |s| {
            s.dual_push_with_budget(tol.dual_tol, ctl, ctl)
        })?;
        let snapped = self.profile_phase("primal_push", |s| {
            s.primal_push_with_budget(tol.primal_tol, ctl, ctl)
        })?;
        let dual_stalled = self.base.iter().any(|&j| self.z[j] != 0.);
        if xo_profile() {
            eprintln!(
                "crossover post_push: snapped_nonbasics={snapped}, priced_basics_remain={dual_stalled}"
            );
        }
        self.profile_phase("prepare_vertex", |s| s.prepare_vertex(ctl))?;
        let mut v = self.vertex_residuals(tol);
        // After many FT updates on a large basis, BTRAN/FTRAN drift can create
        // spurious residual blowups that make a one-sided vertex look two-sided
        // and misclassify `preferred_cleanup`. Refactor once when both sides
        // appear infeasible with large residual drift after many FT updates.
        if self.base.len() >= LARGE_BASIS_ROWS
            && self.updates >= UPDATE_WINDOW
            && v.dual_count > 0
            && v.primal_count > 0
            && ((!dual_stalled && v.dual_max > 100.0 * tol.dual_tol)
                || (snapped == 0 && v.primal_max > 100.0 * tol.primal_tol))
        {
            self.profile_phase("prepare_vertex_refactor", |s| -> Result<(), String> {
                s.refactor(ctl)?;
                s.refresh_vertex();
                Ok(())
            })?;
            v = self.vertex_residuals(tol);
        }
        let mut cond = self.repair_ill_conditioned_vertex(tol, ctl, &mut v)?;
        // If snapping unpushed interior nonbasics injected massive primal
        // infeasibility relative to the IPM seed (even when `x_max` is large),
        // mark the vertex Degraded so warm simplex cleanup uses a tight
        // deterministic budget instead of burning tens of thousands of pivots.
        if cond == VertexCondition::Healthy && snapped > 0 && v.primal_count >= 512 {
            let snap_ref = 1.0_f64
                .max(self.seed_scale.primal_max)
                .max(0.01 * self.seed_scale.x_max);
            if v.primal_max > 1.0e3 * snap_ref {
                cond = VertexCondition::Degraded;
            }
        }
        let quick = if self.base.len() >= LARGE_BASIS_ROWS {
            if v.primal_max <= tol.primal_tol && v.dual_max <= tol.dual_tol {
                QuickCleanup::Candidate(0)
            } else if cond == VertexCondition::Healthy
                && snapped == 0
                && !dual_stalled
                && (v.dual_count == 0 || v.primal_count == 0)
                && self.factor.l_index.len() + self.factor.u_index.len() >= 16_384
            {
                // Reuse the already-factored crossover LU for a short, zero-refactor
                // pure-Phase-2 cleanup burst before paying for a warm-simplex LU rebuild.
                // Snapshot the basis so a non-converged handoff can never degrade it.
                let snap = (
                    self.base.clone(),
                    self.nonbase.clone(),
                    self.x.clone(),
                    self.y.clone(),
                    self.z.clone(),
                );
                let prev_infeas = v.primal_count.saturating_add(v.dual_count);
                let prev_max = v.primal_max.max(v.dual_max);
                let q = self.profile_phase("quick_cleanup", |s| {
                    s.quick_cleanup_with_limits(tol, LARGE_QUICK_CLEANUP_LIMIT, false, true, ctl)
                })?;
                if matches!(q, QuickCleanup::Handoff(steps) if steps > 0) {
                    self.refresh_vertex();
                    let after_v = self.vertex_residuals(tol);
                    let after_infeas = after_v.primal_count.saturating_add(after_v.dual_count);
                    let after_max = after_v.primal_max.max(after_v.dual_max);
                    let lost_clean_side = (v.dual_count == 0 && after_v.dual_count > 0)
                        || (v.primal_count == 0 && after_v.primal_count > 0);
                    if lost_clean_side
                        || !after_max.is_finite()
                        || (after_infeas > prev_infeas && after_max >= prev_max)
                    {
                        self.restore_partition(&snap.0, &snap.1);
                        (self.x, self.y, self.z) = (snap.2, snap.3, snap.4);
                        QuickCleanup::Handoff(0)
                    } else {
                        q
                    }
                } else {
                    q
                }
            } else {
                QuickCleanup::Handoff(0)
            }
        } else if cond == VertexCondition::Healthy
            && snapped == 0
            && !dual_stalled
            && v.primal_count.saturating_add(v.dual_count) <= QUICK_CLEANUP_LIMIT
            && !(v.dual_max > tol.dual_tol
                && self.preferred_cleanup(tol, &v) == CleanupMethod::Primal)
        {
            self.profile_phase("quick_cleanup", |s| s.quick_cleanup_from_vertex(tol, ctl))?
        } else {
            QuickCleanup::Handoff(0)
        };
        if matches!(quick, QuickCleanup::Handoff(steps) if steps > 0) {
            self.refresh_vertex();
        }
        if !matches!(quick, QuickCleanup::Handoff(0) | QuickCleanup::Candidate(0)) {
            v = self.vertex_residuals(tol);
            cond = self.repair_ill_conditioned_vertex(tol, ctl, &mut v)?;
        }
        let preferred = self.handoff_preference(tol, &v);
        self.last_vertex_residuals = v;
        self.last_vertex_condition = cond;
        check_control(ctl)?;
        Ok((quick, preferred))
    }

    fn take_basis(&mut self) -> BasisSnapshot {
        BasisSnapshot {
            num_row: self.matrix.num_row,
            nonbasic_move: self.nonbase.iter().map(|&j| self.movement(j)).collect(),
            base_index: std::mem::take(&mut self.base),
            nonbase_index: std::mem::take(&mut self.nonbase),
        }
    }

    #[cfg(test)]
    fn into_solution(self, lp: &LpModel, basis: BasisSnapshot) -> BasicSolution {
        self.into_unscaled_solution(lp, basis, None)
    }

    fn into_unscaled_solution(
        mut self,
        lp: &LpModel,
        basis: BasisSnapshot,
        scaling: Option<&Scaling>,
    ) -> BasicSolution {
        self.x.truncate(lp.num_col);
        self.z.truncate(lp.num_col);
        if let Some(s) = scaling.filter(|s| s.scaled) {
            for (&cs, (xv, zv)) in s
                .col_scale
                .iter()
                .zip(self.x.iter_mut().zip(self.z.iter_mut()))
            {
                *xv *= cs;
                *zv /= cs;
            }
            for (&rs, yv) in s.row_scale.iter().zip(self.y.iter_mut()) {
                *yv *= rs;
            }
        }
        BasicSolution {
            objective: super::form::original_objective(lp, &self.x),
            row_activity: super::form::original_activities(lp, &self.x),
            col_value: self.x,
            row_dual: self.y,
            col_dual: self.z,
            basis,
        }
    }
}

fn validate_crossover_input(lp: &LpModel, seed: &CrossoverSeed) -> Result<usize, String> {
    let (m, n) = (lp.num_row, lp.num_col);
    let total = n.checked_add(m).ok_or("Crossover dimension overflow")?;
    if m > i32::MAX as usize
        || n > i32::MAX as usize
        || seed.primal.len() != total
        || seed.reduced_cost.len() != total
        || seed.col_weight.len() != total
        || seed.row_dual.len() != m
        || lp.col_cost.len() != n
        || lp.col_lb.len() != n
        || lp.col_ub.len() != n
        || lp.row_lb.len() != m
        || lp.row_ub.len() != m
        || lp.a_start.len() != n + 1
        || lp.a_start.first() != Some(&0)
        || lp.a_start.last() != Some(&lp.a_value.len())
        || lp.a_index.len() != lp.a_value.len()
        || !lp.a_start.is_sorted()
        || lp.a_index.iter().any(|&r| r >= m)
    {
        return Err("Invalid crossover dimensions or CSC matrix".into());
    }
    if !lp.obj_offset.is_finite()
        || lp
            .a_value
            .iter()
            .chain(&lp.col_cost)
            .chain(&seed.primal)
            .chain(&seed.row_dual)
            .chain(&seed.reduced_cost)
            .any(|v| !v.is_finite())
        || seed.col_weight.iter().any(|v| v.is_nan() || *v < 0.0)
    {
        return Err("Nonfinite crossover data or invalid column weight".into());
    }
    Ok(total)
}

fn build_scaled_crossover_input(
    lp: &LpModel,
    seed: &CrossoverSeed,
) -> Option<(Scaling, LpModel, CrossoverSeed)> {
    let total = validate_crossover_input(lp, seed).ok()?;
    let scaling = Scaling::for_model(lp);
    if !scaling.scaled {
        return None;
    }
    let (m, n) = (lp.num_row, lp.num_col);
    let mut scaled_lp = lp.clone();
    scaling.apply(
        m,
        n,
        &scaled_lp.a_start,
        &scaled_lp.a_index,
        &mut scaled_lp.a_value,
        &mut scaled_lp.col_cost,
        &mut scaled_lp.col_lb,
        &mut scaled_lp.col_ub,
        &mut scaled_lp.row_lb,
        &mut scaled_lp.row_ub,
    );
    let (mut primal, mut reduced_cost, mut col_weight) = (
        Vec::with_capacity(total),
        Vec::with_capacity(total),
        Vec::with_capacity(total),
    );
    let mut push_scaled = |idx: usize, scale: f64| {
        primal.push(seed.primal[idx] * scale);
        reduced_cost.push(seed.reduced_cost[idx] / scale);
        let w = seed.col_weight[idx];
        col_weight.push(if w.is_finite() {
            (w * scale).min(f64::MAX)
        } else {
            w
        });
    };
    for j in 0..n {
        push_scaled(j, 1.0 / scaling.col_scale[j]);
    }
    for r in 0..m {
        push_scaled(n + r, scaling.row_scale[r]);
    }
    let row_dual = (0..m)
        .map(|r| seed.row_dual[r] / scaling.row_scale[r])
        .collect();
    let scaled_seed = CrossoverSeed {
        primal,
        row_dual,
        reduced_cost,
        col_weight,
    };
    if validate_crossover_input(&scaled_lp, &scaled_seed).is_err()
        || scaled_lp
            .col_lb
            .iter()
            .zip(&scaled_lp.col_ub)
            .chain(scaled_lp.row_lb.iter().zip(&scaled_lp.row_ub))
            .any(|(&lo, &hi)| lo.is_nan() || hi.is_nan() || lo > hi)
    {
        return None;
    }
    Some((scaling, scaled_lp, scaled_seed))
}

/// Recover and verify an optimal basic solution from an unscaled IPM seed,
/// using the same acceptance gate as the IPM driver.
/// Cancellation, exhausted cleanup, and failed residual checks return `Err`;
/// an interior or uncertified point is never returned as a basic optimum.
pub fn run_crossover(
    lp: &LpModel,
    seed: &CrossoverSeed,
    tol: &Tolerances,
    ctl: &Control<'_>,
) -> Result<BasicSolution, String> {
    crate::verified_crossover(lp, seed, tol, ctl, true).map(|(basic, _)| basic)
}

/// Recover and verify an optimal basic solution from an unscaled IPM seed,
/// optionally running crash, dual push, and primal push in equilibrated
/// scaling coordinates before unscaling and certifying in original units.
pub(crate) fn run_crossover_with_scaling(
    lp: &LpModel,
    seed: &CrossoverSeed,
    tol: &Tolerances,
    ctl: &Control<'_>,
    enable_scaling: bool,
) -> Result<BasicSolution, String> {
    if !tol.primal_tol.is_finite()
        || tol.primal_tol <= 0.0
        || !tol.dual_tol.is_finite()
        || tol.dual_tol <= 0.0
        || !tol.gap_tol.is_finite()
        || tol.gap_tol < 0.0
    {
        return Err("Invalid crossover feasibility tolerances".into());
    }
    let caller_tol = tol;
    let strict_tol = Tolerances {
        primal_tol: caller_tol.primal_tol.min(CERTIFICATE_TOL),
        dual_tol: caller_tol.dual_tol.min(CERTIFICATE_TOL),
        gap_tol: caller_tol.gap_tol.min(CERTIFICATE_TOL),
    };
    let disable_eq_xo = std::env::var_os("ZLP_NO_EQ_XO").is_some_and(|v| v != "0");
    let scaled_attempt = if enable_scaling && !disable_eq_xo {
        build_scaled_crossover_input(lp, seed)
    } else {
        None
    };
    let (mut state, quick, preferred, active_scaling) = if let Some((
        scaling,
        scaled_lp,
        scaled_seed,
    )) = scaled_attempt
    {
        if xo_profile() {
            let extrema = |s: &[f64]| {
                s.iter().fold((f64::INFINITY, 0.0_f64), |(lo, hi), &v| {
                    (lo.min(v), hi.max(v))
                })
            };
            let ((rmin, rmax), (cmin, cmax)) =
                (extrema(&scaling.row_scale), extrema(&scaling.col_scale));
            eprintln!(
                "crossover scaling: active (row_scale=[{rmin:.3e}..{rmax:.3e}], col_scale=[{cmin:.3e}..{cmax:.3e}])"
            );
        }
        match Crossover::recover_vertex(&scaled_lp, &scaled_seed, &strict_tol, ctl) {
            Ok((state, quick, preferred))
                if state.last_vertex_condition != VertexCondition::Catastrophic
                    || matches!(quick, QuickCleanup::Candidate(_)) =>
            {
                (state, quick, preferred, Some(scaling))
            }
            Ok((state, _, _)) => {
                if xo_profile() {
                    eprintln!(
                        "crossover scaling: scaled vertex catastrophically ill-conditioned (primal_max={:.3e}, dual_max={:.3e}); falling back to unscaled crossover",
                        state.last_vertex_residuals.primal_max,
                        state.last_vertex_residuals.dual_max
                    );
                }
                drop((state, scaled_lp, scaled_seed));
                let (state, quick, preferred) =
                    Crossover::recover_vertex(lp, seed, &strict_tol, ctl)?;
                (state, quick, preferred, None)
            }
            Err(error) if ctl.is_stopped() => return Err(error),
            Err(error) => {
                if xo_profile() {
                    eprintln!(
                        "crossover scaling: scaled vertex recovery failed ({error}); falling back to unscaled crossover"
                    );
                }
                drop((scaled_lp, scaled_seed));
                let (state, quick, preferred) =
                    Crossover::recover_vertex(lp, seed, &strict_tol, ctl)?;
                (state, quick, preferred, None)
            }
        }
    } else {
        let (state, quick, preferred) = Crossover::recover_vertex(lp, seed, &strict_tol, ctl)?;
        (state, quick, preferred, None)
    };
    let vertex_cond = state.last_vertex_condition;
    let budget = warm_cleanup_budget(lp.num_row, vertex_cond == VertexCondition::Degraded);
    let handoff_candidate = matches!(quick, QuickCleanup::Handoff(_)) && {
        let v = &state.last_vertex_residuals;
        v.primal_max <= caller_tol.primal_tol && v.dual_max <= caller_tol.dual_tol.max(1e-6)
    };
    if vertex_cond == VertexCondition::Catastrophic
        && !matches!(quick, QuickCleanup::Candidate(_))
        && !handoff_candidate
    {
        return Err(format!(
            "Crossover vertex remains catastrophically ill-conditioned after numerical pruning (primal_max={:.3e}, dual_max={:.3e})",
            state.last_vertex_residuals.primal_max, state.last_vertex_residuals.dual_max
        ));
    }
    let mut basis = state.take_basis();
    // The public crossover also accepts unsorted CSC and duplicate entries.
    // The IPM verifier expects canonical CSC. Preserve the original units
    // and bounds, using the already summed columns in that uncommon case.
    let canonical;
    let certificate_model = if lp.a_index.iter().copied().eq(state
        .matrix
        .a_index
        .iter()
        .map(|&r| r as usize))
    {
        lp
    } else {
        let a_start = std::mem::take(&mut state.matrix.a_start);
        let a_index: Vec<usize> = std::mem::take(&mut state.matrix.a_index)
            .into_iter()
            .map(|r| r as usize)
            .collect();
        let mut a_value = std::mem::take(&mut state.matrix.a_value);
        if let Some(ref s) = active_scaling {
            for c in 0..lp.num_col {
                let cs = s.col_scale[c];
                for k in a_start[c]..a_start[c + 1] {
                    a_value[k] /= s.row_scale[a_index[k]] * cs;
                }
            }
        }
        canonical = LpModel {
            a_start,
            a_index,
            a_value,
            ..lp.clone()
        };
        &canonical
    };
    let (spent, check_candidate) = match quick {
        QuickCleanup::Candidate(steps) => (steps, true),
        QuickCleanup::Handoff(steps) => (steps, handoff_candidate),
    };
    let mut verified_fallback = None;
    if check_candidate {
        let mut candidate =
            state.into_unscaled_solution(certificate_model, basis, active_scaling.as_ref());
        if certify(certificate_model, &mut candidate, &strict_tol, ctl).is_ok() {
            return Ok(candidate);
        }
        if certify_with_strict_support(
            certificate_model,
            &mut candidate,
            &strict_tol,
            caller_tol,
            ctl,
        )
        .is_ok()
        {
            basis = candidate.basis.clone();
            verified_fallback = Some(candidate);
        } else {
            basis = candidate.basis;
        }
    } else {
        // Free the crossover LU before allocating the simplex workspace.
        drop(state);
    }
    if let Some(fallback) = verified_fallback {
        // The recovered vertex already passes OriginalKkt at caller tolerances.
        // Run a brief deterministic-budget polish toward strict CERTIFICATE_TOL;
        // if cleanup stalls or exhausts its polish budget, return the verified vertex.
        let polish_budget = budget.saturating_sub(spent).min(POLISH_ITER_LIMIT);
        if polish_budget == 0 {
            return Ok(fallback);
        }
        let opts = handoff_options(polish_budget, &strict_tol, ctl);
        return match warm_cleanup_with_cert_tol(
            certificate_model,
            basis,
            preferred,
            opts,
            &strict_tol,
            &strict_tol,
            ctl,
        ) {
            Ok(polished) => Ok(polished),
            Err(error) if ctl.is_stopped() => Err(error),
            Err(_) => Ok(fallback),
        };
    }
    simplex_handoff_with_cert_tol(
        certificate_model,
        basis,
        preferred,
        budget.saturating_sub(spent).max(1),
        &strict_tol,
        caller_tol,
        ctl,
    )
}

fn handoff_options(iter_limit: usize, tol: &Tolerances, ctl: &Control<'_>) -> DualSimplexOptions {
    DualSimplexOptions {
        max_iter: iter_limit,
        deadline: ctl.deadline,
        primal_tol: tol.primal_tol,
        dual_tol: tol.dual_tol,
        ..Default::default()
    }
}

#[cfg(test)]
fn simplex_handoff(
    lp: &LpModel,
    basis: BasisSnapshot,
    preferred: CleanupMethod,
    iter_limit: usize,
    tol: &Tolerances,
    ctl: &Control<'_>,
) -> Result<BasicSolution, String> {
    simplex_handoff_with_cert_tol(lp, basis, preferred, iter_limit, tol, tol, ctl)
}

fn simplex_handoff_with_cert_tol(
    lp: &LpModel,
    basis: BasisSnapshot,
    preferred: CleanupMethod,
    iter_limit: usize,
    strict_tol: &Tolerances,
    cert_tol: &Tolerances,
    ctl: &Control<'_>,
) -> Result<BasicSolution, String> {
    // Use a deterministic per-method iteration budget rather than splitting
    // wall-clock time; `ctl.deadline` acts solely as an outer safety ceiling.
    let opts = handoff_options(iter_limit, cert_tol, ctl);
    warm_cleanup_with_cert_tol(lp, basis, preferred, opts, strict_tol, cert_tol, ctl)
}

fn promote_method(attempts: &mut VecDeque<(SimplexMethod, bool)>, method: SimplexMethod) -> bool {
    if let Some(i) = attempts.iter().position(|&(m, _)| m == method) {
        let attempt = attempts.remove(i).unwrap();
        attempts.push_front(attempt);
        true
    } else {
        false
    }
}

fn visit_plateau_basis(seen: &mut [bool], basics: &[usize]) -> bool {
    let mut new_basic = false;
    for &j in basics {
        new_basic |= !std::mem::replace(&mut seen[j], true);
    }
    new_basic
}

#[cfg(test)]
fn warm_cleanup(
    lp: &LpModel,
    basis: BasisSnapshot,
    preferred: CleanupMethod,
    opts: DualSimplexOptions,
    tol: &Tolerances,
    ctl: &Control<'_>,
) -> Result<BasicSolution, String> {
    warm_cleanup_with_cert_tol(lp, basis, preferred, opts, tol, tol, ctl)
}

fn warm_cleanup_with_cert_tol(
    lp: &LpModel,
    mut basis: BasisSnapshot,
    preferred: CleanupMethod,
    mut opts: DualSimplexOptions,
    strict_tol: &Tolerances,
    cert_tol: &Tolerances,
    ctl: &Control<'_>,
) -> Result<BasicSolution, String> {
    check_control(ctl)?;
    // Use the same sparse simplex admission estimate as the IPM recovery path.
    let required = lp
        .num_row
        .saturating_add(lp.num_col)
        .saturating_mul(1024)
        .saturating_add(lp.a_value.len().saturating_mul(128));
    if required > ctl.max_bytes {
        return Err(format!(
            "Warm simplex workspace needs at least {required} bytes"
        ));
    }
    let methods = if preferred == CleanupMethod::Primal {
        [SimplexMethod::Primal, SimplexMethod::Dual]
    } else {
        [SimplexMethod::Dual, SimplexMethod::Primal]
    };
    let mut attempts = [true, false]
        .into_iter()
        .flat_map(|scaled| methods.map(|method| (method, scaled)))
        .collect::<VecDeque<_>>();
    if preferred == CleanupMethod::DualPhaseTwo {
        // Retry a numerical failure in original units before switching methods.
        attempts.swap(1, 2);
    }
    let profile = xo_profile();
    let (mut repriced_support, mut dual_retries_after_primal, mut primal_retries_after_dual) =
        (false, 0usize, 0usize);
    let mut certified_fallback: Option<BasicSolution> = None;
    let (mut dual_limit, mut primal_limit) = (opts.max_iter, opts.max_iter);
    // A plateau retry may move a violation along a chain at unchanged
    // objective. Keep following new basic variables, but yield to primal
    // when another plateau just recycles previously visited columns.
    let mut visited_basics = Vec::new();
    let mut last_error: Option<String> = None;
    while let Some((method, scaled)) = attempts.pop_front() {
        check_control(ctl)?;
        if method != methods[0] || attempts.is_empty() {
            opts.deadline = ctl.deadline;
        }
        (opts.method, opts.enable_scaling) = (method, scaled);
        let primal = method == SimplexMethod::Primal;
        let remaining = if primal { primal_limit } else { dual_limit };
        if remaining == 0 {
            continue;
        }
        opts.max_iter = remaining;
        let start = profile.then(Instant::now);
        let (result, dual) = if primal {
            solve_primal_from_basis(lp, &mut basis, &opts, ctl.cancel)
        } else {
            solve_dual_from_basis(lp, &mut basis, &opts, ctl.cancel)
        };
        if let Some(t0) = start {
            let name = if primal { "primal" } else { "dual" };
            let p = &result.profile;
            let counts = p
                .warm_infeasibilities
                .map_or_else(|| "unavailable".into(), |(pr, du)| format!("{pr}/{du}"));
            eprintln!(
                "crossover cleanup_{name}: scaled={scaled}, status={:?}, start_primal/dual_infeas={counts}, pivots={}, iterations={}, phase1_pivots={}, degenerate_pivots={}, perturbations={}, stall={}, dse_ftrans={}, dse={:.3}s, refactors={}, factor={:.3}s, elapsed={:.3}s",
                result.status,
                p.basis_pivots,
                result.iterations,
                p.dual_phase1_pivots + p.primal_phase1_pivots,
                p.degenerate_pivots,
                p.cost_perturbations + p.bound_perturbations,
                p.stall_bailout,
                p.dse_ftrans,
                p.dse_secs,
                p.refactor_count,
                p.factor_secs,
                t0.elapsed().as_secs_f64()
            );
        }
        check_control(ctl)?;
        #[cfg(test)]
        tests::HANDOFF_ATTEMPTS.with_borrow_mut(|attempts| {
            attempts.push((opts.method, result.status, result.iterations));
        });
        let thrashing = is_refactor_thrashing(&result);
        if primal {
            primal_limit = if thrashing {
                0
            } else {
                primal_limit.saturating_sub(result.iterations)
            };
            if thrashing && lp.num_row >= LARGE_BASIS_ROWS {
                dual_limit = dual_limit.min(DEGRADED_CLEANUP_BUDGET_MAX);
            }
        } else {
            dual_limit = if thrashing {
                0
            } else {
                dual_limit.saturating_sub(result.iterations)
            };
            if thrashing && lp.num_row >= LARGE_BASIS_ROWS {
                primal_limit = primal_limit.min(DEGRADED_CLEANUP_BUDGET_MAX);
            }
        }
        if result.status == LpStatus::TimeLimit && opts.deadline != ctl.deadline {
            // A time-limited simplex call retains its incoming basis. An
            // earlier plateau may already have exported a better one.
            promote_method(&mut attempts, methods[1]);
            opts.deadline = ctl.deadline;
            continue;
        }
        // If scaled pricing restored one side but missed the certificate on
        // the other, try the same method in original units. Restarting Phase 1
        // with the opposite method can lose thousands of restoration pivots.
        if scaled && result.status == LpStatus::NumericalError && !thrashing {
            let retry_unscaled = if primal {
                result.primal_residual <= opts.primal_tol
                    && result.dual_residual.is_finite()
                    && result.dual_residual > opts.dual_tol
            } else {
                let zero_pivot_clean = result.profile.basis_pivots == 0
                    && result.profile.warm_infeasibilities == Some((0, 0));
                (zero_pivot_clean
                    || result
                        .profile
                        .warm_infeasibilities
                        .is_some_and(|(p, d)| p > d && (d == 0 || result.profile.basis_pivots > 0)))
                    && result.dual_residual <= opts.dual_tol
                    && result.primal_residual.is_finite()
                    && result.primal_residual > opts.primal_tol
            };
            if retry_unscaled && promote_method(&mut attempts, method) {
                continue;
            }
        }
        if result.status == LpStatus::Optimal
            && let Some(row_dual) = dual
        {
            let mut solution = BasicSolution {
                objective: super::form::original_objective(lp, &result.col_value),
                row_activity: super::form::original_activities(lp, &result.col_value),
                col_dual: super::form::original_reduced_costs(lp, &row_dual),
                col_value: result.col_value,
                row_dual,
                basis,
            };
            // A simplex tolerance can stop pricing before a genuinely
            // improving one-sided nonbasic (column or row) reaches its opposite
            // blocker. Keep the native prices in case certificate roundoff
            // repair fails.
            let support_tol = strict_tol.dual_tol.min(SUPPORT_PRICING_TOL);
            let unsupported = max_unsupported_dual(lp, &solution);
            match certify_with_strict_support(lp, &mut solution, strict_tol, cert_tol, ctl) {
                Ok(()) => return Ok(solution),
                Err(_) if !repriced_support && unsupported > 0. => {
                    check_control(ctl)?;
                    if certified_fallback.is_none()
                        && certify(lp, &mut solution, cert_tol, ctl).is_ok()
                    {
                        certified_fallback = Some(solution.clone());
                    }
                    basis = solution.basis;
                    attempts.clear();
                    attempts.extend([
                        (SimplexMethod::Primal, true),
                        (SimplexMethod::Primal, false),
                        (SimplexMethod::Dual, false),
                    ]);
                    // Bound support-repricing retries to a deterministic polish
                    // budget so chasing near-machine-epsilon one-sided roundoff
                    // never burns tens of thousands of degenerate iterations.
                    primal_limit = primal_limit.clamp(QUICK_CLEANUP_LIMIT, POLISH_ITER_LIMIT);
                    dual_limit = dual_limit.clamp(QUICK_CLEANUP_LIMIT, POLISH_ITER_LIMIT);
                    opts.dual_tol = opts
                        .dual_tol
                        .min(support_tol)
                        .min((0.5 * unsupported).max(f64::MIN_POSITIVE));
                    repriced_support = true;
                    continue;
                }
                Err(_)
                    if opts.primal_tol > strict_tol.primal_tol
                        || opts.dual_tol > strict_tol.dual_tol =>
                {
                    check_control(ctl)?;
                    basis = solution.basis;
                    (opts.primal_tol, opts.dual_tol) = (strict_tol.primal_tol, strict_tol.dual_tol);
                    primal_limit = primal_limit.max(QUICK_CLEANUP_LIMIT);
                    dual_limit = dual_limit.max(QUICK_CLEANUP_LIMIT);
                    if attempts.is_empty() {
                        attempts.push_back((method, false));
                    }
                    continue;
                }
                Err(_) if !attempts.is_empty() => {
                    basis = solution.basis;
                    continue;
                }
                Err(error) => return Err(error),
            }
        }
        let method_name = if primal { "primal" } else { "dual" };
        last_error = Some(format!(
            "Crossover warm {method_name} simplex ended with {:?}",
            result.status
        ));
        if primal
            && (result.profile.stall_bailout
                || matches!(
                    result.status,
                    LpStatus::NumericalError | LpStatus::MaxIterations
                ))
        {
            // The primal solver exported its current partition (or kept the
            // warm basis). Hand off to warm dual with a fresh perturbation
            // seed instead of discarding the barrier basis for cold simplex.
            if dual_limit > 0 && promote_method(&mut attempts, SimplexMethod::Dual) {
                opts.seed = opts.seed.wrapping_add(1);
                continue;
            }
            if dual_retries_after_primal < MAX_DUAL_RETRIES_AFTER_PRIMAL && dual_limit > 0 {
                dual_retries_after_primal += 1;
                opts.seed = opts.seed.wrapping_add(1);
                let retry_scaled = if dual_retries_after_primal == 1 {
                    !result.profile.stall_bailout && !scaled
                } else {
                    result.profile.stall_bailout || scaled
                };
                attempts.push_front((SimplexMethod::Dual, retry_scaled));
                continue;
            }
        }
        if !primal
            && preferred == CleanupMethod::DualPhaseTwo
            && result.status == LpStatus::MaxIterations
        {
            if result.profile.stall_bailout && result.iterations > 0 && dual_limit > 0 {
                // The warm solver exports its last Phase 2 partition on a plateau.
                // Reprice that basis with a fresh deterministic perturbation order,
                // unless the basis is already primal-feasible (only dual infeasible),
                // Dual fell back to Phase 1, or plateau retries are exhausted.
                opts.seed = opts.seed.wrapping_add(1);
                let primal_feasible_only = result
                    .profile
                    .warm_infeasibilities
                    .is_some_and(|(p, d)| p == 0 && d > 0)
                    || (result.primal_residual.is_finite()
                        && result.primal_residual <= opts.primal_tol
                        && result.dual_residual.is_finite()
                        && result.dual_residual > opts.dual_tol);
                if primal_feasible_only {
                    if !promote_method(&mut attempts, SimplexMethod::Primal) {
                        attempts.push_back((SimplexMethod::Primal, scaled));
                    }
                } else if !scaled || result.profile.dual_phase1_pivots == 0 {
                    if visited_basics.is_empty() {
                        visited_basics.resize(lp.num_row + lp.num_col, false);
                    }
                    if visit_plateau_basis(&mut visited_basics, &basis.base_index) {
                        attempts.push_front((method, scaled));
                    } else if !promote_method(&mut attempts, SimplexMethod::Primal) {
                        attempts.push_back((SimplexMethod::Primal, scaled));
                    }
                }
                continue;
            }
            return Err("Crossover warm dual simplex exhausted its iteration budget".into());
        }
        // If the last dual attempt stopped with a new Phase 2 basis, allow
        // bounded primal follow-ups (never infinite unscaled ping-pong).
        if !primal
            && result.profile.stall_bailout
            && attempts.is_empty()
            && primal_retries_after_dual < 2
            && primal_limit > 0
        {
            primal_retries_after_dual += 1;
            let next_scaled = if primal_retries_after_dual == 1 {
                scaled
            } else {
                !scaled
            };
            attempts.push_back((SimplexMethod::Primal, next_scaled));
        }
        if !attempts.is_empty()
            && (primal
                || matches!(
                    result.status,
                    LpStatus::NumericalError | LpStatus::MaxIterations
                ))
        {
            // Preserve the existing Phase 1 recovery allowance for a tall or
            // degenerate dual attempt within a deterministic pivot budget.
            if !primal
                && result.status == LpStatus::MaxIterations
                && !thrashing
                && (result.profile.stall_bailout
                    || result.profile.stalled_windows > 0
                    || (lp.num_col > 0 && lp.num_row / lp.num_col >= 4)
                    || (result.iterations > 0
                        && result.profile.degenerate_pivots >= result.iterations.div_ceil(2)))
            {
                primal_limit = primal_limit.max(QUICK_CLEANUP_LIMIT);
            }
            continue;
        }
        return if let Some(fallback) = certified_fallback {
            Ok(fallback)
        } else {
            Err(last_error.unwrap())
        };
    }
    if let Some(fallback) = certified_fallback {
        return Ok(fallback);
    }
    Err(last_error.unwrap_or_else(|| {
        "Crossover warm cleanup exhausted its deterministic iteration budget".into()
    }))
}

fn max_unsupported_in_slice(duals: &[f64], lb: &[f64], ub: &[f64]) -> f64 {
    duals
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            if (v > 0. && !lower_bound(lb[i]).is_finite())
                || (v < 0. && !upper_bound(ub[i]).is_finite())
            {
                v.abs()
            } else {
                0.
            }
        })
        .fold(0.0_f64, f64::max)
}

fn max_unsupported_dual(lp: &LpModel, solution: &BasicSolution) -> f64 {
    let col_dual = super::form::original_reduced_costs(lp, &solution.row_dual);
    max_unsupported_in_slice(&col_dual, &lp.col_lb, &lp.col_ub).max(max_unsupported_in_slice(
        &solution.row_dual,
        &lp.row_lb,
        &lp.row_ub,
    ))
}

/// Maximum scale-normalized unsupported reduced-cost residual across columns and rows.
///
/// Normalizing by `1 + |c_j| + sum_k |a_{kj} y_k|` (matching `OriginalKkt`'s
/// `column_price_scale`) keeps genuine recession/unbounded-direction violations
/// strictly below `SUPPORT_PRICING_TOL` while preventing IEEE-754 cancellation
/// roundoff on `1e6..1e8`-scale models from triggering hopeless `1e-10` repricing.
fn max_scaled_unsupported_dual(lp: &LpModel, solution: &BasicSolution) -> f64 {
    let col_dual = super::form::original_reduced_costs(lp, &solution.row_dual);
    let mut worst = 0.0_f64;
    for (j, &v) in col_dual.iter().enumerate() {
        let unsupported = (v > 0. && !lower_bound(lp.col_lb[j]).is_finite())
            || (v < 0. && !upper_bound(lp.col_ub[j]).is_finite());
        if unsupported {
            let mut scale = 1.0 + lp.col_cost[j].abs();
            for k in lp.a_start[j]..lp.a_start[j + 1] {
                scale += (lp.a_value[k] * solution.row_dual[lp.a_index[k]]).abs();
            }
            worst = worst.max(v.abs() / scale);
        }
    }
    let y_scale = 1.0
        + solution
            .row_dual
            .iter()
            .fold(0.0_f64, |acc, &v| acc.max(v.abs()));
    for (r, &v) in solution.row_dual.iter().enumerate() {
        if (v > 0. && !lower_bound(lp.row_lb[r]).is_finite())
            || (v < 0. && !upper_bound(lp.row_ub[r]).is_finite())
        {
            worst = worst.max(v.abs() / y_scale);
        }
    }
    worst
}

fn certify_with_strict_support(
    lp: &LpModel,
    solution: &mut BasicSolution,
    strict_tol: &Tolerances,
    cert_tol: &Tolerances,
    ctl: &Control<'_>,
) -> Result<(), String> {
    // Run `certify` first so `repair_basis_dual_support` / `repair_dual_support`
    // can clean up floating-point roundoff on one-sided multipliers before checking
    // scale-normalized unsupported residuals against `SUPPORT_PRICING_TOL`.
    certify(lp, solution, cert_tol, ctl)?;
    let support_tol = strict_tol.dual_tol.min(SUPPORT_PRICING_TOL);
    if max_scaled_unsupported_dual(lp, solution) > support_tol {
        return Err("Unsupported dual residual exceeds strict certificate tolerance".into());
    }
    Ok(())
}

fn certify(
    lp: &LpModel,
    solution: &mut BasicSolution,
    tol: &Tolerances,
    ctl: &Control<'_>,
) -> Result<(), String> {
    let check = |solution: &mut BasicSolution| {
        for (j, price) in solution.col_dual.iter_mut().enumerate() {
            *price = super::form::supported_price(
                *price,
                lower_bound(lp.col_lb[j]).is_finite(),
                upper_bound(lp.col_ub[j]).is_finite(),
                tol.dual_tol,
            );
        }
        super::verify_ipm_basic(lp, solution, tol)
    };
    if let Err(error) = check(solution) {
        if solution.basis.base_index.iter().any(|&j| j >= lp.num_col) {
            let original = solution.row_dual.clone();
            if super::form::repair_basis_dual_support(
                lp,
                &mut solution.row_dual,
                &solution.basis.base_index,
                ctl,
            ) {
                solution.col_dual = super::form::original_reduced_costs(lp, &solution.row_dual);
                if check(solution).is_ok() {
                    return check_control(ctl);
                }
            }
            // The certificate also admits roundoff-sized basic prices. Retry
            // from the original multipliers if an exact basic logical pin failed.
            solution.row_dual = original;
        }
        if !super::form::repair_dual_support(lp, &mut solution.row_dual, ctl) {
            return Err(error);
        }
        solution.col_dual = super::form::original_reduced_costs(lp, &solution.row_dual);
        check(solution)?;
    }
    check_control(ctl)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;
    use std::time::{Duration, Instant};
    use zlp_simplex::incremental::{IncLpStatus, IncrementalDualSimplex};
    use zlp_simplex::simplex::solve_lp;

    thread_local! {
        pub(super) static HANDOFF_ATTEMPTS: std::cell::RefCell<Vec<(SimplexMethod, LpStatus, usize)>> =
            const { std::cell::RefCell::new(Vec::new()) };
    }

    impl Crossover {
        fn residuals(&self) -> (f64, f64) {
            let v = self.vertex_residuals(&tolerances());
            (v.primal_max, v.dual_max)
        }

        fn quick_cleanup(
            &mut self,
            tol: &Tolerances,
            ctl: &Control<'_>,
        ) -> Result<QuickCleanup, String> {
            self.prepare_vertex(ctl)?;
            self.quick_cleanup_from_vertex(tol, ctl)
        }
    }

    fn model(
        rows: &[&[f64]],
        cost: &[f64],
        lower: &[f64],
        upper: &[f64],
        row_lower: &[f64],
        row_upper: &[f64],
    ) -> LpModel {
        let mut lp = LpModel {
            name: "crossover-test".into(),
            num_row: rows.len(),
            num_col: cost.len(),
            obj_offset: 0.0,
            col_cost: cost.to_vec(),
            col_lb: lower.to_vec(),
            col_ub: upper.to_vec(),
            col_is_int: vec![false; cost.len()],
            row_lb: row_lower.to_vec(),
            row_ub: row_upper.to_vec(),
            a_start: vec![0],
            a_index: Vec::new(),
            a_value: Vec::new(),
        };
        for j in 0..cost.len() {
            for (r, row) in rows.iter().enumerate() {
                if row[j] != 0.0 {
                    lp.a_index.push(r);
                    lp.a_value.push(row[j]);
                }
            }
            lp.a_start.push(lp.a_value.len());
        }
        lp
    }

    fn block_diagonal(block: &LpModel, copies: usize) -> LpModel {
        let mut lp = block.clone();
        lp.num_row *= copies;
        lp.num_col *= copies;
        lp.row_lb = block.row_lb.repeat(copies);
        lp.row_ub = block.row_ub.repeat(copies);
        lp.col_cost = block.col_cost.repeat(copies);
        lp.col_lb = block.col_lb.repeat(copies);
        lp.col_ub = block.col_ub.repeat(copies);
        lp.col_is_int = block.col_is_int.repeat(copies);
        lp.a_value = block.a_value.repeat(copies);
        lp.a_start = vec![0];
        lp.a_index.clear();
        for b in 0..copies {
            lp.a_start.extend(
                block.a_start[1..]
                    .iter()
                    .map(|k| k + b * block.a_value.len()),
            );
            lp.a_index
                .extend(block.a_index.iter().map(|r| r + b * block.num_row));
        }
        lp
    }

    fn seed(lp: &LpModel, x: &[f64]) -> CrossoverSeed {
        let mut primal = x.to_vec();
        let mut activity = vec![0.0; lp.num_row];
        for (j, &value) in x.iter().enumerate() {
            for k in lp.a_start[j]..lp.a_start[j + 1] {
                activity[lp.a_index[k]] += lp.a_value[k] * value;
            }
        }
        primal.extend(activity.iter().map(|a| -a));
        CrossoverSeed {
            primal,
            row_dual: vec![0.0; lp.num_row],
            reduced_cost: vec![0.0; lp.num_col + lp.num_row],
            col_weight: vec![1.0; lp.num_col + lp.num_row],
        }
    }

    fn tolerances() -> Tolerances {
        Tolerances {
            primal_tol: 1e-10,
            dual_tol: 1e-10,
            gap_tol: 1e-10,
        }
    }

    /// Independently validate the exported snapshot against the original CSC,
    /// including logical signs, nonbasic positions, LU rank, and duality gap.
    fn verify(lp: &LpModel, solution: &BasicSolution) {
        let (m, n) = (lp.num_row, lp.num_col);
        let snap = &solution.basis;
        assert_eq!(snap.num_row, m);
        assert_eq!(snap.base_index.len(), m);
        assert_eq!(snap.nonbase_index.len(), n);
        assert_eq!(snap.nonbasic_move.len(), n);
        assert_eq!(solution.col_value.len(), n);
        assert_eq!(solution.row_dual.len(), m);
        assert_eq!(solution.row_activity.len(), m);
        assert_eq!(solution.col_dual.len(), n);
        let mut inverse = vec![-1; n + m];
        let mut seen = vec![false; n + m];
        for &j in snap.base_index.iter().chain(&snap.nonbase_index) {
            assert!(j < n + m && !seen[j], "invalid basis partition: {snap:?}");
            seen[j] = true;
        }
        let mut x = solution.col_value.clone();
        x.extend(solution.row_activity.iter().map(|a| -a));
        let mut lo: Vec<_> = lp.col_lb.iter().map(|&v| lower_bound(v)).collect();
        let mut hi: Vec<_> = lp.col_ub.iter().map(|&v| upper_bound(v)).collect();
        lo.extend(lp.row_ub.iter().map(|&v| -upper_bound(v)));
        hi.extend(lp.row_lb.iter().map(|&v| -lower_bound(v)));
        let mut z = lp.col_cost.clone();
        z.extend(solution.row_dual.iter().map(|v| -v));
        let mut equality = vec![0.0; m];
        for j in 0..n {
            for k in lp.a_start[j]..lp.a_start[j + 1] {
                let r = lp.a_index[k];
                equality[r] += lp.a_value[k] * x[j];
                z[j] -= lp.a_value[k] * solution.row_dual[r];
            }
            assert!((z[j] - solution.col_dual[j]).abs() < 1e-8);
        }
        for r in 0..m {
            assert!((equality[r] - solution.row_activity[r]).abs() < 1e-8);
        }
        for j in 0..n + m {
            assert!(x[j].is_finite() && z[j].is_finite());
            assert!(
                x[j] >= lo[j] - 1e-8 && x[j] <= hi[j] + 1e-8,
                "bound violation j={j}: {} not in [{}, {}]",
                x[j],
                lo[j],
                hi[j]
            );
        }
        for &j in &snap.base_index {
            assert!(z[j].abs() < 1e-8, "basic reduced cost {j}: {}", z[j]);
        }
        let mut dual_objective = lp.obj_offset;
        for (slot, &j) in snap.nonbase_index.iter().enumerate() {
            inverse[j] = slot as i32;
            match snap.nonbasic_move[slot] {
                0 => {
                    assert_eq!(lo[j], hi[j]);
                    assert!((x[j] - lo[j]).abs() < 1e-8);
                }
                1 => {
                    assert!((x[j] - lo[j]).abs() < 1e-8);
                    assert!(z[j] > -1e-8);
                }
                -1 => {
                    assert!((x[j] - hi[j]).abs() < 1e-8);
                    assert!(z[j] < 1e-8);
                }
                NONBASIC_MOVE_FREE => {
                    assert!(!lo[j].is_finite() && !hi[j].is_finite());
                    assert_eq!(x[j], 0.0);
                    assert!(z[j].abs() < 1e-8);
                }
                status => panic!("illegal nonbasic status {status}"),
            }
            dual_objective += z[j] * x[j];
        }
        assert!(
            (dual_objective - solution.objective).abs() < 1e-8,
            "duality gap: {dual_objective} vs {}",
            solution.objective
        );
        let matrix = SparseMatrix::from_csc(
            m,
            n,
            lp.a_start.clone(),
            lp.a_index.clone(),
            lp.a_value.clone(),
        );
        let mut base = snap.base_index.clone();
        let mut nonbase = snap.nonbase_index.clone();
        let mut factor = LuFactor::new(m);
        assert_eq!(
            factor
                .build(&matrix, &mut base, &mut nonbase, &mut inverse)
                .unwrap(),
            0,
            "exported basis is singular"
        );
        assert_eq!(base, snap.base_index);
        assert_eq!(nonbase, snap.nonbase_index);
        let mut rhs = vec![0.0; m];
        for &j in &nonbase {
            matrix.axpy_col(j, -x[j], &mut rhs);
        }
        let mut vector = SparseVec::new(m);
        copy_solve_rhs(&mut vector, &rhs);
        factor.ftran(&mut vector, 1.0);
        for (p, &j) in base.iter().enumerate() {
            assert!((vector.array[p] - x[j]).abs() < 1e-8);
        }
    }

    fn solve_and_compare(lp: &LpModel, initial: &CrossoverSeed, unique: bool) -> BasicSolution {
        let solution = run_crossover(lp, initial, &tolerances(), &Control::default()).unwrap();
        verify(lp, &solution);
        let reference = solve_lp(
            lp,
            &DualSimplexOptions {
                primal_tol: 1e-10,
                dual_tol: 1e-10,
                enable_scaling: false,
                ..DualSimplexOptions::default()
            },
        );
        assert_eq!(reference.status, LpStatus::Optimal);
        assert!((reference.objective - solution.objective).abs() < 1e-8);
        if unique {
            for (actual, expected) in solution.col_value.iter().zip(&reference.col_value) {
                assert!((actual - expected).abs() < 1e-8);
            }
        }
        solution
    }

    #[test]
    fn simplex_warm_start_from_crossover_keeps_upper_sides_and_native_duals() {
        // A zero-cost column at its upper bound distinguishes the handed-off
        // vertex from the equally optimal lower side chosen by a cold start.
        let block = model(
            &[&[16., 0.]],
            &[3., 0.],
            &[0.; 2],
            &[INF, 7.],
            &[32.],
            &[INF],
        );
        let rows = 64;
        let mut lp = block_diagonal(&block, rows);
        lp.row_lb[rows - 1] = 0.;
        let mut x = [2., 7.].repeat(rows);
        x[2 * (rows - 1)] = 0.;
        let vertex = run_crossover_with_scaling(
            &lp,
            &seed(&lp, &x),
            &tolerances(),
            &Control::default(),
            false,
        )
        .unwrap();
        lp.row_lb[rows - 1] = 32.;
        let opts = DualSimplexOptions::default();
        let cold = solve_lp(&lp, &opts);
        let mut basis = vertex.basis;
        let (warm, dual) = solve_dual_from_basis(&lp, &mut basis, &opts, None);
        assert_eq!(
            (cold.status, warm.status),
            (LpStatus::Optimal, LpStatus::Optimal)
        );
        assert_eq!((cold.iterations, warm.iterations), (rows, 1));
        let row_dual = dual.unwrap();
        assert_eq!(row_dual, vec![3. / 16.; rows]);
        assert_eq!(warm.col_value, [2., 7.].repeat(rows));
        assert_eq!(warm.objective, 6. * rows as f64);
        let solution = BasicSolution {
            row_activity: super::super::form::original_activities(&lp, &warm.col_value),
            col_dual: super::super::reduced_costs(&lp, &row_dual),
            col_value: warm.col_value,
            objective: warm.objective,
            row_dual,
            basis,
        };
        verify(&lp, &solution);
        super::super::verify_ipm_basic(&lp, &solution, &tolerances()).unwrap();
    }

    fn logical_basis(lp: &LpModel, moves: Vec<i8>) -> BasisSnapshot {
        BasisSnapshot {
            num_row: lp.num_row,
            base_index: (lp.num_col..lp.num_col + lp.num_row).collect(),
            nonbase_index: (0..lp.num_col).collect(),
            nonbasic_move: moves,
        }
    }

    #[test]
    fn post_push_dual_degenerate_vertex_takes_one_warm_primal_pivot() {
        // All but one row bind at the seed. Equal-cost duplicate columns
        // give each binding row a nonbasic with exactly zero reduced cost.
        let rows = 32;
        let block = model(
            &[&[16., 16., 0.]],
            &[-2., -2., 0.],
            &[0.; 3],
            &[INF, INF, 7.],
            &[-INF],
            &[32.],
        );
        let lp = block_diagonal(&block, rows);
        let mut x = [2., 0., 7.].repeat(rows);
        x[3 * (rows - 1)] = 0.;
        let initial = seed(&lp, &x);
        let tol = tolerances();
        let ctl = Control::default();
        let cold = zlp_simplex::primal::solve_primal_lp(&lp, &handoff_options(1000, &tol, &ctl));
        assert_eq!((cold.status, cold.iterations), (LpStatus::Optimal, rows));

        HANDOFF_ATTEMPTS.with_borrow_mut(Vec::clear);
        let solution = run_crossover_with_scaling(&lp, &initial, &tol, &ctl, false).unwrap();
        HANDOFF_ATTEMPTS.with_borrow(|a| {
            assert_eq!(
                a.as_slice(),
                [(SimplexMethod::Primal, LpStatus::Optimal, 1)]
            )
        });
        assert_eq!(solution.objective, -4. * rows as f64);
        assert_eq!(solution.row_dual, vec![-0.125; rows]);
        assert_eq!(solution.row_activity, vec![32.; rows]);
        assert!(solution.col_value.chunks_exact(3).all(|x| x[2] == 7.));
        verify(&lp, &solution);
        super::super::verify_ipm_basic(&lp, &solution, &tol).unwrap();
    }

    #[test]
    fn primal_pricing_avoids_dual_bound_repairs_on_boxed_columns() {
        // At the origin one global pivot makes every small column unprofitable.
        // Dual pricing first moves those columns to their upper bounds, which
        // violates their individual row bounds.
        let n = 32;
        let a = 1. / 1024.;
        let mut rows = vec![vec![0.; n + 1]; n + 1];
        for (j, row) in rows[..n].iter_mut().enumerate() {
            row[j + 1] = 1.;
        }
        rows[n].fill(a);
        rows[n][0] = 1.;
        let mut costs = vec![-a; n + 1];
        costs[0] = -2.;
        let mut upper = vec![1.; n + 1];
        upper[0] = 1.03125;
        let mut row_upper = vec![0.5; n + 1];
        row_upper[n] = 1.;
        let lp = model(
            &rows.iter().map(Vec::as_slice).collect::<Vec<_>>(),
            &costs,
            &vec![0.; n + 1],
            &upper,
            &vec![-INF; n + 1],
            &row_upper,
        );
        let tol = tolerances();
        let ctl = Control::default();
        let initial = seed(&lp, &vec![0.; n + 1]);
        let (mut state, quick, preferred) =
            Crossover::recover_vertex(&lp, &initial, &tol, &ctl).unwrap();
        assert_eq!(quick, QuickCleanup::Handoff(0));
        assert_eq!(preferred, CleanupMethod::Primal);
        let (dual, _) = solve_dual_from_basis(
            &lp,
            &mut state.take_basis(),
            &handoff_options(1000, &tol, &ctl),
            None,
        );
        assert_eq!(dual.status, LpStatus::Optimal);
        assert!(dual.iterations >= n, "dual pivots: {}", dual.iterations);
        HANDOFF_ATTEMPTS.with_borrow_mut(Vec::clear);
        let solution = run_crossover_with_scaling(&lp, &initial, &tol, &ctl, false).unwrap();
        HANDOFF_ATTEMPTS.with_borrow(|a| {
            assert_eq!(
                a.as_slice(),
                [(SimplexMethod::Primal, LpStatus::Optimal, 1)]
            )
        });
        assert_eq!(solution.objective, -2.);
        assert_eq!(dual.objective, solution.objective);
        verify(&lp, &solution);
        super::super::verify_ipm_basic(&lp, &solution, &tol).unwrap();
    }

    #[test]
    fn primal_plateau_hands_its_current_chain_basis_to_dual() {
        // x0 = x1 = ... = 0. Each zero-step exchange transports the one
        // unsupported price to the next free column at an unchanged objective.
        let n = 4012;
        let block = model(&[&[1.]], &[-2e-6], &[-INF], &[INF], &[0.], &[0.]);
        let mut lp = block_diagonal(&block, n);
        lp.col_cost[1..].fill(0.);
        lp.a_index.clear();
        lp.a_value.clear();
        for j in 0..n {
            if j > 0 {
                lp.a_index.push(j - 1);
                lp.a_value.push(-1.);
            }
            lp.a_index.push(j);
            lp.a_value.push(1.);
            lp.a_start[j + 1] = lp.a_index.len();
        }
        let basis = logical_basis(&lp, vec![NONBASIC_MOVE_FREE; n]);
        let tol = tolerances();
        let ctl = Control::default();
        let opts = handoff_options(n + 1, &tol, &ctl);
        let mut exported = basis.clone();
        let (stalled, prices) = solve_primal_from_basis(&lp, &mut exported, &opts, None);
        assert_eq!(stalled.status, LpStatus::MaxIterations);
        assert!(stalled.profile.stall_bailout && prices.is_none());
        assert_eq!(stalled.primal_residual, 0.);
        assert_eq!(stalled.dual_residual, 2e-6);
        let pivots = stalled.iterations;
        assert_eq!(pivots, 4000);
        assert_eq!(pivots, stalled.profile.degenerate_pivots);
        assert_eq!(
            exported.base_index.iter().filter(|&&j| j < n).count(),
            pivots
        );

        HANDOFF_ATTEMPTS.with_borrow_mut(Vec::clear);
        let solution =
            simplex_handoff(&lp, basis, CleanupMethod::Primal, n + 1, &tol, &ctl).unwrap();
        HANDOFF_ATTEMPTS.with_borrow(|attempts| {
            assert_eq!(
                attempts.as_slice(),
                [
                    (SimplexMethod::Primal, LpStatus::MaxIterations, pivots),
                    (SimplexMethod::Dual, LpStatus::Optimal, n - pivots),
                ]
            );
        });
        verify(&lp, &solution);
    }

    #[test]
    fn failed_scaled_pricing_retries_warm_primal_in_original_units() {
        // Scaling hides the improving price in the first column. Its native
        // residual prevents a scaled primal optimum from being published.
        let lp = model(
            &[&[64., 0., 0.], &[0., 0.0625, 0.]],
            &[-4e-8, 0., 0.],
            &[0.; 3],
            &[INF, INF, 7.],
            &[-INF; 2],
            &[64., 1.],
        );
        let initial = seed(&lp, &[0., 0., 7.]);
        let tol = Tolerances {
            dual_tol: CERTIFICATE_TOL,
            ..tolerances()
        };
        HANDOFF_ATTEMPTS.with_borrow_mut(Vec::clear);
        let solution =
            run_crossover_with_scaling(&lp, &initial, &tol, &Control::default(), false).unwrap();
        HANDOFF_ATTEMPTS.with_borrow(|a| {
            assert_eq!(a[0], (SimplexMethod::Primal, LpStatus::NumericalError, 0));
            assert_eq!(a.len(), 2);
            assert_eq!((a[1].0, a[1].1), (SimplexMethod::Primal, LpStatus::Optimal));
        });
        assert_eq!(solution.col_value, [1., 0., 7.]);
        assert_eq!(solution.objective, -4e-8);
        verify(&lp, &solution);
        super::super::verify_ipm_basic(&lp, &solution, &tol).unwrap();
    }

    #[test]
    fn timed_warm_handoff_enforces_deterministic_iteration_budget() {
        let block = model(&[&[1.]], &[1.], &[0.], &[INF], &[1.], &[1.]);
        let lp = block_diagonal(&block, 8);
        let basis = logical_basis(&lp, vec![1; 8]);
        let tol = tolerances();
        let error = simplex_handoff(
            &lp,
            basis.clone(),
            CleanupMethod::Dual,
            2,
            &tol,
            &Control::default(),
        )
        .unwrap_err();
        assert!(error.contains("MaxIterations"), "{error}");

        let ctl = Control {
            deadline: Some(Instant::now() + Duration::from_secs(30)),
            ..Default::default()
        };
        let opts = handoff_options(2, &tol, &ctl);
        assert_eq!(opts.max_iter, 2);
        assert_eq!(opts.deadline, ctl.deadline);
        // Even with a 30s wall-clock deadline, the deterministic iteration
        // budget bounds both Dual and Primal without multiplying across retries.
        HANDOFF_ATTEMPTS.with_borrow_mut(Vec::clear);
        let timed_err =
            simplex_handoff(&lp, basis.clone(), CleanupMethod::Dual, 2, &tol, &ctl).unwrap_err();
        assert!(timed_err.contains("MaxIterations"), "{timed_err}");
        HANDOFF_ATTEMPTS.with_borrow(|a| {
            assert_eq!(
                a.as_slice(),
                [
                    (SimplexMethod::Dual, LpStatus::MaxIterations, 2),
                    (SimplexMethod::Primal, LpStatus::MaxIterations, 2),
                ]
            );
        });
        // With a sufficient deterministic budget, the timed handoff certifies cleanly.
        let solution =
            simplex_handoff(&lp, basis.clone(), CleanupMethod::Dual, 16, &tol, &ctl).unwrap();
        assert_eq!(solution.col_value, [1.; 8]);
        verify(&lp, &solution);
        let expired = Control {
            deadline: Some(Instant::now()),
            ..ctl
        };
        assert!(simplex_handoff(&lp, basis, CleanupMethod::Dual, 16, &tol, &expired).is_err());
    }

    #[test]
    fn cont1_cleanup_counts_outweigh_a_large_dual_violation() {
        let block = model(&[&[1.]], &[0.], &[0.], &[INF], &[0.005033], &[INF]);
        let mut lp = block_diagonal(&block, 20_769);
        lp.col_cost[..2].fill(-0.2929);
        let initial = seed(&lp, &vec![0.; lp.num_col]);
        let tol = tolerances();
        let (state, quick, preferred) =
            Crossover::recover_vertex(&lp, &initial, &tol, &Control::default()).unwrap();
        let v = state.vertex_residuals(&tol);
        assert_eq!((v.primal_count, v.dual_count), (20_769, 2));
        assert_eq!((v.primal_max, v.dual_max), (0.005033, 0.2929));
        assert_eq!(
            (quick, preferred),
            (QuickCleanup::Handoff(0), CleanupMethod::Dual)
        );

        // At exactly 4:1 the larger normalized violation breaks the tie.
        for (primal, dual, preferred) in [
            (8, 2, CleanupMethod::Primal),
            (9, 2, CleanupMethod::Dual),
            (2, 9, CleanupMethod::Primal),
            (1, 0, CleanupMethod::Dual),
            (0, 1, CleanupMethod::Primal),
        ] {
            let counts = VertexResiduals {
                primal_count: primal,
                dual_count: dual,
                primal_max: if primal < dual { 1.0 } else { v.primal_max },
                ..v
            };
            assert_eq!(state.preferred_cleanup(&tol, &counts), preferred);
        }
    }

    #[test]
    fn dual_feasible_cleanup_resumes_the_plateau_basis_within_its_budget() {
        // On each free-variable chain the unit violation moves to the next
        // equality. The first 32 exchanges cannot finish even one chain.
        let length = 40;
        let mut rows = vec![vec![0.; length]; length];
        for (r, row) in rows.iter_mut().enumerate() {
            row[r] = 1.;
            if r > 0 {
                row[r - 1] = -1.;
            }
        }
        let mut rhs = vec![0.; length];
        rhs[0] = 1.;
        let chain = model(
            &rows.iter().map(Vec::as_slice).collect::<Vec<_>>(),
            &vec![0.; length],
            &vec![-INF; length],
            &vec![INF; length],
            &rhs,
            &rhs,
        );
        let lp = block_diagonal(&chain, 101);
        let tol = tolerances();
        let ctl = Control::default();
        let mut state = Crossover::new(&lp, &seed(&lp, &vec![0.; lp.num_col]), &ctl).unwrap();
        state.prepare_vertex(&ctl).unwrap();
        let v = state.vertex_residuals(&tol);
        assert_eq!((v.primal_count, v.dual_count), (101, 0));
        let preferred = state.handoff_preference(&tol, &v);
        let basis = state.take_basis();
        HANDOFF_ATTEMPTS.with_borrow_mut(Vec::clear);
        assert!(simplex_handoff(&lp, basis.clone(), preferred, 33, &tol, &ctl).is_err());
        HANDOFF_ATTEMPTS.with_borrow(|a| {
            assert_eq!(
                a.as_slice(),
                [
                    (SimplexMethod::Dual, LpStatus::MaxIterations, 32),
                    (SimplexMethod::Dual, LpStatus::MaxIterations, 1),
                ]
            )
        });

        HANDOFF_ATTEMPTS.with_borrow_mut(Vec::clear);
        let solution = simplex_handoff(&lp, basis, preferred, lp.num_col + 1, &tol, &ctl).unwrap();
        HANDOFF_ATTEMPTS.with_borrow(|a| {
            assert!(a.len() > 1);
            assert!(a.iter().all(|attempt| attempt.0 == SimplexMethod::Dual));
            assert_eq!(a.last().unwrap().1, LpStatus::Optimal);
            assert_eq!(a.iter().map(|attempt| attempt.2).sum::<usize>(), lp.num_col);
        });
        assert_eq!(solution.col_value, vec![1.; lp.num_col]);
        super::super::verify_ipm_basic(&lp, &solution, &tol).unwrap();
    }

    #[test]
    fn degenerate_handoff_prices_the_more_feasible_side() {
        // Use inequality rows (`x0 + x1 >= rhs`, `0 <= x <= 1`) so non-fixed slacks
        // legitimately remain basic at the degenerate vertex and exercise all four
        // `preferred_cleanup` handoff decisions cleanly.
        let block = model(&[&[1., 1.]], &[0., 0.], &[0.; 2], &[1.; 2], &[0.], &[INF]);
        for (rhs, cost, expected) in [
            (0., -1e-4, SimplexMethod::Primal),
            (5e-7, 0., SimplexMethod::Dual),
            (5e-7, -1e-4, SimplexMethod::Primal),
            (5e-7, -1e-8, SimplexMethod::Dual),
        ] {
            let mut lp = block_diagonal(&block, LARGE_BASIS_ROWS);
            lp.row_lb[0] = rhs;
            lp.col_cost[0] = cost;
            let initial = seed(&lp, &vec![0.; lp.num_col]);
            HANDOFF_ATTEMPTS.with_borrow_mut(Vec::clear);
            let tol = tolerances();
            let solution = run_crossover(&lp, &initial, &tol, &Control::default()).unwrap();
            HANDOFF_ATTEMPTS.with_borrow(|a| {
                assert_eq!(a.len(), 1);
                assert_eq!((a[0].0, a[0].1), (expected, LpStatus::Optimal));
            });
            assert_eq!(solution.objective, cost);
            super::super::verify_ipm_basic(&lp, &solution, &tol).unwrap();
        }
    }

    #[test]
    fn dual_numerical_error_recovers_on_the_same_vertex_with_warm_primal() {
        // The two equalities fix x=16 and y=0. A disconnected box at its
        // upper side distinguishes this pushed vertex from a cold restart.
        let small = 2f64.powi(-30);
        let rhs = [16384., 16. * small];
        let lp = model(
            &[&[1024., 2f64.powi(48), 0.], &[small, 2f64.powi(-23), 0.]],
            &[1., 1., 0.],
            &[0.; 3],
            &[INF, INF, 7.],
            &rhs,
            &rhs,
        );
        let basis = logical_basis(&lp, vec![1, 1, -1]);
        HANDOFF_ATTEMPTS.with_borrow_mut(Vec::clear);
        let tol = tolerances();
        let solution = simplex_handoff(
            &lp,
            basis,
            CleanupMethod::Dual,
            100,
            &tol,
            &Control::default(),
        )
        .unwrap();
        HANDOFF_ATTEMPTS.with_borrow(|a| {
            assert!(a.len() >= 2);
            assert_eq!(
                (a[0].0, a[0].1),
                (SimplexMethod::Dual, LpStatus::NumericalError)
            );
            let last = a.last().unwrap();
            assert_eq!((last.0, last.1), (SimplexMethod::Primal, LpStatus::Optimal));
        });
        assert_eq!(solution.col_value, [16., 0., 7.]);
        verify(&lp, &solution);
        super::super::verify_ipm_basic(&lp, &solution, &tol).unwrap();
    }

    #[test]
    fn numerical_error_retries_unscaled_from_the_same_vertex() {
        // Equilibration hides the only usable pivot behind two large inactive
        // coefficients. The last zero-cost column marks the upper-bound side
        // of this particular vertex and would start at zero in a cold solve.
        let small = 2.0_f64.powi(-15);
        let large = 2.0_f64.powi(26);
        let lp = model(
            &[&[small, large, 0.], &[large, 0., 0.]],
            &[1., 0., 0.],
            &[0.; 3],
            &[INF, 0., 7.],
            &[1., -INF],
            &[1., INF],
        );
        let basis = logical_basis(&lp, vec![1, 0, -1]);
        let tol = tolerances();
        let ctl = Control {
            deadline: Some(Instant::now() + std::time::Duration::from_secs(30)),
            ..Default::default()
        };
        let opts = DualSimplexOptions {
            primal_tol: tol.primal_tol,
            dual_tol: tol.dual_tol,
            deadline: ctl.deadline,
            ..Default::default()
        };
        let (scaled, _) = solve_dual_from_basis(&lp, &mut basis.clone(), &opts, None);
        assert_eq!(scaled.status, LpStatus::NumericalError);
        let solution = simplex_handoff(&lp, basis, CleanupMethod::Dual, 1000, &tol, &ctl).unwrap();
        assert_eq!(solution.col_value, [1. / small, 0., 7.]);
        verify(&lp, &solution);
    }

    #[test]
    fn warm_dual_limit_recovers_immediately_by_primal_pricing() {
        // The identity basis needs eight exchanges. Exercise both the tall
        // model and the degenerate-dual triggers for warm primal recovery.
        for (rows, cost) in [(4, 1.), (1, 0.)] {
            let block = model(
                &vec![&[1.][..]; rows],
                &[cost],
                &[0.],
                &[INF],
                &vec![1.; rows],
                &vec![1.; rows],
            );
            let lp = block_diagonal(&block, 8);
            let basis = logical_basis(&lp, vec![1; 8]);
            for enable_scaling in [true, false] {
                let opts = DualSimplexOptions {
                    max_iter: 2,
                    enable_scaling,
                    ..Default::default()
                };
                let (result, _) = solve_dual_from_basis(&lp, &mut basis.clone(), &opts, None);
                assert_eq!(result.status, LpStatus::MaxIterations);
            }
            HANDOFF_ATTEMPTS.with_borrow_mut(Vec::clear);
            let solution = simplex_handoff(
                &lp,
                basis.clone(),
                CleanupMethod::Dual,
                2,
                &tolerances(),
                &Control::default(),
            )
            .unwrap();
            HANDOFF_ATTEMPTS.with_borrow(|attempts| {
                assert_eq!(
                    attempts.as_slice(),
                    [
                        (SimplexMethod::Dual, LpStatus::MaxIterations, 2),
                        (SimplexMethod::Primal, LpStatus::Optimal, 8),
                    ]
                );
            });
            assert_ne!(solution.basis.base_index, basis.base_index);
            assert_eq!(solution.col_value, [1.; 8]);
            verify(&lp, &solution);
        }
    }

    #[test]
    fn degenerate_quick_cleanup_hands_its_unfinished_basis_to_dual_simplex() {
        // Each equality needs a dual pivot of length zero. The objective is
        // stationary throughout, but the first 500 exchanges must survive.
        let block = model(&[&[1.]], &[0.], &[0.], &[INF], &[1.], &[1.]);
        let rows = QUICK_CLEANUP_LIMIT + 16;
        let lp = block_diagonal(&block, rows);
        let initial = seed(&lp, &vec![0.; rows]);
        let ctl = Control::default();
        let tol = tolerances();
        let mut state = Crossover::new(&lp, &initial, &ctl).unwrap();
        state.crash(&ctl).unwrap();
        state.dual_push(tol.dual_tol, &ctl).unwrap();
        state.primal_push(tol.primal_tol, &ctl).unwrap();
        assert_eq!(
            state.quick_cleanup(&tol, &ctl).unwrap(),
            QuickCleanup::Handoff(QUICK_CLEANUP_LIMIT)
        );
        assert_eq!(
            state.base.iter().filter(|&&j| j < rows).count(),
            QUICK_CLEANUP_LIMIT
        );
        assert!(state.cleanup_leaving(&tol, false).is_some());
        let mut basis = BasisSnapshot {
            num_row: rows,
            nonbasic_move: state.nonbase.iter().map(|&j| state.movement(j)).collect(),
            base_index: state.base,
            nonbase_index: state.nonbase,
        };
        let limited = DualSimplexOptions {
            max_iter: 15,
            ..Default::default()
        };
        let (stopped, dual) = solve_dual_from_basis(&lp, &mut basis, &limited, None);
        assert_eq!(stopped.status, LpStatus::MaxIterations);
        assert_eq!(stopped.iterations, 15);
        assert!(dual.is_none());
        let opts = DualSimplexOptions {
            max_iter: 17,
            ..Default::default()
        };
        let (result, dual) = solve_dual_from_basis(&lp, &mut basis, &opts, None);
        assert_eq!(result.status, LpStatus::Optimal);
        assert_eq!(result.iterations, 16);
        assert_eq!(result.profile.degenerate_pivots, 16);
        assert_eq!(dual.unwrap(), vec![0.; rows]);

        let solution = run_crossover(&lp, &initial, &tol, &ctl).unwrap();
        assert_eq!(solution.col_value, vec![1.; rows]);
        assert_eq!(solution.objective, 0.);
        assert_eq!(solution.basis.base_index, basis.base_index);
        verify(&lp, &solution);
    }

    #[test]
    fn even_cycle_midpoint_becomes_a_true_optimal_vertex() {
        for equality in [false, true] {
            let lp = model(
                &[
                    &[1., 1., 0., 0.],
                    &[0., 1., 1., 0.],
                    &[0., 0., 1., 1.],
                    &[1., 0., 0., 1.],
                ],
                &[-1.; 4],
                &[0.; 4],
                &[INF; 4],
                &if equality { [1.; 4] } else { [-INF; 4] },
                &[1.; 4],
            );
            let initial = seed(&lp, &[0.5; 4]);
            let solution = solve_and_compare(&lp, &initial, false);
            assert_eq!(solution.objective, -2.0);
            assert!(
                solution.col_value.iter().all(|&v| v == 0.0 || v == 1.0),
                "optimal-face midpoint was incorrectly returned: {:?}",
                solution.col_value
            );
            assert_ne!(solution.col_value, initial.primal[..4]);
            // An actual consumer can load exactly the exported basis.
            let mut warm = IncrementalDualSimplex::new(&lp, false);
            warm.load_basis(&solution.basis).unwrap();
            assert_eq!(warm.save_basis().base_index, solution.basis.base_index);
            assert_eq!(
                warm.save_basis().nonbase_index,
                solution.basis.nonbase_index
            );
            assert_eq!(
                warm.save_basis().nonbasic_move,
                solution.basis.nonbasic_move
            );
            let result = warm.solve(100, None);
            assert_eq!(result.status, IncLpStatus::Optimal);
            assert!((result.objective - solution.objective).abs() < 1e-8);
        }
    }

    #[test]
    fn free_boxed_fixed_upper_only_and_ranged_rows_match_dual_simplex() {
        let mut lp = model(
            &[
                &[1., 1., 0., 0., 0.],
                &[1., 0., 0., 0., -1.],
                &[0., 0., 0., 1., 0.],
                &[0., 1., 1., 0., 0.],
            ],
            &[1., 0.1, 2., -1., 1.],
            &[-INF, 0., 2., -INF, 0.],
            &[INF, 3., 2., 1., INF],
            &[4., 1., -2., 3.],
            &[4., INF, INF, 4.5],
        );
        lp.obj_offset = 7.0;
        let solution = solve_and_compare(&lp, &seed(&lp, &[2.5, 1.5, 2., 0., 0.5]), true);
        assert_eq!(solution.col_value, vec![1.5, 2.5, 2., 1., 0.]);
        assert!((solution.objective - 11.75).abs() < 1e-10);
    }

    #[test]
    fn primal_push_keeps_a_priced_basic_fixed_and_pushes_independent_columns() {
        let lp = model(
            &[&[1., 0.], &[0., 1.]],
            &[0., 0.],
            &[0.; 2],
            &[1.; 2],
            &[0.5, -INF],
            &[0.5, INF],
        );
        let ctl = Control::default();
        let mut initial = seed(&lp, &[0.5, 0.25]);
        initial.reduced_cost[2] = 1.;
        let mut state = Crossover::new(&lp, &initial, &ctl).unwrap();
        assert_eq!(state.primal_push(1e-10, &ctl).unwrap(), 0);
        // The first column enters at zero step, retaining its value. The
        // independent second column reaches its lower bound without a pivot.
        assert_eq!(state.base, [0, 3]);
        assert_eq!(state.x, [0.5, 0., -0.5, 0.]);
        assert_eq!(state.z[2], 1.);
    }

    #[test]
    fn primal_push_pivots_on_harris_blocker() {
        let lp = model(&[&[1., 1.]], &[0., 0.], &[0., 0.], &[0.6, 1.], &[1.], &[1.]);
        let mut initial = seed(&lp, &[0.5, 0.5]);
        initial.col_weight[0] = 10.0;
        let ctl = Control::default();
        let mut state = Crossover::new(&lp, &initial, &ctl).unwrap();
        state.crash(&ctl).unwrap();
        assert_eq!(state.base, vec![0]);
        state.dual_push(1e-10, &ctl).unwrap();
        state.primal_push(1e-10, &ctl).unwrap();
        assert_eq!(state.base, vec![1]);
        assert_eq!(state.x[0], 0.6);
        assert!((state.x[1] - 0.4).abs() < 1e-10);
        solve_and_compare(&lp, &initial, false);
    }

    #[test]
    fn deferred_primal_push_retries_after_another_column_enters() {
        let weak = 2f64.powi(-20);
        let rhs = 0.75 + 0.5 * weak;
        let lp = model(
            &[&[weak, 1., 0.], &[0., 0., 1.]],
            &[0.; 3],
            &[0.; 3],
            &[1.; 3],
            &[rhs, 0.],
            &[rhs, 0.],
        );
        let ctl = Control::default();
        let tol = tolerances();
        let initial = seed(&lp, &[0.5, 0.75, 0.]);
        let mut state = Crossover::new(&lp, &initial, &ctl).unwrap();
        state.pivot(1, 2, &ctl).unwrap();
        assert_eq!(state.updates, 1);

        // The fixed logical blocks column 0 on a dirty basis. Column 1 can
        // replace the logical at zero step, then absorb column 0's full push.
        assert_eq!(state.primal_push(tol.primal_tol, &ctl).unwrap(), 0);
        assert_eq!(state.updates, 1);
        assert_eq!(state.base, [1, 2]);
        assert_eq!(state.x[..3], [0., 0.75 + 0.5 * weak, 0.]);
        assert_eq!(state.residuals(), (0., 0.));
    }

    #[test]
    fn joint_pushes_use_cancellation_and_leave_rejected_points_intact() {
        let lp = model(
            &[&[1., 1.], &[1., 1.]],
            &[0.; 2],
            &[0.; 2],
            &[1.; 2],
            &[1.; 2],
            &[1.; 2],
        );
        let mut initial = seed(&lp, &[0.25, 0.75]);
        initial.row_dual = vec![1., -1.];
        initial.reduced_cost[2..].copy_from_slice(&[-1., 1.]);
        let mut state = Crossover::new(&lp, &initial, &Control::default()).unwrap();
        assert!(!state.try_joint_dual_push(&[(0, 2)], 1e-10));
        assert_eq!(state.y, initial.row_dual);
        assert_eq!(state.z, initial.reduced_cost);
        assert!(state.try_joint_dual_push(&[(0, 2), (1, 3)], 1e-10));
        assert_eq!(state.y, [0.; 2]);
        let before = state.x.clone();
        assert!(!state.try_joint_primal_push(&[0], 1e-10));
        assert_eq!(state.x, before);
        assert!(state.try_joint_primal_push(&[0, 1], 1e-10));
        assert_eq!(state.x, [0., 1., -1., -1.]);
        assert_eq!(state.base, [2, 3]);
        let basis = state.take_basis();
        verify(&lp, &state.into_solution(&lp, basis));
    }

    #[test]
    fn crash_augmenting_path_reassigns_an_occupied_row() {
        let lp = model(
            &[&[1., 1.], &[1., 0.]],
            &[0.; 2],
            &[0.; 2],
            &[1.; 2],
            &[1., 0.5],
            &[1., 0.5],
        );
        let ctl = Control::default();
        let mut state = Crossover::new(&lp, &seed(&lp, &[0.5; 2]), &ctl).unwrap();
        state.exchange(0, 0);
        let mut edge_visits = 0;
        assert_eq!(
            state
                .augment_crash_matching(&[1], &[false; 2], 4, 0.0, &mut edge_visits, &ctl)
                .unwrap(),
            1
        );
        assert_eq!(state.base, [1, 0]);
        assert_eq!(state.nonbase, [2, 3]);
        state.matrix.rebuild_partition(&state.inverse);
        assert_eq!(state.refactor(&ctl).unwrap(), 0);
        state.refresh_vertex();
        let basis = state.take_basis();
        verify(&lp, &state.into_solution(&lp, basis));
    }

    #[test]
    fn primal_push_retries_a_consistent_weak_pivot_before_snapping() {
        let a = 2f64.powi(-20);
        let lp = model(&[&[a]], &[0.], &[0.], &[1.], &[0.25 * a], &[0.25 * a]);
        let ctl = Control::default();
        let mut state = Crossover::new(&lp, &seed(&lp, &[0.25]), &ctl).unwrap();
        assert_eq!(state.primal_push(1e-10, &ctl).unwrap(), 0);
        assert_eq!(state.base, [0]);
        assert_eq!(state.x, [0.25, -0.25 * a]);
    }

    #[test]
    fn rejected_primal_update_preserves_the_old_partition_and_point() {
        let a = 2f64.powi(-26);
        let b = 2f64.powi(-40);
        let rhs = 0.75 * b;
        let lp = model(&[&[a, b]], &[0.; 2], &[0.; 2], &[1.; 2], &[rhs], &[rhs]);
        let ctl = Control::default();
        let mut state = Crossover::new(&lp, &seed(&lp, &[0., 0.75]), &ctl).unwrap();
        state.pivot(0, 0, &ctl).unwrap();
        // Moving x1 upward is blocked by x0 at zero. The tableau entry
        // clears Harris, but the incoming U diagonal would be too small.
        let point = state.x.clone();
        assert_ne!(
            state
                .try_primal_push(1, 1e-12, false, PIVOT_ZERO_TOL, &ctl)
                .unwrap(),
            PrimalPushStatus::Pushed
        );
        assert_eq!(state.base, [0]);
        assert_eq!(state.x, point);
    }

    #[test]
    fn warm_simplex_repairs_primal_infeasibility_after_a_small_pivot_snap() {
        // Basic column x1 has coefficient 1e3 while interior nonbasic x0 has
        // coefficient 1e-8: the tableau entry 1e-11 is below CLEANUP_PIVOT_TOL
        // (1e-10), so primal_push snaps x0, while x0's column itself (1e-8) is
        // nonsingular in LuFactor and warm simplex repairs the basis cleanly.
        let weak = 1e-8;
        let big = 1e3;
        for (x0, bound) in [(250., 0.), (750., 1000.)] {
            let rhs = weak * x0;
            let lp = model(
                &[&[weak, big]],
                &[weak, big],
                &[0., 0.],
                &[1000., 0.],
                &[rhs],
                &[rhs],
            );
            let initial = seed(&lp, &[x0, 0.]);
            let ctl = Control::default();
            let tol = tolerances();
            let mut state = Crossover::new(&lp, &initial, &ctl).unwrap();
            state.exchange(0, state.inverse[1] as usize);
            state.matrix.rebuild_partition(&state.inverse);
            state.refactor(&ctl).unwrap();
            state.dual_push(tol.dual_tol, &ctl).unwrap();
            assert_eq!(state.primal_push(tol.primal_tol, &ctl).unwrap(), 1);
            assert_eq!(state.base, [1]);
            assert_eq!(state.x[0], bound);
            state.recompute_primal();
            assert!(state.cleanup_leaving(&tol, false).is_some());

            let solution = run_crossover(&lp, &initial, &tol, &ctl).unwrap();
            assert!((solution.col_value[0] - x0).abs() < 1e-9);
            assert_eq!(solution.col_value[1], 0.);
            assert!((solution.objective - rhs).abs() < 1e-9);
            assert!((solution.row_dual[0] - 1.).abs() < 1e-9);
            verify(&lp, &solution);
        }
    }

    #[test]
    fn dual_push_pivots_without_violating_admissible_signs() {
        let lp = model(
            &[&[1., 1.]],
            &[2., 1.],
            &[0., 0.],
            &[INF, INF],
            &[0.],
            &[0.],
        );
        let mut initial = seed(&lp, &[0., 0.]);
        initial.reduced_cost = vec![2., 1., 0.];
        let ctl = Control::default();
        let mut state = Crossover::new(&lp, &initial, &ctl).unwrap();
        state.pivot(0, 0, &ctl).unwrap();
        state.dual_push(1e-10, &ctl).unwrap();
        assert_eq!(state.base, vec![1]);
        assert_eq!(state.y, vec![1.]);
        assert_eq!(state.z, vec![1., 0., -1.]);
        assert!(matches!(
            state.quick_cleanup(&tolerances(), &ctl).unwrap(),
            QuickCleanup::Candidate(_)
        ));
        assert_eq!(state.residuals(), (0., 0.));
    }

    #[test]
    fn singular_repair_rebuilds_nonbasic_values_and_partition() {
        let lp = model(
            &[&[1., 1.], &[1., 1.]],
            &[1., 2.],
            &[0., 0.],
            &[2., 2.],
            &[1., 1.],
            &[1., 1.],
        );
        let initial = seed(&lp, &[0.5, 0.5]);
        let ctl = Control::default();
        let mut state = Crossover::new(&lp, &initial, &ctl).unwrap();
        state.base = vec![0, 1];
        state.nonbase = vec![2, 3];
        state.inverse = vec![-1, -1, 0, 1];
        assert_eq!(state.refactor(&ctl).unwrap(), 1);
        assert_eq!(state.x, initial.primal);
        for (slot, &j) in state.nonbase.iter().enumerate() {
            assert_eq!(state.inverse[j], slot as i32);
        }
        state.tableau_row(0);
        for (slot, &j) in state.nonbase.clone().iter().enumerate() {
            state.column(j);
            assert!((state.row.array[slot] - state.direction.array[0]).abs() < 1e-10);
        }
        assert!(matches!(
            state.quick_cleanup(&tolerances(), &ctl).unwrap(),
            QuickCleanup::Candidate(_)
        ));
        assert!(state.nonbase.iter().all(|&j| state.at_bound(j)));
        assert_eq!(state.residuals(), (0., 0.));
        solve_and_compare(&lp, &initial, true);
    }

    #[test]
    fn cleanup_pivots_on_small_unsupported_cost_before_certificate_repair() {
        let lp = model(&[&[1.0]], &[-2e-9], &[0.0], &[INF], &[-INF], &[100.0]);
        let solution = run_crossover(
            &lp,
            &seed(&lp, &[0.0]),
            &Tolerances::default(),
            &Control::default(),
        )
        .unwrap();
        assert_eq!(solution.col_value, [100.0]);
        assert_eq!(solution.row_dual, [-2e-9]);
    }

    #[test]
    fn cleanup_batches_full_solves_across_sparse_pivots_and_bound_flips() {
        let ctl = Control::default();
        // Each block needs a bound flip in column 0 and a pivot in column 1.
        let block = model(
            &[&[0., 1.]],
            &[-1., -2.],
            &[0.; 2],
            &[1., INF],
            &[-INF],
            &[2.],
        );
        let lp = block_diagonal(&block, 128);
        let mut state = Crossover::new(&lp, &seed(&lp, &vec![0.; lp.num_col]), &ctl).unwrap();
        assert!(matches!(
            state.quick_cleanup(&tolerances(), &ctl).unwrap(),
            QuickCleanup::Candidate(_)
        ));
        for (r, block_x) in state.x[..lp.num_col].chunks_exact(2).enumerate() {
            assert_eq!(block_x, [1., 2.]);
            assert_eq!(state.base[r], 2 * r + 1);
        }
        assert_eq!(state.residuals(), (0., 0.));
        assert_eq!(state.full_primal_solves, state.full_dual_solves);
        assert!(
            (2..=4).contains(&state.full_primal_solves),
            "{}",
            state.full_primal_solves
        );
    }

    #[test]
    fn cleanup_updates_match_fresh_basis_solves() {
        let ctl = Control::default();
        // The first pivot changes prices in both columns. Repeating blocks
        // keeps several sparse FT updates live before a refactor is due.
        for dual in [false, true] {
            let costs = if dual { [2., 1.] } else { [-2., -1.] };
            let lo = if dual { 3. } else { -INF };
            let block = model(
                &[&[2., 0.5], &[1., 3.]],
                &costs,
                &[0.; 2],
                &[INF; 2],
                &[lo; 2],
                &[4.; 2],
            );
            let lp = block_diagonal(&block, 64);
            let mut state = Crossover::new(&lp, &seed(&lp, &vec![0.; lp.num_col]), &ctl).unwrap();
            state.recompute_primal();
            state.recompute_dual();
            for _ in 0..4 {
                let rebuilt = if dual {
                    state
                        .dual_cleanup_step(
                            state.cleanup_leaving(&tolerances(), false).unwrap(),
                            false,
                            tolerances().dual_tol * 0.1,
                            CLEANUP_PIVOT_TOL,
                            true,
                            &ctl,
                        )
                        .unwrap()
                } else {
                    state
                        .primal_cleanup_step(
                            state
                                .cleanup_entering(tolerances().dual_tol, false)
                                .unwrap(),
                            &tolerances(),
                            CLEANUP_PIVOT_TOL,
                            false,
                            true,
                            &ctl,
                        )
                        .unwrap()
                };
                assert_eq!(rebuilt, CleanupStep::Advanced { refactored: false });
                let (x, y, z) = (state.x.clone(), state.y.clone(), state.z.clone());
                state.recompute_primal();
                state.recompute_dual();
                for (updated, solved) in x
                    .iter()
                    .chain(&y)
                    .chain(&z)
                    .zip(state.x.iter().chain(&state.y).chain(&state.z))
                {
                    assert!(
                        (updated - solved).abs() < 1e-12,
                        "{updated} versus {solved}"
                    );
                }
                // Continue from the incremental values, including their roundoff.
                (state.x, state.y, state.z) = (x, y, z);
            }
        }
    }

    #[test]
    fn warm_cleanup_handles_primal_dual_and_neither_feasible_bases() {
        // These seeds intentionally precede barrier convergence. With only
        // logical basics they exercise all three cleanup entry conditions.
        let lp = model(
            &[&[1., 1.]],
            &[-2., -1.],
            &[0., 0.],
            &[2., 2.],
            &[-INF],
            &[1.],
        );
        let ctl = Control::default();
        for x in [[0., 0.], [2., 2.]] {
            let mut state = Crossover::new(&lp, &seed(&lp, &x), &ctl).unwrap();
            assert!(matches!(
                state.quick_cleanup(&tolerances(), &ctl).unwrap(),
                QuickCleanup::Candidate(_)
            ));
            assert!(state.residuals().0 < 1e-8 && state.residuals().1 < 1e-8);
            assert_eq!(state.x[..2], [1., 0.]);
            assert!(state.base.contains(&0));
        }
        let lp = model(
            &[&[1., 1.]],
            &[2., 1.],
            &[0., 0.],
            &[INF, INF],
            &[1.],
            &[1.],
        );
        let mut state = Crossover::new(&lp, &seed(&lp, &[0., 0.]), &ctl).unwrap();
        assert!(matches!(
            state.quick_cleanup(&tolerances(), &ctl).unwrap(),
            QuickCleanup::Candidate(_)
        ));
        assert_eq!(state.x[..2], [0., 1.]);
        assert!(state.residuals().0 < 1e-8 && state.residuals().1 < 1e-8);
    }

    #[test]
    fn independent_free_columns_precede_large_weights_and_dependent_columns() {
        let lp = model(
            &[&[1., 1., 0.], &[0., 0., 1.]],
            &[0.; 3],
            &[-INF, 0., 0.],
            &[INF; 3],
            &[1., 1.],
            &[1., 1.],
        );
        let mut initial = seed(&lp, &[0.5, 0.5, 1.]);
        initial.col_weight = vec![0., 1e20, 1., 0., 0.];
        let ctl = Control::default();
        let mut state = Crossover::new(&lp, &initial, &ctl).unwrap();
        state.crash(&ctl).unwrap();
        assert!(state.base.contains(&0));
        assert!(!state.base.contains(&1));
        solve_and_compare(&lp, &initial, false);
    }

    #[test]
    fn dropping_compares_bound_distance_with_the_signed_multiplier() {
        let lp = model(
            &[],
            &[0.; 7],
            &[0., 0., 0., 2., -INF, 0., -INF],
            &[1., 1., 1., 2., INF, INF, 1.],
            &[],
            &[],
        );
        let mut initial = seed(&lp, &[0.1, 0.9, 0.5, 2., 4., 0.01, 0.99]);
        initial.reduced_cost = vec![0.2, -0.2, 0.1, -7., 10., 0.1, -0.1];
        let state = Crossover::new(&lp, &initial, &Control::default()).unwrap();
        assert_eq!(state.x, vec![0., 1., 0.5, 2., 4., 0., 1.]);
        assert_eq!(state.z, vec![0.2, -0.2, 0., -7., 0., 0.1, -0.1]);
    }

    #[test]
    fn a_tiny_harris_blocker_is_not_mistaken_for_a_full_step() {
        let lp = model(
            &[&[1., 1e-12]],
            &[0., -1.],
            &[0., 0.],
            &[1., INF],
            &[0.],
            &[0.],
        );
        let ctl = Control::default();
        let mut state = Crossover::new(&lp, &seed(&lp, &[0., 0.]), &ctl).unwrap();
        state.pivot(0, 0, &ctl).unwrap();
        state.column(1);
        assert!(
            state
                .primal_blocker(1.0, f64::INFINITY, 1e-10, CLEANUP_PIVOT_TOL, false)
                .is_err()
        );
    }

    #[test]
    fn empty_rows_columns_and_free_nonbasics_are_legal() {
        let lp = model(
            &[],
            &[1., -1., 0., 3.],
            &[2., -INF, -INF, 4.],
            &[INF, 3., INF, 4.],
            &[],
            &[],
        );
        let solution = solve_and_compare(&lp, &seed(&lp, &[3., 2., 5., 4.]), false);
        assert_eq!(solution.col_value, vec![2., 3., 0., 4.]);
        assert_eq!(
            solution.basis.nonbasic_move,
            vec![1, -1, NONBASIC_MOVE_FREE, 0]
        );
        let lp = model(&[&[], &[]], &[], &[], &[], &[-1., 0.], &[1., 0.]);
        solve_and_compare(&lp, &seed(&lp, &[]), true);
    }

    #[test]
    fn cancellation_deadline_budget_and_malformed_seed_return_errors() {
        let lp = model(&[&[1.]], &[1.], &[0.], &[1.], &[0.], &[1.]);
        let mut initial = seed(&lp, &[0.5]);
        let cancelled = AtomicBool::new(true);
        for ctl in [
            Control {
                cancel: crate::api::Cancel::new(&cancelled),
                ..Control::default()
            },
            Control {
                deadline: Some(Instant::now()),
                ..Control::default()
            },
            Control {
                max_bytes: 0,
                ..Control::default()
            },
        ] {
            assert!(run_crossover(&lp, &initial, &tolerances(), &ctl).is_err());
        }
        initial.col_weight.pop();
        assert!(run_crossover(&lp, &initial, &tolerances(), &Control::default()).is_err());
        initial = seed(&lp, &[0.5]);
        initial.primal[0] = f64::NAN;
        assert!(run_crossover(&lp, &initial, &tolerances(), &Control::default()).is_err());
    }

    #[test]
    fn endpoint_pushes_reach_the_vertex_without_exchanges() {
        let m = 48;
        let n = 2 * m;
        let rows: Vec<Vec<_>> = (0..m)
            .map(|r| (0..n).map(|j| if j / 2 == r { 1.0 } else { 0.0 }).collect())
            .collect();
        let borrowed: Vec<_> = rows.iter().map(Vec::as_slice).collect();
        let lp = model(
            &borrowed,
            &vec![0.0; n],
            &vec![0.0; n],
            &vec![1.0; n],
            &vec![1.0; m],
            &vec![1.0; m],
        );
        let initial = seed(&lp, &vec![0.5; n]);
        let ctl = Control::default();
        let mut state = Crossover::new(&lp, &initial, &ctl).unwrap();
        state.crash(&ctl).unwrap();
        assert_eq!(state.updates, 0);
        state.primal_push(1e-10, &ctl).unwrap();
        assert_eq!(state.updates, 0);
        assert!(state.x[..n].iter().all(|&v| v == 0.0 || v == 1.0));
        let solution = run_crossover(&lp, &initial, &tolerances(), &ctl).unwrap();
        verify(&lp, &solution);
    }

    #[test]
    fn paired_push_preserves_priced_rows_and_obeys_unpriced_slack_bounds() {
        let lp = model(
            &[&[1., 1.], &[1., 1.], &[1., 0.], &[0., 1.]],
            &[-1., -1.],
            &[0.; 2],
            &[1.; 2],
            &[1., -INF, 0.25, 0.5],
            &[1., 1., 0.75, INF],
        );
        let mut initial = seed(&lp, &[0.5, 0.5]);
        initial.row_dual[1] = -1.;
        initial.reduced_cost[3] = 1.;
        let mut state = Crossover::new(&lp, &initial, &Control::default()).unwrap();
        assert_eq!(state.push_pair(0, 1), 0);
        // The fourth row leaves its bound while the third stops the pair.
        assert_eq!(state.x, [0.25, 0.75, -1., -1., -0.25, -0.75]);
        assert_eq!(state.y, initial.row_dual);
        assert_eq!(state.z, initial.reduced_cost);
    }

    #[test]
    fn infeasible_restricted_face_retains_the_seed_for_full_model_cleanup() {
        let lp = model(&[&[1., 1.]], &[0., 1.], &[0.; 2], &[1.; 2], &[1.], &[1.]);
        let ctl = Control::default();
        let mut state = Crossover::new(&lp, &seed(&lp, &[0., 0.]), &ctl).unwrap();
        let before = (state.x.clone(), state.weight.clone());
        assert!(!state.solve_restricted_face(&lp, &tolerances(), &ctl));
        assert_eq!((state.x, state.weight), before);
    }

    #[test]
    fn competitive_singleton_is_crashed_before_a_heavier_overlapping_column() {
        let lp = model(
            &[&[1., 1.], &[2., 0.]],
            &[0.; 2],
            &[0.; 2],
            &[1.; 2],
            &[-INF; 2],
            &[INF; 2],
        );
        let mut initial = seed(&lp, &[0.5; 2]);
        initial.col_weight[..2].copy_from_slice(&[10., 6.]);
        let ctl = Control::default();
        let mut state = Crossover::new(&lp, &initial, &ctl).unwrap();
        state.crash(&ctl).unwrap();
        assert_eq!(state.base, [1, 0]);
        assert_eq!(state.ftran_density, 0.);
    }

    #[test]
    fn crash_batches_a_linking_row_and_singletons_without_ft_updates() {
        // All structural columns touch row zero and one private row. The
        // private pivots form a diagonal block in the bordered basis.
        let n = 1024;
        let mut lp = model(&[], &vec![0.; n], &vec![0.; n], &vec![1.; n], &[], &[]);
        lp.num_row = n + 1;
        lp.row_lb = vec![-INF; n + 1];
        lp.row_ub = vec![INF; n + 1];
        lp.a_start = (0..=n).map(|j| 2 * j).collect();
        lp.a_index = (0..n).flat_map(|j| [0, j + 1]).collect();
        lp.a_value = vec![1.; 2 * n];
        let ctl = Control::default();
        let mut state = Crossover::new(&lp, &seed(&lp, &vec![0.5; n]), &ctl).unwrap();
        state.crash(&ctl).unwrap();
        assert_eq!(state.base[0], n);
        assert!(state.base[1..].iter().copied().eq(0..n));
        assert_eq!(state.ftran_density, 0.); // no numerical fallback solves
        assert_eq!(state.updates, 0);
        assert_eq!(state.factor.l_index.len() + state.factor.u_index.len(), n);
    }

    #[test]
    fn large_crash_keeps_barrier_weights_after_complementary_dropping() {
        // Two columns compete for each row. Dropping snaps both to zero.
        let block = model(
            &[&[1., 1.]],
            &[2e-4, 1e-4],
            &[0.; 2],
            &[1.; 2],
            &[1.],
            &[1.],
        );
        let rows = 188_696;
        let lp = block_diagonal(&block, rows);
        let mut initial = seed(&lp, &vec![1e-5; lp.num_col]);
        initial.reduced_cost[..lp.num_col].copy_from_slice(&lp.col_cost);
        for weights in initial.col_weight[..lp.num_col].chunks_exact_mut(2) {
            weights.copy_from_slice(&[0.25, 8.]);
        }
        let ctl = Control::default();
        let mut state = Crossover::new(&lp, &initial, &ctl).unwrap();
        assert!(state.x[..lp.num_col].iter().all(|&v| v == 0.));
        let initial_builds = state.lu_builds;
        state.crash(&ctl).unwrap();
        assert_eq!(state.lu_builds - initial_builds, 1);
        assert!(state.base.iter().enumerate().all(|(r, &j)| j == 2 * r + 1));
        state.prepare_vertex(&ctl).unwrap();
        assert_eq!(state.residuals(), (0., 0.));
    }

    #[test]
    fn large_sparse_crossover_batches_overlapping_candidates() {
        // The first column covers both rows. The second is independent,
        // but has no untouched pivot row. The third must push to zero.
        let block = model(
            &[&[1., 1., 1.], &[1., -1., 1.]],
            &[0.; 3],
            &[0.; 3],
            &[2.; 3],
            &[1.5, 0.5],
            &[1.5, 0.5],
        );
        let copies = 25_000;
        let lp = block_diagonal(&block, copies);
        let initial = seed(&lp, &[0.5; 3].repeat(copies));
        let ctl = Control {
            deadline: Some(Instant::now() + Duration::from_secs(10)),
            ..Control::default()
        };
        let mut state = Crossover::new(&lp, &initial, &ctl).unwrap();
        let initial_builds = state.lu_builds;
        let start = Instant::now();
        state.crash(&ctl).unwrap();
        let crash_time = start.elapsed();
        let crash_builds = state.lu_builds;
        state.dual_push(1e-10, &ctl).unwrap();
        let dual_builds = state.lu_builds;
        state.primal_push(1e-10, &ctl).unwrap();
        let primal_builds = state.lu_builds;
        eprintln!(
            "50k rows: init {initial_builds}, crash {} ({crash_time:?}), dual {}, primal {} ({:?} since crash)",
            crash_builds - initial_builds,
            dual_builds - crash_builds,
            primal_builds - dual_builds,
            start.elapsed() - crash_time
        );
        state.prepare_vertex(&ctl).unwrap();
        let basis = state.take_basis();
        let sol = state.into_solution(&lp, basis);
        assert!(sol.col_value.chunks_exact(3).all(|x| x == [1., 0.5, 0.]));
        assert_eq!(
            super::super::form::verify_basic(&lp, &sol, &tolerances()).unwrap(),
            (0., 0., 0., 0.)
        );
        assert_eq!(crash_builds - initial_builds, 1);
        assert_eq!(primal_builds, crash_builds);
    }

    #[test]
    fn wide_crash_batches_overlaps_below_the_large_row_cutoff() {
        let block = model(
            &[&[1., 1., 1., 1., 1.], &[1., -1., 1., -1., 1.]],
            &[0.; 5],
            &[0.; 5],
            &[1.; 5],
            &[2.5, 0.5],
            &[2.5, 0.5],
        );
        let lp = block_diagonal(&block, 1900);
        let initial = seed(&lp, &vec![0.5; lp.num_col]);
        let ctl = Control::default();
        let mut state = Crossover::new(&lp, &initial, &ctl).unwrap();
        let builds = state.lu_builds;
        state.crash(&ctl).unwrap();
        assert_eq!(state.lu_builds - builds, 1);
        assert_eq!(state.ftran_density, 0.);
        assert!(state.base.iter().all(|&j| j < lp.num_col));
        let sol = run_crossover(&lp, &initial, &tolerances(), &ctl).unwrap();
        super::super::verify_ipm_basic(&lp, &sol, &tolerances()).unwrap();
    }

    #[test]
    fn plateau_restarts_end_when_exchanges_only_recycle_basic_columns() {
        let mut seen = [false; 5];
        assert!(visit_plateau_basis(&mut seen, &[0, 4]));
        assert!(visit_plateau_basis(&mut seen, &[4, 2]));
        // Different partition and ordering, but neither variable is new.
        assert!(!visit_plateau_basis(&mut seen, &[2, 0]));
        assert!(!visit_plateau_basis(&mut seen, &[4, 0]));
    }

    #[test]
    fn timed_out_preferred_cleanup_yields_the_basis_to_the_other_method() {
        let block = model(
            &[&[1.], &[1.], &[1.], &[1.]],
            &[0.],
            &[0.],
            &[1.],
            &[1.; 4],
            &[1.; 4],
        );
        let lp = block_diagonal(&block, 8);
        let ctl = Control {
            deadline: Some(Instant::now() + Duration::from_secs(10)),
            ..Default::default()
        };
        let tol = tolerances();
        // Expire only the preferred method's slice, with the caller's
        // deadline still live. Both methods see a real degenerate tall LP.
        for (preferred, first, next) in [
            (
                CleanupMethod::DualPhaseTwo,
                SimplexMethod::Dual,
                SimplexMethod::Primal,
            ),
            (
                CleanupMethod::Primal,
                SimplexMethod::Primal,
                SimplexMethod::Dual,
            ),
        ] {
            let opts = DualSimplexOptions {
                deadline: Some(Instant::now()),
                ..handoff_options(100, &tol, &ctl)
            };
            HANDOFF_ATTEMPTS.with_borrow_mut(Vec::clear);
            let sol = warm_cleanup(
                &lp,
                logical_basis(&lp, vec![1; 8]),
                preferred,
                opts,
                &tol,
                &ctl,
            )
            .unwrap();
            HANDOFF_ATTEMPTS.with_borrow(|a| {
                assert_eq!(a[0], (first, LpStatus::TimeLimit, 0));
                assert_eq!((a[1].0, a[1].1), (next, LpStatus::Optimal));
            });
            super::super::verify_ipm_basic(&lp, &sol, &tol).unwrap();
        }
    }

    #[test]
    fn warm_pricing_pivots_a_small_unsupported_improving_cost() {
        let price = 2.0_f64.powi(-42);
        let upper = 2.0_f64.powi(40);
        let lp = model(&[&[1.]], &[-price], &[0.], &[INF], &[-INF], &[upper]);
        let tol = Tolerances {
            dual_tol: CERTIFICATE_TOL,
            ..tolerances()
        };
        let ctl = Control::default();
        let sol = simplex_handoff(
            &lp,
            logical_basis(&lp, vec![1]),
            CleanupMethod::Dual,
            100,
            &tol,
            &ctl,
        )
        .unwrap();
        assert_eq!(sol.col_value, [upper]);
        assert_eq!(sol.objective, -0.25);
        assert_eq!(
            super::super::form::verify_basic(&lp, &sol, &tol).unwrap(),
            (0., 0., 0., 0.)
        );
    }

    #[test]
    fn crossover_certifies_one_sided_noise_with_a_transitive_bound() {
        // x0 >= 0, 3*x0 = x1, x1 = x2, -1 <= x2 <= 1.
        // The rounded equality price points towards x0's missing upper
        // bound. The two equalities jointly bound its objective effect.
        let cost = -2_f64.powi(-59);
        let y = cost / 3.;
        let lp = model(
            &[&[3., -1., 0.], &[0., 1., -1.]],
            &[cost, -y, 0.],
            &[0., -INF, -1.],
            &[INF, INF, 1.],
            &[0.; 2],
            &[0.; 2],
        );
        let mut sol = BasicSolution {
            col_value: vec![0.; 3],
            row_activity: vec![0.; 2],
            row_dual: vec![y, 0.],
            col_dual: super::super::form::original_reduced_costs(&lp, &[y, 0.]),
            objective: 0.,
            basis: BasisSnapshot {
                num_row: 2,
                base_index: vec![1, 2],
                nonbase_index: vec![0, 3, 4],
                nonbasic_move: vec![1, 0, 0],
            },
        };
        let noise = -9.62964972193618e-35;
        assert_eq!(sol.col_dual[0], noise);
        certify(&lp, &mut sol, &tolerances(), &Control::default()).unwrap();
        assert_eq!(sol.col_dual[0], 0.);
        assert_eq!(
            super::super::form::verify_basic(&lp, &sol, &tolerances())
                .unwrap()
                .1,
            -noise
        );
        let strict = Tolerances {
            dual_tol: (-noise).next_down(),
            ..tolerances()
        };
        assert!(super::super::form::verify_basic(&lp, &sol, &strict).is_err());
    }

    #[test]
    fn weak_tableau_entry_does_not_block_a_subtolerance_dual_step() {
        let a = 2_f64.powi(-24);
        let step = 2_f64.powi(-20);
        let lp = model(&[&[a]], &[a * step], &[-INF], &[INF], &[0.], &[0.]);
        let mut initial = seed(&lp, &[0.]);
        initial.row_dual[0] = step;
        initial.reduced_cost[1] = -step;
        let ctl = Control::default();
        let tol = tolerances();
        let mut state = Crossover::new(&lp, &initial, &ctl).unwrap();
        state.dual_push(tol.dual_tol, &ctl).unwrap();
        assert_eq!(state.base, [1]);
        assert_eq!(state.z, [0., 0.]);
        assert_eq!(state.y, [0.]);
        let basis = state.take_basis();
        let mut sol = state.into_solution(&lp, basis);
        certify(&lp, &mut sol, &tol, &ctl).unwrap();
        assert_eq!(
            super::super::form::verify_basic(&lp, &sol, &tol).unwrap().1,
            a * step
        );
    }

    #[test]
    fn strict_free_price_blocks_subtolerance_dual_push() {
        // The equality logical is basic. Moving its tiny multiplier to zero
        // would leave the free nonbasic with an unsupported positive price.
        let price = 2.0_f64.powi(-40);
        let lp = model(&[&[1.]], &[price], &[-INF], &[INF], &[0.], &[0.]);
        let mut initial = seed(&lp, &[0.]);
        initial.row_dual[0] = price;
        initial.reduced_cost[1] = -price;
        let ctl = Control::default();
        let mut state = Crossover::new(&lp, &initial, &ctl).unwrap();
        state.dual_push(1e-8, &ctl).unwrap();
        assert_eq!(state.base, [0]);
        assert_eq!(state.y, [price]);
        assert_eq!(state.z, [0., -price]);
    }

    #[test]
    fn expired_crash_slice_still_pushes_priced_basics_and_interior_nonbasics() {
        let price = 2.0_f64.powi(-40);
        let lp = model(
            &[&[1., 0., 0.], &[0., 1., 1.]],
            &[price, 0., 0.],
            &[-INF, 0., 0.],
            &[INF, 1., 1.],
            &[0., 1.],
            &[0., 1.],
        );
        let mut initial = seed(&lp, &[0., 0.5, 0.5]);
        initial.row_dual[0] = price;
        initial.reduced_cost[lp.num_col] = -price;
        let ctl = Control::default();
        let expired = Control {
            deadline: Some(Instant::now()),
            ..ctl
        };
        let tol = tolerances();
        let mut state = Crossover::new(&lp, &initial, &ctl).unwrap();
        let (quick, _) = state.crash_and_push(&lp, &tol, &ctl, &expired).unwrap();
        assert_eq!(quick, QuickCleanup::Candidate(1));
        assert_eq!(state.base[0], 0);
        assert!(state.base[1] == 1 || state.base[1] == 2);
        assert!(state.nonbase.iter().all(|&j| state.at_bound(j)));
        let basis = state.take_basis();
        verify(&lp, &state.into_solution(&lp, basis));
    }

    #[test]
    fn cancelled_push_does_not_snap_an_interior_point() {
        let lp = model(
            &[&[1., 1.]],
            &[1., 2.],
            &[-INF, 0.],
            &[INF, INF],
            &[1.],
            &[1.],
        );
        let mut state = Crossover::new(&lp, &seed(&lp, &[0.5, 0.5]), &Control::default()).unwrap();
        let expired = Control {
            deadline: Some(Instant::now()),
            ..Control::default()
        };
        let old = state.x.clone();
        assert!(state.push_vertex(&tolerances(), &expired).is_err());
        assert_eq!(state.x, old);
    }

    #[test]
    fn crash_vertex_selects_priced_sides_and_preserves_a_rejected_seed() {
        // Nearest-bound snapping chooses zero for both columns. Repricing
        // the basis puts x0 on its upper bound and requires no exchanges.
        let ctl = Control::default();
        let tol = tolerances();
        for (rhs, accepted) in [(1., true), (0.5, false)] {
            let lp = model(&[&[1., 1.]], &[-1., 0.], &[0.; 2], &[1.; 2], &[rhs], &[rhs]);
            let mut state = Crossover::new(&lp, &seed(&lp, &[0.25; 2]), &ctl).unwrap();
            let original = (state.x.clone(), state.y.clone(), state.z.clone());
            assert_eq!(state.try_crash_vertex(&lp, &tol), accepted);
            if accepted {
                assert_eq!(state.x, [1., 0., -1.]);
                let basis = state.take_basis();
                verify(&lp, &state.into_solution(&lp, basis));
            } else {
                assert_eq!((state.x, state.y, state.z), original);
            }
        }
    }

    #[test]
    fn joint_dual_push_skips_degenerate_exchanges_for_roundoff() {
        let price = 2_f64.powi(-40);
        let block = model(&[&[1.]], &[price], &[-INF], &[INF], &[0.], &[0.]);
        let lp = block_diagonal(&block, UPDATE_WINDOW);
        let mut initial = seed(&lp, &vec![0.; lp.num_col]);
        initial.row_dual.fill(price);
        initial.reduced_cost[..lp.num_col].fill(0.);
        initial.reduced_cost[lp.num_col..].fill(-price);
        let ctl = Control::default();
        let mut state = Crossover::new(&lp, &initial, &ctl).unwrap();
        let base = state.base.clone();
        let builds = state.lu_builds;
        state.dual_push(1e-10, &ctl).unwrap();
        assert_eq!(state.base, base);
        assert_eq!(state.lu_builds, builds);
        assert!(state.z.iter().all(|&z| z == 0.));
        state.prepare_vertex(&ctl).unwrap();
        let basis = state.take_basis();
        let mut sol = state.into_solution(&lp, basis);
        certify(&lp, &mut sol, &tolerances(), &ctl).unwrap();
        assert!(sol.col_dual.iter().all(|&z| z == 0.));
    }

    #[test]
    fn wide_weak_blocker_retries_without_rebuilding_a_valid_basis() {
        let weak = 2_f64.powi(-20);
        let mut lp = model(
            &[&[weak, 0.], &[0., 1.]],
            &[0.; 2],
            &[0.; 2],
            &[1.; 2],
            &[weak / 2., 0.],
            &[weak / 2., 0.],
        );
        // Empty fixed columns make this a short, wide partition.
        lp.num_col = LARGE_BASIS_ROWS;
        lp.a_start.resize(lp.num_col + 1, lp.a_value.len());
        lp.col_cost.resize(lp.num_col, 0.);
        lp.col_lb.resize(lp.num_col, 0.);
        lp.col_ub.resize(lp.num_col, 0.);
        lp.col_is_int.resize(lp.num_col, false);
        let mut x = vec![0.; lp.num_col];
        x[0] = 0.5;
        let ctl = Control::default();
        let mut state = Crossover::new(&lp, &seed(&lp, &x), &ctl).unwrap();
        state.pivot(1, 1, &ctl).unwrap();
        let builds = state.lu_builds;
        assert_eq!(
            state
                .try_primal_push(0, 1e-10, false, PIVOT_ZERO_TOL, &ctl)
                .unwrap(),
            PrimalPushStatus::BlockedSmallPivot
        );
        assert_eq!(
            state
                .try_primal_push(0, 1e-10, false, RETRY_PIVOT_TOL, &ctl)
                .unwrap(),
            PrimalPushStatus::Pushed
        );
        assert_eq!(state.lu_builds, builds);
        assert_eq!(state.base, [0, 1]);
    }

    #[test]
    fn large_sparse_pushes_finish_the_tail_without_warm_simplex() {
        let block = model(
            &[&[1., 1., 0., 0.], &[0., 0., 1., 1.]],
            &[0., -1., 0., 0.],
            &[0.; 4],
            &[1., 1., 0.75, 1.],
            &[0., 1.],
            &[0., 1.],
        );
        let copies = 2048;
        let lp = block_diagonal(&block, copies);
        let mut initial = seed(&lp, &[0., 0., 0.5, 0.5].repeat(copies));
        for b in 0..copies {
            initial.row_dual[2 * b] = -2.;
            initial.reduced_cost[lp.num_col + 2 * b] = 2.;
            initial.reduced_cost[4 * b..4 * b + 2].copy_from_slice(&[2., 1.]);
        }
        let ctl = Control::default();
        let tol = tolerances();
        let mut state = Crossover::new(&lp, &initial, &ctl).unwrap();
        state.crash(&ctl).unwrap();
        let after_crash = state.lu_builds;
        state.dual_push(tol.dual_tol, &ctl).unwrap();
        assert!((0..copies).all(|b| state.base[2 * b] == 4 * b + 1));
        assert!(state.lu_builds - after_crash < copies / UPDATE_WINDOW);
        let remaining = state.primal_push(tol.primal_tol, &ctl).unwrap();
        assert_eq!(remaining, 0);
        assert!(state.lu_builds - after_crash < 2 * copies / UPDATE_WINDOW);
        state.prepare_vertex(&ctl).unwrap();
        let basis = state.take_basis();
        let solution = state.into_solution(&lp, basis);
        assert_eq!(
            super::super::form::verify_basic(&lp, &solution, &tol).unwrap(),
            (0., 0., 0., 0.)
        );
    }

    #[test]
    fn large_rank_deficient_face_finishes_zero_step_pushes() {
        // After x1 reaches zero, x0 is at its upper bound. Pushing x2
        // requires exchanging it with x0 without moving the primal point.
        // The duplicate equality leaves a degenerate fixed logical in each block.
        let block = model(
            &[&[1., 1., 1.], &[1., 1., 1.]],
            &[-1.; 3],
            &[0.; 3],
            &[0.5, 1., 1.],
            &[1.; 2],
            &[1.; 2],
        );
        let copies = 1024;
        let lp = block_diagonal(&block, copies);
        let initial = seed(&lp, &[0.375, 0.125, 0.5].repeat(copies));
        let ctl = Control::default();
        let mut state = Crossover::new(&lp, &initial, &ctl).unwrap();
        state.crash(&ctl).unwrap();
        for b in 0..copies {
            assert!(state.inverse[3 * b] < 0);
        }
        state.primal_push(1e-10, &ctl).unwrap();
        for b in 0..copies {
            assert_eq!(&state.x[3 * b..3 * b + 3], &[0.5, 0., 0.5]);
            assert!(state.inverse[3 * b + 2] < 0);
            assert!(state.inverse[3 * b] >= 0);
        }
        let solution = run_crossover(&lp, &initial, &tolerances(), &ctl).unwrap();
        verify(&lp, &solution);
        assert_eq!(solution.objective, -(copies as f64));
    }

    #[test]
    fn relaxed_harris_steps_do_not_accumulate_or_reverse_direction() {
        let lp = model(&[&[1., 1.]], &[0.; 2], &[0.; 2], &[1.; 2], &[-INF], &[INF]);
        let initial = seed(&lp, &[1., 8e-11]);
        let ctl = Control::default();
        let mut state = Crossover::new(&lp, &initial, &ctl).unwrap();
        state.pivot(0, 0, &ctl).unwrap();
        // Only 2e-11 of relaxed feasibility remains, less than the new push.
        state.x[0] = 1. + 8e-11;
        // Keep the logical at its free nonbasic reference.
        state.x[2] = 0.;
        state.primal_push(1e-10, &ctl).unwrap();
        assert_eq!(state.base, [1]);
        assert_eq!(state.x[..2], [1., 8e-11]);
    }

    #[test]
    fn weak_dual_push_after_an_ft_update_recovers_on_retry_or_in_cleanup() {
        // Both 2^-20 (at RETRY_PIVOT_TOL = 1e-8) and 2^-30 (at CLEANUP_PIVOT_TOL = 1e-10)
        // now enter during dual_push instead of stalling.
        for weak in [2f64.powi(-20), 2f64.powi(-30)] {
            let lp = model(
                &[&[1., 0.], &[0., weak]],
                &[-1., -weak],
                &[0.; 2],
                &[INF; 2],
                &[0.; 2],
                &[0.; 2],
            );
            let mut initial = seed(&lp, &[0.; 2]);
            initial.row_dual.fill(-1.);
            initial.reduced_cost[2..].fill(1.);
            let ctl = Control::default();
            let mut state = Crossover::new(&lp, &initial, &ctl).unwrap();
            state.dual_push(tolerances().dual_tol, &ctl).unwrap();
            assert_eq!(state.base, [0, 1]);
            assert_eq!(state.z[3], 1.);
            assert_eq!(state.y, [-1.; 2]);
            let solution = run_crossover(&lp, &initial, &tolerances(), &ctl).unwrap();
            assert_eq!(solution.basis.base_index, [0, 1]);
            assert_eq!(solution.col_value, [0.; 2]);
            assert_eq!(solution.objective, 0.);
            verify(&lp, &solution);
        }
        // A tableau entry strictly below CLEANUP_PIVOT_TOL (1e-8 / 1e3 = 1e-11)
        // on a dirty basis refactors and defers cleanly to warm cleanup.
        let lp = model(
            &[&[1., 0., 0.], &[0., 1e-8, 1e3]],
            &[-1., -1e-8, -1e3],
            &[0.; 3],
            &[INF, INF, 0.],
            &[0.; 2],
            &[0.; 2],
        );
        let mut initial = seed(&lp, &[0.; 3]);
        initial.row_dual.fill(-1.);
        initial.reduced_cost[3] = 1.;
        initial.reduced_cost[2] = 1e3;
        let ctl = Control::default();
        let mut state = Crossover::new(&lp, &initial, &ctl).unwrap();
        state.exchange(1, state.inverse[2] as usize);
        state.matrix.rebuild_partition(&state.inverse);
        state.refactor(&ctl).unwrap();
        state.dual_push(1e-12, &ctl).unwrap();
        assert_eq!(state.base, [0, 2]);
        assert_eq!(state.updates, 0);
        let solution = run_crossover(&lp, &initial, &tolerances(), &ctl).unwrap();
        assert_eq!(solution.col_value, [0.; 3]);
        assert_eq!(solution.objective, 0.);
        verify(&lp, &solution);
    }

    #[test]
    fn rejected_ft_update_leaves_the_dual_push_unapplied() {
        // In this basis the tableau pivot is 2^-14, above the push cutoff,
        // but the replacement column itself is too small for an LU pivot.
        let lp = model(
            &[&[2f64.powi(-26), 2f64.powi(-40)]],
            &[0., -2f64.powi(-14)],
            &[0.; 2],
            &[INF; 2],
            &[0.],
            &[0.],
        );
        let mut initial = seed(&lp, &[0.; 2]);
        initial.row_dual[0] = -2f64.powi(26);
        initial.reduced_cost = vec![1., 0., 2f64.powi(26)];
        let ctl = Control::default();
        let mut state = Crossover::new(&lp, &initial, &ctl).unwrap();
        state.pivot(0, 0, &ctl).unwrap();
        state.dual_push(tolerances().dual_tol, &ctl).unwrap();
        assert_eq!(state.base, [0]);
        assert_eq!(state.y, initial.row_dual);
        assert_eq!(state.z, initial.reduced_cost);
        state.column(1);
        assert_eq!(state.direction.array[0], 2f64.powi(-14));
    }

    #[test]
    fn stalled_restoration_recovers_then_switches_to_primal_pricing() {
        // The crash basis scales a unit entering column down to 2^-37.
        // After restoring the equality, the independent third variable
        // still requires a primal bound flip under the true objective.
        let lp = model(
            &[&[2f64.powi(37), 1., 0.]],
            &[0., -1., -1.],
            &[0., -2048., 0.],
            &[INF, 0., 1.],
            &[-1024.],
            &[-1024.],
        );
        let initial = seed(&lp, &[0.5, 0., 0.]);
        let solution = run_crossover(&lp, &initial, &tolerances(), &Control::default()).unwrap();
        assert_eq!(solution.basis.base_index, [1]);
        assert_eq!(solution.col_value, [0., -1024., 1.]);
        assert_eq!(solution.row_dual, [-1.]);
        assert_eq!(solution.objective, 1023.);
        verify(&lp, &solution);
    }

    #[test]
    fn blocked_quick_cleanup_recovers_with_a_scaled_warm_basis() {
        // The pivot needed to leave the first column is smaller than every
        // quick-cleanup cutoff in original coordinates. Equilibration makes
        // it usable by the warm solver. Its multiplier must come back unscaled.
        let lp = model(
            &[&[2f64.powi(46), 1.]],
            &[0., -1.],
            &[0., -2048.],
            &[INF, 0.],
            &[-1024.],
            &[-1024.],
        );
        let tol = Tolerances {
            primal_tol: 1e-12,
            ..tolerances()
        };
        let ctl = Control::default();
        let initial = seed(&lp, &[0.5, 0.]);
        let mut state = Crossover::new(&lp, &initial, &ctl).unwrap();
        state.crash(&ctl).unwrap();
        state.dual_push(tol.dual_tol, &ctl).unwrap();
        state.primal_push(tol.primal_tol, &ctl).unwrap();
        assert!(
            matches!(state.quick_cleanup(&tol, &ctl).unwrap(), QuickCleanup::Handoff(steps) if steps < QUICK_CLEANUP_LIMIT)
        );
        let solution = run_crossover(&lp, &initial, &tol, &ctl).unwrap();
        assert_eq!(solution.col_value, [0., -1024.]);
        assert_eq!(solution.row_dual, [-1.]);
        assert_eq!(solution.basis.base_index, [1]);
        verify(&lp, &solution);
    }

    #[test]
    fn sparse_dual_pushes_keep_original_stationarity_across_zero_steps() {
        let block = model(&[&[1., 1.]], &[0., -1.], &[0.; 2], &[1.; 2], &[0.], &[0.]);
        let mut lp = block_diagonal(&block, 512);
        let mut initial = seed(&lp, &vec![0.; lp.num_col]);
        // Alternate unit steps and zero steps. Every exchange
        // touches just one dual row and two structural reduced costs.
        for r in 0..lp.num_row {
            lp.col_cost[2 * r + 1] = if r % 2 == 0 { -1. } else { -2. };
            initial.row_dual[r] = -2.;
            initial.reduced_cost[lp.num_col + r] = 2.;
            initial.reduced_cost[2 * r] = 2.;
            initial.reduced_cost[2 * r + 1] = 2. + lp.col_cost[2 * r + 1];
        }
        let ctl = Control::default();
        let mut state = Crossover::new(&lp, &initial, &ctl).unwrap();
        state.dual_push(1e-10, &ctl).unwrap();
        for r in 0..lp.num_row {
            let y = lp.col_cost[2 * r + 1];
            assert_eq!(state.base[r], 2 * r + 1);
            assert_eq!(state.y[r], y);
            assert_eq!(state.z[2 * r..2 * r + 2], [-y, 0.]);
            assert_eq!(state.z[lp.num_col + r], -y);
        }
        assert_eq!(state.residuals(), (0., 0.));
    }

    #[test]
    fn reused_sparse_solves_match_two_by_two_inverse_after_ft_updates() {
        let block = model(
            &[&[2., 1., 0.], &[1., 3., 1.]],
            &[0.; 3],
            &[0.; 3],
            &[1.; 3],
            &[0.; 2],
            &[1.; 2],
        );
        let lp = block_diagonal(&block, 96);
        let ctl = Control::default();
        let mut state = Crossover::new(&lp, &seed(&lp, &vec![0.; lp.num_col]), &ctl).unwrap();
        // Jump between disjoint supports while the FT file grows. The
        // analytical inverse of each local basis is [[3,-1],[-1,2]] / 5.
        for b in (0..96).map(|i| (37 * i) % 96) {
            let (r, j) = (2 * b, 3 * b);
            state.pivot(r, j, &ctl).unwrap();
            state.pivot(r + 1, j + 1, &ctl).unwrap();
            state.column(j + 2);
            assert_eq!(state.direction.count, 2);
            for i in 0..lp.num_row {
                let expected = if i == r {
                    -0.2
                } else if i == r + 1 {
                    0.4
                } else {
                    0.
                };
                assert!((state.direction.array[i] - expected).abs() < 1e-13);
            }
            state.tableau_row(r);
            assert_eq!(state.direction.count, 2);
            assert_eq!(state.row.count, 3);
            for (slot, &k) in state.nonbase.iter().enumerate() {
                let expected = if k == lp.num_col + r {
                    0.6
                } else if k == lp.num_col + r + 1 || k == j + 2 {
                    -0.2
                } else {
                    0.
                };
                assert!((state.row.array[slot] - expected).abs() < 1e-13);
            }
        }
    }

    #[test]
    fn dense_spike_triggers_work_refactor_before_update_limit() {
        let m = 64;
        let rows: Vec<_> = (0..m).map(|r| [if r == 0 { 1. } else { 0. }, 1.]).collect();
        let borrowed: Vec<_> = rows.iter().map(|row| &row[..]).collect();
        let lp = model(
            &borrowed,
            &[0.; 2],
            &[0.; 2],
            &[1.; 2],
            &vec![0.; m],
            &vec![1.; m],
        );
        let ctl = Control::default();
        let mut state = Crossover::new(&lp, &seed(&lp, &[0.; 2]), &ctl).unwrap();
        state.pivot(0, 0, &ctl).unwrap();
        assert_eq!(state.updates, 1);
        state.pivot(1, 1, &ctl).unwrap();
        assert_eq!(state.updates, 0);
        assert_eq!(state.base[..2], [0, 1]);
        state.column(lp.num_col + 1);
        assert_eq!(state.direction.count, m);
        for i in 0..m {
            assert_eq!(state.direction.array[i], if i == 1 { 1. } else { -1. });
        }
    }

    #[test]
    fn certificate_accepts_duplicate_and_unsorted_input_in_original_units() {
        let mut lp = model(&[&[2.], &[1.]], &[-1.], &[0.], &[2.], &[0., 0.], &[2., 1.]);
        lp.a_start = vec![0, 3];
        lp.a_index = vec![1, 0, 0];
        lp.a_value = vec![1., 0.75, 1.25];
        let solution = run_crossover_with_scaling(
            &lp,
            &seed(&lp, &[0.5]),
            &tolerances(),
            &Control::default(),
            true,
        )
        .unwrap();
        assert_eq!(solution.col_value, [1.]);
        verify(&lp, &solution);
    }

    #[test]
    fn loose_caller_tolerance_does_not_certify_a_small_reduced_cost_violation() {
        let lp = model(&[], &[-5e-8], &[0.], &[1.], &[], &[]);
        let result = run_crossover(
            &lp,
            &seed(&lp, &[0.]),
            &Tolerances::default(),
            &Control::default(),
        )
        .unwrap();
        assert_eq!(result.col_value, [1.]);
        verify(&lp, &result);
    }

    #[test]
    fn deterministic_ranged_lps_with_imprecise_seeds_match_dual_simplex() {
        let mut random_state = 123456789_u64;
        let mut next = || {
            random_state ^= random_state << 13;
            random_state ^= random_state >> 7;
            random_state ^= random_state << 17;
            random_state
        };
        for case in 0..64 {
            let (m, n) = (3, 6);
            let rows: Vec<Vec<_>> = (0..m)
                .map(|_| (0..n).map(|_| (next() % 9) as f64 - 4.0).collect())
                .collect();
            let activity: Vec<f64> = rows
                .iter()
                .map(|row| row.iter().sum::<f64>() * 0.5)
                .collect();
            let lower: Vec<_> = activity.iter().map(|a| a - 0.375).collect();
            let upper: Vec<_> = activity.iter().map(|a| a + 0.625).collect();
            let costs: Vec<_> = (0..n).map(|_| (next() % 11) as f64 - 5.0).collect();
            let borrowed: Vec<_> = rows.iter().map(Vec::as_slice).collect();
            let lp = model(&borrowed, &costs, &[0.; 6], &[1.; 6], &lower, &upper);
            let start = if case % 2 == 0 {
                [0.5; 6]
            } else {
                [0.2, 0.8, 0.3, 0.7, 0.1, 0.9]
            };
            let initial = seed(&lp, &start);
            let solution = run_crossover(&lp, &initial, &tolerances(), &Control::default())
                .unwrap_or_else(|error| panic!("case {case}: {error}; model={lp:?}"));
            verify(&lp, &solution);
            let reference = solve_lp(
                &lp,
                &DualSimplexOptions {
                    enable_scaling: false,
                    primal_tol: 1e-10,
                    dual_tol: 1e-10,
                    ..DualSimplexOptions::default()
                },
            );
            assert_eq!(reference.status, LpStatus::Optimal, "case {case}");
            assert!(
                (reference.objective - solution.objective).abs() < 1e-8,
                "case {case}"
            );
        }
    }

    #[test]
    fn infeasible_and_unbounded_models_never_return_a_basic_optimum() {
        let infeasible = model(&[&[1.]], &[0.], &[0.], &[1.], &[2.], &[2.]);
        assert!(
            run_crossover(
                &infeasible,
                &seed(&infeasible, &[0.5]),
                &tolerances(),
                &Control::default()
            )
            .is_err()
        );
        let unbounded = model(&[], &[-1.], &[0.], &[INF], &[], &[]);
        assert!(
            run_crossover(
                &unbounded,
                &seed(&unbounded, &[1.]),
                &tolerances(),
                &Control::default()
            )
            .is_err()
        );
    }

    #[test]
    fn stalled_push_pass_caps_quadratic_retry_sweeps() {
        assert!(!Crossover::stalled_push_pass(100, 100, PIVOT_ZERO_TOL, 1));
        assert!(Crossover::stalled_push_pass(100, 100, RETRY_PIVOT_TOL, 1));
        assert!(Crossover::stalled_push_pass(20, 30, RETRY_PIVOT_TOL, 1));
        assert!(!Crossover::stalled_push_pass(10, 30, RETRY_PIVOT_TOL, 1));
        assert!(Crossover::stalled_push_pass(
            5,
            30,
            RETRY_PIVOT_TOL,
            MAX_PUSH_PASSES
        ));
        assert!(Crossover::stalled_push_pass(20, 30, CLEANUP_PIVOT_TOL, 1));
        assert!(!Crossover::stalled_push_pass(10, 30, CLEANUP_PIVOT_TOL, 1));
    }

    #[test]
    fn primal_push_relaxes_to_cleanup_pivot_tol_instead_of_snapping() {
        // 24 independent blocks (>= 16 so stalled_push_pass fires on the 1e-8
        // pass) where every interior nonbasic hits its blocker with a 1e-9
        // pivot (below RETRY_PIVOT_TOL = 1e-8, above CLEANUP_PIVOT_TOL = 1e-10).
        // primal_push must refactor and relax to 1e-10 instead of snapping.
        let pivot = 1e-9;
        let block = model(
            &[&[1.0, pivot]],
            &[0.0, 0.0],
            &[0.0, 0.0],
            &[0.8, 1e9],
            &[1.0],
            &[1.0],
        );
        let copies = 24;
        let lp = block_diagonal(&block, copies);
        let initial = seed(&lp, &[0.6, 0.4e9].repeat(copies));
        let ctl = Control::default();
        let tol = tolerances();
        let mut state = Crossover::new(&lp, &initial, &ctl).unwrap();
        for b in 0..copies {
            state.exchange(b, state.inverse[2 * b] as usize);
        }
        state.matrix.rebuild_partition(&state.inverse);
        state.refactor(&ctl).unwrap();
        let snapped = state.primal_push(tol.primal_tol, &ctl).unwrap();
        assert_eq!(snapped, 0);
        state.prepare_vertex(&ctl).unwrap();
        let v = state.vertex_residuals(&tol);
        assert!(v.primal_max <= 1e-9, "primal_max={}", v.primal_max);
    }

    #[test]
    fn dual_push_relaxes_to_cleanup_pivot_tol_instead_of_stalling() {
        // 24 blocks where each basic logical has nonzero reduced cost blocked
        // by a nonbasic structural with tableau entry 1e-9 (between 1e-10 and 1e-8).
        let pivot = 1e-9;
        let block = model(&[&[pivot]], &[0.0], &[0.0], &[1.0], &[0.0], &[1.0]);
        let copies = 24;
        let lp = block_diagonal(&block, copies);
        let mut initial = seed(&lp, &vec![0.0; copies]);
        for b in 0..copies {
            initial.row_dual[b] = -1.0;
            initial.reduced_cost[lp.num_col + b] = 1.0;
            initial.reduced_cost[b] = 0.0;
        }
        let ctl = Control::default();
        let tol = tolerances();
        let mut state = Crossover::new(&lp, &initial, &ctl).unwrap();
        state.dual_push(tol.dual_tol, &ctl).unwrap();
        assert!(
            state.base.iter().all(|&j| state.z[j] == 0.0),
            "all priced basics should be cleared at CLEANUP_PIVOT_TOL"
        );
    }

    #[test]
    fn caller_tolerance_vertex_certifies_and_polishes_cleanly() {
        // A basic vertex with zero primal residual and 3e-7 dual residual:
        // 1. Under caller_tol = (1e-7, 1e-6, 1e-6), run_crossover certifies a
        //    valid optimal basic solution passing verify_ipm_basic.
        // 2. Under default tolerances (1e-7, 1e-7, 1e-7), warm_cleanup polishes
        //    the 3e-7 dual residual and certifies within 1e-7.
        let lp = model(
            &[&[1.0, 1.0]],
            &[-3e-7, 0.0],
            &[0.0, 0.0],
            &[1.0, 1.0],
            &[1.0],
            &[1.0],
        );
        let initial = seed(&lp, &[0.0, 1.0]);
        let relaxed_tol = Tolerances {
            primal_tol: 1e-7,
            dual_tol: 1e-6,
            gap_tol: 1e-6,
        };
        let sol_relaxed = run_crossover(&lp, &initial, &relaxed_tol, &Control::default()).unwrap();
        verify(&lp, &sol_relaxed);
        super::super::verify_ipm_basic(&lp, &sol_relaxed, &relaxed_tol).unwrap();

        let default_tol = Tolerances::default();
        let sol_default = run_crossover(&lp, &initial, &default_tol, &Control::default()).unwrap();
        assert_eq!(sol_default.col_value, [1.0, 0.0]);
        verify(&lp, &sol_default);
        super::super::verify_ipm_basic(&lp, &sol_default, &default_tol).unwrap();
    }

    #[test]
    fn expired_push_budget_hands_off_cleanly_to_warm_simplex() {
        // Degenerate multi-block LP with interior seed on the optimal face.
        // An exhausted push budget must stop pushing cleanly (not error),
        // snap remaining nonbasics, and let warm simplex certify the optimum.
        let block = model(
            &[&[1., 1., 1., 0.], &[0., 1., 1., 1.]],
            &[-1., -1., -1., 0.],
            &[0.; 4],
            &[1.; 4],
            &[1., 1.],
            &[1., 1.],
        );
        let copies = 32;
        let lp = block_diagonal(&block, copies);
        let initial = seed(&lp, &[0.25, 0.25, 0.5, 0.25].repeat(copies));
        let ctl = Control::default();
        let expired_push = Control {
            deadline: Some(Instant::now()),
            ..ctl
        };
        let tol = tolerances();
        let mut state = Crossover::new(&lp, &initial, &ctl).unwrap();
        state
            .dual_push_with_budget(tol.dual_tol, &ctl, &expired_push)
            .unwrap();
        let snapped = state
            .primal_push_with_budget(tol.primal_tol, &ctl, &expired_push)
            .unwrap();
        assert!(snapped > 0);
        state.prepare_vertex(&ctl).unwrap();
        let v = state.vertex_residuals(&tol);
        let preferred = state.handoff_preference(&tol, &v);
        let basis = state.take_basis();
        let solution = simplex_handoff(&lp, basis, preferred, 10_000, &tol, &ctl).unwrap();
        verify(&lp, &solution);
        super::super::verify_ipm_basic(&lp, &solution, &tol).unwrap();
        let reference = solve_lp(&lp, &DualSimplexOptions::default());
        assert_eq!(reference.status, LpStatus::Optimal);
        assert!((solution.objective - reference.objective).abs() < 1e-8);
    }

    #[test]
    fn heavily_degenerate_optimal_face_crossover_recovers_verified_basis() {
        // Coupled ring-network flow LP where every node has zero net demand
        // except a source-sink pair and parallel arcs tie on optimal cost,
        // creating a massive degenerate optimal face with all variables interior.
        let nodes = 48;
        let arcs_per_node = 3;
        let num_col = nodes * arcs_per_node;
        let mut rows = vec![vec![0.0; num_col]; nodes];
        let mut costs = vec![0.0; num_col];
        let mut x = vec![0.0; num_col];
        for u in 0..nodes {
            let v = (u + 1) % nodes;
            for k in 0..arcs_per_node {
                let col = u * arcs_per_node + k;
                rows[u][col] = 1.0;
                rows[v][col] = -1.0;
                // All parallel forward arcs share the same optimal cost.
                costs[col] = if u < nodes / 2 { 1.0 } else { 0.0 };
                // Interior optimal-face flow splitting evenly across parallel arcs.
                x[col] = if u < nodes / 2 {
                    1.0 / arcs_per_node as f64
                } else {
                    0.0
                };
            }
        }
        let mut rhs = vec![0.0; nodes];
        rhs[0] = 1.0;
        rhs[nodes / 2] = -1.0;
        let borrowed: Vec<_> = rows.iter().map(Vec::as_slice).collect();
        let lp = model(
            &borrowed,
            &costs,
            &vec![0.0; num_col],
            &vec![1.0; num_col],
            &rhs,
            &rhs,
        );
        let initial = seed(&lp, &x);
        let tol = tolerances();
        let ctl = Control {
            deadline: Some(Instant::now() + Duration::from_secs(10)),
            ..Control::default()
        };
        let solution = run_crossover(&lp, &initial, &tol, &ctl).unwrap();
        verify(&lp, &solution);
        super::super::verify_ipm_basic(&lp, &solution, &tol).unwrap();
        let reference = solve_lp(&lp, &DualSimplexOptions::default());
        assert_eq!(reference.status, LpStatus::Optimal);
        assert!((solution.objective - reference.objective).abs() < 1e-8);
    }

    #[test]
    fn primal_push_orders_largest_bound_displacement_first() {
        // One equality row: x0 + x1 = 1000.001, 0 <= x0, x1 <= 2000.
        // x0 has tiny displacement (1e-3) but huge barrier weight; x1 has large
        // displacement (1e3) but tiny weight. Descending displacement order must
        // push x1 first so x1 enters the basis and x0 moves to 0.
        let lp = model(
            &[&[1.0, 1.0]],
            &[0.0, 0.0],
            &[0.0, 0.0],
            &[2000.0, 2000.0],
            &[1000.001],
            &[1000.001],
        );
        let mut initial = seed(&lp, &[0.001, 1000.0]);
        initial.col_weight = vec![1e6, 1e-6, 0.0];
        let ctl = Control::default();
        let mut state = Crossover::new(&lp, &initial, &ctl).unwrap();
        let snapped = state.primal_push(1e-8, &ctl).unwrap();
        assert_eq!(snapped, 0);
        assert_eq!(
            state.base,
            vec![1],
            "largest displacement column x1 must enter the basis first"
        );
        assert!((state.x[0] - 0.0).abs() <= 1e-12);
        assert!((state.x[1] - 1000.001).abs() <= 1e-9);
    }

    #[test]
    fn dual_push_orders_largest_reduced_cost_first() {
        // Two basics (logicals 1 and 2) share one nonbasic blocker col 0 with
        // z[0] = 0 and x[0] = 0 (at lower bound, so z[0] must stay >= 0).
        // Row 0 has tiny |z| = 1e-3 (small weight); row 1 has huge |z| = 1e4
        // (huge weight). Descending |z| order must push row 1 first, pivoting
        // col 0 into row 1 instead of row 0.
        let lp = model(
            &[&[1.0], &[1.0]],
            &[0.0],
            &[0.0],
            &[INF],
            &[0.0, 0.0],
            &[0.0, 0.0],
        );
        let mut initial = seed(&lp, &[0.0]);
        // Logical 1 (row 0) and logical 2 (row 1) are fixed at 0 and start basic.
        initial.reduced_cost = vec![0.0, 1e-3, 1e4];
        initial.col_weight = vec![1.0, 1e-6, 1e6];
        let ctl = Control::default();
        let mut state = Crossover::new(&lp, &initial, &ctl).unwrap();
        let snapped_or_err = state.dual_push(1e-8, &ctl);
        assert!(snapped_or_err.is_ok());
        // Row 1 (basic logical 2, |z| = 1e4) must be pushed first and receive col 0.
        assert_eq!(
            state.base[1], 0,
            "largest |z| basic row must pivot first; base={:?}",
            state.base
        );
    }

    #[test]
    fn primal_push_uses_opposite_direction_instead_of_snapping_large_interior() {
        // Row 0: 1e-12 * x0 + s0 = 1e-6, with s0 >= -1e-6 (so moving x0 down
        // toward 0 increases s0... wait: in [A I]x = 0, s0 = -1e-12 * x0 = -1e-6
        // at upper bound -1e-6 -> pushing x0 DOWN increases s0, blocked at step 0
        // by tiny rate 1e-12 -> SmallPivot!).
        // Row 1: 1.0 * x0 + s1 = 1e6, with s1 >= -2e6 (i.e. x0 <= 2e6): pushing
        // x0 UP (+1) decreases s1 cleanly with rate 1.0 and pivots x0 into row 1!
        let lp = model(
            &[&[1e-12], &[1.0]],
            &[0.0],
            &[0.0],
            &[INF],
            &[1e-6, -INF],
            &[INF, 2e6],
        );
        let initial = seed(&lp, &[1e6]);
        let ctl = Control::default();
        let mut state = Crossover::new(&lp, &initial, &ctl).unwrap();
        let snapped = state.primal_push(1e-8, &ctl).unwrap();
        assert_eq!(
            snapped, 0,
            "opposite-direction push must enter basis instead of snapping x0=1e6 to 0"
        );
        state.prepare_vertex(&ctl).unwrap();
        let v = state.vertex_residuals(&tolerances());
        assert!(
            v.primal_max <= 1e-8,
            "primal residual blew up after push: {:.3e}",
            v.primal_max
        );
    }

    #[test]
    fn primal_push_ignores_sub_tolerance_roundoff_on_locked_priced_basic() {
        // Row 0 has a locked priced basic logical (fixed at 0, z != 0) coupled
        // to nonbasic x0 by pure sub-tolerance noise 1e-15 (|1e-15 * 1.0| <= 1e-8).
        // Row 1 has an unpriced basic slack allowing x0 = 1.0 to push cleanly to 0.
        let lp = model(
            &[&[1e-15], &[1.0]],
            &[0.0],
            &[0.0],
            &[10.0],
            &[1e-15, -10.0],
            &[1e-15, 10.0],
        );
        let mut initial = seed(&lp, &[1.0]);
        initial.reduced_cost[1] = 1.0; // locked priced basic on row 0
        let ctl = Control::default();
        let mut state = Crossover::new(&lp, &initial, &ctl).unwrap();
        let snapped = state.primal_push(1e-8, &ctl).unwrap();
        assert_eq!(
            snapped, 0,
            "sub-tolerance coupling to a priced basic must not lock out primal push"
        );
        assert_eq!(state.x[0], 0.0);
    }

    #[test]
    fn large_basis_refactor_schedule_avoids_premature_lu_rebuilds() {
        let block = model(&[&[1.0]], &[0.0], &[0.0], &[1.0], &[0.0], &[1.0]);
        let lp = block_diagonal(&block, LARGE_BASIS_ROWS);
        let ctl = Control::default();
        let mut state =
            Crossover::new(&lp, &seed(&lp, &vec![0.0; LARGE_BASIS_ROWS]), &ctl).unwrap();
        assert!(state.large_partition());
        assert!(state.large_rebuild_work >= state.rebuild_work * 16);
        let builds_before = state.lu_builds;
        // Simulate UPDATE_WINDOW/2 updates whose accumulated ETA work exceeds
        // the uncalibrated 1x rebuild_work but stays well below large_rebuild_work.
        state.updates = UPDATE_WINDOW / 2;
        state.update_work = state.rebuild_work.saturating_mul(2);
        state.refactor_if_due(&ctl).unwrap();
        assert_eq!(
            state.lu_builds, builds_before,
            "large basis must not trigger premature LU rebuild below calibrated work"
        );
        // Once accumulated work reaches large_rebuild_work, refactor triggers.
        state.update_work = state.large_rebuild_work;
        state.refactor_if_due(&ctl).unwrap();
        assert_eq!(state.lu_builds, builds_before + 1);
    }

    #[test]
    fn joint_dual_push_batches_retires_clean_half_and_small_price_band() {
        // 512 independent 1x1 rows:
        // - rows 0..256 have small basic prices (1e-7) that stay on-face
        // - rows 256..511 have larger basic prices (1.0) that stay on-face
        // - row 511 has a basic price (-1.0) that violates x_511 = lower = 0
        //   (so the full 512-row joint push fails, while the small-price band
        //   and clean bisected batches retire cleanly with 0 LU rebuilds).
        let n = 768;
        let block = model(&[&[1.0]], &[0.0], &[0.0], &[10.0], &[-10.0], &[10.0]);
        let lp = block_diagonal(&block, n);
        let mut initial = seed(&lp, &vec![0.0; n]);
        for r in 0..256 {
            initial.reduced_cost[n + r] = -1e-7;
        }
        for r in 256..n - 1 {
            initial.reduced_cost[n + r] = -1.0;
        }
        initial.reduced_cost[n + (n - 1)] = 1.0;
        let ctl = Control::default();
        let mut state = Crossover::new(&lp, &initial, &ctl).unwrap();
        // Restore explicit basic prices (drop_complementarity zeroes interior ones).
        // With logical basis B = I and A[r, r] = 1, dy[r] = z[n + r] shifts
        // nonbasic reduced cost z[r] -> -z[n + r]; since x[r] = lower = 0,
        // negative z[n + r] stays on-face (z[r] >= 0) while positive z[n + r]
        // violates the sign restriction.
        for r in 0..256 {
            state.z[n + r] = -1e-7;
        }
        for r in 256..n - 1 {
            state.z[n + r] = -1.0;
        }
        state.z[n + (n - 1)] = 1.0;
        let builds_before = state.lu_builds;
        let mut pending: Vec<_> = (0..n).map(|r| (r, n + r)).collect();
        state
            .joint_dual_push_batches(&mut pending, 1e-10, &ctl, &ctl)
            .unwrap();
        assert_eq!(state.lu_builds, builds_before);
        // The small-price band (256 rows) was retired in one batch (768 -> 512),
        // and the clean bisected half of the remaining 512 rows was retired as
        // well (512 -> 256, where 256 < 2 * UPDATE_WINDOW stops bisection).
        assert_eq!(
            pending.len(),
            256,
            "expected joint_dual_push_batches to retire 256 small-price + 256 bisected rows"
        );
        // The blocking row must still be pending and untouched.
        assert!(pending.iter().any(|&(r, _)| r == n - 1));
        assert_eq!(state.z[n + (n - 1)], 1.0);
    }

    #[test]
    fn joint_primal_push_batches_retires_small_displacement_band_and_bisects() {
        // 512 independent rows:
        // - cols 0..256 are near-bound (x = 1e-5) with slack room -> retired by 1e-4 band
        // - cols 256..511 have x = 0.5 with slack room -> retired by BFS bisection
        // - col 511 has x = 0.5 and a tight equality row that blocks pushing col 511
        let n = 512;
        let block = model(&[&[1.0]], &[0.0], &[0.0], &[10.0], &[-10.0], &[10.0]);
        let mut lp = block_diagonal(&block, n);
        lp.row_lb[n - 1] = 0.5;
        lp.row_ub[n - 1] = 0.5;
        let mut x = vec![0.5; n];
        for v in &mut x[..256] {
            *v = 1e-5;
        }
        let ctl = Control::default();
        let mut state = Crossover::new(&lp, &seed(&lp, &x), &ctl).unwrap();
        let builds_before = state.lu_builds;
        let snapped = state.primal_push(1e-10, &ctl).unwrap();
        assert_eq!(snapped, 0);
        assert_eq!(
            state.lu_builds, builds_before,
            "clean bands and bisected halves should retire without extra LU rebuilds"
        );
        for j in 0..n - 1 {
            assert_eq!(state.x[j], 0.0);
        }
        // Blocking col 511 entered the basis for row 511.
        assert_eq!(state.base[n - 1], n - 1);
    }

    #[test]
    fn primal_push_skips_redundant_pivot_tol_retries_for_locked_interior_basics() {
        // Row 0 has a locked priced basic logical strictly inside its bounds
        // (-5 in [-10, 10]) with z != 0, coupled to nonbasic x0 = 5.0 by coeff 1.0.
        // Because the basic is strictly interior, no pivot_tol relaxation can
        // unblock x0 without another basis change.
        let lp = model(&[&[1.0]], &[0.0], &[0.0], &[10.0], &[-10.0], &[10.0]);
        let initial = seed(&lp, &[5.0]);
        let ctl = Control::default();
        let mut state = Crossover::new(&lp, &initial, &ctl).unwrap();
        state.z[1] = 1.0; // lock interior basic logical
        assert_eq!(
            state
                .try_primal_push(0, 1e-10, true, PIVOT_ZERO_TOL, &ctl)
                .unwrap(),
            PrimalPushStatus::BlockedLockedBasic
        );
        let snapped = state.primal_push(1e-10, &ctl).unwrap();
        assert_eq!(snapped, 1);
        assert_eq!(state.x[0], 0.0);
    }

    #[test]
    fn equilibrated_crossover_solves_badly_scaled_lp_and_certifies_in_original_units() {
        // Row and column coefficients span 1e-6 .. 1e+6:
        //   row 0 (scale ~1e-6): 1e-6 * x0 + 1e-6 * x1 = 1.0  (x0 ~ 5e5, x1 ~ 5e5)
        //   row 1 (scale ~1.0):  1e-6 * x0 + 1.0  * x2 + 1e6 * x3 = 2.0
        //   row 2 (scale ~1e+6): 1e6  * x3 + 1e6  * x4 = 1.0  (x3 ~ 5e-7, x4 ~ 5e-7)
        // Costs: minimize 1e-6 * x0 + 2e-6 * x1 + 1.0 * x2 + 1e6 * x3 + 2e6 * x4
        // Optimal vertex: x0 = 1e6, x1 = 0, x2 = 0, x3 = 1e-6, x4 = 0, obj = 2.0.
        let lp = model(
            &[
                &[1e-6, 1e-6, 0.0, 0.0, 0.0],
                &[1e-6, 0.0, 1.0, 1e6, 0.0],
                &[0.0, 0.0, 0.0, 1e6, 1e6],
            ],
            &[1e-6, 2e-6, 1.0, 1e6, 2e6],
            &[0.0; 5],
            &[INF; 5],
            &[1.0, 2.0, 1.0],
            &[1.0, 2.0, 1.0],
        );
        // Interior feasible seed in original units: x = [5e5, 5e5, 1.0, 5e-7, 5e-7].
        let initial = seed(&lp, &[5e5, 5e5, 1.0, 5e-7, 5e-7]);
        let (scaling, _, _) = build_scaled_crossover_input(&lp, &initial)
            .expect("badly scaled LP must activate scaling");
        assert!(scaling.scaled);
        let col_ratio = scaling.col_scale.iter().copied().fold(0.0_f64, f64::max)
            / scaling
                .col_scale
                .iter()
                .copied()
                .fold(f64::INFINITY, f64::min);
        assert!(
            col_ratio >= 1e6,
            "expected large column equilibration span, got {col_ratio:.3e}"
        );

        let tol = tolerances();
        let sol = run_crossover(&lp, &initial, &tol, &Control::default())
            .expect("equilibrated crossover must succeed");
        super::super::form::verify_basic(&lp, &sol, &tol)
            .expect("solution must pass strict original-unit verification");
        assert!(
            (sol.objective - 2.0).abs() <= 1e-7,
            "unexpected objective: {}",
            sol.objective
        );
    }

    #[test]
    fn eval_crash_conditioning_rejects_dual_ill_conditioned_basis_with_zero_primal_residual() {
        // Basis B = [[1, 1], [1, 1 + 1e-10]] with x = 0 gives B x_B = 0 (primal_max = 0),
        // while B^T y = c_B = [0, 1] explodes to |y| ~ 1e10 and z_N = c_2 - a_2^T y ~ -1e10.
        let lp = model(
            &[&[1.0, 1.0, 0.0], &[1.0, 1.0 + 1e-10, 1.0]],
            &[0.0, 1.0, 0.0],
            &[0.0, 0.0, 0.0],
            &[10.0, 10.0, 10.0],
            &[0.0, 0.0],
            &[0.0, 0.0],
        );
        let initial = seed(&lp, &[0.0, 0.0, 0.0]);
        let ctl = Control::default();
        let mut state = Crossover::new(&lp, &initial, &ctl).unwrap();
        // Force the ill-conditioned basis {col 0, col 1}, nonbasics {col 2, log 0, log 1}.
        state.restore_partition(&[0, 1], &[2, 3, 4]);
        state.matrix.rebuild_partition(&state.inverse);
        state.refactor(&ctl).unwrap();

        let (post_primal_max, post_dual_max, post_y_max) = state.eval_crash_conditioning();
        assert!(
            post_primal_max <= 1e-12,
            "expected zero primal residual, got {post_primal_max:.3e}"
        );
        assert!(
            post_dual_max > 1e8 && post_y_max > 1e8,
            "expected dual conditioning check to detect ~1e10 blowup, got dual={post_dual_max:.3e}, y={post_y_max:.3e}"
        );
    }

    #[test]
    fn dual_push_rejects_near_singular_relative_cancellation_pivot() {
        // Basis B = [col 0, log 1] = [[1, 0], [1, 1]], so B^-1 = [[1, 0], [-1, 1]]
        // and rho = B^-T e_1 = [-1, 1]. Nonbasic col 1 = [1, 1 + 1e-9] has
        // tableau entry a = rho^T a_1 = 1e-9 (above CLEANUP_PIVOT_TOL = 1e-10),
        // while ||rho||_inf * ||a_1||_inf ~ 1.0 -> relative ratio ~ 1e-9 < 1e-7.
        // Accepting col 1 into row 1 would make B = [[1, 1], [1, 1 + 1e-9]]
        // and blow up dual multipliers by 1e9. dual_push must reject it.
        let lp = model(
            &[&[1.0, 1.0], &[1.0, 1.0 + 1e-9]],
            &[0.0, 1.0],
            &[0.0, 0.0],
            &[10.0, 10.0],
            &[0.0, 0.0],
            &[0.0, 0.0],
        );
        let mut initial = seed(&lp, &[0.0, 0.0]);
        initial.reduced_cost = vec![0.0, 0.0, 0.0, 1.0];
        let ctl = Control::default();
        let mut state = Crossover::new(&lp, &initial, &ctl).unwrap();
        // Put col 0 in row 0, keep logical 3 in row 1 with nonzero price z[3] = 1.0.
        state.restore_partition(&[0, 3], &[1, 2]);
        state.matrix.rebuild_partition(&state.inverse);
        state.refactor(&ctl).unwrap();
        state.z = vec![0.0, 0.0, 0.0, 1.0];

        state.dual_push(tolerances().dual_tol, &ctl).unwrap();
        assert_ne!(
            state.base,
            vec![0, 1],
            "dual_push must not admit a near-singular 1e-9 relative-cancellation pivot"
        );
    }

    #[test]
    fn primal_push_rejects_near_singular_inverse_growth_pivot() {
        // Basis B = [col 0, log 1] = [[1, 0], [1, 1]]; entering col 1 = [1, 1 + 1e-9]
        // gives d = B^-1 a_1 = [1, 1e-9] (dir_max = 1.0, col_pivot on row 1 = 1e-9).
        // With col 0 free and log 1 fixed at 0, row 1 is the only blocker in both
        // directions. try_commit_primal_pivot and primal_push must reject this 1e-9
        // inverse-growth pivot instead of forming near-singular basis [0, 1].
        let lp = model(
            &[&[1.0, 1.0], &[1.0, 1.0 + 1e-9]],
            &[0.0, 0.0],
            &[-INF, 0.0],
            &[INF, 10.0],
            &[2.0, 0.0],
            &[2.0, 0.0],
        );
        let initial = seed(&lp, &[1.0, 1.0]);
        let ctl = Control::default();
        let mut state = Crossover::new(&lp, &initial, &ctl).unwrap();
        state.restore_partition(&[0, 3], &[1, 2]);
        state.matrix.rebuild_partition(&state.inverse);
        state.refactor(&ctl).unwrap();
        state.x[0] = 1.0;
        state.x[1] = 1.0;
        state.x[2] = -2.0;
        state.x[3] = 0.0;

        state.column(1);
        assert_eq!(
            state
                .try_commit_primal_pivot(1, 1, 0.0, -1.0, &ctl)
                .unwrap(),
            CommitPrimalPivot::Rejected,
            "try_commit_primal_pivot must reject 1e-9 inverse-growth pivot"
        );
        let snapped = state.primal_push(tolerances().primal_tol, &ctl).unwrap();
        assert_eq!(snapped, 1);
        assert_eq!(
            state.base,
            vec![0, 3],
            "primal_push must not admit a near-singular 1e-9 inverse-growth pivot"
        );
    }

    #[test]
    fn post_push_vertex_conditioning_prunes_near_singular_dual_blowup() {
        // Reproduce the fome13 failure mode: a basis with zero primal residual
        // and ~1e10 dual residual caused by one near-singular column pair.
        // vertex_condition must flag it Catastrophic and repair_ill_conditioned_vertex
        // must numerically prune the bad column to restore a Healthy vertex.
        let lp = model(
            &[&[1.0, 1.0, 0.0], &[1.0, 1.0 + 1e-10, 1.0]],
            &[0.0, 1.0, 0.0],
            &[0.0, 0.0, 0.0],
            &[10.0, 10.0, 10.0],
            &[0.0, 0.0],
            &[0.0, 0.0],
        );
        let initial = seed(&lp, &[0.0, 0.0, 0.0]);
        let ctl = Control::default();
        let tol = tolerances();
        let mut state = Crossover::new(&lp, &initial, &ctl).unwrap();
        state.restore_partition(&[0, 1], &[2, 3, 4]);
        state.matrix.rebuild_partition(&state.inverse);
        state.refactor(&ctl).unwrap();
        state.refresh_vertex();

        let mut v = state.vertex_residuals(&tol);
        assert_eq!(
            state.vertex_condition(&tol, &v),
            VertexCondition::Catastrophic,
            "expected Catastrophic conditioning before pruning (dual_max={:.3e})",
            v.dual_max
        );

        let repaired = state
            .repair_ill_conditioned_vertex(&tol, &ctl, &mut v)
            .unwrap();
        assert_eq!(
            repaired,
            VertexCondition::Healthy,
            "IPX-style numerical pruning should restore Healthy conditioning (dual_max={:.3e})",
            v.dual_max
        );
        assert!(
            v.dual_max <= 10.0,
            "expected dual_max to drop from ~1e10 after pruning, got {:.3e}",
            v.dual_max
        );
    }

    #[test]
    fn refactor_thrashing_and_degraded_budget_helpers_bound_ill_conditioned_cleanup() {
        let healthy = warm_cleanup_budget(3787, false);
        let degraded = warm_cleanup_budget(3787, true);
        assert_eq!(healthy, 3787 * 4);
        assert_eq!(degraded, DEGRADED_CLEANUP_BUDGET_MAX);
        assert!(degraded < healthy);

        let mut thrashing = zlp_simplex::simplex::SolveResult {
            status: LpStatus::MaxIterations,
            objective: 0.0,
            iterations: 7200,
            primal_residual: 1e-2,
            dual_residual: 1e8,
            col_value: Vec::new(),
            profile: Default::default(),
        };
        thrashing.profile.refactor_count = 24;
        assert!(is_refactor_thrashing(&thrashing));

        let mut normal = thrashing.clone();
        normal.profile.refactor_count = 5;
        assert!(!is_refactor_thrashing(&normal));

        let mut optimal = thrashing;
        optimal.status = LpStatus::Optimal;
        assert!(!is_refactor_thrashing(&optimal));
    }

    #[test]
    fn parallel_push_hash_grouping_and_multithreaded_pricing_match_sequential() {
        // Large enough to trigger push_parallel_columns (>= LARGE_BASIS_ROWS)
        // and verify identical deterministic output between 1 thread and 4 threads.
        let copies = LARGE_BASIS_ROWS / 2 + 64;
        let block = model(
            &[&[1.0, 1.0], &[1.0, 0.0], &[0.0, 1.0]],
            &[-1.0, -1.0],
            &[0.0, 0.0],
            &[1.0, 1.0],
            &[1.0, 0.0, 0.0],
            &[1.0, 1.0, 1.0],
        );
        let lp = block_diagonal(&block, copies);
        let initial = seed(&lp, &[0.5, 0.5].repeat(copies));

        let ctl_seq = Control {
            threads: 1,
            ..Default::default()
        };
        let ctl_par = Control {
            threads: 4,
            ..Default::default()
        };
        let mut s_seq = Crossover::new(&lp, &initial, &ctl_seq).unwrap();
        let mut s_par = Crossover::new(&lp, &initial, &ctl_par).unwrap();
        let closed_seq = s_seq.push_parallel_columns(&ctl_seq).unwrap();
        let closed_par = s_par.push_parallel_columns(&ctl_par).unwrap();
        assert!(closed_seq >= copies);
        assert_eq!(closed_seq, closed_par);
        assert_eq!(s_seq.x, s_par.x);
        assert_eq!(s_seq.weight, s_par.weight);
    }

    #[test]
    fn crash_prefers_equality_and_priced_rows_over_inactive_slacks() {
        // Each block has 1 free column touching:
        //   row 0: inactive slack (x0 <= 10, degree 1, interior slack, z=0)
        //   row 1: equality row (x0 = 1, degree 1, fixed logical, z=-1)
        // Crash must displace the equality row logical instead of the inactive slack,
        // leaving 0 priced basics and 0 interior nonbasic slacks.
        let copies = LARGE_BASIS_ROWS / 2 + 64;
        let block = model(
            &[&[1.0], &[1.0]],
            &[1.0],
            &[-INF],
            &[INF],
            &[-INF, 1.0],
            &[10.0, 1.0],
        );
        let lp = block_diagonal(&block, copies);
        let mut initial = seed(&lp, &vec![1.0; copies]);
        for r in 0..copies {
            initial.row_dual[2 * r + 1] = 1.0;
            initial.reduced_cost[copies + 2 * r + 1] = -1.0;
        }
        let ctl = Control::default();
        let mut state = Crossover::new(&lp, &initial, &ctl).unwrap();
        state.crash(&ctl).unwrap();
        let priced_basics = state.base.iter().filter(|&&j| state.z[j] != 0.0).count();
        let interior_nonbasics = state
            .nonbase
            .iter()
            .filter(|&&j| !state.at_bound(j))
            .count();
        assert_eq!(priced_basics, 0);
        assert_eq!(interior_nonbasics, 0);
    }

    /// Verify `Bounds` cache-line packing layout invariants.
    #[test]
    fn bounds_packing_layout_invariants() {
        assert_eq!(std::mem::size_of::<Bounds>(), 16);
        assert_eq!(std::mem::align_of::<Bounds>(), 8);
    }

    /// Verify fused wide Column-CSC `dual_push` matches 1T bit-for-bit across thread counts.
    #[test]
    fn wide_dual_push_parallel_matches_single_thread_bit_for_bit() {
        let m = 12usize;
        let n = WIDE_DUAL_PUSH_MIN_COLS + 4_096; // 36,864 cols (> 4 chunks)
        let mut a_start = Vec::with_capacity(n + 1);
        let mut a_index = Vec::with_capacity(n * 3);
        let mut a_value = Vec::with_capacity(n * 3);
        let mut col_cost = vec![0.0; n];
        let col_lb = vec![0.0; n];
        let mut col_ub = vec![10.0; n];
        a_start.push(0);
        for j in 0..n {
            // Every column touches row 0..3 heavily so row_work triggers wide CSC,
            // plus two deterministic rows with mixed signs and deliberate ties
            // across distant chunks (`j = 100` vs `j = 25_000`).
            let r0 = j % 4;
            let r1 = 4 + (j % 4);
            let r2 = 8 + ((j * 7 + 3) % 4);
            a_index.push(r0);
            a_value.push(if j % 5 == 0 { -1.5 } else { 1.0 });
            a_index.push(r1);
            a_value.push(if j % 3 == 0 { -0.75 } else { 0.5 });
            a_index.push(r2);
            a_value.push(if j % 2 == 0 { 1.25 } else { -0.25 });
            a_start.push(a_index.len());
            col_cost[j] = 1.0 + ((j % 97) as f64) * 0.05;
            if j % 11 == 0 {
                col_ub[j] = f64::INFINITY;
            }
        }
        // Plant exact tie candidates in separate 8192-slot chunks so tie-breaking
        // by smallest variable ID is exercised across parallel chunk boundaries.
        let tie_a = 100usize;
        let tie_b = 2 * WIDE_DUAL_PUSH_CHUNK + 100;
        col_cost[tie_a] = 0.2;
        col_cost[tie_b] = 0.2;

        let lp = LpModel {
            name: String::new(),
            num_row: m,
            num_col: n,
            a_start,
            a_index,
            a_value,
            col_cost,
            col_lb,
            col_ub,
            col_is_int: vec![false; n],
            row_lb: vec![-100.0; m],
            row_ub: vec![100.0; m],
            obj_offset: 0.0,
        };
        let mut initial = seed(&lp, &vec![0.0; n]);
        for j in 0..n {
            initial.reduced_cost[j] = if j == tie_a || j == tie_b {
                0.2
            } else if j % 17 == 0 {
                0.05 + ((j % 13) as f64) * 0.01
            } else {
                1.0 + ((j % 31) as f64) * 0.1
            };
        }
        let run_with_threads = |threads: usize| {
            let ctl = Control {
                threads,
                ..Control::default()
            };
            let mut state = Crossover::new(&lp, &initial, &ctl).unwrap();
            // Seed both positive and negative basic prices to trigger exchanges and free pushes.
            for r in 0..m {
                state.z[n + r] = if r % 2 == 0 { 2.5 } else { -1.5 };
            }
            // Perform one initial exchange so a logical column also sits in `nonbase`
            // and `btran` combines multiple rows.
            state.pivot(0, 0, &ctl).unwrap();
            state.z[0] = 2.0;
            state.z[n] = 0.4;
            state.dual_push(1e-10, &ctl).unwrap();
            assert!(
                state.wide_dual_steps > 0,
                "expected wide CSC dual_push path to engage for threads={threads}"
            );
            state
        };

        let ref_state = run_with_threads(1);
        for threads in [4usize, 8, 14] {
            let cur = run_with_threads(threads);
            assert_eq!(cur.wide_dual_steps, ref_state.wide_dual_steps);
            assert_eq!(cur.base, ref_state.base);
            assert_eq!(cur.nonbase, ref_state.nonbase);
            assert_eq!(
                cur.x.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                ref_state.x.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
            assert_eq!(
                cur.y.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                ref_state.y.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
            assert_eq!(
                cur.z.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                ref_state.z.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
        }
    }

    /// Verify BTRAN blocker-peeling retires clean nonbasics around scattered tight/locked rows.
    #[test]
    fn joint_primal_push_btran_peels_tight_and_locked_blockers_on_wide_lp() {
        let m = 8usize;
        let n = 2_048usize;
        let mut a_start = Vec::with_capacity(n + 1);
        let mut a_index = Vec::with_capacity(n * 2);
        let mut a_value = Vec::with_capacity(n * 2);
        a_start.push(0);
        for j in 0..n {
            if j % 13 == 0 {
                // Scattered tight equality blockers (row 0).
                a_index.push(0);
                a_value.push(1.0);
            } else if j % 19 == 0 {
                // Scattered locked priced-basic blockers (row 1).
                a_index.push(1);
                a_value.push(1.0);
            } else if j % 7 == 0 {
                // Shared positive-slack capacity row (row 2) overshot by the full batch.
                a_index.push(2);
                a_value.push(1.0);
            } else {
                // Clean interior columns coupled to rows 3..8 with generous slack.
                a_index.push(3 + (j % 5));
                a_value.push(1.0);
            }
            a_start.push(a_index.len());
        }
        // Compute exact initial row activities for x = 0.25 so equality row 0 is feasible.
        let mut x0 = vec![0.25; n];
        for (j, v) in x0.iter_mut().enumerate() {
            if j % 7 == 0 && j % 13 != 0 && j % 19 != 0 {
                *v = 0.05 + ((j % 5) as f64) * 0.01;
            }
        }
        let mut row_act = vec![0.0; m];
        for j in 0..n {
            for k in a_start[j]..a_start[j + 1] {
                row_act[a_index[k]] += a_value[k] * x0[j];
            }
        }
        let mut row_lb = vec![-1e4; m];
        let mut row_ub = vec![1e4; m];
        // Row 0: tight equality at initial activity (0 slack -> moving x_j -> 0 violates lb).
        row_lb[0] = row_act[0];
        row_ub[0] = row_act[0];
        // Row 2: positive slack of 2.0 below row_act[2] (full batch pushes ~15 > 2.0).
        row_lb[2] = row_act[2] - 2.0;

        let lp = LpModel {
            name: String::new(),
            num_row: m,
            num_col: n,
            a_start,
            a_index,
            a_value,
            col_cost: vec![0.0; n],
            col_lb: vec![0.0; n],
            col_ub: vec![1.0; n],
            col_is_int: vec![false; n],
            row_lb,
            row_ub,
            obj_offset: 0.0,
        };
        let initial = seed(&lp, &x0);
        let run_case = |threads: usize| {
            let ctl = Control {
                threads,
                ..Control::default()
            };
            let mut state = Crossover::new(&lp, &initial, &ctl).unwrap();
            // Lock basic logical for row 1 with a nonzero reduced cost.
            let locked_basic = state.base[1];
            let locked_x_before = state.x[locked_basic];
            state.z[locked_basic] = 1.0;

            let builds_before = state.lu_builds;
            let mut pending: Vec<usize> = state
                .nonbase
                .iter()
                .copied()
                .filter(|&j| !state.at_bound(j))
                .collect();
            assert_eq!(pending.len(), n);
            state
                .joint_primal_push_batches(&mut pending, 1e-10, &ctl, &ctl)
                .unwrap();
            let retired = n - pending.len();
            assert_eq!(state.lu_builds, builds_before);
            assert!(
                retired >= 1_500,
                "expected BTRAN peeling to retire >= 1500/2048 clean nonbasics, got {retired}"
            );
            assert_eq!(
                state.x[locked_basic], locked_x_before,
                "locked priced basic must remain untouched"
            );
            // Check exact primal feasibility and equality Ax + s = 0 on all variables.
            for j in 0..state.x.len() {
                let b = state.bounds[j];
                assert!(
                    state.x[j] >= b.lb - 1e-9 && state.x[j] <= b.ub + 1e-9,
                    "variable {j} violated bounds: x={} not in [{}, {}]",
                    state.x[j],
                    b.lb,
                    b.ub
                );
            }
            let mut eq = vec![0.0; m];
            for j in 0..state.x.len() {
                state.matrix.axpy_col(j, state.x[j], &mut eq);
            }
            for (r, &v) in eq.iter().enumerate() {
                assert!(v.abs() <= 1e-9, "row {r} equality residual {v}");
            }
            state
        };

        let s1 = run_case(1);
        let s4 = run_case(4);
        assert_eq!(
            s1.x.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            s4.x.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }

    /// Verify alpha-guided AIMD chunking retires feasible sub-batches when huge blocks overshoot.
    #[test]
    fn joint_primal_push_alpha_guided_sweep_avoids_bfs_depth_starvation() {
        let m = 32usize;
        let n = 4_096usize;
        let mut a_start = Vec::with_capacity(n + 1);
        let mut a_index = Vec::with_capacity(n);
        let mut a_value = Vec::with_capacity(n);
        a_start.push(0);
        for j in 0..n {
            // Every 32-column block touches each row once; 128 cols per row total.
            a_index.push(j % m);
            a_value.push(1.0);
            a_start.push(a_index.len());
        }
        let x0 = vec![0.5; n];
        // Initial row activity = 128 * 0.5 = 64.0. Allow downward slack of 20.0 per row
        // (so full batch of 4096 needs 64.0 > 20.0 -> fails, and half = 2048 needs 32.0 > 20.0
        // -> fails, while alpha ~ 20/64 = 0.3125 immediately guides chunking to retire ~1200+ cols!).
        let lp = LpModel {
            name: String::new(),
            num_row: m,
            num_col: n,
            a_start,
            a_index,
            a_value,
            col_cost: vec![0.0; n],
            col_lb: vec![0.0; n],
            col_ub: vec![1.0; n],
            col_is_int: vec![false; n],
            row_lb: vec![44.0; m],
            row_ub: vec![100.0; m],
            obj_offset: 0.0,
        };
        let ctl = Control::default();
        let mut state = Crossover::new(&lp, &seed(&lp, &x0), &ctl).unwrap();
        let builds_before = state.lu_builds;
        let mut pending: Vec<usize> = state
            .nonbase
            .iter()
            .copied()
            .filter(|&j| !state.at_bound(j))
            .collect();
        state
            .joint_primal_push_batches(&mut pending, 1e-10, &ctl, &ctl)
            .unwrap();
        let retired = n - pending.len();
        assert_eq!(state.lu_builds, builds_before);
        assert!(
            retired >= 1_000,
            "expected alpha-guided chunking to retire >= 1000/4096 cols, got {retired}"
        );
        for j in 0..state.x.len() {
            let b = state.bounds[j];
            assert!(state.x[j] >= b.lb - 1e-9 && state.x[j] <= b.ub + 1e-9);
        }
    }

    #[test]
    fn primal_push_ignores_harris_drifted_sub_pivot_noise_without_snapping() {
        // Row 0 has a basic slack already drifted 2*tol past its upper bound
        // from an earlier relaxed Harris step, coupled to interior nonbasic x0
        // by a tiny sub-pivot_tol coefficient (1e-12) and a sub-TINY noise row (1e-15).
        // Row 2 has generous slack with coefficient 1.0.
        // harris_primal_limit must not collapse `limit` to 0 on the drifted
        // sub-pivot_tol entry; x0 must push cleanly to 0 with 0 snapped nonbasics.
        let lp = model(
            &[&[1e-12], &[1e-15], &[1.0]],
            &[0.0],
            &[0.0],
            &[100.0],
            &[-1e-11, -1e-14, -100.0],
            &[0.0, 0.0, 100.0],
        );
        let ctl = Control::default();
        let mut state = Crossover::new(&lp, &seed(&lp, &[10.0]), &ctl).unwrap();
        let tol = 1e-8;
        // Simulate basic logicals on rows 0 and 1 drifted 2*tol above their upper bound.
        let log0 = lp.num_col;
        let log1 = lp.num_col + 1;
        state.x[log0] = state.bounds[log0].ub + 2.0 * tol;
        state.x[log1] = state.bounds[log1].ub + 2.0 * tol;

        let snapped = state.primal_push(tol, &ctl).unwrap();
        assert_eq!(
            snapped, 0,
            "Harris-drifted sub-pivot_tol / TINY entries must not force primal_push to snap"
        );
        assert_eq!(state.x[0], 0.0);
    }

    #[test]
    fn joint_primal_push_strided_regions_and_pass1_micro_batching_match_1t_mt() {
        // Part A: strided region probing in joint_primal_push_batches.
        // The first 400 smallest-displacement nonbasics all hit a tight equality
        // on row 0 (causing cursor=0 skips), while the remaining 1,648 nonbasics
        // have generous slack on rows 1..8 and are clean free pushes.
        let m = 8usize;
        let n = 2_048usize;
        let mut a_start = Vec::with_capacity(n + 1);
        let mut a_index = Vec::with_capacity(n);
        let mut a_value = Vec::with_capacity(n);
        a_start.push(0);
        let mut x0 = Vec::with_capacity(n);
        let mut row_act = vec![0.0; m];
        for j in 0..n {
            if j < 400 {
                let v = 1e-3 + (j as f64) * 1e-6;
                x0.push(v);
                a_index.push(0);
                a_value.push(1.0);
                row_act[0] += v;
            } else {
                let v = 0.25 + ((j % 7) as f64) * 0.01;
                x0.push(v);
                let r = 1 + (j % (m - 1));
                a_index.push(r);
                a_value.push(1.0);
                row_act[r] += v;
            }
            a_start.push(a_index.len());
        }
        let mut row_lb = vec![-1e4; m];
        let mut row_ub = vec![1e4; m];
        row_lb[0] = row_act[0];
        row_ub[0] = row_act[0];
        let lp_strided = LpModel {
            name: String::new(),
            num_row: m,
            num_col: n,
            a_start,
            a_index,
            a_value,
            col_cost: vec![0.0; n],
            col_lb: vec![0.0; n],
            col_ub: vec![1.0; n],
            col_is_int: vec![false; n],
            row_lb,
            row_ub,
            obj_offset: 0.0,
        };
        let init_strided = seed(&lp_strided, &x0);
        let run_strided = |threads: usize| {
            let ctl = Control {
                threads,
                ..Control::default()
            };
            let mut state = Crossover::new(&lp_strided, &init_strided, &ctl).unwrap();
            let builds_before = state.lu_builds;
            let mut pending: Vec<usize> = state
                .nonbase
                .iter()
                .copied()
                .filter(|&j| !state.at_bound(j))
                .collect();
            state
                .joint_primal_push_batches(&mut pending, 1e-10, &ctl, &ctl)
                .unwrap();
            let retired = n - pending.len();
            assert_eq!(state.lu_builds, builds_before);
            assert!(
                retired >= 1_000,
                "strided region probing must jump past front blocker cluster and retire >= 1000, got {retired}"
            );
            state.x.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        };
        assert_eq!(run_strided(1), run_strided(4));

        // Part B: Pass-1 adaptive micro-batching in primal_push_with_budget.
        // Every column touches one of 16 tight-or-generous rows; large-displacement
        // blockers at the front force exchanges, while the remaining 400+ columns
        // form a long free-push stretch retired in micro-batches.
        let m2 = 16usize;
        let n2 = 512usize;
        let mut a2_start = Vec::with_capacity(n2 + 1);
        let mut a2_index = Vec::with_capacity(n2);
        let mut a2_value = Vec::with_capacity(n2);
        a2_start.push(0);
        let mut x2 = Vec::with_capacity(n2);
        let mut act2 = vec![0.0; m2];
        for j in 0..n2 {
            let r = j % m2;
            let v = if j < 32 { 0.45 } else { 0.05 };
            x2.push(v);
            a2_index.push(r);
            a2_value.push(1.0);
            act2[r] += v;
            a2_start.push(a2_index.len());
        }
        // Each row can move downward by 0.20 (blocking the initial 0.45 cols so
        // they exchange into the basis, while leaving generous room once in).
        let row_lb2: Vec<f64> = act2.iter().map(|&a| a - 100.0).collect();
        let row_ub2: Vec<f64> = act2.iter().map(|&a| a + 100.0).collect();
        let mut row_lb2_tight = row_lb2;
        for (r, lb) in row_lb2_tight.iter_mut().enumerate().take(4) {
            *lb = act2[r] - 0.10;
        }
        let lp_micro = LpModel {
            name: String::new(),
            num_row: m2,
            num_col: n2,
            a_start: a2_start,
            a_index: a2_index,
            a_value: a2_value,
            col_cost: vec![0.0; n2],
            col_lb: vec![0.0; n2],
            col_ub: vec![1.0; n2],
            col_is_int: vec![false; n2],
            row_lb: row_lb2_tight,
            row_ub: row_ub2,
            obj_offset: 0.0,
        };
        let init_micro = seed(&lp_micro, &x2);
        let run_micro = |threads: usize| {
            let ctl = Control {
                threads,
                ..Control::default()
            };
            let mut state = Crossover::new(&lp_micro, &init_micro, &ctl).unwrap();
            let snapped = state.primal_push(1e-8, &ctl).unwrap();
            assert_eq!(snapped, 0);
            state.prepare_vertex(&ctl).unwrap();
            let v = state.vertex_residuals(&tolerances());
            assert!(v.primal_max <= 1e-8, "primal_max={:.3e}", v.primal_max);
            (
                state.base.clone(),
                state.x.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            )
        };
        assert_eq!(run_micro(1), run_micro(4));
    }

    #[test]
    fn large_basis_refactor_schedule_caps_updates_and_pf_fill() {
        let block = model(&[&[1.0]], &[0.0], &[0.0], &[1.0], &[0.0], &[1.0]);
        let lp = block_diagonal(&block, LARGE_BASIS_ROWS);
        let ctl = Control::default();
        let mut state =
            Crossover::new(&lp, &seed(&lp, &vec![0.0; LARGE_BASIS_ROWS]), &ctl).unwrap();
        assert!(state.pf_limit <= LARGE_BASIS_MAX_PF_NNZ);
        let expected_limit = (state.base.len() / 8).clamp(UPDATE_WINDOW, LARGE_BASIS_MAX_UPDATES);
        state.updates = expected_limit - 1;
        state.update_work = 0;
        assert!(!state.is_refactor_due());
        state.updates = expected_limit;
        assert!(
            state.is_refactor_due(),
            "large basis must trigger refactor at expected update limit ({expected_limit})"
        );
    }

    #[test]
    fn certify_with_strict_support_accepts_large_scale_machine_roundoff() {
        // One-sided [0, INF) variable at x0 = 0 with 1e7 cost/dual scale and
        // pure IEEE-754 cancellation residual rc = -5e-10 (5e-17 relative).
        let c = 1e7_f64;
        let lp_large = model(
            &[&[1.0, 1.0]],
            &[c, c],
            &[0.0, 0.0],
            &[INF, 10.0],
            &[1.0],
            &[1.0],
        );
        let tol = Tolerances::default();
        let strict_tol = Tolerances {
            primal_tol: CERTIFICATE_TOL,
            dual_tol: CERTIFICATE_TOL,
            gap_tol: CERTIFICATE_TOL,
        };
        let ctl = Control::default();
        let mut sol = BasicSolution {
            objective: c,
            col_value: vec![0.0, 1.0],
            row_activity: vec![1.0],
            row_dual: vec![c + 5e-10],
            col_dual: vec![-5e-10, -5e-10],
            basis: BasisSnapshot {
                num_row: 1,
                nonbasic_move: vec![1, 0],
                base_index: vec![1],
                nonbase_index: vec![0, 2],
            },
        };
        assert!(
            certify_with_strict_support(&lp_large, &mut sol, &strict_tol, &tol, &ctl).is_ok(),
            "1e7-scale machine roundoff (-5e-10) on one-sided variable must certify cleanly"
        );

        // Contrast: unit-scale LP with a genuine -5e-8 unsupported reduced cost
        // must still be strictly rejected.
        let lp_unit = model(
            &[&[1.0, 1.0]],
            &[-5e-8, 0.0],
            &[0.0, 0.0],
            &[INF, 10.0],
            &[1.0],
            &[1.0],
        );
        let mut sol_unit = BasicSolution {
            objective: 0.0,
            col_value: vec![0.0, 1.0],
            row_activity: vec![1.0],
            row_dual: vec![0.0],
            col_dual: vec![-5e-8, 0.0],
            basis: BasisSnapshot {
                num_row: 1,
                nonbasic_move: vec![1, 0],
                base_index: vec![1],
                nonbase_index: vec![0, 2],
            },
        };
        assert!(
            certify_with_strict_support(&lp_unit, &mut sol_unit, &strict_tol, &tol, &ctl).is_err(),
            "unit-scale unsupported reduced cost (-5e-8) must remain rejected"
        );
    }

    #[test]
    fn warm_cleanup_budget_bounds_large_bases_and_post_snap_degradation() {
        // Huge 85k-row bases must cap warm cleanup at MAX_CLEANUP_BUDGET (25k),
        // not 100k+, while medium bases still scale linearly with 4 * num_row.
        assert_eq!(warm_cleanup_budget(85_115, false), MAX_CLEANUP_BUDGET);
        assert_eq!(MAX_CLEANUP_BUDGET, 25_000);
        assert_eq!(warm_cleanup_budget(18_440, false), MAX_CLEANUP_BUDGET);
        assert_eq!(
            warm_cleanup_budget(32_768, true),
            DEGRADED_CLEANUP_BUDGET_MAX
        );
    }

    #[test]
    fn inverse_search_repairs_only_bad_column_on_zero_objective_crash_basis() {
        // Zero-objective LP (c = 0): columns 0 and 1 form a clean 2x2 identity,
        // while columns 2 and 3 are nearly collinear ([1, 0] and [1, 1e-7]) so
        // ||B^-1||_max = 1e7 even though B^T y = 0 and primal residual is 0.
        let eps = 1e-7;
        let lp = model(
            &[
                &[1.0, 0.0, 0.0, 0.0],
                &[0.0, 1.0, 0.0, 0.0],
                &[0.0, 0.0, 1.0, 1.0],
                &[0.0, 0.0, 0.0, eps],
            ],
            &[0.0; 4],
            &[0.0; 4],
            &[10.0; 4],
            &[0.0; 4],
            &[10.0; 4],
        );
        let initial = seed(&lp, &[1.0, 1.0, 1.0, 1.0]);
        let ctl = Control::default();
        let mut state = Crossover::new(&lp, &initial, &ctl).unwrap();
        // Force all 4 structural columns into the basis directly.
        state.restore_partition(&[0, 1, 2, 3], &[4, 5, 6, 7]);
        state.refactor(&ctl).unwrap();

        // Residual-only conditioning check is completely blind on c = 0.
        let (pp, pd, py) = state.eval_crash_conditioning();
        assert!(pp <= 1e-9 && pd == 0.0 && py == 0.0);

        // Higham-Relton InverseSearch must catch ||B^-1|| >= 1e6.
        let (_, _, worst_before) = state.inverse_search().expect("finite inverse_search");
        assert!(
            worst_before.abs() >= 1e6,
            "expected ||B^-1|| >= 1e6 before repair, got {:.3e}",
            worst_before.abs()
        );

        // Targeted repair must swap ONLY the single bad column with a slack,
        // keeping the well-conditioned columns 0 and 1 in the basis.
        let outcome = state.repair_basis_inverse(&ctl).unwrap();
        assert_eq!(outcome, BasisRepairOutcome::Clean { repairs: 1 });
        assert!(state.base.contains(&0));
        assert!(state.base.contains(&1));
        assert_eq!(state.structural_basic_count(), 3);
        let (_, _, worst_after) = state.inverse_search().expect("finite inverse_search");
        assert!(
            worst_after.abs() <= 10.0,
            "expected O(1) inverse after repair, got {:.3e}",
            worst_after.abs()
        );

        // Budget-exceeded fallback: > MAX_BASIS_REPAIR independent 1e-7 columns
        // on a c = 0 LP must cleanly fall back to the slack basis in crash().
        let m_cap = MAX_BASIS_REPAIR + 5;
        let mut a_start = Vec::with_capacity(m_cap + 1);
        let mut a_index = Vec::with_capacity(m_cap);
        let mut a_value = Vec::with_capacity(m_cap);
        a_start.push(0);
        for i in 0..m_cap {
            a_index.push(i);
            a_value.push(1e-7);
            a_start.push(i + 1);
        }
        let lp_cap = LpModel {
            name: "repair-cap-fallback".into(),
            num_row: m_cap,
            num_col: m_cap,
            a_start,
            a_index,
            a_value,
            col_cost: vec![0.0; m_cap],
            col_lb: vec![0.0; m_cap],
            col_ub: vec![10.0; m_cap],
            col_is_int: vec![false; m_cap],
            row_lb: vec![0.0; m_cap],
            row_ub: vec![10.0; m_cap],
            obj_offset: 0.0,
        };
        let mut state_cap =
            Crossover::new(&lp_cap, &seed(&lp_cap, &vec![1.0; m_cap]), &ctl).unwrap();
        state_cap.crash(&ctl).unwrap();
        assert_eq!(
            state_cap.structural_basic_count(),
            0,
            "exceeding MAX_BASIS_REPAIR must fall back cleanly to the slack basis"
        );
        let (_, _, inv_cap) = state_cap.inverse_search().unwrap();
        assert!((inv_cap.abs() - 1.0).abs() <= 1e-12);
    }

    #[test]
    fn pivot_fixed_variables_out_eliminates_dependent_equality_without_stalling_push() {
        // Row 0: x0 + x1 + x2 = 2
        // Row 1: x0 + x1 + x2 = 2  (linearly dependent duplicate equality!)
        // Row 2: x1 + 2*x2 = 2     (independent equality)
        // With c = [5, 5, 5], y = [2, 3, 0], z_col = [0, 0, 0], z_log = [-2, -3, 0],
        // x = [1.0, 0.5, 0.5] is an interior optimal point on a redundant equality face.
        let lp = model(
            &[&[1.0, 1.0, 1.0], &[1.0, 1.0, 1.0], &[0.0, 1.0, 2.0]],
            &[5.0, 5.0, 5.0],
            &[0.0; 3],
            &[10.0; 3],
            &[2.0, 2.0, 2.0],
            &[2.0, 2.0, 2.0],
        );
        let mut initial = seed(&lp, &[1.0, 0.5, 0.5]);
        initial.row_dual = vec![2.0, 3.0, 0.0];
        initial.reduced_cost = vec![0.0, 0.0, 0.0, -2.0, -3.0, 0.0];
        initial.col_weight = vec![1.0, 1.0, 5.0, 0.0, 0.0, 0.0];
        let ctl = Control::default();
        let mut state = Crossover::new(&lp, &initial, &ctl).unwrap();
        // Start with x0 basic in row 0 and fixed equality logicals (4, 5) in rows 1, 2.
        state.restore_partition(&[0, 4, 5], &[3, 1, 2]);
        state.refactor(&ctl).unwrap();

        let dep = state.pivot_fixed_variables_out(&ctl).unwrap();
        assert_eq!(dep, 1, "expected exactly 1 linearly dependent equality row");
        assert!(state.dependent_eq_rows[1]);
        // Independent equality logical 5 (row 2) must be pivoted out for x2 (max |r|*weight).
        assert!(
            state.inverse[5] >= 0,
            "independent equality logical must leave basis"
        );
        assert!(
            state.base.contains(&2),
            "max-volume column x2 must enter basis"
        );
        // Dependent row 1 dual y[1] and slack price z[4] must be zeroed while preserving A^T y = c.
        assert_eq!(state.y[1], 0.0);
        assert_eq!(state.z[4], 0.0);
        assert!((state.y[0] - 5.0).abs() <= 1e-12);

        // Push phases must finish with 0 priced basics and 0 snapped nonbasics.
        state.dual_push(1e-10, &ctl).unwrap();
        assert!(state.base.iter().all(|&j| state.z[j] == 0.0));
        let snapped = state.primal_push(1e-10, &ctl).unwrap();
        assert_eq!(
            snapped, 0,
            "dependent equality slack must not stall primal_push or cause snap_nonbasics"
        );

        let sol = solve_and_compare(&lp, &initial, false);
        verify(&lp, &sol);
    }

    #[test]
    fn progressive_lu_pivot_tol_tightening_advances_ladder_and_preserves_state() {
        let a = 2f64.powi(-26);
        let b = 2f64.powi(-40);
        // Include two extra unit rows so `rebuild_work > update_work` after a single
        // FT pivot (`updates == 1`), exercising both non-fresh refactor and fresh tightening.
        let lp = model(
            &[
                &[a, b, 0.0, 0.0],
                &[0.0, 0.0, 1.0, 0.0],
                &[0.0, 0.0, 0.0, 1.0],
            ],
            &[0.0; 4],
            &[0.0; 4],
            &[1.0; 4],
            &[0.0; 3],
            &[0.0; 3],
        );
        let ctl = Control::default();
        let mut state = Crossover::new(&lp, &seed(&lp, &[0.0; 4]), &ctl).unwrap();
        assert_eq!(state.lu_pivot_tol(), 0.0625);

        // Put column 0 (a = 2^-26) in the basis with one FT update pending (`updates == 1`).
        state.pivot(0, 0, &ctl).unwrap();
        assert_eq!(state.base[0], 0);
        assert_eq!(state.updates, 1);

        // Exchange with near-zero column 1 (b = 2^-40) fails FT update:
        // First failure (updates > 0) refactors without tightening yet.
        let slot1 = state.inverse[1] as usize;
        assert!(matches!(
            state.exchange_if_stable(0, slot1, &ctl).unwrap(),
            ExchangeOutcome::RefactoredRetry { .. }
        ));
        assert_eq!(state.updates, 0);
        assert_eq!(state.lu_pivot_tol(), 0.0625);

        // Fresh LU failures step cleanly through 0.0625 -> 0.1 -> 0.3 -> 0.9.
        for expected_tol in [0.1, 0.3, 0.9] {
            let slot1 = state.inverse[1] as usize;
            assert!(matches!(
                state.exchange_if_stable(0, slot1, &ctl).unwrap(),
                ExchangeOutcome::RefactoredRetry { .. }
            ));
            assert_eq!(state.lu_pivot_tol(), expected_tol);
            assert_eq!(state.base[0], 0);
        }

        // At the tightest tolerance (0.9) on a fresh LU, report TooIllConditioned.
        let slot1 = state.inverse[1] as usize;
        assert_eq!(
            state.exchange_if_stable(0, slot1, &ctl).unwrap(),
            ExchangeOutcome::TooIllConditioned
        );
        assert_eq!(state.lu_pivot_tol(), 0.9);
        assert_eq!(state.base[0], 0);
    }

    #[test]
    fn ipx_repair_and_fixed_pivot_are_bit_identical_between_1t_and_mt() {
        // Combine independent equalities, a duplicate dependent equality, and a
        // near-collinear pair in a block-diagonal LP; verify 1T and 4T produce
        // bit-identical crossover solutions and bases.
        let eps = 1e-7;
        let block = model(
            &[
                &[1.0, 1.0, 1.0, 0.0, 0.0],
                &[1.0, 1.0, 1.0, 0.0, 0.0],
                &[0.0, 1.0, 2.0, 0.0, 0.0],
                &[0.0, 0.0, 0.0, 1.0, 1.0],
                &[0.0, 0.0, 0.0, 0.0, eps],
            ],
            &[2.0, 2.0, 2.0, 0.0, 0.0],
            &[0.0; 5],
            &[10.0; 5],
            &[2.0, 2.0, 2.0, 0.0, 0.0],
            &[2.0, 2.0, 2.0, 10.0, 10.0],
        );
        let lp = block_diagonal(&block, 32);
        let mut x0 = Vec::with_capacity(lp.num_col);
        for _ in 0..32 {
            x0.extend_from_slice(&[1.0, 0.5, 0.5, 1.0, 1.0]);
        }
        let mut initial = seed(&lp, &x0);
        for b in 0..32 {
            initial.row_dual[5 * b] = 1.0;
            initial.row_dual[5 * b + 1] = 1.0;
            initial.reduced_cost[lp.num_col + 5 * b] = -1.0;
            initial.reduced_cost[lp.num_col + 5 * b + 1] = -1.0;
        }
        let run = |threads: usize| {
            let ctl = Control {
                threads,
                ..Control::default()
            };
            let sol = run_crossover(&lp, &initial, &tolerances(), &ctl).unwrap();
            verify(&lp, &sol);
            (
                sol.basis.base_index,
                sol.basis.nonbase_index,
                sol.col_value
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                sol.row_dual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                sol.col_dual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            )
        };
        assert_eq!(run(1), run(4));
    }
}
