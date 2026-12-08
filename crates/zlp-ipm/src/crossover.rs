//! IPX-style complementary dropping, dual push, and primal push.
//!
//! Pushes use original simplex coordinates: `[A I] x = 0`,
//! with logical bounds `[-row_ub, -row_lb]`. A restricted feasibility solve can
//! complete a large complementary face. The full LP supplies the final basis,
//! objective and optimality checks.

use std::collections::VecDeque;
use std::time::{Duration, Instant};

use super::api::{BasicSolution, Control, CrossoverSeed, Tolerances};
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
use zlp_simplex::vector::SparseVec;

const PIVOT_ZERO_TOL: f64 = 1e-5;
const RETRY_PIVOT_TOL: f64 = 1e-8;
const CLEANUP_PIVOT_TOL: f64 = 1e-10;
const PUSH_PIVOT_LEVELS: [f64; 3] = [PIVOT_ZERO_TOL, RETRY_PIVOT_TOL, CLEANUP_PIVOT_TOL];
// These cutoffs apply to tableau coefficients. A small entry of B^-1 A
// can still replace a large basis column with a well-conditioned one.
const CLEANUP_PIVOT_LEVELS: [f64; 4] = [CLEANUP_PIVOT_TOL, 1e-11, 1e-12, 1e-13];
const SUPPORT_PRICING_TOL: f64 = 1e-10;
// Refactorization interval on small bases and minimum batch for joint pushes.
const UPDATE_WINDOW: usize = 192;
const LARGE_BASIS_ROWS: usize = 4096;
const MAX_JOINT_PROBES: usize = 64;
const JOINT_MAGNITUDE_BANDS: [f64; 3] = [1e-6, 1e-4, 1e-2];
const CRASH_TIME_LIMIT: Duration = Duration::from_secs(180);
const FACE_TIME_LIMIT: Duration = Duration::from_secs(60);
const PUSH_TIME_LIMIT: Duration = Duration::from_secs(600);
const POLISH_TIME_LIMIT: Duration = Duration::from_secs(5);
const POLISH_ITER_LIMIT: usize = 2000;
const MAX_PUSH_PASSES: usize = 4;
const MAX_DUAL_RETRIES_AFTER_PRIMAL: usize = 2;
const QUICK_CLEANUP_LIMIT: usize = 500;
const CERTIFICATE_TOL: f64 = 1e-8_f64.next_down();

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
    // Continue dual Phase 2 from each exported plateau basis.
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

struct Crossover {
    matrix: SparseMatrix,
    factor: LuFactor,
    base: Vec<usize>,
    nonbase: Vec<usize>,
    inverse: Vec<i32>,
    lower: Vec<f64>,
    upper: Vec<f64>,
    cost: Vec<f64>,
    x: Vec<f64>,
    y: Vec<f64>,
    z: Vec<f64>,
    weight: Vec<f64>,
    direction: SparseVec, // FTRAN column or BTRAN unit row
    row: SparseVec,       // tableau coefficients in nonbasic slot order
    raw: SparseVec,       // entering column consumed by the FT update
    ftran_density: f64,
    btran_density: f64,
    updates: usize,
    update_work: usize,
    rebuild_work: usize,
    large_rebuild_work: usize,
    pf_limit: usize,
    lu_builds: usize,
    partition_dirty: bool,
    #[cfg(test)]
    full_primal_solves: usize,
    #[cfg(test)]
    full_dual_solves: usize,
}

impl Crossover {
    fn new(lp: &LpModel, seed: &CrossoverSeed, ctl: &Control<'_>) -> Result<Self, String> {
        check_control(ctl)?;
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
            || lp.a_start.windows(2).any(|w| w[0] > w[1])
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
        let mut lower: Vec<_> = lp.col_lb.iter().map(|&v| lower_bound(v)).collect();
        let mut upper: Vec<_> = lp.col_ub.iter().map(|&v| upper_bound(v)).collect();
        lower.extend(lp.row_ub.iter().map(|&v| -upper_bound(v)));
        upper.extend(lp.row_lb.iter().map(|&v| -lower_bound(v)));
        if lower.iter().zip(&upper).any(|(&lo, &hi)| {
            lo.is_nan() || hi.is_nan() || lo > hi || lo == f64::INFINITY || hi == f64::NEG_INFINITY
        }) {
            return Err("Invalid crossover variable bounds".into());
        }
        let mut cost = lp.col_cost.clone();
        cost.resize(total, 0.0);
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
            lower,
            upper,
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
            partition_dirty: false,
            #[cfg(test)]
            full_primal_solves: 0,
            #[cfg(test)]
            full_dual_solves: 0,
        };
        state.drop_complementarity();
        state.matrix.rebuild_partition(&state.inverse);
        state.profile_phase("initial", |s| s.refactor(ctl))?;
        Ok(state)
    }

    fn is_free(&self, j: usize) -> bool {
        !self.lower[j].is_finite() && !self.upper[j].is_finite()
    }

    fn at_bound(&self, j: usize) -> bool {
        self.x[j] == self.lower[j]
            || self.x[j] == self.upper[j]
            || (self.is_free(j) && self.x[j] == 0.0)
    }

    fn nearest_bound(&self, j: usize) -> f64 {
        let (lo, hi) = (self.lower[j], self.upper[j]);
        if lo.is_finite() && (!hi.is_finite() || self.x[j] - lo <= hi - self.x[j]) {
            lo
        } else if hi.is_finite() {
            hi
        } else {
            0.0
        }
    }

    fn drop_complementarity(&mut self) {
        // The seed exposes signed multipliers, rather than the two barrier
        // multipliers. Their positive/negative parts supply the active side.
        for j in 0..self.x.len() {
            let (lo, hi) = (self.lower[j], self.upper[j]);
            self.x[j] = self.x[j].clamp(lo, hi);
            if lo == hi || (lo.is_finite() && self.z[j] > 0.0 && self.z[j] >= self.x[j] - lo) {
                self.x[j] = lo;
            } else if hi.is_finite() && self.z[j] < 0.0 && -self.z[j] >= hi - self.x[j] {
                self.x[j] = hi;
            } else {
                self.z[j] = 0.0;
            }
        }
    }

    fn movement(&self, j: usize) -> i8 {
        if self.lower[j] == self.upper[j] {
            0
        } else if self.x[j] == self.lower[j] {
            1
        } else if self.x[j] == self.upper[j] {
            -1
        } else {
            NONBASIC_MOVE_FREE
        }
    }

    fn profile_phase<T>(&mut self, phase: &str, run: impl FnOnce(&mut Self) -> T) -> T {
        if std::env::var_os("ZLP_CROSSOVER_PROFILE").is_none() {
            return run(self);
        }
        let before = self.lu_builds;
        let start = Instant::now();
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

    fn refactor(&mut self, ctl: &Control<'_>) -> Result<usize, String> {
        check_control(ctl)?;
        let mut repaired = self.build_basis(ctl)?;
        // A repaired column may have been a superbasic. Associate values and
        // statuses with variable IDs, never with the old nonbasic slot.
        if repaired != 0 {
            // Verify the replacement columns as an actual basis, independently
            // of the elimination in which logical pivots were substituted.
            let mut structural = self
                .base
                .iter()
                .filter(|&&j| j < self.matrix.num_col)
                .count();
            loop {
                let additional = self.build_basis(ctl)?;
                if additional == 0 {
                    break;
                }
                let remaining = self
                    .base
                    .iter()
                    .filter(|&&j| j < self.matrix.num_col)
                    .count();
                if remaining >= structural {
                    return Err("Crossover basis remains singular after logical repair".into());
                }
                repaired += additional;
                structural = remaining;
                check_control(ctl)?;
            }
            self.matrix.rebuild_partition(&self.inverse);
        }
        // A fresh elimination visits the factors and the outer product
        // of each off-diagonal L column with the corresponding U row.
        let triangular = self.factor.l_index.len() + self.factor.u_index.len();
        let mut elim = 0usize;
        for k in 0..self.base.len() {
            let below = self.factor.l_start[k + 1] - self.factor.l_start[k];
            let right = self.factor.ur_lastp[k] - self.factor.ur_start[k];
            elim = elim.saturating_add(below.saturating_mul(right));
        }
        self.rebuild_work = self
            .base
            .len()
            .saturating_add(triangular)
            .saturating_add(elim);
        // Match simplex ReinversionWork's build-vs-ETA-scan calibration
        // (160*m + 60*(L+U) + 80*elim vs 5*pf_nnz -> 32*m + 12*(L+U) + 16*elim
        // vs 1*pf_nnz) on large bases so push phases don't trigger premature LU rebuilds.
        self.large_rebuild_work = self
            .base
            .len()
            .saturating_mul(32)
            .saturating_add(triangular.saturating_mul(12))
            .saturating_add(elim.saturating_mul(16));
        // Scale-invariant FT storage budget: proportional to L+U size rather
        // than an arbitrary row-count step cap, letting the continuous
        // update_work vs rebuild_work curve govern reinversion cadence.
        self.pf_limit = triangular.max(4096);
        self.update_work = 0;
        self.updates = 0;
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
        let entering = self.nonbase[slot];
        let leaving = self.base[p];
        self.base[p] = entering;
        self.nonbase[slot] = leaving;
        self.inverse[entering] = -1;
        self.inverse[leaving] = slot as i32;
    }

    fn refactor_if_due(&mut self, ctl: &Control<'_>) -> Result<(), String> {
        // Empty row-ETAs add no work to subsequent triangular solves. Allow a
        // longer sequence on large bases, but bound U storage and ETA fill even
        // if every exchange is a permutation.
        let large = self.large_partition();
        if !large {
            if self.updates >= UPDATE_WINDOW
                || (self.updates != 0 && self.update_work >= self.rebuild_work)
            {
                self.refactor(ctl)?;
            }
            return Ok(());
        }
        let limit = (self.base.len() / 8).clamp(UPDATE_WINDOW, 2048);
        if self.updates >= limit
            || (self.updates >= UPDATE_WINDOW / 2
                && (self.update_work >= self.large_rebuild_work
                    || self.factor.pf_index.len() > self.pf_limit))
        {
            self.refactor(ctl)?;
        }
        Ok(())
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
        let j = self.nonbase[slot];
        let leaving = self.base[p];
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
        self.refactor_if_due(ctl)
    }

    fn restore_partition(&mut self, base: &[usize], nonbase: &[usize]) {
        self.base.copy_from_slice(base);
        self.nonbase.copy_from_slice(nonbase);
        self.inverse.fill(-1);
        for (slot, &j) in nonbase.iter().enumerate() {
            self.inverse[j] = slot as i32;
        }
        self.matrix.rebuild_partition(&self.inverse);
    }

    // A complementary drop can snap an interior seed to its bound. Its barrier
    // weight still ranks it against the logical column it would displace.
    fn crash_eligible_in_row(&self, j: usize, row: usize) -> bool {
        self.is_free(j)
            || !self.at_bound(j)
            || self.weight[j] > self.weight[self.matrix.num_col + row]
    }

    fn select_crash_column(
        &mut self,
        j: usize,
        row_degree: &[usize],
        keep_logical: &[bool],
        covered: &mut [bool],
        triangular: bool,
    ) -> bool {
        let range = self.matrix.a_start[j]..self.matrix.a_start[j + 1];
        let scale = self.matrix.a_value[range.clone()]
            .iter()
            .fold(0.0_f64, |v, a| v.max(a.abs()));
        let pivot = range
            .clone()
            .filter(|&k| {
                let p = self.matrix.a_index[k] as usize;
                let a = self.matrix.a_value[k].abs();
                self.base[p] == self.matrix.num_col + p
                    && (!keep_logical[p] || self.is_free(j))
                    && self.crash_eligible_in_row(j, p)
                    && a > PIVOT_ZERO_TOL * scale.max(1.)
                    && (!triangular || (!covered[p] && a >= 0.5 * scale))
            })
            .map(|k| self.matrix.a_index[k] as usize)
            .min_by_key(|&p| (row_degree[p], p));
        let Some(p) = pivot else { return false };
        self.exchange(p, self.inverse[j] as usize);
        for k in range {
            covered[self.matrix.a_index[k] as usize] = true;
        }
        true
    }

    // Extend the structural matching through already occupied rows. A direct
    // match can miss an independent column whose only neighbor was selected
    // for an earlier column with another eligible row. LU checks numeric rank.
    fn augment_crash_matching(
        &mut self,
        unmatched: &[usize],
        keep_logical: &[bool],
        ctl: &Control<'_>,
    ) -> Result<usize, String> {
        let n = self.matrix.num_col;
        let m = self.base.len();
        let mut visited = vec![usize::MAX; m];
        let mut parent = vec![m; m];
        let mut queue = Vec::new();
        let mut added = 0;
        for &root in unmatched {
            check_control(ctl)?;
            queue.clear();
            // The sentinel denotes the incoming column before the first row.
            queue.push(m);
            let mut next = 0;
            let mut matched = false;
            while next < queue.len() && !matched {
                if next.is_multiple_of(256) {
                    check_control(ctl)?;
                }
                let from = queue[next];
                next += 1;
                let j = if from == m { root } else { self.base[from] };
                let entries = self.matrix.a_start[j]..self.matrix.a_start[j + 1];
                let scale = self.matrix.a_value[entries.clone()]
                    .iter()
                    .fold(1.0_f64, |v, a| v.max(a.abs()));
                for k in entries {
                    let r = self.matrix.a_index[k] as usize;
                    if visited[r] == root
                        || visited[r] == n
                        || self.matrix.a_value[k].abs() <= scale * PIVOT_ZERO_TOL
                    {
                        continue;
                    }
                    if self.base[r] < n {
                        visited[r] = root;
                        parent[r] = from;
                        queue.push(r);
                    } else if self.base[r] == n + r
                        && (!keep_logical[r] || self.is_free(root))
                        && self.crash_eligible_in_row(root, r)
                    {
                        // The only change in membership is root for this
                        // logical; rotate basic IDs back along the path.
                        self.exchange(r, self.inverse[root] as usize);
                        let mut dest = r;
                        let mut prev = from;
                        while prev != m {
                            self.base.swap(dest, prev);
                            dest = prev;
                            prev = parent[prev];
                        }
                        matched = true;
                        added += 1;
                        break;
                    }
                }
            }
            // For interior roots all admissible unused logicals were eligible.
            // Future augmentations cannot open an exit from this closed set.
            if !matched {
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
        let forward = (self.upper[j] - self.x[j]).min(self.x[k] - self.lower[k]);
        let backward = (self.x[j] - self.lower[j]).min(self.upper[k] - self.x[k]);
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
            let lo = (self.lower[id] - self.x[id]) / rate;
            let hi = (self.upper[id] - self.x[id]) / rate;
            pos = pos.min(lo.max(hi));
            neg = neg.min(-lo.min(hi));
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
            self.x[id] =
                (self.x[id] + step * self.raw.array[r]).clamp(self.lower[id], self.upper[id]);
        }
        for (id, delta) in [(j, step), (k, -step)] {
            let bound = if delta > 0. {
                self.upper[id]
            } else {
                self.lower[id]
            };
            self.x[id] = if delta == bound - self.x[id] {
                bound
            } else {
                (self.x[id] + delta).clamp(self.lower[id], self.upper[id])
            };
        }
        usize::from(self.at_bound(j)) + usize::from(self.at_bound(k))
    }

    fn push_parallel_columns(&mut self, ctl: &Control<'_>) -> Result<usize, String> {
        use std::collections::BTreeMap;
        let n = self.matrix.num_col;
        if (0..n)
            .filter(|&j| !self.at_bound(j))
            .nth(LARGE_BASIS_ROWS - 1)
            .is_none()
        {
            return Ok(0);
        }
        // Only these rows must cancel exactly; the ratio test can move an
        // unpriced logical away from a bound. CSC row order makes the keys canonical.
        let mut groups = BTreeMap::<Vec<(u32, u64)>, Vec<usize>>::new();
        for j in 0..n {
            if j.is_multiple_of(1024) {
                check_control(ctl)?;
            }
            if self.at_bound(j) || self.is_free(j) {
                continue;
            }
            let signature = (self.matrix.a_start[j]..self.matrix.a_start[j + 1])
                .filter_map(|a| {
                    let r = self.matrix.a_index[a];
                    let id = n + r as usize;
                    (self.z[id] != 0. || self.lower[id] == self.upper[id])
                        .then_some((r, self.matrix.a_value[a].to_bits()))
                })
                .collect();
            groups.entry(signature).or_default().push(j);
        }
        let mut random = 77u64;
        let mut total = 0;
        // Bound the cost on a wide face with many mutually blocked partners.
        const MAX_SWEEPS: usize = 12;
        const PARTNERS: usize = 32;
        for _ in 0..MAX_SWEEPS {
            let mut closed = 0;
            for group in groups.values_mut() {
                check_control(ctl)?;
                group.retain(|&j| !self.at_bound(j));
                // Vary the partner order deterministically so rows that
                // limited an earlier pair need not block the next pass.
                for i in 1..group.len() {
                    random ^= random << 13;
                    random ^= random >> 7;
                    random ^= random << 17;
                    group.swap(i, random as usize % (i + 1));
                }
                for (i, &j) in group.iter().enumerate() {
                    if i.is_multiple_of(256) {
                        check_control(ctl)?;
                    }
                    for &k in group.iter().skip(i + 1).take(PARTNERS) {
                        if self.at_bound(j) {
                            break;
                        }
                        if !self.at_bound(k) {
                            closed += self.push_pair(j, k);
                        }
                    }
                }
            }
            total += closed;
            if closed <= n / 4096 {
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

    // The paired pushes preserve the seed residuals. Fix their endpoints
    // and the priced logicals, then find a feasible point on
    // that face. Its auxiliary objective is constant. Only the subsequent
    // full-model crossover and original-cost certificate can accept a result.
    fn solve_restricted_face(&mut self, lp: &LpModel, tol: &Tolerances, ctl: &Control<'_>) -> bool {
        use zlp_simplex::presolve::{PresolveStatus, presolve_with_deadline};
        let n = lp.num_col;
        let m = lp.num_row;
        let workspace = self
            .x
            .len()
            .saturating_mul(1024 + 240)
            .saturating_add(lp.a_value.len().saturating_mul(128 + 64));
        if workspace > ctl.max_bytes || ctl.is_stopped() {
            return false;
        }
        let now = Instant::now();
        let allowance = ctl.deadline.map_or(FACE_TIME_LIMIT, |end| {
            (end.saturating_duration_since(now) / 8).min(FACE_TIME_LIMIT)
        });
        let face_ctl = Control {
            deadline: Some(now + allowance),
            ..*ctl
        };
        if !lp
            .a_index
            .iter()
            .copied()
            .eq(self.matrix.a_index.iter().map(|&r| r as usize))
        {
            return false;
        }
        let mut face = lp.clone();
        face.col_is_int.resize(n, false);
        face.obj_offset = 0.;
        face.col_cost.fill(0.);
        for j in 0..n {
            if self.at_bound(j) {
                face.col_lb[j] = self.x[j];
                face.col_ub[j] = self.x[j];
            }
        }
        for r in 0..m {
            let j = n + r;
            if self.z[j] != 0. && self.at_bound(j) {
                face.row_lb[r] = -self.x[j];
                face.row_ub[r] = -self.x[j];
            }
        }
        let Some(pre) = presolve_with_deadline(&face, face_ctl.deadline) else {
            return false;
        };
        drop(face);
        let reduced = &pre.reduced_model;
        if std::env::var_os("ZLP_CROSSOVER_PROFILE").is_some() {
            eprintln!(
                "crossover restricted face: rows={} cols={} nnz={} presolve={:.3}s",
                reduced.num_row,
                reduced.num_col,
                reduced.a_value.len(),
                now.elapsed().as_secs_f64()
            );
        }
        let x = match pre.status {
            PresolveStatus::EmptyOptimal => pre.postsolve.recover_primal(&[]),
            PresolveStatus::Reduced if reduced.a_value.len() < lp.a_value.len() / 2 => {
                let opts = DualSimplexOptions {
                    deadline: face_ctl.deadline,
                    ..Default::default()
                };
                let (sol, _) = super::solve_simplex_with_dual(reduced, &opts, &face_ctl);
                if std::env::var_os("ZLP_CROSSOVER_PROFILE").is_some() {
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
        let mut point = x;
        let activity = super::form::original_activities(lp, &point);
        point.extend(activity.iter().map(|a| -a));
        // Postsolve may split duplicate columns or reconstruct a bound with
        // roundoff. Validate first so a failed face solve leaves the seed intact.
        for (j, &v) in point.iter().enumerate() {
            if !v.is_finite()
                || self.lower[j] - v > tol.primal_tol
                || v - self.upper[j] > tol.primal_tol
                || (self.z[j] != 0. && (self.x[j] - v).abs() > tol.primal_tol)
            {
                return false;
            }
        }
        for (j, v) in point.into_iter().enumerate() {
            self.x[j] = v;
            let bound = self.nearest_bound(j);
            let distance = (v - bound).abs();
            if distance <= tol.primal_tol {
                self.x[j] = bound;
                self.weight[j] = 0.;
            } else {
                self.weight[j] = distance;
            }
        }
        true
    }

    fn crash(&mut self, ctl: &Control<'_>) -> Result<(), String> {
        let n = self.matrix.num_col;
        let mut candidates: Vec<_> = (0..n)
            .filter(|&j| {
                self.lower[j] != self.upper[j]
                    && self.matrix.a_index[self.matrix.a_start[j]..self.matrix.a_start[j + 1]]
                        .iter()
                        .any(|&r| self.crash_eligible_in_row(j, r as usize))
            })
            .collect();
        if candidates.is_empty() {
            return check_control(ctl);
        }
        let mut row_degree = vec![0usize; self.base.len()];
        let mut row_max = vec![0.0_f64; self.base.len()];
        for &j in &candidates {
            check_control(ctl)?;
            for k in self.matrix.a_start[j]..self.matrix.a_start[j + 1] {
                let r = self.matrix.a_index[k] as usize;
                row_degree[r] += 1;
                row_max[r] = row_max[r].max(self.weight[j] * self.matrix.a_value[k].abs());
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
                    && self.lower[j] != self.upper[j]
                    && !self.at_bound(j)
                    && self.weight[j] > 0.
                    && self.weight[j] >= 0.5 * largest
            })
            .collect();
        candidates.sort_unstable_by(|&a, &b| {
            self.is_free(b)
                .cmp(&self.is_free(a))
                .then_with(|| singleton[b].cmp(&singleton[a]))
                .then_with(|| self.weight[b].total_cmp(&self.weight[a]))
                .then_with(|| {
                    (self.matrix.a_start[a + 1] - self.matrix.a_start[a])
                        .cmp(&(self.matrix.a_start[b + 1] - self.matrix.a_start[b]))
                })
                .then(a.cmp(&b))
        });
        // Finish free columns, including those requiring numerical elimination,
        // before bounded columns can occupy any of their independent rows.
        let free = candidates.partition_point(|&j| self.is_free(j));
        let mut covered = vec![false; self.base.len()];
        let mut structural = 0;
        for group in [&candidates[..free], &candidates[free..]] {
            if group.is_empty() || structural == self.base.len() {
                continue;
            }
            let mut deferred = Vec::new();
            let mut added = false;
            for &j in group {
                check_control(ctl)?;
                if structural == self.base.len() {
                    break;
                }
                // An untouched pivot row extends the triangular block without fill.
                if self.select_crash_column(j, &row_degree, &keep_logical, &mut covered, true) {
                    structural += 1;
                    added = true;
                } else {
                    deferred.push(j);
                }
            }
            // For large bases, match the remainder against unused logical rows
            // and augment unmatched interior columns. LU checks numerical rank. Save
            // the triangular selection so a failed/timed-out speculative LU
            // can hand simplex a cheaper basis, without using partial factors.
            // Wide faces can have thousands of deferred columns even with
            // a moderately sized basis. Batch those matches too.
            if self.base.len().max(group.len()) >= LARGE_BASIS_ROWS
                && structural < self.base.len()
                && !deferred.is_empty()
            {
                let triangular_base = self.base.clone();
                let triangular_nonbase = self.nonbase.clone();
                let mut matched = false;
                let mut unmatched = Vec::new();
                for j in deferred {
                    check_control(ctl).inspect_err(|_| {
                        self.restore_partition(&triangular_base, &triangular_nonbase);
                    })?;
                    if self.select_crash_column(j, &row_degree, &keep_logical, &mut covered, false)
                    {
                        structural += 1;
                        matched = true;
                        if structural == self.base.len() {
                            break;
                        }
                    } else if self.is_free(j) || !self.at_bound(j) {
                        unmatched.push(j);
                    }
                }
                if structural < self.base.len() && !unmatched.is_empty() {
                    let extra = self
                        .augment_crash_matching(&unmatched, &keep_logical, ctl)
                        .inspect_err(|_| {
                            self.restore_partition(&triangular_base, &triangular_nonbase)
                        })?;
                    matched |= extra != 0;
                }
                if added || matched {
                    let (pre_primal_max, pre_dual_max, pre_y_max, pre_c_max) = if matched {
                        let pre_primal_max = self
                            .x
                            .iter()
                            .enumerate()
                            .map(|(j, &v)| (self.lower[j] - v).max(v - self.upper[j]).max(0.0))
                            .fold(0.0_f64, f64::max);
                        let pre_dual_max = (0..self.x.len())
                            .map(|j| {
                                let price = self.shifted_price(j, self.cost[j], &self.y);
                                self.dual_violation_at(j, price)
                            })
                            .fold(0.0_f64, f64::max);
                        let pre_y_max = self.y.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
                        let pre_c_max = self.cost.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
                        (pre_primal_max, pre_dual_max, pre_y_max, pre_c_max)
                    } else {
                        (0.0, 0.0, 0.0, 0.0)
                    };
                    let matched_base = matched.then(|| self.base.clone());
                    let matched_nonbase = matched.then(|| self.nonbase.clone());
                    let primal_limit = 1.0e4_f64.max(1.0e4 * pre_primal_max);
                    let y_limit = 1.0e4_f64.max(1.0e4 * pre_y_max.max(pre_c_max));
                    let check_conditioning = |me: &mut Self| -> (bool, f64, f64, f64) {
                        let base_z_max = me
                            .base
                            .iter()
                            .map(|&j| me.z[j].abs())
                            .fold(0.0_f64, f64::max);
                        let dual_limit = 1.0e4_f64.max(1.0e4 * pre_dual_max.max(base_z_max));
                        let (post_primal_max, post_dual_max, post_y_max) =
                            me.eval_crash_conditioning();
                        let ok = post_primal_max.is_finite()
                            && post_primal_max <= primal_limit
                            && post_dual_max.is_finite()
                            && post_dual_max <= dual_limit
                            && post_y_max.is_finite()
                            && post_y_max <= y_limit;
                        (ok, post_primal_max, post_dual_max, post_y_max)
                    };
                    self.matrix.rebuild_partition(&self.inverse);
                    let mut bad_matching = false;
                    if let Err(error) = self.refactor(ctl) {
                        if ctl.is_stopped() || !matched {
                            self.restore_partition(&triangular_base, &triangular_nonbase);
                            return Err(error);
                        }
                        bad_matching = true;
                    } else if matched {
                        // Verify the speculative structurally-matched basis is
                        // numerically well-conditioned in BOTH primal (B x_B = -N x_N)
                        // and dual (B^T y = c_B, z_N = c_N - N^T y) solves before
                        // accepting it: an ill-conditioned match (e.g. bdry2 primal
                        // blowup or stat96v2 dual blowup) explodes even when LU avoids
                        // exact zeros.
                        let (ok, post_primal_max, post_dual_max, post_y_max) =
                            check_conditioning(self);
                        if !ok {
                            if std::env::var_os("ZLP_CROSSOVER_PROFILE").is_some() {
                                eprintln!(
                                    "crossover crash: ill-conditioned matching (primal_max={post_primal_max:.3e} vs pre={pre_primal_max:.3e}, dual_max={post_dual_max:.3e} vs pre={pre_dual_max:.3e}, y_max={post_y_max:.3e}); trying IPX-style numerical pruning"
                                );
                            }
                            bad_matching = true;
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
                        && let (Some(mb), Some(mnb)) = (matched_base, matched_nonbase)
                    {
                        for abs_tol in [1e-4, 1e-2] {
                            if ctl.is_stopped() {
                                break;
                            }
                            self.restore_partition(&mb, &mnb);
                            self.matrix.rebuild_partition(&self.inverse);
                            self.factor.set_pivot_thresholds(abs_tol, 0.5);
                            let res = self.refactor(ctl);
                            self.factor.reset_pivot_thresholds();
                            if res.is_ok() {
                                let (ok, post_primal_max, post_dual_max, post_y_max) =
                                    check_conditioning(self);
                                if ok {
                                    if std::env::var_os("ZLP_CROSSOVER_PROFILE").is_some() {
                                        eprintln!(
                                            "crossover crash: numerical pruning accepted (abs_tol={abs_tol:.0e}, primal_max={post_primal_max:.3e}, dual_max={post_dual_max:.3e}, y_max={post_y_max:.3e})"
                                        );
                                    }
                                    bad_matching = false;
                                    break;
                                }
                            }
                        }
                    }
                    if bad_matching {
                        if std::env::var_os("ZLP_CROSSOVER_PROFILE").is_some() {
                            eprintln!("crossover crash: reverting to triangular basis");
                        }
                        self.restore_partition(&triangular_base, &triangular_nonbase);
                        self.matrix.rebuild_partition(&self.inverse);
                        self.refactor(ctl)?;
                    }
                    structural = self.base.iter().filter(|&&j| j < n).count();
                }
                continue;
            }
            if added {
                self.matrix.rebuild_partition(&self.inverse);
                self.refactor(ctl)?;
                structural = self.base.iter().filter(|&&j| j < n).count();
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
                let magnitude = |p: usize| self.direction.array[p].abs();
                let scale = support.iter().fold(1.0_f64, |v, &p| v.max(magnitude(p)));
                let pivot = support
                    .iter()
                    .copied()
                    .filter(|&p| {
                        self.base[p] >= n
                            && self.crash_eligible_in_row(j, self.base[p] - n)
                            && magnitude(p) > PIVOT_ZERO_TOL * scale
                    })
                    .max_by(|&a, &b| magnitude(a).total_cmp(&magnitude(b)).then(a.cmp(&b)));
                if let Some(p) = pivot {
                    self.pivot(p, j, ctl)?;
                    for k in self.matrix.a_start[j]..self.matrix.a_start[j + 1] {
                        covered[self.matrix.a_index[k] as usize] = true;
                    }
                    structural += 1;
                    if self.updates == 0 {
                        structural = self.base.iter().filter(|&&k| k < n).count();
                    }
                }
            }
        }
        Ok(())
    }

    fn dual_violation_at(&self, j: usize, price: f64) -> f64 {
        if !price.is_finite() {
            return f64::INFINITY;
        }
        if self.lower[j] == self.upper[j] {
            0.0
        } else if self.x[j] == self.lower[j] {
            (-price).max(0.0)
        } else if self.x[j] == self.upper[j] {
            price.max(0.0)
        } else {
            price.abs()
        }
    }

    /// Evaluate both primal (`B x_B = -N x_N`) and dual (`B^T y = c_B`,
    /// `z_N = c_N - N^T y`) conditioning of the current basis factor during
    /// crash matching and numerical pruning.
    fn eval_crash_conditioning(&mut self) -> (f64, f64, f64) {
        let mut rhs = vec![0.0; self.base.len()];
        for &j in &self.nonbase {
            self.matrix.axpy_col(j, -self.x[j], &mut rhs);
        }
        copy_solve_rhs(&mut self.direction, &rhs);
        self.factor.ftran(&mut self.direction, 1.0);
        let mut post_primal_max = 0.0_f64;
        for (p, &j) in self.base.iter().enumerate() {
            let v = self.direction.array[p];
            if !v.is_finite() {
                return (f64::INFINITY, f64::INFINITY, f64::INFINITY);
            }
            let viol = (self.lower[j] - v).max(v - self.upper[j]).max(0.0);
            if viol > post_primal_max {
                post_primal_max = viol;
            }
        }

        let c_b: Vec<f64> = self.base.iter().map(|&j| self.cost[j]).collect();
        copy_solve_rhs(&mut self.direction, &c_b);
        self.factor.btran(&mut self.direction, 1.0);
        let mut post_y_max = 0.0_f64;
        for &v in &self.direction.array {
            if !v.is_finite() {
                return (post_primal_max, f64::INFINITY, f64::INFINITY);
            }
            post_y_max = post_y_max.max(v.abs());
        }
        let mut post_dual_max = 0.0_f64;
        for &j in &self.nonbase {
            let price = self.shifted_price(j, self.cost[j], &self.direction.array);
            let viol = self.dual_violation_at(j, price);
            if !viol.is_finite() {
                return (post_primal_max, f64::INFINITY, post_y_max);
            }
            if viol > post_dual_max {
                post_dual_max = viol;
            }
        }
        (post_primal_max, post_dual_max, post_y_max)
    }

    fn shifted_price(&self, j: usize, price: f64, dy: &[f64]) -> f64 {
        if j >= self.matrix.num_col {
            return price - dy[j - self.matrix.num_col];
        }
        super::form::reduced_cost_sum(
            price,
            (self.matrix.a_start[j]..self.matrix.a_start[j + 1])
                .map(|k| (self.matrix.a_value[k], dy[self.matrix.a_index[k] as usize])),
        )
        .value()
    }

    /// Remove all basic prices with one transposed solve when their joint
    /// direction stays on the complementary face. On dependent equalities
    /// individual tableau rows may be large even when their sum cancels.
    fn try_joint_dual_push(&mut self, pending: &[(usize, usize)], tol: f64) -> bool {
        self.direction.clear();
        for &(p, j) in pending {
            if self.base[p] != j || self.z[j] == 0.0 {
                continue;
            }
            self.direction.index[self.direction.count] = p;
            self.direction.count += 1;
            self.direction.array[p] = self.z[j];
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
            let mut updates = Vec::with_capacity(self.row.count);
            for &slot in &self.row.index[..self.row.count] {
                let j = self.nonbase[slot];
                let price = self.shifted_price(j, self.z[j], &self.direction.array);
                let off_face = (price < 0. && self.x[j] != self.upper[j])
                    || (price > 0. && self.x[j] != self.lower[j]);
                if !price.is_finite() || (off_face && price.abs() > tol) {
                    return false;
                }
                updates.push((j, if off_face { 0. } else { price }));
            }
            for &i in &self.direction.index[..self.direction.count] {
                self.y[i] += self.direction.array[i];
            }
            for (j, price) in updates {
                self.z[j] = price;
            }
            for &(_, j) in pending {
                self.z[j] = 0.;
            }
            return true;
        }
        // Compute all candidate prices in original units. In particular a
        // tiny coefficient on a free column cannot be filtered from this test.
        let mut prices = Vec::with_capacity(self.nonbase.len());
        for &j in &self.nonbase {
            let price = self.shifted_price(j, self.z[j], &self.direction.array);
            let off_face = (price < 0. && self.x[j] != self.upper[j])
                || (price > 0. && self.x[j] != self.lower[j]);
            if !price.is_finite() || (off_face && price.abs() > tol) {
                return false;
            }
            prices.push(if off_face { 0. } else { price });
        }
        for &i in &self.direction.index[..self.direction.count] {
            self.y[i] += self.direction.array[i];
        }
        for (&j, price) in self.nonbase.iter().zip(prices) {
            self.z[j] = price;
        }
        for &(_, j) in pending {
            self.z[j] = 0.;
        }
        true
    }

    fn joint_dual_push_batches(
        &mut self,
        pending: &mut Vec<(usize, usize)>,
        tol: f64,
        ctl: &Control<'_>,
        push_ctl: &Control<'_>,
    ) -> Result<(), String> {
        if pending.len() < UPDATE_WINDOW {
            return Ok(());
        }
        check_control(ctl)?;
        if self.try_joint_dual_push(pending, tol) {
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
                .filter(|&(_, j)| self.z[j].abs() <= band_tol)
                .collect();
            if near.len() >= UPDATE_WINDOW
                && near.len() < pending.len()
                && self.try_joint_dual_push(&near, tol)
            {
                pending.retain(|&(_, j)| self.z[j] != 0.0);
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
            if end - start < UPDATE_WINDOW || probes >= MAX_JOINT_PROBES || push_ctl.is_stopped() {
                break;
            }
            check_control(ctl)?;
            probes += 1;
            if !self.try_joint_dual_push(&pending[start..end], tol)
                && end - start >= 2 * UPDATE_WINDOW
            {
                let mid = start + (end - start) / 2;
                queue.push_back((start, mid));
                queue.push_back((mid, end));
            }
        }
        pending.retain(|&(_, j)| self.z[j] != 0.0);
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
        if std::env::var_os("ZLP_CROSSOVER_PROFILE").is_some() {
            eprintln!("crossover dual_push: priced_basics={}", pending.len());
        }
        if pending.is_empty() {
            return check_control(ctl);
        }
        self.joint_dual_push_batches(&mut pending, tol, ctl, push_ctl)?;
        if pending.is_empty() {
            return check_control(ctl);
        }
        pending.sort_unstable_by(|&(_, a), &(_, b)| {
            self.z[b]
                .abs()
                .total_cmp(&self.z[a].abs())
                .then_with(|| self.weight[a].total_cmp(&self.weight[b]))
                .then(a.cmp(&b))
        });
        // Sign restrictions and bound finiteness remain attached to the dropped
        // primal point. Packing both into one byte avoids touching `upper`/`lower`
        // inside the wide inner scan of `dual_push`.
        // Bit 0: x != upper (z >= 0), Bit 1: x != lower (z <= 0),
        // Bit 2: !upper.is_finite(),  Bit 3: !lower.is_finite().
        let signs: Vec<u8> = (0..self.x.len())
            .map(|j| {
                u8::from(self.x[j] != self.upper[j])
                    | (u8::from(self.x[j] != self.lower[j]) << 1)
                    | (u8::from(!self.upper[j].is_finite()) << 2)
                    | (u8::from(!self.lower[j].is_finite()) << 3)
            })
            .collect();
        let mut candidates: Vec<(usize, f64, f64)> = Vec::new();
        let mut pivot_level = 0usize;
        let mut pass = 0usize;
        let mut final_refactored = false;
        loop {
            let pivot_tol = PUSH_PIVOT_LEVELS[pivot_level];
            let count = pending.len();
            let mut deferred = Vec::new();
            for (step_idx, (p, j)) in pending.into_iter().enumerate() {
                if (step_idx & 63) == 0 {
                    check_control(ctl)?;
                    if push_ctl.is_stopped() {
                        if std::env::var_os("ZLP_CROSSOVER_PROFILE").is_some() {
                            eprintln!(
                                "crossover dual_push: budget exhausted; handing off to warm simplex"
                            );
                        }
                        return Ok(());
                    }
                }
                if self.base[p] != j || self.z[j] == 0.0 {
                    continue;
                }
                self.tableau_row(p);
                let row_idx = &self.row.index[..self.row.count];
                let row_arr = &self.row.array;
                let nonbase = &self.nonbase;
                let z = &self.z;
                let desired = z[j];
                let direction = desired.signum();
                let mut limit = desired.abs();
                let mut blocked = false;
                candidates.clear();
                for &slot in row_idx {
                    let a = row_arr[slot];
                    if a == 0.0 {
                        continue;
                    }
                    let k = nonbase[slot];
                    let s = signs[k];
                    let da = direction * a;
                    let eligible = (s & 1 != 0 && da > 0.0) || (s & 2 != 0 && da < 0.0);
                    if !eligible {
                        continue;
                    }
                    // Prefer an exact sign when a stable exchange can
                    // preserve it. A coefficient below the pivot cutoff
                    // cannot enter on this pass; allow its roundoff-sized
                    // price change and project it in the update below.
                    let a_abs = a.abs();
                    let unsupported = (da > 0.0 && s & 4 != 0) || (da < 0.0 && s & 8 != 0);
                    let allowance = if unsupported && a_abs > pivot_tol {
                        0.0
                    } else {
                        tol
                    };
                    let zk = z[k];
                    let relaxed = (zk.abs() + allowance) / a_abs;
                    if relaxed < limit {
                        limit = relaxed;
                        blocked = true;
                    }
                    // Since `limit` only decreases during this pass, any slot
                    // with `|z[k] / a| <= final_limit` satisfies `<= limit` now.
                    if a_abs > pivot_tol {
                        let exact_ratio = (zk / a).abs();
                        if exact_ratio <= limit {
                            candidates.push((k, a_abs, exact_ratio));
                        }
                    }
                }
                let mut blocker = None;
                let mut largest = pivot_tol;
                if blocked {
                    for &(k, a_abs, exact_ratio) in &candidates {
                        if exact_ratio <= limit
                            && (a_abs > largest
                                || (a_abs == largest && blocker.is_some_and(|other| k < other)))
                        {
                            blocker = Some(k);
                            largest = a_abs;
                        }
                    }
                }
                // FT checks its numerical pivot before mutating the factors. Do
                // this while the old partition still names the tableau entries.
                let unstable = match blocker {
                    Some(k) => {
                        self.matrix.collect_col(k, &mut self.raw);
                        self.factor.update(&mut self.raw, p).is_err()
                    }
                    None => blocked,
                };
                if unstable {
                    // A full step would violate a sign restriction. Leave the
                    // multipliers untouched and revisit it after the other pushes.
                    if self.updates != 0 && !self.large_partition() {
                        self.refactor(ctl)?;
                    }
                    deferred.push((p, j));
                    continue;
                }
                let step =
                    blocker.map_or(desired, |k| self.z[k] / self.row.array[self.inverse[k] as usize]);
                if step != 0.0 {
                    for &i in &self.direction.index[..self.direction.count] {
                        self.y[i] += step * self.direction.array[i];
                    }
                    let row_idx = &self.row.index[..self.row.count];
                    let row_arr = &self.row.array;
                    let nonbase = &self.nonbase;
                    let z = &mut self.z;
                    for &slot in row_idx {
                        let k = nonbase[slot];
                        let mut zk = z[k] - step * row_arr[slot];
                        let s = signs[k];
                        if s & 1 != 0 && zk < 0.0 {
                            zk = 0.0;
                        }
                        if s & 2 != 0 && zk > 0.0 {
                            zk = 0.0;
                        }
                        z[k] = zk;
                    }
                    z[j] -= step;
                }
                if let Some(k) = blocker {
                    self.z[k] = 0.0;
                    self.finish_exchange(p, self.inverse[k] as usize, ctl)?;
                } else {
                    self.z[j] = 0.0;
                    self.refactor_if_due(ctl)?;
                }
            }
            if deferred.is_empty() {
                break;
            }
            pass += 1;
            if pivot_level == 0 {
                if self.large_partition() && self.updates != 0 && !push_ctl.is_stopped() {
                    self.refactor(ctl)?;
                }
                pivot_level = 1;
                pass = 0;
            } else if Self::stalled_push_pass(deferred.len(), count, pivot_tol, pass) {
                if pivot_level + 1 < PUSH_PIVOT_LEVELS.len() {
                    if self.updates != 0 && !push_ctl.is_stopped() {
                        self.refactor(ctl)?;
                    }
                    pivot_level += 1;
                    pass = 0;
                } else if self.updates != 0 && !final_refactored && !push_ctl.is_stopped() {
                    final_refactored = true;
                    self.refactor(ctl)?;
                    pass = 0;
                } else {
                    break;
                }
            }
            pending = deferred;
        }
        Ok(())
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
        let bounds = self.direction.index[..self.direction.count]
            .iter()
            .filter_map(|&p| {
                let j = self.base[p];
                let rate = -direction * self.direction.array[p];
                if rate == 0.0 {
                    return None;
                }
                let target = if rate > 0.0 {
                    self.upper[j]
                } else {
                    self.lower[j]
                };
                if !target.is_finite() {
                    return None;
                }
                let step = (target - self.x[j]) / rate;
                Some((p, target, step, rate.abs()))
            });
        let limit = bounds.clone().fold(max_step, |limit, (_, _, step, rate)| {
            limit.min((step + tol / rate).max(0.0))
        });
        // A full push that only meets another bound at its endpoint needs no
        // exchange.
        if limit == max_step && max_step.is_finite() {
            return Ok(None);
        }
        let blocker = bounds
            .filter(|&(_, _, step, rate)| step <= limit && rate > pivot_tol)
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
    ) -> Result<bool, String> {
        let leaving = self.base[p];
        let col_pivot = self.direction.array[p];
        let step = (self.x[leaving] - bound) / col_pivot;
        let actual_delta = direction * (direction * step).max(0.0);
        if !actual_delta.is_finite() || !(self.x[j] + actual_delta).is_finite() {
            return Ok(false);
        }
        // A tableau pivot can pass Harris while its new U diagonal is
        // singular. Retry the old basis before changing either point.
        let stable = col_pivot.abs() > PIVOT_ZERO_TOL || {
            self.raw.set_unit(p);
            self.factor.btran(&mut self.raw, self.btran_density);
            let row_pivot = -self.shifted_price(j, 0., &self.raw.array);
            consistent_pivot(col_pivot, row_pivot)
        };
        self.matrix.collect_col(j, &mut self.raw);
        if !stable || self.factor.update(&mut self.raw, p).is_err() {
            return Ok(false);
        }
        // A previous relaxed Harris step can leave a basic just
        // outside its bound. Exchange it without stepping backwards.
        self.move_primal(j, actual_delta);
        self.x[leaving] = bound;
        self.finish_exchange(p, self.inverse[j] as usize, ctl)?;
        Ok(true)
    }

    fn try_primal_push_direction(
        &mut self,
        j: usize,
        direction: f64,
        target: f64,
        tol: f64,
        pivot_tol: f64,
        ctl: &Control<'_>,
    ) -> Result<bool, String> {
        let max_step = if target.is_finite() {
            (target - self.x[j]).abs()
        } else {
            f64::INFINITY
        };
        match self.primal_blocker(direction, max_step, tol, pivot_tol, false) {
            Ok(Some((p, bound))) => {
                if self.try_commit_primal_pivot(j, p, bound, direction, ctl)? {
                    return Ok(true);
                }
                // On a fresh or large basis, if the strongest Harris blocker
                // fails pivot consistency or FT update, try other Harris-admissible
                // blockers before giving up on this direction.
                if self.updates == 0 || self.large_partition() {
                    let mut limit = max_step;
                    for &q in &self.direction.index[..self.direction.count] {
                        let var = self.base[q];
                        let rate = -direction * self.direction.array[q];
                        if rate == 0.0 {
                            continue;
                        }
                        let q_bound = if rate > 0.0 {
                            self.upper[var]
                        } else {
                            self.lower[var]
                        };
                        if !q_bound.is_finite() {
                            continue;
                        }
                        let step = (q_bound - self.x[var]) / rate;
                        limit = limit.min((step + tol / rate.abs()).max(0.0));
                    }
                    let mut alts: Vec<_> = self.direction.index[..self.direction.count]
                        .iter()
                        .filter_map(|&q| {
                            if q == p {
                                return None;
                            }
                            let var = self.base[q];
                            let rate = -direction * self.direction.array[q];
                            if rate.abs() <= pivot_tol {
                                return None;
                            }
                            let q_bound = if rate > 0.0 {
                                self.upper[var]
                            } else {
                                self.lower[var]
                            };
                            if !q_bound.is_finite() {
                                return None;
                            }
                            let step = (q_bound - self.x[var]) / rate;
                            (step <= limit).then_some((q, q_bound, rate.abs()))
                        })
                        .collect();
                    alts.sort_unstable_by(|a, b| {
                        b.2.total_cmp(&a.2)
                            .then_with(|| self.base[a.0].cmp(&self.base[b.0]))
                    });
                    for (q, q_bound, _) in alts.into_iter().take(8) {
                        check_control(ctl)?;
                        if self.try_commit_primal_pivot(j, q, q_bound, direction, ctl)? {
                            return Ok(true);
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

    // A basic with a surviving multiplier must keep its current value. Its
    // zero-length exchange is legal only if it can leave on a true bound.
    fn try_primal_push(
        &mut self,
        j: usize,
        tol: f64,
        lock_priced_basics: bool,
        pivot_tol: f64,
        ctl: &Control<'_>,
    ) -> Result<PrimalPushStatus, String> {
        let mut retries = 0usize;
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
            let direction = delta.signum();
            let max_step = delta.abs();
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
            if let Some(p) = priced {
                let leaving = self.base[p];
                let leaving_at_bound = self.x[leaving] == self.lower[leaving]
                    || self.x[leaving] == self.upper[leaving];
                if self.direction.array[p].abs() > pivot_tol
                    && leaving_at_bound
                    && self.try_commit_primal_pivot(j, p, self.x[leaving], direction, ctl)?
                {
                    return Ok(PrimalPushStatus::Pushed);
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
            if self.try_primal_push_direction(j, direction, target, tol, pivot_tol, ctl)? {
                return Ok(PrimalPushStatus::Pushed);
            }
            // On retry passes (after the primary nearest-bound direction failed
            // at PIVOT_ZERO_TOL), try the opposite feasible direction using the
            // same FTRAN column so large interior or free nonbasics enter the
            // basis instead of being snapped.
            if pivot_tol < PIVOT_ZERO_TOL {
                let opp_direction = -direction;
                let opp_target = if opp_direction > 0.0 {
                    self.upper[j]
                } else {
                    self.lower[j]
                };
                let opp_max_step = if opp_target.is_finite() {
                    (opp_target - self.x[j]).abs()
                } else {
                    f64::INFINITY
                };
                let opp_blocks_priced = lock_priced_basics
                    && self.direction.index[..self.direction.count].iter().any(|&p| {
                        let a = self.direction.array[p].abs();
                        self.z[self.base[p]] != 0.
                            && a != 0.
                            && (!opp_max_step.is_finite() || a * opp_max_step > tol)
                    });
                if !opp_blocks_priced
                    && self.try_primal_push_direction(
                        j,
                        opp_direction,
                        opp_target,
                        tol,
                        pivot_tol,
                        ctl,
                    )?
                {
                    return Ok(PrimalPushStatus::Pushed);
                }
            }
            if self.updates != 0 && !self.large_partition() {
                self.refactor(ctl)?;
                continue;
            }
            return Ok(PrimalPushStatus::BlockedSmallPivot);
        }
    }

    // Endpoint moves can cancel in the same row. Try them together before a
    // serial ratio test pivots on that row. Commit only if the entire segment
    // is feasible; convexity makes checking its endpoint sufficient.
    fn try_joint_primal_push(&mut self, variables: &[usize], tol: f64) -> bool {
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
        for &p in support {
            let j = self.base[p];
            let x = self.x[j] + self.direction.array[p];
            if !x.is_finite()
                || self.lower[j] - x > tol
                || x - self.upper[j] > tol
                || (self.z[j] != 0. && x != self.x[j])
            {
                return false;
            }
        }
        for &p in support {
            self.x[self.base[p]] += self.direction.array[p];
        }
        for &j in variables {
            self.x[j] = self.nearest_bound(j);
        }
        true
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
        if std::env::var_os("ZLP_CROSSOVER_PROFILE").is_some() {
            eprintln!(
                "crossover primal_push: interior_nonbasics={}",
                pending.len()
            );
        }
        // The primal phase uses only CSC. Updating the row partition at each
        // exchange repeatedly searches long linking rows for the old slot.
        // Rebuild once on demand if cleanup subsequently needs a tableau row.
        if pending.len() >= UPDATE_WINDOW {
            check_control(ctl)?;
            if self.try_joint_primal_push(&pending, tol) {
                return Ok(0);
            }
            // Very small endpoint moves are common after complementary
            // dropping. Price their combined displacement in progressive bands,
            // then bisect remaining blocks with bounded BFS FTRAN probes before
            // entering serial basis exchanges.
            let mut shrank = false;
            for band_tol in std::iter::once(tol).chain(JOINT_MAGNITUDE_BANDS) {
                if pending.len() < UPDATE_WINDOW || push_ctl.is_stopped() {
                    break;
                }
                check_control(ctl)?;
                let near: Vec<_> = pending
                    .iter()
                    .copied()
                    .filter(|&j| (self.x[j] - self.nearest_bound(j)).abs() <= band_tol)
                    .collect();
                if near.len() >= UPDATE_WINDOW
                    && near.len() < pending.len()
                    && self.try_joint_primal_push(&near, tol)
                {
                    pending.retain(|&j| !self.at_bound(j));
                    shrank = true;
                }
            }
            if pending.len() >= UPDATE_WINDOW && !push_ctl.is_stopped() {
                // Group smallest-displacement nonbasics together before bisection
                // so blocks of near-bound variables can be jointly pushed in a single FTRAN.
                pending.sort_unstable_by(|&a, &b| {
                    (self.x[a] - self.nearest_bound(a))
                        .abs()
                        .total_cmp(&(self.x[b] - self.nearest_bound(b)).abs())
                        .then(a.cmp(&b))
                });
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
                    if end - start < UPDATE_WINDOW
                        || probes >= MAX_JOINT_PROBES
                        || push_ctl.is_stopped()
                    {
                        break;
                    }
                    check_control(ctl)?;
                    probes += 1;
                    if !self.try_joint_primal_push(&pending[start..end], tol)
                        && end - start >= 2 * UPDATE_WINDOW
                    {
                        let mid = start + (end - start) / 2;
                        queue.push_back((start, mid));
                        queue.push_back((mid, end));
                    }
                }
                pending.retain(|&j| !self.at_bound(j));
            }
            if pending.is_empty() {
                return Ok(0);
            }
            self.partition_dirty = true;
        }
        pending.sort_unstable_by(|&a, &b| {
            (self.x[b] - self.nearest_bound(b))
                .abs()
                .total_cmp(&(self.x[a] - self.nearest_bound(a)).abs())
                .then_with(|| self.weight[b].total_cmp(&self.weight[a]))
                .then(a.cmp(&b))
        });
        let mut pivot_level = 0usize;
        let mut pass = 0usize;
        let mut final_refactored = false;
        loop {
            let pivot_tol = PUSH_PIVOT_LEVELS[pivot_level];
            let updates_before = self.updates;
            let lu_before = self.lu_builds;
            let mut deferred = Vec::new();
            let mut locked_deferred = Vec::new();
            let count = pending.len();
            for (step_idx, j) in pending.into_iter().enumerate() {
                if (step_idx & 63) == 0 {
                    check_control(ctl)?;
                    if push_ctl.is_stopped() {
                        if std::env::var_os("ZLP_CROSSOVER_PROFILE").is_some() {
                            eprintln!(
                                "crossover primal_push: budget exhausted; snapping remaining nonbasics"
                            );
                        }
                        return Ok(self.snap_nonbasics());
                    }
                }
                match self.try_primal_push(j, tol, lock_priced_basics, pivot_tol, ctl)? {
                    PrimalPushStatus::Pushed => {}
                    PrimalPushStatus::BlockedSmallPivot => deferred.push(j),
                    PrimalPushStatus::BlockedLockedBasic => locked_deferred.push(j),
                }
            }
            let basis_changed = self.updates != updates_before || self.lu_builds != lu_before;
            if basis_changed {
                deferred.extend(locked_deferred);
            }
            if deferred.is_empty() {
                break;
            }
            // Each successful push removes its variable from the queue.
            // Refresh accumulated FT updates and progressively relax the pivot
            // threshold (1e-5 -> 1e-8 -> 1e-10) before giving up and snapping.
            pass += 1;
            if pivot_level == 0 {
                if self.large_partition() && self.updates != 0 && !push_ctl.is_stopped() {
                    self.refactor(ctl)?;
                }
                pivot_level = 1;
                pass = 0;
            } else if Self::stalled_push_pass(deferred.len(), count, pivot_tol, pass) {
                if pivot_level + 1 < PUSH_PIVOT_LEVELS.len() {
                    if self.updates != 0 && !push_ctl.is_stopped() {
                        self.refactor(ctl)?;
                    }
                    pivot_level += 1;
                    pass = 0;
                } else if self.updates != 0 && !final_refactored && !push_ctl.is_stopped() {
                    final_refactored = true;
                    self.refactor(ctl)?;
                    pass = 0;
                } else {
                    break;
                }
            }
            pending = deferred;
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
        let mut rhs = vec![0.0; self.base.len()];
        for &j in &self.nonbase {
            self.matrix.axpy_col(j, -self.x[j], &mut rhs);
        }
        copy_solve_rhs(&mut self.direction, &rhs);
        self.factor.ftran(&mut self.direction, 1.0);
        for (p, &j) in self.base.iter().enumerate() {
            self.x[j] = self.direction.array[p];
        }
    }

    fn recompute_dual(&mut self) {
        #[cfg(test)]
        {
            self.full_dual_solves += 1;
        }
        let rhs: Vec<_> = self.base.iter().map(|&j| self.cost[j]).collect();
        copy_solve_rhs(&mut self.direction, &rhs);
        self.factor.btran(&mut self.direction, 1.0);
        self.y.copy_from_slice(&self.direction.array);
        for j in 0..self.z.len() {
            self.z[j] = self.shifted_price(j, self.cost[j], &self.y);
        }
    }

    fn vertex_residuals(&self, tol: &Tolerances) -> VertexResiduals {
        let mut result = VertexResiduals::default();
        let mut equality = vec![0.0; self.base.len()];
        for j in 0..self.x.len() {
            if !self.x[j].is_finite() || !self.z[j].is_finite() {
                result.primal_max = f64::INFINITY;
                result.dual_max = f64::INFINITY;
                continue;
            }
            self.matrix.axpy_col(j, self.x[j], &mut equality);
            let primal = (self.lower[j] - self.x[j]).max(self.x[j] - self.upper[j]);
            let basic = self.inverse[j] < 0;
            let dual = if basic {
                self.z[j].abs()
            } else if self.lower[j] == self.upper[j] {
                0.0
            } else if self.x[j] == self.lower[j] {
                -self.z[j]
            } else if self.x[j] == self.upper[j] {
                self.z[j]
            } else {
                self.z[j].abs()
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

    // Validate both solves before moving either point. BTRAN occupies the
    // FT scratch vector until pivot() collects the entering column there.
    fn finish_cleanup_pivot(
        &mut self,
        p: usize,
        j: usize,
        bound: f64,
        ctl: &Control<'_>,
    ) -> Result<CleanupStep, String> {
        let row_pivot = self.row.array[self.inverse[j] as usize];
        let col_pivot = self.direction.array[p];
        let leaving = self.base[p];
        let delta = (self.x[leaving] - bound) / col_pivot;
        let step = self.z[j] / row_pivot;
        for &r in &self.raw.index[..self.raw.count] {
            self.y[r] += step * self.raw.array[r];
        }
        for &slot in &self.row.index[..self.row.count] {
            self.z[self.nonbase[slot]] -= step * self.row.array[slot];
        }
        self.z[leaving] = -step;
        self.z[j] = 0.0;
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

    fn cleanup_leaving(&self, tol: &Tolerances) -> Option<usize> {
        (0..self.base.len())
            .filter(|&p| {
                let j = self.base[p];
                self.x[j] < self.lower[j] - tol.primal_tol
                    || self.x[j] > self.upper[j] + tol.primal_tol
            })
            .min_by_key(|&p| self.base[p])
    }

    fn cleanup_entering(&self, pricing_tol: f64) -> Option<usize> {
        self.nonbase
            .iter()
            .copied()
            .filter(|&j| {
                (self.x[j] < self.upper[j] && self.z[j] < -pricing_tol)
                    || (self.x[j] > self.lower[j] && self.z[j] > pricing_tol)
            })
            .min()
    }

    fn cleanup_pivot_is_stable(&self, p: usize, j: usize, pivot_tol: f64) -> bool {
        let row = self.row.array[self.inverse[j] as usize];
        let col = self.direction.array[p];
        row.abs().min(col.abs()) > pivot_tol && consistent_pivot(col, row)
    }

    // With an infeasible true dual, use a zero auxiliary objective. Every
    // eligible column then ties in the dual ratio test. Keep the true
    // reduced costs up to date so primal cleanup can resume at feasibility.
    fn dual_cleanup_step(
        &mut self,
        p: usize,
        restoration: bool,
        harris_tol: f64,
        pivot_tol: f64,
        ctl: &Control<'_>,
    ) -> Result<CleanupStep, String> {
        let leaving = self.base[p];
        let (bound, sign) = if self.x[leaving] < self.lower[leaving] {
            (self.lower[leaving], 1.0)
        } else {
            (self.upper[leaving], -1.0)
        };
        self.tableau_row(p);
        let candidates = self.row.index[..self.row.count].iter().filter_map(|&slot| {
            let j = self.nonbase[slot];
            let a = self.row.array[slot];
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
            .fold(f64::INFINITY, |limit, (_, ratio, a)| {
                limit.min(ratio + harris_tol / a)
            });
        let mut admissible: Vec<_> = candidates
            .filter(|&(_, ratio, a)| a > pivot_tol && ratio <= limit)
            .collect();
        // Try the strongest first. If fresh forward and backward solves
        // disagree, another Harris-admissible column may still be stable.
        admissible
            .sort_unstable_by(|left, right| right.2.total_cmp(&left.2).then(left.0.cmp(&right.0)));
        std::mem::swap(&mut self.raw, &mut self.direction);
        for (j, _, _) in admissible {
            check_control(ctl)?;
            self.column(j);
            if self.cleanup_pivot_is_stable(p, j, pivot_tol) {
                return self.finish_cleanup_pivot(p, j, bound, ctl);
            }
            if self.updates != 0 {
                break;
            }
        }
        Ok(CleanupStep::Blocked(
            "Dual crossover cleanup has no stable blocker",
        ))
    }

    fn primal_cleanup_step(
        &mut self,
        j: usize,
        tol: &Tolerances,
        pivot_tol: f64,
        bland: bool,
        ctl: &Control<'_>,
    ) -> Result<CleanupStep, String> {
        let direction = -self.z[j].signum();
        let target = if direction > 0.0 {
            self.upper[j]
        } else {
            self.lower[j]
        };
        let max_step = (target - self.x[j]).abs();
        self.column(j);
        let blocker = match self.primal_blocker(
            direction,
            max_step,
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
            return self.finish_cleanup_pivot(p, j, bound, ctl);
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
        if v.dual_count.saturating_mul(4) < v.primal_count {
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
                    .any(|&j| self.lower[j] != self.upper[j] && self.z[j].abs() <= tol.dual_tol)
        };
        if primal_first {
            CleanupMethod::Primal
        } else {
            CleanupMethod::Dual
        }
    }

    fn handoff_preference(&self, tol: &Tolerances, v: &VertexResiduals) -> CleanupMethod {
        let preferred = self.preferred_cleanup(tol, v);
        if std::env::var_os("ZLP_CROSSOVER_PROFILE").is_some() {
            let method = if preferred == CleanupMethod::Primal {
                "primal"
            } else {
                "dual"
            };
            let structurals = self
                .base
                .iter()
                .filter(|&&j| j < self.matrix.num_col)
                .count();
            eprintln!(
                "crossover vertex: structural_basics={structurals}/{}, primal_infeas={}, dual_infeas={}, original_primal_max={:.3e}, original_dual_max={:.3e}, preferred_cleanup={method}",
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
        let mut refresh = true;
        let mut pricing_tol = tol.dual_tol;
        let mut pivot_level = 0;
        let mut degenerate_steps = 0;
        let mut bland = false;
        for step_count in 1..=QUICK_CLEANUP_LIMIT {
            check_control(ctl)?;
            if refresh && step_count > 1 {
                self.refresh_vertex();
            }
            let leaving = self.cleanup_leaving(tol);
            let mut entering = self.cleanup_entering(pricing_tol);
            // At an otherwise optimal vertex, reprice an unsupported sign
            // before attempting roundoff repair. Use the tighter pricing
            // through the ensuing pivots, whose effects can reach other columns.
            if refresh
                && leaving.is_none()
                && entering.is_none()
                && pricing_tol > SUPPORT_PRICING_TOL
                && self.nonbase.iter().any(|&j| {
                    (!self.upper[j].is_finite() && self.z[j] < -SUPPORT_PRICING_TOL)
                        || (!self.lower[j].is_finite() && self.z[j] > SUPPORT_PRICING_TOL)
                })
            {
                pricing_tol = SUPPORT_PRICING_TOL;
                entering = self.cleanup_entering(pricing_tol);
            }
            let pivot_tol = CLEANUP_PIVOT_LEVELS[pivot_level];
            let step = if let Some(p) = leaving {
                degenerate_steps = 0;
                self.dual_cleanup_step(p, entering.is_some(), tol.dual_tol * 0.1, pivot_tol, ctl)?
            } else if let Some(j) = entering {
                let previous = self.x[j];
                let step = self.primal_cleanup_step(j, tol, pivot_tol, bland, ctl)?;
                if matches!(step, CleanupStep::Advanced { .. }) {
                    if (self.x[j] - previous).abs() <= tol.primal_tol {
                        degenerate_steps += 1;
                    } else {
                        degenerate_steps = 0;
                    }
                    // Reprice on a fresh LU before continuing a long string
                    // of zero-length primal pivots. Keep Bland pricing on
                    // the recovered basis to break degenerate Harris ties.
                    if degenerate_steps >= UPDATE_WINDOW && !bland {
                        self.refactor(ctl)?;
                        refresh = true;
                        bland = true;
                        continue;
                    }
                }
                step
            } else if refresh {
                let v = self.vertex_residuals(tol);
                if v.primal_max > tol.primal_tol || v.dual_max > tol.dual_tol {
                    return Ok(QuickCleanup::Handoff(step_count));
                }
                return Ok(QuickCleanup::Candidate(step_count));
            } else {
                if self.updates != 0 {
                    self.refactor(ctl)?;
                }
                refresh = true;
                continue;
            };
            match step {
                CleanupStep::Advanced { refactored } => refresh = refactored,
                CleanupStep::Blocked(_) => {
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
        Ok(QuickCleanup::Handoff(QUICK_CLEANUP_LIMIT))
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
        if closed > 0 && std::env::var_os("ZLP_CROSSOVER_PROFILE").is_some() {
            eprintln!("crossover paired endpoints={closed}, restricted solution={solved_face}");
        }
        let crash_ctl = Self::crash_control(ctl);
        let (quick, preferred) = state.crash_and_push(lp, tol, ctl, &crash_ctl)?;
        Ok((state, quick, preferred))
    }

    fn crash_control<'a>(ctl: &Control<'a>) -> Control<'a> {
        let now = Instant::now();
        let allowance = ctl.deadline.map_or(CRASH_TIME_LIMIT, |end| {
            (end.saturating_duration_since(now) / 3).min(CRASH_TIME_LIMIT)
        });
        Control {
            deadline: Some(now + allowance),
            ..*ctl
        }
    }

    fn push_control<'a>(ctl: &Control<'a>) -> Control<'a> {
        let now = Instant::now();
        let allowance = ctl.deadline.map_or(PUSH_TIME_LIMIT, |end| {
            (end.saturating_duration_since(now) / 2).min(PUSH_TIME_LIMIT)
        });
        Control {
            deadline: Some(now + allowance),
            ..*ctl
        }
    }

    // Check whether crash already found an optimal partition. On a
    // degenerate face the interior seed can disagree with this vertex at
    // thousands of coordinates. Two basis solves can avoid those pushes.
    fn try_crash_vertex(&mut self, lp: &LpModel, tol: &Tolerances) -> bool {
        let m = self.base.len();
        let costs: Vec<_> = self.base.iter().map(|&j| self.cost[j]).collect();
        copy_solve_rhs(&mut self.direction, &costs);
        self.factor.btran(&mut self.direction, self.btran_density);
        let y = self.direction.array.clone();
        let mut x = vec![0.; self.x.len()];
        let mut rhs = vec![0.; m];
        let mut z = vec![0.; self.z.len()];
        for &j in &self.nonbase {
            let price = self.shifted_price(j, self.cost[j], &y);
            z[j] = price;
            x[j] = if price > tol.dual_tol {
                self.lower[j]
            } else if price < -tol.dual_tol {
                self.upper[j]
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
        copy_solve_rhs(&mut self.direction, &rhs);
        self.factor.ftran(&mut self.direction, self.ftran_density);
        for (p, &j) in self.base.iter().enumerate() {
            x[j] = self.direction.array[p];
            if !x[j].is_finite()
                || self.lower[j] - x[j] > tol.primal_tol
                || x[j] - self.upper[j] > tol.primal_tol
            {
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
        self.x = x;
        self.y = y;
        self.z = z;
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
            if std::env::var_os("ZLP_CROSSOVER_PROFILE").is_some() {
                eprintln!("crossover crash budget exhausted; rebuilding before pushes");
            }
            // Matching updates the column IDs before it rebuilds the row
            // partition. An interrupt can occur between those two operations.
            self.matrix.rebuild_partition(&self.inverse);
            self.refactor(ctl)?;
        }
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
        let dual_ctl = Self::push_control(ctl);
        self.profile_phase("dual_push", |s| {
            s.dual_push_with_budget(tol.dual_tol, ctl, &dual_ctl)
        })?;
        let primal_ctl = Self::push_control(ctl);
        let snapped = self.profile_phase("primal_push", |s| {
            s.primal_push_with_budget(tol.primal_tol, ctl, &primal_ctl)
        })?;
        let dual_stalled = self.base.iter().any(|&j| self.z[j] != 0.);
        if std::env::var_os("ZLP_CROSSOVER_PROFILE").is_some() {
            eprintln!(
                "crossover post_push: snapped_nonbasics={snapped}, priced_basics_remain={dual_stalled}"
            );
        }
        self.profile_phase("prepare_vertex", |s| s.prepare_vertex(ctl))?;
        let mut v = self.vertex_residuals(tol);
        let quick = if self.base.len() >= LARGE_BASIS_ROWS {
            if v.primal_max <= tol.primal_tol && v.dual_max <= tol.dual_tol {
                QuickCleanup::Candidate(0)
            } else {
                QuickCleanup::Handoff(0)
            }
        } else if snapped == 0
            && !dual_stalled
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
        }
        let preferred = self.handoff_preference(tol, &v);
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

fn valid_crossover_input(lp: &LpModel, seed: &CrossoverSeed) -> bool {
    let (m, n) = (lp.num_row, lp.num_col);
    let Some(total) = n.checked_add(m) else {
        return false;
    };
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
        || lp.a_start.windows(2).any(|w| w[0] > w[1])
        || lp.a_index.iter().any(|&r| r >= m)
    {
        return false;
    }
    lp.obj_offset.is_finite()
        && !lp
            .a_value
            .iter()
            .chain(&lp.col_cost)
            .chain(&seed.primal)
            .chain(&seed.row_dual)
            .chain(&seed.reduced_cost)
            .any(|v| !v.is_finite())
        && !seed.col_weight.iter().any(|v| v.is_nan() || *v < 0.0)
}

fn build_scaled_crossover_input(
    lp: &LpModel,
    seed: &CrossoverSeed,
) -> Option<(Scaling, LpModel, CrossoverSeed)> {
    if !valid_crossover_input(lp, seed) {
        return None;
    }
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
    let total = n + m;
    let mut primal = Vec::with_capacity(total);
    let mut reduced_cost = Vec::with_capacity(total);
    let mut col_weight = Vec::with_capacity(total);
    for j in 0..n {
        let cs = scaling.col_scale[j];
        primal.push(seed.primal[j] / cs);
        reduced_cost.push(seed.reduced_cost[j] * cs);
        let w = seed.col_weight[j];
        col_weight.push(if w.is_finite() {
            (w / cs).min(f64::MAX)
        } else {
            w
        });
    }
    for r in 0..m {
        let rs = scaling.row_scale[r];
        primal.push(seed.primal[n + r] * rs);
        reduced_cost.push(seed.reduced_cost[n + r] / rs);
        let w = seed.col_weight[n + r];
        col_weight.push(if w.is_finite() {
            (w * rs).min(f64::MAX)
        } else {
            w
        });
    }
    let row_dual: Vec<f64> = (0..m)
        .map(|r| seed.row_dual[r] / scaling.row_scale[r])
        .collect();
    let scaled_seed = CrossoverSeed {
        primal,
        row_dual,
        reduced_cost,
        col_weight,
    };
    if !valid_crossover_input(&scaled_lp, &scaled_seed)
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
    let scaled_attempt = if enable_scaling {
        build_scaled_crossover_input(lp, seed)
    } else {
        None
    };
    let (mut state, quick, preferred, active_scaling) =
        if let Some((scaling, scaled_lp, scaled_seed)) = scaled_attempt {
            if std::env::var_os("ZLP_CROSSOVER_PROFILE").is_some() {
                let (rmin, rmax) = scaling
                    .row_scale
                    .iter()
                    .fold((f64::INFINITY, 0.0_f64), |(lo, hi), &v| {
                        (lo.min(v), hi.max(v))
                    });
                let (cmin, cmax) = scaling
                    .col_scale
                    .iter()
                    .fold((f64::INFINITY, 0.0_f64), |(lo, hi), &v| {
                        (lo.min(v), hi.max(v))
                    });
                eprintln!(
                    "crossover scaling: active (row_scale=[{rmin:.3e}..{rmax:.3e}], col_scale=[{cmin:.3e}..{cmax:.3e}])"
                );
            }
            match Crossover::recover_vertex(&scaled_lp, &scaled_seed, &strict_tol, ctl) {
                Ok((state, quick, preferred)) => (state, quick, preferred, Some(scaling)),
                Err(error) if ctl.is_stopped() => return Err(error),
                Err(error) => {
                    if std::env::var_os("ZLP_CROSSOVER_PROFILE").is_some() {
                        eprintln!(
                            "crossover scaling: scaled vertex recovery failed ({error}); falling back to unscaled crossover"
                        );
                    }
                    drop(scaled_lp);
                    drop(scaled_seed);
                    let (state, quick, preferred) =
                        Crossover::recover_vertex(lp, seed, &strict_tol, ctl)?;
                    (state, quick, preferred, None)
                }
            }
        } else {
            let (state, quick, preferred) = Crossover::recover_vertex(lp, seed, &strict_tol, ctl)?;
            (state, quick, preferred, None)
        };
    let budget = state.x.len().saturating_mul(100).clamp(1000, 100_000);
    let handoff_candidate = matches!(quick, QuickCleanup::Handoff(_)) && {
        let v = state.vertex_residuals(caller_tol);
        v.primal_max <= caller_tol.primal_tol && v.dual_max <= caller_tol.dual_tol.max(1e-6)
    };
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
    let mut verified_fallback = None;
    let spent = match quick {
        QuickCleanup::Candidate(steps) => {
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
            steps
        }
        QuickCleanup::Handoff(steps) => {
            if handoff_candidate {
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
            steps
        }
    };
    if let Some(fallback) = verified_fallback {
        // The recovered vertex already passes OriginalKkt at caller tolerances.
        // Run a brief bounded polish toward strict CERTIFICATE_TOL; if cleanup
        // stalls or exhausts its polish slice, return the verified vertex.
        let now = Instant::now();
        let polish_deadline = ctl
            .deadline
            .map_or(now + POLISH_TIME_LIMIT, |end| {
                end.min(now + POLISH_TIME_LIMIT)
            });
        let polish_ctl = Control {
            deadline: Some(polish_deadline),
            ..*ctl
        };
        let polish_budget = (budget - spent).min(POLISH_ITER_LIMIT);
        let mut opts = handoff_options(polish_budget, &strict_tol, &polish_ctl);
        opts.max_iter = polish_budget;
        let start = Instant::now();
        opts.deadline = polish_ctl
            .deadline
            .map(|end| start + end.saturating_duration_since(start) / 2);
        return match warm_cleanup_with_cert_tol(
            certificate_model,
            basis,
            preferred,
            opts,
            &strict_tol,
            &strict_tol,
            &polish_ctl,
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
        budget - spent,
        &strict_tol,
        caller_tol,
        ctl,
    )
}

fn handoff_options(
    untimed_limit: usize,
    tol: &Tolerances,
    ctl: &Control<'_>,
) -> DualSimplexOptions {
    DualSimplexOptions {
        max_iter: if ctl.deadline.is_some() {
            usize::MAX
        } else {
            untimed_limit
        },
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
    untimed_limit: usize,
    tol: &Tolerances,
    ctl: &Control<'_>,
) -> Result<BasicSolution, String> {
    simplex_handoff_with_cert_tol(lp, basis, preferred, untimed_limit, tol, tol, ctl)
}

fn simplex_handoff_with_cert_tol(
    lp: &LpModel,
    basis: BasisSnapshot,
    preferred: CleanupMethod,
    untimed_limit: usize,
    strict_tol: &Tolerances,
    cert_tol: &Tolerances,
    ctl: &Control<'_>,
) -> Result<BasicSolution, String> {
    let mut opts = handoff_options(untimed_limit, cert_tol, ctl);
    // A warm Phase 1 can consume the entire deadline without exporting a
    // plateau basis. Reserve half the shared time for the opposite method.
    let start = Instant::now();
    opts.deadline = ctl
        .deadline
        .map(|end| start + end.saturating_duration_since(start) / 2);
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
    let profile = std::env::var_os("ZLP_CROSSOVER_PROFILE").is_some();
    let mut repriced_support = false;
    let mut dual_retries_after_primal = 0usize;
    let mut dual_limit = opts.max_iter;
    let mut primal_limit = dual_limit;
    // A plateau retry may move a violation along a chain at unchanged
    // objective. Keep following new basic variables, but yield to primal
    // when another plateau just recycles previously visited columns.
    let mut visited_basics = Vec::new();
    while let Some((method, scaled)) = attempts.pop_front() {
        check_control(ctl)?;
        if method != methods[0] || attempts.is_empty() {
            opts.deadline = ctl.deadline;
        }
        opts.method = method;
        opts.enable_scaling = scaled;
        let primal = method == SimplexMethod::Primal;
        opts.max_iter = if primal { primal_limit } else { dual_limit };
        let start = Instant::now();
        let (result, dual) = if primal {
            solve_primal_from_basis(lp, &mut basis, &opts, ctl.cancel)
        } else {
            solve_dual_from_basis(lp, &mut basis, &opts, ctl.cancel)
        };
        if profile {
            let name = if primal { "primal" } else { "dual" };
            let p = &result.profile;
            let counts = p.warm_infeasibilities.map_or_else(
                || "unavailable".into(),
                |(primal, dual)| format!("{primal}/{dual}"),
            );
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
                start.elapsed().as_secs_f64()
            );
        }
        check_control(ctl)?;
        #[cfg(test)]
        tests::HANDOFF_ATTEMPTS.with_borrow_mut(|attempts| {
            attempts.push((opts.method, result.status, result.iterations));
        });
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
        if scaled && result.status == LpStatus::NumericalError {
            let retry_unscaled = if primal {
                result.primal_residual <= opts.primal_tol
                    && result.dual_residual.is_finite()
                    && result.dual_residual > opts.dual_tol
            } else {
                result.profile.basis_pivots > 0
                    && result
                        .profile
                        .warm_infeasibilities
                        .is_some_and(|(p, d)| p > d && d > 0)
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
            // improving one-sided nonbasic reaches its opposite blocker.
            // Keep the native prices in case certificate roundoff repair fails.
            let unsupported = solution
                .basis
                .nonbase_index
                .iter()
                .copied()
                .filter(|&j| j < lp.num_col)
                .map(|j| {
                    let z = solution.col_dual[j];
                    if (z > 0. && !lower_bound(lp.col_lb[j]).is_finite())
                        || (z < 0. && !upper_bound(lp.col_ub[j]).is_finite())
                    {
                        z.abs()
                    } else {
                        0.
                    }
                })
                .fold(0.0_f64, f64::max);
            match certify_with_strict_support(lp, &mut solution, strict_tol, cert_tol, ctl) {
                Ok(()) => return Ok(solution),
                Err(_) if !primal && !repriced_support && unsupported > 0. => {
                    check_control(ctl)?;
                    basis = solution.basis;
                    attempts.clear();
                    attempts.push_back((SimplexMethod::Primal, false));
                    opts.dual_tol = opts
                        .dual_tol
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
                    opts.primal_tol = strict_tol.primal_tol;
                    opts.dual_tol = strict_tol.dual_tol;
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
            if promote_method(&mut attempts, SimplexMethod::Dual) {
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
            dual_limit = dual_limit.saturating_sub(result.iterations);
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
        // If the last dual attempt stopped with a new Phase 2 basis, primal
        // has not tried that partition, even if it ran before dual.
        if !primal && result.profile.stall_bailout && attempts.is_empty() {
            attempts.push_back((SimplexMethod::Primal, scaled));
        }
        if !attempts.is_empty()
            && (primal
                || matches!(
                    result.status,
                    LpStatus::NumericalError | LpStatus::MaxIterations
                ))
        {
            // Preserve the existing untimed Phase 1 recovery allowance for
            // a tall or degenerate dual attempt. Timed attempts share one deadline.
            if !primal
                && result.status == LpStatus::MaxIterations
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
        let method = if primal { "primal" } else { "dual" };
        return Err(format!(
            "Crossover warm {method} simplex ended with {:?}",
            result.status
        ));
    }
    unreachable!("each final warm attempt returns its result")
}

fn max_unsupported_dual(lp: &LpModel, solution: &BasicSolution) -> f64 {
    let col_dual = super::form::original_reduced_costs(lp, &solution.row_dual);
    let col_max = col_dual
        .iter()
        .enumerate()
        .map(|(j, &z)| {
            if (z > 0. && !lower_bound(lp.col_lb[j]).is_finite())
                || (z < 0. && !upper_bound(lp.col_ub[j]).is_finite())
            {
                z.abs()
            } else {
                0.
            }
        })
        .fold(0.0_f64, f64::max);
    let row_max = solution
        .row_dual
        .iter()
        .enumerate()
        .map(|(r, &y)| {
            if (y > 0. && !lower_bound(lp.row_lb[r]).is_finite())
                || (y < 0. && !upper_bound(lp.row_ub[r]).is_finite())
            {
                y.abs()
            } else {
                0.
            }
        })
        .fold(0.0_f64, f64::max);
    col_max.max(row_max)
}

fn certify_with_strict_support(
    lp: &LpModel,
    solution: &mut BasicSolution,
    strict_tol: &Tolerances,
    cert_tol: &Tolerances,
    ctl: &Control<'_>,
) -> Result<(), String> {
    // Keep unsupported (unbounded-direction) reduced-cost violations under
    // SUPPORT_PRICING_TOL (1e-10) so recession rays are never mistaken for optima.
    let support_tol = strict_tol.dual_tol.min(SUPPORT_PRICING_TOL);
    if max_unsupported_dual(lp, solution) > support_tol {
        return Err("Unsupported dual residual exceeds strict certificate tolerance".into());
    }
    certify(lp, solution, cert_tol, ctl)?;
    if max_unsupported_dual(lp, solution) > support_tol {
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
    use zlp_simplex::incremental::{IncLpStatus, IncrementalDualSimplex};
    use zlp_simplex::simplex::solve_lp;
    use std::sync::atomic::AtomicBool;
    use std::time::Instant;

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
    fn timed_warm_handoff_can_pivot_past_the_untimed_limit() {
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
            deadline: Some(Instant::now() + std::time::Duration::from_secs(30)),
            ..Default::default()
        };
        let opts = handoff_options(2, &tol, &ctl);
        assert_eq!(opts.max_iter, usize::MAX);
        assert_eq!(opts.deadline, ctl.deadline);
        let solution =
            simplex_handoff(&lp, basis.clone(), CleanupMethod::Dual, 2, &tol, &ctl).unwrap();
        assert_eq!(solution.col_value, [1.; 8]);
        verify(&lp, &solution);
        let expired = Control {
            deadline: Some(Instant::now()),
            ..ctl
        };
        assert!(simplex_handoff(&lp, basis, CleanupMethod::Dual, 2, &tol, &expired).is_err());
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
        let block = model(&[&[1., 1.]], &[0., 0.], &[0.; 2], &[INF; 2], &[0.], &[0.]);
        for (rhs, cost, expected) in [
            (0., -1e-4, SimplexMethod::Primal),
            (5e-7, 0., SimplexMethod::Dual),
            (5e-7, -1e-4, SimplexMethod::Primal),
            (5e-7, -1e-8, SimplexMethod::Dual),
        ] {
            let mut lp = block_diagonal(&block, LARGE_BASIS_ROWS);
            lp.row_lb[0] = rhs;
            lp.row_ub[0] = rhs;
            lp.col_cost[0] = cost;
            let initial = seed(&lp, &vec![0.; lp.num_col]);
            HANDOFF_ATTEMPTS.with_borrow_mut(Vec::clear);
            let tol = tolerances();
            let solution = run_crossover(&lp, &initial, &tol, &Control::default()).unwrap();
            HANDOFF_ATTEMPTS.with_borrow(|a| {
                assert_eq!(a.len(), 1);
                assert_eq!((a[0].0, a[0].1), (expected, LpStatus::Optimal));
            });
            assert_eq!(solution.objective, rhs * cost);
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
        assert!(state.cleanup_leaving(&tol).is_some());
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
        assert_eq!(
            state
                .augment_crash_matching(&[1], &[false; 2], &ctl)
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
            assert!(state.cleanup_leaving(&tol).is_some());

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
                            state.cleanup_leaving(&tolerances()).unwrap(),
                            false,
                            tolerances().dual_tol * 0.1,
                            CLEANUP_PIVOT_TOL,
                            &ctl,
                        )
                        .unwrap()
                } else {
                    state
                        .primal_cleanup_step(
                            state.cleanup_entering(tolerances().dual_tol).unwrap(),
                            &tolerances(),
                            CLEANUP_PIVOT_TOL,
                            false,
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
                cancel: Some(&cancelled),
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
        let block = model(
            &[&[pivot]],
            &[0.0],
            &[0.0],
            &[1.0],
            &[0.0],
            &[1.0],
        );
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
        let mut state = Crossover::new(&lp, &seed(&lp, &vec![0.0; LARGE_BASIS_ROWS]), &ctl)
            .unwrap();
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
        let (scaling, _, _) =
            build_scaled_crossover_input(&lp, &initial).expect("badly scaled LP must activate scaling");
        assert!(scaling.scaled);
        let col_ratio = scaling.col_scale.iter().copied().fold(0.0_f64, f64::max)
            / scaling.col_scale.iter().copied().fold(f64::INFINITY, f64::min);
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
}
