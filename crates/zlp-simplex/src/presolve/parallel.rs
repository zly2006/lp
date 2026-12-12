use super::{
    Entry, INF, INF_THRESH, LoopOutcome, PostsolveOp, Presolver, PriceRounding, exact_product,
    exact_sum, expired, has_lb, has_ub, splitmix64,
};
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

/// Identity hasher for keys that are already `splitmix64`-mixed `u64` digests.
#[derive(Default)]
struct IdentityU64Hasher(u64);

impl Hasher for IdentityU64Hasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = self.0.rotate_left(8) ^ b as u64;
        }
    }
    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = i;
    }
}

type DigestMap<V> = HashMap<u64, V, BuildHasherDefault<IdentityU64Hasher>>;

#[derive(Clone, Copy, PartialEq, Eq)]
enum ParallelMatch {
    Exact,
    /// Matrix entries match with exact scale `alpha`, but costs are not
    /// proportional (eligible for parallel column dominance fixing).
    MatrixExactCostDiff,
    /// Support matches and values are approximately proportional, so the
    /// reciprocal orientation `(candidate, rep)` may still have an exact scale.
    NeedsReverse,
    /// Different support or non-proportional values: reverse cannot match either.
    Mismatch,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum ParallelAxis {
    Row,
    Column,
}

impl ParallelAxis {
    fn coordinate(self, entry: Entry) -> usize {
        match self {
            Self::Row => entry.col as usize,
            Self::Column => entry.row as usize,
        }
    }

    pub(super) fn support(self, lp: &Presolver, i: usize) -> &[u32] {
        match self {
            Self::Row => &lp.row_entries[i],
            Self::Column => &lp.col_entries[i],
        }
    }
}

impl Presolver {
    /// Use a signed largest coefficient, breaking ties by coordinate so that
    /// swap-removal order and negative scales do not affect the fingerprint.
    fn parallel_support(&self, axis: ParallelAxis, i: usize) -> Option<(u64, f64)> {
        let support = axis.support(self, i);
        let mut pivot = self.entries[support[0] as usize];
        let mut hash = splitmix64(support.len() as u64);
        for &e in support {
            let entry = self.entries[e as usize];
            let coord = axis.coordinate(entry);
            let opposite_degree = match axis {
                ParallelAxis::Row => self.col_entries[coord].len(),
                ParallelAxis::Column => self.row_entries[coord].len(),
            };
            if opposite_degree == 1 {
                return None;
            }
            hash = hash.wrapping_add(splitmix64(coord as u64));
            if entry.val.abs() > pivot.val.abs()
                || (entry.val.abs() == pivot.val.abs() && coord < axis.coordinate(pivot))
            {
                pivot = entry;
            }
        }
        Some((hash, pivot.val))
    }

    fn parallel_signature(&self, axis: ParallelAxis, i: usize, pivot: f64) -> u64 {
        let support = axis.support(self, i);
        let normalized = |value: f64| {
            let ratio = value / pivot;
            if ratio == 0.0 { 0 } else { ratio.to_bits() }
        };
        let mut hash = splitmix64(support.len() as u64);
        if axis == ParallelAxis::Column {
            hash ^= splitmix64(normalized(self.col_cost[i]));
        }
        for &e in support {
            let entry = self.entries[e as usize];
            hash = hash.wrapping_add(splitmix64(
                splitmix64(axis.coordinate(entry) as u64) ^ normalized(entry.val),
            ));
        }
        hash
    }

    /// Scatter the representative and consume each coordinate once. This also
    /// rejects duplicate-index input and hash collisions. Scratch is zero on
    /// entry and exit, even after a mismatch.
    fn parallel_matches(
        &self,
        axis: ParallelAxis,
        keep: usize,
        other: usize,
        alpha: f64,
        scratch: &mut [f64],
    ) -> ParallelMatch {
        let rep = axis.support(self, keep);
        let candidate = axis.support(self, other);
        if candidate.len() != rep.len() || !(1e-6..=1e6).contains(&alpha.abs()) {
            return ParallelMatch::Mismatch;
        }
        let mut cost_inexact = false;
        let mut cost_diff = false;
        if axis == ParallelAxis::Column
            && !exact_product(alpha, self.col_cost[keep], self.col_cost[other])
        {
            let ck = self.col_cost[keep];
            let co = self.col_cost[other];
            let approx_ok = (alpha * ck - co).abs() <= 1e-11 * co.abs().max(1.0);
            if approx_ok {
                cost_inexact = true;
            } else {
                // Keep checking matrix proportionality only when either column can
                // act as an unbounded donor for parallel-column dominance.
                let can_dominate = ((!has_ub(self.col_ub[keep]) || !has_lb(self.col_lb[keep]))
                    && (has_lb(self.col_lb[other]) || has_ub(self.col_ub[other])))
                    || ((!has_ub(self.col_ub[other]) || !has_lb(self.col_lb[other]))
                        && (has_lb(self.col_lb[keep]) || has_ub(self.col_ub[keep])));
                if !can_dominate {
                    return ParallelMatch::Mismatch;
                }
                cost_diff = true;
            }
        }
        for &e in rep {
            let entry = self.entries[e as usize];
            scratch[axis.coordinate(entry)] = entry.val;
        }
        let mut exact = !cost_inexact;
        let mut mismatch = false;
        for &e in candidate {
            let entry = self.entries[e as usize];
            let value = std::mem::take(&mut scratch[axis.coordinate(entry)]);
            if value == 0.0 {
                mismatch = true;
                break;
            }
            if !exact_product(alpha, value, entry.val) {
                exact = false;
                if (alpha * value - entry.val).abs() > 1e-11 * entry.val.abs().max(1.0) {
                    mismatch = true;
                    break;
                }
            }
        }
        if mismatch {
            for &e in rep {
                scratch[axis.coordinate(self.entries[e as usize])] = 0.0;
            }
            return ParallelMatch::Mismatch;
        }
        if cost_diff {
            if exact {
                ParallelMatch::MatrixExactCostDiff
            } else {
                ParallelMatch::NeedsReverse
            }
        } else if exact {
            ParallelMatch::Exact
        } else {
            ParallelMatch::NeedsReverse
        }
    }

    /// Fix a parallel column `victim` to a finite bound when `donor` has
    /// `A_{*, victim} = alpha * A_{*, donor}` (exact), is unbounded in the
    /// absorbing direction, and has no worse marginal cost (`alpha * c_donor`).
    /// Because `donor` remains active with an open bound in the absorbing
    /// direction, every dual-feasible `y` of the reduced LP automatically gives
    /// `victim` a valid reduced-cost sign under `PostsolveOp::FixCol`.
    fn try_parallel_col_dominance(&mut self, donor: usize, victim: usize, alpha: f64) -> bool {
        let transfer_cost = alpha * self.col_cost[donor];
        if !exact_product(alpha, self.col_cost[donor], transfer_cost) {
            return false;
        }
        let c_victim = self.col_cost[victim];
        let can_reduce = c_victim >= transfer_cost
            && if alpha > 0.0 {
                !has_ub(self.col_ub[donor])
            } else {
                !has_lb(self.col_lb[donor])
            };
        let can_increase = c_victim <= transfer_cost
            && if alpha > 0.0 {
                !has_lb(self.col_lb[donor])
            } else {
                !has_ub(self.col_ub[donor])
            };
        let bound = if can_reduce && has_lb(self.col_lb[victim]) {
            self.col_lb[victim]
        } else if can_increase && has_ub(self.col_ub[victim]) {
            self.col_ub[victim]
        } else {
            return false;
        };
        let mut shifted_rows = Vec::new();
        if !self.can_shift_exactly(victim, bound, &mut shifted_rows) {
            return false;
        }
        self.fix_col(victim, bound);
        self.stats.dual_fixed_cols += 1;
        true
    }

    pub(super) fn merge_parallel_rows(
        &mut self,
        keep: usize,
        other: usize,
        alpha: f64,
    ) -> (LoopOutcome, bool) {
        let intersect_side = |bound, lower: bool| {
            let from_lower = (alpha > 0.0) == lower;
            if !(if from_lower {
                has_lb(bound)
            } else {
                has_ub(bound)
            }) {
                return Some(if lower { -INF } else { INF });
            }
            let value: f64 = bound / alpha;
            // A strict comparison to a representable endpoint survives
            // rounding to nearest. Only a side we actually install needs
            // an exactly representable quotient.
            if lower && has_lb(self.row_lb[keep]) && value < self.row_lb[keep] {
                return Some(self.row_lb[keep]);
            }
            if !lower && has_ub(self.row_ub[keep]) && value > self.row_ub[keep] {
                return Some(self.row_ub[keep]);
            }
            (value.abs() < INF_THRESH && exact_product(alpha, value, bound)).then_some(value)
        };
        let (lb, ub) = (self.row_lb[other], self.row_ub[other]);
        let lower = intersect_side(if alpha > 0.0 { lb } else { ub }, true);
        let upper = intersect_side(if alpha > 0.0 { ub } else { lb }, false);
        let (Some(lower), Some(upper)) = (lower, upper) else {
            return (LoopOutcome::Continue, false);
        };
        let removed_lower = lower > self.row_lb[keep];
        let removed_upper = upper < self.row_ub[keep];
        let lb = self.row_lb[keep].max(lower);
        let ub = self.row_ub[keep].min(upper);
        if lb > ub {
            return (LoopOutcome::Infeasible, false);
        }
        self.ops.push(PostsolveOp::SplitParallelRow {
            keep: keep as u32,
            removed: other as u32,
            alpha,
            removed_lower,
            removed_upper,
            keep_rounding: PriceRounding::for_bounds(self.row_lb[keep], self.row_ub[keep]),
        });
        self.row_lb[keep] = lb;
        self.row_ub[keep] = ub;
        self.delete_row(other);
        self.enqueue_row(keep as u32);
        self.stats.parallel_rows += 1;
        (LoopOutcome::Continue, true)
    }

    fn merge_parallel_cols(&mut self, keep: usize, other: usize, alpha: f64) -> bool {
        let (lb1, ub1) = (self.col_lb[keep], self.col_ub[keep]);
        let (lb2, ub2) = (self.col_lb[other], self.col_ub[other]);
        let endpoint = |a, b, finite: bool, missing| {
            if !finite {
                return Some(missing);
            }
            let term = alpha * b;
            if !exact_product(alpha, b, term) {
                return None;
            }
            exact_sum(a, term).filter(|s| s.abs() < INF_THRESH)
        };
        let (lo, hi) = if alpha > 0.0 {
            (
                endpoint(lb1, lb2, has_lb(lb1) && has_lb(lb2), -INF),
                endpoint(ub1, ub2, has_ub(ub1) && has_ub(ub2), INF),
            )
        } else {
            (
                endpoint(lb1, ub2, has_lb(lb1) && has_ub(ub2), -INF),
                endpoint(ub1, lb2, has_ub(ub1) && has_lb(lb2), INF),
            )
        };
        let (Some(lo), Some(hi)) = (lo, hi) else {
            return false;
        };
        self.ops.push(PostsolveOp::SplitParallelCol {
            c1: keep as u32,
            c2: other as u32,
            alpha,
            lb1,
            ub1,
            lb2,
            ub2,
        });
        self.col_lb[keep] = lo;
        self.col_ub[keep] = hi;
        self.delete_col(other);
        self.enqueue_col(keep as u32);
        self.stats.parallel_cols += 1;
        true
    }

    fn try_parallel_pair(
        &mut self,
        axis: ParallelAxis,
        rep: (usize, f64),
        candidate: (usize, f64),
        scratch: &mut [f64],
        work: &mut usize,
    ) -> (LoopOutcome, Option<(usize, f64)>) {
        // One orientation can have an exact scale or endpoint when the
        // reciprocal direction requires a nonrepresentable quotient.
        for (idx, (keep, other)) in [(rep, candidate), (candidate, rep)].into_iter().enumerate() {
            let scale = other.1 / keep.1;
            *work = work.saturating_add(axis.support(self, keep.0).len().saturating_mul(2));
            match self.parallel_matches(axis, keep.0, other.0, scale, scratch) {
                ParallelMatch::Exact => {}
                ParallelMatch::MatrixExactCostDiff => {
                    if axis == ParallelAxis::Column
                        && self.try_parallel_col_dominance(keep.0, other.0, scale)
                    {
                        return (LoopOutcome::Continue, Some(keep));
                    }
                    if idx == 0 {
                        continue;
                    }
                    break;
                }
                ParallelMatch::NeedsReverse if idx == 0 => continue,
                ParallelMatch::NeedsReverse | ParallelMatch::Mismatch => break,
            }
            let (out, merged) = match axis {
                ParallelAxis::Row => self.merge_parallel_rows(keep.0, other.0, scale),
                ParallelAxis::Column => (
                    LoopOutcome::Continue,
                    self.merge_parallel_cols(keep.0, other.0, scale),
                ),
            };
            if out != LoopOutcome::Continue || merged {
                return (out, merged.then_some(keep));
            }
        }
        (LoopOutcome::Continue, None)
    }

    /// For same-support rows S and T, enclose T*x by scale*S*x plus
    /// extrema of (T-scale*S)*x on the column box. An eliminated row has
    /// multiplier zero, including when both original sides are tight.
    fn row_dominates(&self, source: usize, target: usize, scale: f64, scratch: &mut [f64]) -> bool {
        let rep = &self.row_entries[source];
        let row = &self.row_entries[target];
        if rep.len() != row.len() || !scale.is_finite() || scale == 0.0 {
            return false;
        }
        // Extremum of factor*x, requiring a finite endpoint and exact product.
        let extremum = |factor: f64, lower, upper, maximum| {
            let bound = if (factor > 0.0) == maximum {
                has_ub(upper).then_some(upper)?
            } else {
                has_lb(lower).then_some(lower)?
            };
            let value = factor * bound;
            exact_product(factor, bound, value).then_some(value)
        };
        let (lb, ub) = (self.row_lb[target], self.row_ub[target]);
        let source_bound =
            |maximum| extremum(scale, self.row_lb[source], self.row_ub[source], maximum);
        let mut lo = if has_lb(lb) {
            source_bound(false)
        } else {
            None
        };
        let mut hi = if has_ub(ub) { source_bound(true) } else { None };
        if (has_lb(lb) && lo.is_none()) || (has_ub(ub) && hi.is_none()) {
            return false;
        }
        for &e in rep {
            let entry = self.entries[e as usize];
            scratch[entry.col as usize] = entry.val;
        }
        let proven = row.iter().all(|&e| {
            let entry = self.entries[e as usize];
            let c = entry.col as usize;
            let a = std::mem::take(&mut scratch[c]);
            let scaled = scale * a;
            if a == 0.0 || !exact_product(scale, a, scaled) {
                return false;
            }
            let Some(diff) = exact_sum(entry.val, -scaled) else {
                return false;
            };
            if diff == 0.0 {
                return true;
            }
            let extend = |sum, maximum| {
                exact_sum(
                    sum,
                    extremum(diff, self.col_lb[c], self.col_ub[c], maximum)?,
                )
            };
            lo = lo.and_then(|sum| extend(sum, false));
            hi = hi.and_then(|sum| extend(sum, true));
            (!has_lb(lb) || lo.is_some()) && (!has_ub(ub) || hi.is_some())
        });
        if !proven {
            for &e in rep {
                scratch[self.entries[e as usize].col as usize] = 0.0;
            }
        }
        proven && lo.is_none_or(|v| v >= lb) && hi.is_none_or(|v| v <= ub)
    }

    pub(super) fn run_parallel(&mut self, axis: ParallelAxis) -> (LoopOutcome, bool) {
        let (count, dimension, active_count) = match axis {
            ParallelAxis::Row => (self.num_row, self.num_col, self.active_rows),
            ParallelAxis::Column => (self.num_col, self.num_row, self.active_cols),
        };
        let active_nnz = self.entries.len() - self.free_entries.len();
        // Deterministic work budget prevents quadratic blowups when many dense
        // rows or columns share an identical support hash.
        let work_budget = active_nnz.saturating_mul(8).max(2_000_000);
        let mut work = 0usize;
        let mut supports: DigestMap<(usize, f64)> =
            DigestMap::with_capacity_and_hasher(active_count, BuildHasherDefault::default());
        let mut normalized: DigestMap<(usize, f64)> = DigestMap::default();
        let mut dominance_pairs = Vec::new();
        let mut scratch = Vec::new();
        let mut changed = false;
        let min_len = if axis == ParallelAxis::Row { 2 } else { 1 };
        for i in 0..count {
            if i % 256 == 0 && expired(self.deadline) {
                return (LoopOutcome::TimeLimit, changed);
            }
            let sup_len = axis.support(self, i).len();
            if sup_len < min_len {
                continue;
            }
            if work > work_budget {
                break;
            }
            work = work.saturating_add(sup_len);
            let Some((hash, pivot)) = self.parallel_support(axis, i) else {
                continue;
            };
            let candidate = (i, pivot);
            let first = supports.entry(hash).or_insert(candidate);
            if first.0 == i {
                continue;
            }
            scratch.resize(dimension, 0.0);
            let (out, keep) =
                self.try_parallel_pair(axis, *first, candidate, &mut scratch, &mut work);
            if out != LoopOutcome::Continue {
                return (out, changed);
            }
            if let Some(keep) = keep {
                *first = keep;
                changed = true;
                continue;
            }

            // Normalize only a contested support. The second index also
            // finds compatible pairs hidden behind an unmergeable first box.
            work = work.saturating_add(sup_len);
            let signature = self.parallel_signature(axis, i, pivot);
            let rep = normalized.entry(signature).or_insert(candidate);
            if rep.0 != i {
                let (out, keep) =
                    self.try_parallel_pair(axis, *rep, candidate, &mut scratch, &mut work);
                if out != LoopOutcome::Continue {
                    return (out, changed);
                }
                if let Some(keep) = keep {
                    *rep = keep;
                    changed = true;
                    continue;
                }
            }
            if axis == ParallelAxis::Row {
                dominance_pairs.push((*first, candidate));
            }
        }

        // Give exact intersection priority. At most one same-width pair per
        // incoming row is revisited, even for a million identical supports.
        for (source, target) in dominance_pairs {
            if expired(self.deadline) {
                return (LoopOutcome::TimeLimit, changed);
            }
            if work > work_budget {
                break;
            }
            if !self.row_active[source.0] || !self.row_active[target.0] {
                continue;
            }
            let rlen = self.row_entries[source.0].len();
            for (keep, other) in [(source, target), (target, source)] {
                work = work.saturating_add(rlen.saturating_mul(2));
                if self.row_dominates(keep.0, other.0, other.1 / keep.1, &mut scratch) {
                    self.delete_row(other.0);
                    self.stats.redundant_rows += 1;
                    changed = true;
                    break;
                }
            }
        }
        (LoopOutcome::Continue, changed)
    }
}
