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

use super::{
    AGGREGATION_MAX_FILL, AGGREGATION_PIVOT_THRESHOLD, Bounds, Entry, INF, LoopOutcome,
    PostsolveOp, Presolver, PriceRounding, TightenedSides, exact_product, exact_sum, expired,
    has_lb, has_ub,
};

/// Maximum Markowitz fill product `(row_len - 1) * (col_len - 1)` for non-doubleton,
/// non-singleton pivots; dense pivots cannot satisfy `AGGREGATION_MAX_FILL == 0`
/// without scanning and probing hundreds of thousands of entries.
const MAX_AGG_MARKOWITZ: usize = 4096;

impl Presolver {
    /// Compare the row side directly with the extremal activity at the column
    /// bound. This avoids rounding an implied bound through a pivot division.
    pub(super) fn row_implies_bound(
        &self,
        entry: Entry,
        sides: (f64, f64),
        lower: bool,
        bound: f64,
    ) -> bool {
        let maximum = (entry.val > 0.0) == lower;
        if (maximum && !has_lb(sides.0)) || (!maximum && !has_ub(sides.1)) {
            return false;
        }
        let side = if maximum { sides.0 } else { sides.1 };
        // Enclose the signed residual directly. One outward ULP after an
        // inexact fused operation suffices even through cancellation.
        let mut residual = -side;
        for &e in &self.row_entries[entry.row as usize] {
            let term = self.entries[e as usize];
            let c = term.col as usize;
            let b = self.col_bounds[c];
            let value = if term.col == entry.col {
                bound
            } else if (term.val > 0.0) == maximum {
                if !b.has_ub() {
                    return false;
                }
                b.ub
            } else {
                if !b.has_lb() {
                    return false;
                }
                b.lb
            };
            let product = term.val * value;
            if exact_product(term.val, value, product)
                && let Some(exact) = exact_sum(residual, product)
            {
                residual = exact;
            } else {
                let rounded = term.val.mul_add(value, residual);
                if !rounded.is_finite() {
                    return false;
                }
                residual = if maximum {
                    rounded.next_up()
                } else {
                    rounded.next_down()
                };
            }
        }
        if maximum {
            residual <= 0.0
        } else {
            residual >= 0.0
        }
    }

    /// Only one row may block movement in the improving direction. Moving to
    /// that row's finite face then relaxes every other incident inequality.
    /// A reduced dual lifts with z[c] = 0 and the correct sign on this face.
    pub(super) fn try_inequality_substitution(&mut self, c: usize) -> bool {
        let degree = self.col_entries[c].len();
        // An incident equality blocks motion in either direction. This cheap
        // exit preserves the proof budget for columns on inequality faces.
        let first_row = self.entries[self.col_entries[c][0] as usize].row as usize;
        if self.is_eq_row(first_row) {
            return false;
        }
        // A column singleton in a doubleton inequality row linking to a
        // multi-row partner (`partner_degree >= 2`) is strictly O(1) work and
        // strictly removes 1 row, 1 col, and 2 nonzeros with zero fill-in.
        // Never let failed wide-row proofs on earlier columns starve it.
        let is_singleton_doubleton = degree == 1
            && self.row_entries[first_row].len() == 2
            && self.row_entries[first_row].iter().any(|&e| {
                let col = self.entries[e as usize].col as usize;
                col != c && self.col_entries[col].len() >= 2
            });
        for increase in [true, false] {
            if (increase && self.col_cost[c] > 0.0) || (!increase && self.col_cost[c] < 0.0) {
                continue;
            }
            let mut face = None;
            for &e in &self.col_entries[c] {
                if !is_singleton_doubleton {
                    if self.substitution_scan_budget == 0 {
                        return false;
                    }
                    self.substitution_scan_budget -= 1;
                }
                let entry = self.entries[e as usize];
                let r = entry.row as usize;
                let upper = (entry.val > 0.0) == increase;
                let rb = self.row_bounds[r];
                let rhs = if upper { rb.ub } else { rb.lb };
                if (upper && has_ub(rhs)) || (!upper && has_lb(rhs)) {
                    if face.is_some() || self.is_eq_row(r) || self.row_entries[r].len() < 2 {
                        face = None;
                        break;
                    }
                    face = Some((entry, rhs));
                }
            }
            let Some((entry, rhs)) = face else { continue };
            let r = entry.row as usize;
            let row_len = self.row_entries[r].len();
            if degree > 1
                && row_len > 2
                && (row_len - 1).saturating_mul(degree - 1) > MAX_AGG_MARKOWITZ
            {
                continue;
            }
            // A column singleton in a doubleton inequality row linking to a
            // multi-row partner (`partner_degree >= 2`) only needs the
            // improving-direction bound to be implied on the tight face; the
            // opposite bound transfers cleanly to the partner in `aggregate`.
            let inside = if is_singleton_doubleton {
                let cb = self.col_bounds[c];
                if increase {
                    !cb.has_ub() || self.row_implies_bound(entry, (rhs, rhs), false, cb.ub)
                } else {
                    !cb.has_lb() || self.row_implies_bound(entry, (rhs, rhs), true, cb.lb)
                }
            } else {
                let mut budget = self.substitution_scan_budget;
                let ok = self.bounds_implied_on_face(entry, rhs, &mut budget);
                self.substitution_scan_budget = budget;
                ok
            };
            if !inside {
                continue;
            }
            // Charge support lookups and candidate fill before building the plan.
            if !is_singleton_doubleton {
                if degree > self.substitution_scan_budget {
                    continue;
                }
                self.substitution_scan_budget -= degree;
                let work = self.col_entries[c].iter().fold(
                    self.row_entries[r].len().saturating_mul(degree),
                    |work, &e| {
                        work.saturating_add(
                            self.row_entries[self.entries[e as usize].row as usize].len(),
                        )
                    },
                );
                if work > self.substitution_scan_budget {
                    continue;
                }
                self.substitution_scan_budget -= work;
            }
            if self.aggregate(r, c, rhs, AGGREGATION_MAX_FILL) {
                return true;
            }
        }
        false
    }

    /// The chosen face and the surviving inequalities may independently
    /// certify opposite bounds. Prove each against an outward extremal activity bound
    /// so a rounded residual or pivot division cannot make a bound redundant.
    pub(super) fn bounds_implied_on_face(
        &self,
        pivot: Entry,
        rhs: f64,
        budget: &mut usize,
    ) -> bool {
        let c = pivot.col as usize;
        let cb = self.col_bounds[c];
        let mut need_lb = cb.has_lb();
        let mut need_ub = cb.has_ub();
        if !need_lb && !need_ub {
            return true;
        }
        for entry in std::iter::once(pivot).chain(
            self.col_entries[c]
                .iter()
                .map(|&e| self.entries[e as usize])
                .filter(|e| e.row != pivot.row),
        ) {
            let r = entry.row as usize;
            let sides = if entry.row == pivot.row {
                (rhs, rhs)
            } else {
                let rb = self.row_bounds[r];
                (rb.lb, rb.ub)
            };
            let width = self.row_entries[r].len();
            if width > *budget {
                return false;
            }
            *budget -= width;
            // At most two linear scans of this row.
            need_lb = need_lb && !self.row_implies_bound(entry, sides, true, cb.lb);
            need_ub = need_ub && !self.row_implies_bound(entry, sides, false, cb.ub);
            if !need_lb && !need_ub {
                return true;
            }
        }
        false
    }

    /// Preflight *all* numerical changes and the exact structural nnz delta
    /// before touching the model. This also covers doubletons and singletons.
    /// Callers prove the pivot implied-free unless this is a bounded doubleton.
    pub(super) fn aggregate(&mut self, r: usize, c: usize, rhs: f64, max_fill: isize) -> bool {
        let Some(pivot_entry) = self.find_entry(r as u32, c as u32) else {
            return false;
        };
        let pivot = self.entries[pivot_entry as usize].val;
        let row_max = self.row_entries[r]
            .iter()
            .map(|&e| self.entries[e as usize].val.abs())
            .fold(0.0, f64::max);
        if !pivot.is_finite() || pivot.abs() < AGGREGATION_PIVOT_THRESHOLD * row_max {
            self.stats.aggregation_rejected_pivot += 1;
            return false;
        }
        let terms: Vec<_> = self
            .row_terms(r)
            .into_iter()
            .filter(|&(k, _)| k as usize != c)
            .collect();
        let column: Vec<_> = self.col_entries[c]
            .iter()
            .filter_map(|&e| {
                let entry = self.entries[e as usize];
                (entry.row as usize != r).then_some((entry.row, entry.val))
            })
            .collect();
        let alpha = rhs / pivot;
        let cost = self.col_cost[c];
        let inequality = !self.is_eq_row(r);
        // An inequality substitution commits to one optimal face. Do not
        // change the ranking of faces by rounding a cost or a surviving row.
        let exact_update = |base: f64, factor: f64, value: f64| {
            let product = factor * value;
            exact_product(factor, value, product) && exact_sum(base, product).is_some()
        };
        let mut offset = self.obj_offset.clone();
        offset.add_product(cost, alpha);
        let costs: Vec<_> = terms
            .iter()
            .map(|&(k, a)| (k, self.col_cost[k as usize] - (cost / pivot) * a))
            .collect();
        let mut delta_nnz = -((terms.len() + column.len() + 1) as isize);
        let mut updates = Vec::with_capacity(column.len());
        // Unvisited rows can cancel at most their existing nonpivot entries.
        // This lower bound permits early fill rejection without missing a later
        // cancellation, and bounds temporary plan storage by the original nnz.
        let mut remaining_cancellations: usize = column
            .iter()
            .map(|&(row, _)| {
                terms
                    .len()
                    .min(self.row_entries[row as usize].len().saturating_sub(1))
            })
            .sum();
        let singleton_doubleton_ineq = inequality && column.is_empty() && terms.len() == 1;
        let mut numerical_ok = alpha.is_finite()
            && offset.value().is_finite()
            && (cost / pivot).is_finite()
            && costs.iter().all(|&(_, v)| v.is_finite());
        if inequality {
            numerical_ok &= exact_product(alpha, pivot, rhs)
                && exact_update(self.obj_offset.value(), cost, alpha);
            if !singleton_doubleton_ineq {
                numerical_ok &= exact_product(cost / pivot, pivot, cost)
                    && terms
                        .iter()
                        .all(|&(k, a)| exact_update(self.col_cost[k as usize], -cost / pivot, a));
            }
        }
        for &(row, coefficient) in &column {
            if expired(self.deadline) {
                return false;
            }
            let row_idx = row as usize;
            let shift = coefficient * alpha;
            let rb = self.row_bounds[row_idx];
            let lb = if rb.has_lb() { rb.lb - shift } else { -INF };
            let ub = if rb.has_ub() { rb.ub - shift } else { INF };
            numerical_ok &= shift.is_finite()
                && lb.is_finite()
                && ub.is_finite()
                && (!rb.has_lb() || has_lb(lb))
                && (!rb.has_ub() || has_ub(ub));
            if inequality {
                numerical_ok &= exact_product(coefficient / pivot, pivot, coefficient)
                    && exact_product(coefficient, alpha, shift)
                    && (!rb.has_lb() || exact_sum(rb.lb, -shift).is_some())
                    && (!rb.has_ub() || exact_sum(rb.ub, -shift).is_some());
            }
            // A doubleton pivot needs one lookup per surviving row. Small
            // supports are also cheaper to scan directly than to scatter into
            // the reusable dense column scratch buffer.
            let use_scratch = terms.len() > 1 && self.row_entries[row_idx].len() > 4;
            if use_scratch {
                if self.col_entry_scratch.len() < self.num_col {
                    self.col_entry_scratch.resize(self.num_col, u32::MAX);
                }
                for &e in &self.row_entries[row_idx] {
                    self.col_entry_scratch[self.entries[e as usize].col as usize] = e;
                }
            }
            let mut entries = Vec::with_capacity(terms.len());
            for &(k, a) in &terms {
                let old = if use_scratch {
                    let e = self.col_entry_scratch[k as usize];
                    (e != u32::MAX).then_some(e)
                } else {
                    self.find_entry(row, k)
                };
                let base = old.map_or(0.0, |e| self.entries[e as usize].val);
                let value = (-coefficient / pivot).mul_add(a, base);
                numerical_ok &= value.is_finite();
                if inequality {
                    numerical_ok &= exact_update(base, -coefficient / pivot, a);
                }
                if old.is_none() && value != 0.0 {
                    delta_nnz += 1;
                }
                if old.is_some() && value == 0.0 {
                    delta_nnz -= 1;
                }
                entries.push((k, old, value));
            }
            if use_scratch {
                for &e in &self.row_entries[row_idx] {
                    self.col_entry_scratch[self.entries[e as usize].col as usize] = u32::MAX;
                }
            }
            remaining_cancellations -= terms
                .len()
                .min(self.row_entries[row_idx].len().saturating_sub(1));
            if delta_nnz > max_fill.saturating_add(remaining_cancellations as isize) {
                self.stats.aggregation_rejected_fill += 1;
                return false;
            }
            updates.push((row, lb, ub, entries));
        }
        if delta_nnz > max_fill {
            self.stats.aggregation_rejected_fill += 1;
            return false;
        }
        if !numerical_ok {
            self.stats.aggregation_rejected_numerical += 1;
            return false;
        }
        // Only a doubleton (equality, or singleton column in an inequality row)
        // may transfer nonredundant eliminated bounds onto one retained variable.
        // Longer rows require an implied-free pivot.
        let cb = self.col_bounds[c];
        let doubleton_eq = terms.len() == 1 && (self.is_eq_row(r) || column.is_empty());
        let keep_bounds = if doubleton_eq {
            let keep = terms[0].0 as usize;
            let beta = -terms[0].1 / pivot;
            let (lb, ub) = if beta > 0.0 {
                (
                    if cb.has_lb() {
                        (cb.lb - alpha) / beta
                    } else {
                        -INF
                    },
                    if cb.has_ub() {
                        (cb.ub - alpha) / beta
                    } else {
                        INF
                    },
                )
            } else {
                (
                    if cb.has_ub() {
                        (cb.ub - alpha) / beta
                    } else {
                        -INF
                    },
                    if cb.has_lb() {
                        (cb.lb - alpha) / beta
                    } else {
                        INF
                    },
                )
            };
            let kb = &mut self.col_bounds[keep];
            if !lb.is_finite() || !ub.is_finite() || lb > kb.ub || ub < kb.lb {
                // Let row propagation diagnose infeasibility, without a partial
                // substitution or tolerance-based midpoint repair here.
                return false;
            }
            let sides = TightenedSides {
                lower: lb > kb.lb,
                upper: ub < kb.ub,
            };
            if sides.lower || sides.upper {
                kb.lb = kb.lb.max(lb);
                kb.ub = kb.ub.min(ub);
                self.enqueue_rows_of_col(keep);
            }
            Some((keep as u32, sides))
        } else {
            None
        };
        self.obj_offset = offset;
        for (k, value) in costs {
            self.col_cost[k as usize] = value;
            self.enqueue_col(k);
        }
        self.delete_row(r);
        self.delete_col(c);
        for (row, lb, ub, entries) in updates {
            self.row_bounds[row as usize] = Bounds::new(lb, ub);
            for (k, old, value) in entries {
                if let Some(e) = old {
                    if value == 0.0 {
                        self.remove_entry(e);
                    } else {
                        self.entries[e as usize].val = value;
                    }
                } else if value != 0.0 {
                    self.add_entry(row, k, value);
                }
                self.enqueue_col(k);
            }
            self.enqueue_row(row);
        }
        self.ops.push(PostsolveOp::SubstCol {
            rounding: PriceRounding::for_bounds(cb.lb, cb.ub),
            row: r as u32,
            col: c as u32,
            cost,
            column,
            rhs,
            pivot_a: pivot,
            terms,
            keep_bounds,
        });
        self.stats.aggregations += 1;
        if doubleton_eq {
            self.stats.doubleton_eqs += 1;
        }
        true
    }

    pub(super) fn run_aggregator(&mut self) -> (LoopOutcome, bool) {
        // Sort bounded batches by Markowitz cost. A wide row can span batches
        // so a promising late pivot still gets considered without a global sort.
        const BATCH_SIZE: usize = 32_768;
        let mut candidates = Vec::new();
        let mut row_maxima = vec![0.0; self.num_row];
        let active_nnz = self.entries.len() - self.free_entries.len();
        // Fund one candidate batch in full. On large matrices, bound speculative
        // scans tightly and release more work only for successful substitutions.
        // All credits come from the same linear pass budget.
        let limit = if active_nnz > 250_000 {
            active_nnz.saturating_mul(8).min(16_000_000)
        } else {
            active_nnz.saturating_mul(32).max(1024)
        };
        let mut budget = if active_nnz > 250_000 {
            active_nnz.saturating_mul(2).min(4_000_000).min(limit)
        } else {
            active_nnz.saturating_mul(4).max(32 * BATCH_SIZE).min(limit)
        };
        let mut reserve = limit - budget;
        let mut changed = false;
        let mut next_row = 0;
        let mut next_entry = 0;
        while next_row < self.num_row && budget > 0 {
            while next_row < self.num_row && candidates.len() < BATCH_SIZE {
                let r = next_row;
                if expired(self.deadline) {
                    return (LoopOutcome::TimeLimit, changed);
                }
                let row = &self.row_entries[r];
                if row.len() < 2 || next_entry >= row.len() || !self.is_eq_row(r) {
                    next_row += 1;
                    next_entry = 0;
                    continue;
                }
                if row_maxima[r] == 0.0 {
                    row_maxima[r] = row
                        .iter()
                        .map(|&e| self.entries[e as usize].val.abs())
                        .fold(0.0, f64::max);
                }
                let row_max = row_maxima[r];
                let end = row.len().min(next_entry + (BATCH_SIZE - candidates.len()));
                let row_len = row.len();
                for &e in &row[next_entry..end] {
                    let entry = self.entries[e as usize];
                    if entry.val.abs() < AGGREGATION_PIVOT_THRESHOLD * row_max {
                        self.stats.aggregation_rejected_pivot += 1;
                        continue;
                    }
                    let col_len = self.col_entries[entry.col as usize].len();
                    let product = (row_len - 1).saturating_mul(col_len.saturating_sub(1));
                    // Always allow doubleton equalities and column singletons;
                    // filter dense multi-entry pivots before sorting or proving.
                    if row_len > 2 && col_len > 1 && product > MAX_AGG_MARKOWITZ {
                        continue;
                    }
                    candidates.push((product, r as u32, entry.col));
                }
                next_entry = end;
                if end == row.len() {
                    next_row += 1;
                    next_entry = 0;
                }
            }
            if candidates.is_empty() {
                break;
            }
            candidates.sort_unstable();
            let mut batch_attempted = false;
            for (_, r, c) in candidates.drain(..) {
                let (r, c) = (r as usize, c as usize);
                if expired(self.deadline) {
                    return (LoopOutcome::TimeLimit, changed);
                }
                let row_len = self.row_entries[r].len();
                let col_len = self.col_entries[c].len();
                if row_len < 2 || col_len == 0 || row_len.saturating_mul(col_len) > budget {
                    continue;
                }
                batch_attempted = true;
                budget -= row_len.min(col_len);
                let Some(e) = self.find_entry(r as u32, c as u32) else {
                    continue;
                };
                let pivot = self.entries[e as usize].val;
                if row_maxima[r] == 0.0 {
                    if row_len > budget {
                        continue;
                    }
                    budget -= row_len;
                    row_maxima[r] = self.row_entries[r]
                        .iter()
                        .map(|&e| self.entries[e as usize].val.abs())
                        .fold(0.0, f64::max);
                }
                let row_max = row_maxima[r];
                if pivot.abs() < AGGREGATION_PIVOT_THRESHOLD * row_max {
                    self.stats.aggregation_rejected_pivot += 1;
                    continue;
                }
                if self.row_entries[r].len() > 2
                    && !self.bounds_implied_on_face(
                        self.entries[e as usize],
                        self.row_bounds[r].lb,
                        &mut budget,
                    )
                {
                    self.stats.aggregation_rejected_bounds += 1;
                    continue;
                }
                if col_len > budget {
                    continue;
                }
                budget -= col_len;
                let work = self.col_entries[c].iter().fold(
                    self.row_entries[r]
                        .len()
                        .saturating_mul(self.col_entries[c].len()),
                    |work, &e| {
                        work.saturating_add(
                            self.row_entries[self.entries[e as usize].row as usize].len(),
                        )
                    },
                );
                if work > budget {
                    continue;
                }
                budget -= work;
                let affected: Vec<_> = self.col_entries[c]
                    .iter()
                    .map(|&e| self.entries[e as usize].row as usize)
                    .collect();
                if self.aggregate(r, c, self.row_bounds[r].lb, AGGREGATION_MAX_FILL) {
                    let credit = reserve.min(work.saturating_mul(16));
                    reserve -= credit;
                    budget = budget.saturating_add(credit);
                    for row in affected {
                        row_maxima[row] = 0.0;
                    }
                    changed = true;
                }
            }
            if !batch_attempted && budget < 4 {
                break;
            }
        }
        (LoopOutcome::Continue, changed)
    }
}
