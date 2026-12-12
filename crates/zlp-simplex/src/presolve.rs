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

//! Fast, numerically robust LP Presolve & Postsolve module (zero external dependencies).

mod aggregate;
mod dependent_eq;
mod folding;
mod parallel;
mod pass_manager;
mod postsolve;

#[cfg(test)]
mod tests;

pub use pass_manager::{
    PassPolicy, PassRecord, PassStatus, PassTier, PresolveConfig, PresolvePass, PresolvePassId,
    PresolvePassManager,
};

use crate::dual_row::INF;
use crate::ipm_form::ProductSum;
use crate::mps::LpModel;
use crate::vector::Bounds;
use parallel::ParallelAxis;
#[cfg(test)]
use postsolve::supported_row_prices;
use postsolve::{LiftedBound, PostsolveOp};
pub use postsolve::{PostsolveData, original_solution_metrics, verify_postsolve};
use std::collections::VecDeque;
use std::sync::Arc;
use std::time::Instant;

fn expired(deadline: Option<Instant>) -> bool {
    deadline.is_some_and(|end| Instant::now() >= end)
}

const INF_THRESH: f64 = INF * 0.5;
const FIX_TOL: f64 = 1e-12;
const FEAS_TOL: f64 = 1e-7;
const COST_TOL: f64 = 1e-10;
const IMPLIED_MARGIN: f64 = 1e-12;
const MIN_COEFF_IMPLIED: f64 = 1e-6;
const MAX_NNZ_IMPLIED: usize = 20;
const AGGREGATION_PIVOT_THRESHOLD: f64 = 1e-3;
/// Every accepted substitution must respect this net matrix-growth budget.
const AGGREGATION_MAX_FILL: isize = 0;

#[inline]
fn has_lb(v: f64) -> bool {
    v > -INF_THRESH
}

#[inline]
fn has_ub(v: f64) -> bool {
    v < INF_THRESH
}

/// A bound multiplier belongs to the side that actually narrowed the domain.
#[derive(Clone, Copy, Debug)]
struct TightenedSides {
    lower: bool,
    upper: bool,
}

impl TightenedSides {
    fn owns(self, price: f64) -> bool {
        (price > 0.0 && self.lower) || (price < 0.0 && self.upper)
    }
}

/// Round only after cancellation in the affine inverse and in c - A^T y.
/// A lost low bit can change the sign of a price on a one-sided column.
fn residual_sum(base: f64, terms: impl Iterator<Item = (f64, f64)>) -> ProductSum {
    let mut sum = ProductSum::default();
    sum.add_product(1.0, base);
    for (a, v) in terms {
        sum.add_product(-a, v);
    }
    sum
}

#[derive(Clone, Copy, Debug)]
enum PriceRounding {
    Nearest,
    NonnegativeResidual,
    NonpositiveResidual,
}

impl PriceRounding {
    fn for_bounds(lb: f64, ub: f64) -> Self {
        match (has_lb(lb), has_ub(ub)) {
            (true, false) => Self::NonnegativeResidual,
            (false, true) => Self::NonpositiveResidual,
            _ => Self::Nearest,
        }
    }
}

/// Even a one-ulp negative price has no supporting bound on a column
/// unbounded above. Check the exact numerator minus the rounded product.
fn pivot_price(mut numerator: ProductSum, pivot: f64, rounding: PriceRounding) -> f64 {
    let mut price = numerator.value() / pivot;
    if matches!(rounding, PriceRounding::Nearest) || !price.is_finite() {
        return price;
    }
    numerator.add_product(-pivot, price);
    loop {
        let residual = numerator.value();
        match rounding {
            PriceRounding::NonnegativeResidual if residual < 0.0 => (),
            PriceRounding::NonpositiveResidual if residual > 0.0 => (),
            _ => return price,
        }
        let next = if (residual > 0.0) == (pivot > 0.0) {
            price.next_up()
        } else {
            price.next_down()
        };
        if !next.is_finite() {
            return next;
        }
        numerator.add_product(pivot, price - next);
        price = next;
    }
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

/// A rounded product can agree with a near-parallel coefficient on every
/// entry. FMA tests the real product error, provided its low bits cannot
/// underflow: a product of two binary64 significands has at most 106 bits.
fn exact_product(a: f64, b: f64, expected: f64) -> bool {
    if !a.is_finite() || !b.is_finite() || !expected.is_finite() {
        return false;
    }
    if a.abs() == 1.0 || b.abs() == 1.0 || a == 0.0 || b == 0.0 {
        return a * b == expected;
    }
    expected.abs() >= f64::MIN_POSITIVE * (1u64 << 54) as f64 && a.mul_add(b, -expected) == 0.0
}

/// FastTwoSum: accept only exactly representable endpoint translations.
fn exact_sum(a: f64, b: f64) -> Option<f64> {
    let (large, small) = if a.abs() >= b.abs() { (a, b) } else { (b, a) };
    let sum = large + small;
    (sum.is_finite() && sum - large == small).then_some(sum)
}

/// Check feasibility of an empty row `rl <= 0 <= ru`.
#[inline]
fn empty_row_feasible(rl: f64, ru: f64) -> bool {
    !(has_lb(rl) && rl > FEAS_TOL) && !(has_ub(ru) && ru < -FEAS_TOL)
}

/// Validate `[lb, ub]`, clamping tiny inversions within `FEAS_TOL` to their midpoint.
#[inline]
fn clamp_interval(lb: &mut f64, ub: &mut f64) -> bool {
    if has_lb(*lb) && has_ub(*ub) && *lb > *ub {
        if *lb > *ub + FEAS_TOL {
            return false;
        }
        let m = 0.5 * (*lb + *ub);
        *lb = m;
        *ub = m;
    }
    true
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, serde::Serialize, serde::Deserialize)]
pub enum PresolveStatus {
    Reduced,      // Reduced model ready to solve
    EmptyOptimal, // All variables eliminated; optimal solution already known via postsolve(&[])
    Infeasible,
    Unbounded,
}

#[derive(Clone, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct PresolveStats {
    pub orig_rows: usize,
    pub orig_cols: usize,
    pub orig_nnz: usize,
    pub red_rows: usize,
    pub red_cols: usize,
    pub red_nnz: usize,
    pub fixed_cols: usize,
    pub singleton_rows: usize,
    pub forcing_rows: usize,
    pub redundant_rows: usize,
    pub empty_rows: usize,
    pub empty_cols: usize,
    pub dual_fixed_cols: usize,
    pub doubleton_eqs: usize,
    pub aggregations: usize,
    pub aggregation_rejected_bounds: usize,
    pub aggregation_rejected_pivot: usize,
    pub aggregation_rejected_fill: usize,
    pub aggregation_rejected_numerical: usize,
    pub parallel_rows: usize,
    pub parallel_cols: usize,
    pub time_secs: f64,
    #[serde(skip)]
    pub pass_stats: Vec<PassRecord>,
}

pub struct PresolveResult {
    pub status: PresolveStatus,
    pub reduced_model: LpModel,
    pub postsolve: PostsolveData,
    pub stats: PresolveStats,
}

#[derive(Clone, Copy, Debug)]
struct Entry {
    row: u32,
    col: u32,
    row_pos: u32,
    col_pos: u32,
    val: f64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LoopOutcome {
    Continue,
    TimeLimit,
    Infeasible,
    Unbounded,
}

struct Presolver {
    deadline: Option<Instant>,
    /// Bound coefficient visits for binding-face proofs and substitution plans.
    substitution_scan_budget: usize,
    bound_propagation_budget: usize,
    /// Bound repeated activity re-scans of wide rows (`nnz > 256`) during queue cascades.
    row_activity_budget: usize,
    name: String,
    num_row: usize,
    num_col: usize,
    obj_offset: ProductSum,
    col_cost: Vec<f64>,
    col_bounds: Vec<Bounds>,
    row_bounds: Vec<Bounds>,

    active_rows: usize,
    active_cols: usize,
    local_queue_enabled: bool,
    row_active: Vec<bool>,
    col_active: Vec<bool>,

    entries: Vec<Entry>,
    free_entries: Vec<u32>,
    row_entries: Vec<Vec<u32>>,
    col_entries: Vec<Vec<u32>>,
    /// Reusable dense lookup scratch (`u32::MAX` = absent) for `aggregate()`.
    col_entry_scratch: Vec<u32>,

    row_in_queue: Vec<bool>,
    col_in_queue: Vec<bool>,
    row_queue: VecDeque<u32>,
    col_queue: VecDeque<u32>,

    ops: Vec<PostsolveOp>,
    stats: PresolveStats,
}

impl Presolver {
    fn from_model(model: &LpModel, deadline: Option<Instant>) -> Option<Self> {
        if expired(deadline) {
            return None;
        }
        let num_row = model.num_row;
        let num_col = model.num_col;
        let orig_nnz = model.a_index.len();

        let mut row_counts = vec![0usize; num_row];
        for block in model.a_index.chunks(4096) {
            if expired(deadline) {
                return None;
            }
            for &r in block {
                row_counts[r] += 1;
            }
        }
        let mut row_entries: Vec<Vec<u32>> =
            row_counts.into_iter().map(Vec::with_capacity).collect();
        let mut col_entries: Vec<Vec<u32>> = Vec::with_capacity(num_col);
        let mut entries = Vec::with_capacity(orig_nnz);

        for c in 0..num_col {
            if c % 256 == 0 && expired(deadline) {
                return None;
            }
            let start = model.a_start[c];
            let end = model.a_start[c + 1];
            let mut cvec = Vec::with_capacity(end - start);
            for k in start..end {
                let r = model.a_index[k];
                let v = model.a_value[k];
                if v == 0.0 {
                    continue;
                }
                let e = entries.len() as u32;
                let rpos = row_entries[r].len() as u32;
                let cpos = cvec.len() as u32;
                entries.push(Entry {
                    row: r as u32,
                    col: c as u32,
                    row_pos: rpos,
                    col_pos: cpos,
                    val: v,
                });
                row_entries[r].push(e);
                cvec.push(e);
            }
            col_entries.push(cvec);
        }

        let mut row_queue = VecDeque::with_capacity(num_row);
        for r in 0..num_row {
            row_queue.push_back(r as u32);
        }
        let mut col_queue = VecDeque::with_capacity(num_col);
        for c in 0..num_col {
            col_queue.push_back(c as u32);
        }

        let stats = PresolveStats {
            orig_rows: num_row,
            orig_cols: num_col,
            orig_nnz,
            ..Default::default()
        };

        let substitution_scan_budget = if orig_nnz > 1_000_000 {
            orig_nnz.saturating_mul(4).min(8_000_000)
        } else {
            orig_nnz.saturating_mul(4)
        };
        let row_activity_budget = orig_nnz
            .saturating_mul(16)
            .min(32_000_000)
            .max(orig_nnz.saturating_mul(2))
            .max(1_000_000);

        Some(Self {
            deadline,
            substitution_scan_budget,
            bound_propagation_budget: orig_nnz.saturating_mul(16),
            row_activity_budget,
            name: model.name.clone(),
            num_row,
            num_col,
            obj_offset: residual_sum(model.obj_offset, std::iter::empty()),
            col_cost: model.col_cost.clone(),
            col_bounds: model
                .col_lb
                .iter()
                .zip(&model.col_ub)
                .map(|(&lb, &ub)| Bounds::new(lb, ub))
                .collect(),
            row_bounds: model
                .row_lb
                .iter()
                .zip(&model.row_ub)
                .map(|(&lb, &ub)| Bounds::new(lb, ub))
                .collect(),
            active_rows: num_row,
            active_cols: num_col,
            local_queue_enabled: true,
            row_active: vec![true; num_row],
            col_active: vec![true; num_col],
            entries,
            free_entries: Vec::new(),
            row_entries,
            col_entries,
            col_entry_scratch: Vec::new(),
            row_in_queue: vec![true; num_row],
            col_in_queue: vec![true; num_col],
            row_queue,
            col_queue,
            ops: Vec::new(),
            stats,
        })
    }

    #[inline]
    fn enqueue_row(&mut self, r: u32) {
        let ru = r as usize;
        if self.row_active[ru] && !self.row_in_queue[ru] {
            self.row_in_queue[ru] = true;
            self.row_queue.push_back(r);
        }
    }

    #[inline]
    fn enqueue_col(&mut self, c: u32) {
        let cu = c as usize;
        if self.col_active[cu] && !self.col_in_queue[cu] {
            self.col_in_queue[cu] = true;
            self.col_queue.push_back(c);
        }
    }

    fn enqueue_rows_of_col(&mut self, c: usize) {
        let len = self.col_entries[c].len();
        for i in 0..len {
            let e = self.col_entries[c][i];
            let r = self.entries[e as usize].row;
            self.enqueue_row(r);
        }
    }

    fn enqueue_cols_of_row(&mut self, r: usize) {
        let len = self.row_entries[r].len();
        for i in 0..len {
            let e = self.row_entries[r][i];
            let c = self.entries[e as usize].col;
            self.enqueue_col(c);
        }
    }

    #[inline]
    fn add_entry(&mut self, r: u32, c: u32, val: f64) {
        let ru = r as usize;
        let cu = c as usize;
        let rpos = self.row_entries[ru].len() as u32;
        let cpos = self.col_entries[cu].len() as u32;
        let entry = Entry {
            row: r,
            col: c,
            row_pos: rpos,
            col_pos: cpos,
            val,
        };
        let e = if let Some(idx) = self.free_entries.pop() {
            self.entries[idx as usize] = entry;
            idx
        } else {
            let idx = self.entries.len() as u32;
            self.entries.push(entry);
            idx
        };
        self.row_entries[ru].push(e);
        self.col_entries[cu].push(e);
    }

    #[inline]
    fn remove_entry(&mut self, e: u32) {
        let entry = self.entries[e as usize];
        let r = entry.row as usize;
        let c = entry.col as usize;
        let rpos = entry.row_pos as usize;
        let cpos = entry.col_pos as usize;

        let rvec = &mut self.row_entries[r];
        let last_e = rvec.pop().unwrap();
        if rpos < rvec.len() {
            rvec[rpos] = last_e;
            self.entries[last_e as usize].row_pos = rpos as u32;
        }

        let cvec = &mut self.col_entries[c];
        let last_e = cvec.pop().unwrap();
        if cpos < cvec.len() {
            cvec[cpos] = last_e;
            self.entries[last_e as usize].col_pos = cpos as u32;
        }

        self.free_entries.push(e);
    }

    fn find_entry(&self, r: u32, c: u32) -> Option<u32> {
        let ru = r as usize;
        let cu = c as usize;
        if self.row_entries[ru].len() <= self.col_entries[cu].len() {
            for &e in &self.row_entries[ru] {
                if self.entries[e as usize].col == c {
                    return Some(e);
                }
            }
        } else {
            for &e in &self.col_entries[cu] {
                if self.entries[e as usize].row == r {
                    return Some(e);
                }
            }
        }
        None
    }

    fn delete_row(&mut self, r: usize) {
        debug_assert!(self.row_active[r]);
        self.row_active[r] = false;
        self.active_rows -= 1;
        while let Some(&e) = self.row_entries[r].last() {
            let c = self.entries[e as usize].col;
            self.remove_entry(e);
            self.enqueue_col(c);
        }
    }

    fn delete_col(&mut self, c: usize) {
        debug_assert!(self.col_active[c]);
        self.col_active[c] = false;
        self.active_cols -= 1;
        while let Some(&e) = self.col_entries[c].last() {
            let r = self.entries[e as usize].row;
            self.remove_entry(e);
            self.enqueue_row(r);
        }
    }

    fn row_terms(&self, r: usize) -> Vec<(u32, f64)> {
        self.row_entries[r]
            .iter()
            .map(|&e| {
                let entry = self.entries[e as usize];
                (entry.col, entry.val)
            })
            .collect()
    }

    /// Fix column `c` to `val`, adjust RHS & obj_offset, delete column, record postsolve.
    fn fix_col(&mut self, c: usize, val: f64) {
        debug_assert!(self.col_active[c]);
        let cost = self.col_cost[c];
        let column = self.col_entries[c]
            .iter()
            .map(|&e| {
                let ent = self.entries[e as usize];
                (ent.row, ent.val)
            })
            .collect();
        self.obj_offset.add_product(cost, val);
        if val != 0.0 {
            let len = self.col_entries[c].len();
            for i in 0..len {
                let e = self.col_entries[c][i];
                let entry = self.entries[e as usize];
                let r = entry.row as usize;
                let delta = entry.val * val;
                let rb = &mut self.row_bounds[r];
                if rb.has_lb() {
                    rb.lb -= delta;
                }
                if rb.has_ub() {
                    rb.ub -= delta;
                }
            }
        }
        self.delete_col(c);
        self.ops.push(PostsolveOp::FixCol {
            col: c as u32,
            val,
            cost,
            column,
        });
    }

    /// Tighten column `c` lower and/or upper bounds. Returns `false` if infeasible.
    fn tighten_col_bounds(
        &mut self,
        c: usize,
        new_lb: f64,
        new_ub: f64,
        changed: &mut bool,
    ) -> bool {
        let b = &mut self.col_bounds[c];
        if has_lb(new_lb) && new_lb > b.lb {
            b.lb = new_lb;
            if !clamp_interval(&mut b.lb, &mut b.ub) {
                return false;
            }
            *changed = true;
        }
        if has_ub(new_ub) && new_ub < b.ub {
            b.ub = new_ub;
            if !clamp_interval(&mut b.lb, &mut b.ub) {
                return false;
            }
            *changed = true;
        }
        true
    }

    fn initial_bound_check(&mut self) -> bool {
        self.col_bounds
            .iter_mut()
            .chain(&mut self.row_bounds)
            .all(|b| clamp_interval(&mut b.lb, &mut b.ub))
    }

    #[inline]
    fn is_eq_row(&self, r: usize) -> bool {
        let rb = self.row_bounds[r];
        rb.is_boxed() && rb.is_fixed()
    }

    /// Recheck a binding activity in exact binary64 arithmetic. Even an apparent
    /// equality can hide positive slack when a small term is rounded away.
    fn exact_activity(&self, r: usize, maximum: bool) -> Option<f64> {
        self.row_entries[r].iter().try_fold(0.0, |sum, &e| {
            let entry = self.entries[e as usize];
            let b = self.col_bounds[entry.col as usize];
            let value = if (entry.val > 0.0) == maximum {
                b.has_ub().then_some(b.ub)?
            } else {
                b.has_lb().then_some(b.lb)?
            };
            let term = entry.val * value;
            exact_product(entry.val, value, term).then_some(())?;
            exact_sum(sum, term)
        })
    }

    /// Process a single row from the queue: Rules 1, 4, 5.
    fn process_row(&mut self, r: usize) -> (LoopOutcome, bool) {
        if !self.row_active[r] {
            return (LoopOutcome::Continue, false);
        }
        let nnz = self.row_entries[r].len();
        let rb = self.row_bounds[r];
        let (rl, ru) = (rb.lb, rb.ub);

        // Rule 1: Empty row
        if nnz == 0 {
            if !empty_row_feasible(rl, ru) {
                return (LoopOutcome::Infeasible, false);
            }
            self.delete_row(r);
            self.stats.empty_rows += 1;
            return (LoopOutcome::Continue, true);
        }

        // Rule 4: Singleton row
        if nnz == 1 {
            let entry = self.entries[self.row_entries[r][0] as usize];
            let (c, a) = (entry.col as usize, entry.val);
            if a == 0.0 {
                if !empty_row_feasible(rl, ru) {
                    return (LoopOutcome::Infeasible, false);
                }
                self.delete_row(r);
                self.stats.empty_rows += 1;
                return (LoopOutcome::Continue, true);
            }
            let (lo_src, hi_src) = if a > 0.0 { (rl, ru) } else { (ru, rl) };
            let new_lb = if (a > 0.0 && has_lb(lo_src)) || (a < 0.0 && has_ub(lo_src)) {
                lo_src / a
            } else {
                -INF
            };
            let new_ub = if (a > 0.0 && has_ub(hi_src)) || (a < 0.0 && has_lb(hi_src)) {
                hi_src / a
            } else {
                INF
            };
            let cb = self.col_bounds[c];
            let (lb, ub) = (cb.lb, cb.ub);
            let mut changed = false;
            if !self.tighten_col_bounds(c, new_lb, new_ub, &mut changed) {
                return (LoopOutcome::Infeasible, false);
            }
            self.delete_row(r);
            self.stats.singleton_rows += 1;
            if changed {
                self.ops.push(PostsolveOp::RestoreBound {
                    rounding: if new_ub == lb && new_ub < ub {
                        PriceRounding::NonnegativeResidual
                    } else if new_lb == ub && new_lb > lb {
                        PriceRounding::NonpositiveResidual
                    } else {
                        PriceRounding::for_bounds(lb, ub)
                    },
                    col: c as u32,
                    row: r as u32,
                    sides: TightenedSides {
                        lower: new_lb > lb,
                        upper: new_ub < ub,
                    },
                    terms: Arc::from([(c as u32, a)]),
                });
                self.enqueue_col(c as u32);
                self.enqueue_rows_of_col(c);
            }
            return (LoopOutcome::Continue, true);
        }

        // Rule 5: Row activity bounds (infeasibility, forcing, redundancy, implied bounds)
        if !has_lb(rl) && !has_ub(ru) {
            self.delete_row(r);
            self.stats.redundant_rows += 1;
            return (LoopOutcome::Continue, true);
        }

        // Guard repeated re-scans of wide rows during column-deletion cascades;
        // initial budget is at least `2 * orig_nnz` so every row is scanned at
        // least twice, while empty/singleton/unbounded rules above stay O(1).
        if nnz > 256 {
            if nnz > self.row_activity_budget {
                return (LoopOutcome::Continue, false);
            }
            self.row_activity_budget -= nnz;
        }

        let mut min_act = 0.0f64;
        let mut max_act = 0.0f64;
        let mut min_inf = 0u32;
        let mut max_inf = 0u32;

        for &e in &self.row_entries[r] {
            let entry = self.entries[e as usize];
            let a = entry.val;
            let b = self.col_bounds[entry.col as usize];
            let (lb, ub) = (b.lb, b.ub);
            if a > 0.0 {
                if has_lb(lb) {
                    min_act += a * lb;
                } else {
                    min_inf += 1;
                }
                if has_ub(ub) {
                    max_act += a * ub;
                } else {
                    max_inf += 1;
                }
            } else {
                if has_ub(ub) {
                    min_act += a * ub;
                } else {
                    min_inf += 1;
                }
                if has_lb(lb) {
                    max_act += a * lb;
                } else {
                    max_inf += 1;
                }
            }
        }

        // Infeasibility check
        if min_inf == 0 && has_ub(ru) && min_act > ru + FEAS_TOL {
            return (LoopOutcome::Infeasible, false);
        }
        if max_inf == 0 && has_lb(rl) && max_act < rl - FEAS_TOL {
            return (LoopOutcome::Infeasible, false);
        }

        // Keep row deletion substantially tighter than solver feasibility checks.
        let lb_redundant = !has_lb(rl) || (min_inf == 0 && min_act >= rl);
        let ub_redundant = !has_ub(ru) || (max_inf == 0 && max_act <= ru);
        if lb_redundant && ub_redundant {
            self.delete_row(r);
            self.stats.redundant_rows += 1;
            return (LoopOutcome::Continue, true);
        }

        // A positive slack allows motion, whose objective value can be
        // arbitrarily large even when the slack is below feasibility tolerance.
        let force_min = min_inf == 0
            && has_ub(ru)
            && min_act == ru
            && self.exact_activity(r, false) == Some(ru);
        let force_max =
            max_inf == 0 && has_lb(rl) && max_act == rl && self.exact_activity(r, true) == Some(rl);
        if force_min || force_max {
            let mut to_fix = Vec::with_capacity(nnz);
            for &e in &self.row_entries[r] {
                let entry = self.entries[e as usize];
                let c = entry.col as usize;
                let b = self.col_bounds[c];
                let target = if (entry.val > 0.0) == force_min {
                    b.lb
                } else {
                    b.ub
                };
                to_fix.push((c, target));
            }
            let terms = self.row_entries[r]
                .iter()
                .map(|&e| {
                    let ent = self.entries[e as usize];
                    let c = ent.col as usize;
                    (ent.col, ent.val, self.col_bounds[c].is_fixed())
                })
                .collect();
            self.ops.push(PostsolveOp::RestoreForcingRow {
                row: r as u32,
                minimum: force_min,
                terms,
            });
            self.delete_row(r);
            self.stats.forcing_rows += 1;
            for (c, target) in to_fix {
                if self.col_active[c] {
                    let mut changed = false;
                    if !self.tighten_col_bounds(c, target, target, &mut changed) {
                        return (LoopOutcome::Infeasible, false);
                    }
                    self.enqueue_col(c as u32);
                    if changed {
                        self.enqueue_rows_of_col(c);
                    }
                }
            }
            return (LoopOutcome::Continue, true);
        }

        // Relax one-sided redundant bound on ranged rows (unlocks dual fixing)
        let mut progress = false;
        if has_lb(rl) && has_ub(ru) && (ru - rl) > FIX_TOL {
            if min_inf == 0 && min_act >= rl {
                self.row_bounds[r].lb = -INF;
                self.enqueue_cols_of_row(r);
                progress = true;
            } else if max_inf == 0 && max_act <= ru {
                self.row_bounds[r].ub = INF;
                self.enqueue_cols_of_row(r);
                progress = true;
            }
        }

        // Implied variable bounds when row_nnz <= MAX_NNZ_IMPLIED
        if nnz <= MAX_NNZ_IMPLIED
            && nnz <= self.bound_propagation_budget
            && ((has_ub(ru) && min_inf <= 1) || (has_lb(rl) && max_inf <= 1))
        {
            self.bound_propagation_budget -= nnz;
            let mut updates: Vec<(usize, Option<f64>, Option<f64>)> = Vec::new();
            for &e in &self.row_entries[r] {
                let entry = self.entries[e as usize];
                let c = entry.col as usize;
                let a = entry.val;
                if a.abs() < MIN_COEFF_IMPLIED {
                    continue;
                }
                let b = self.col_bounds[c];
                let (lb, ub) = (b.lb, b.ub);
                let mut imp_lb_opt = None;
                let mut imp_ub_opt = None;

                for (active, rhs, inf_cnt, act, use_min) in [
                    (has_ub(ru) && min_inf <= 1, ru, min_inf, min_act, true),
                    (has_lb(rl) && max_inf <= 1, rl, max_inf, max_act, false),
                ] {
                    if !active {
                        continue;
                    }
                    let use_lb_term = (a > 0.0) == use_min;
                    let term_bound = if use_lb_term { lb } else { ub };
                    let contrib_inf = if use_lb_term {
                        !has_lb(lb)
                    } else {
                        !has_ub(ub)
                    };
                    if inf_cnt != 0 && !(inf_cnt == 1 && contrib_inf) {
                        continue;
                    }
                    let rest = if contrib_inf {
                        act
                    } else {
                        act - a * term_bound
                    };
                    if use_lb_term {
                        let imp_ub = (rhs - rest) / a + IMPLIED_MARGIN;
                        let thresh = if has_ub(ub) {
                            ub - 1e-7 * (1.0 + ub.abs().min(1e10))
                        } else {
                            INF_THRESH
                        };
                        if imp_ub < thresh {
                            imp_ub_opt = Some(imp_ub_opt.map_or(imp_ub, |p: f64| p.min(imp_ub)));
                        }
                    } else {
                        let imp_lb = (rhs - rest) / a - IMPLIED_MARGIN;
                        let thresh = if has_lb(lb) {
                            lb + 1e-7 * (1.0 + lb.abs().min(1e10))
                        } else {
                            -INF_THRESH
                        };
                        if imp_lb > thresh {
                            imp_lb_opt = Some(imp_lb_opt.map_or(imp_lb, |p: f64| p.max(imp_lb)));
                        }
                    }
                }

                if imp_lb_opt.is_some() || imp_ub_opt.is_some() {
                    updates.push((c, imp_lb_opt, imp_ub_opt));
                }
            }

            if updates.is_empty() {
                return (LoopOutcome::Continue, progress);
            }
            let bound_terms: Arc<[(u32, f64)]> = self.row_terms(r).into();
            for (c, imp_lb_opt, imp_ub_opt) in updates {
                // Queue fan-out is also work, especially for dense columns.
                let degree = self.col_entries[c].len();
                if degree > self.bound_propagation_budget {
                    continue;
                }
                self.bound_propagation_budget -= degree;
                let old_b = self.col_bounds[c];
                let (old_lb, old_ub) = (old_b.lb, old_b.ub);
                let mut changed = false;
                if !self.tighten_col_bounds(
                    c,
                    imp_lb_opt.unwrap_or(-INF),
                    imp_ub_opt.unwrap_or(INF),
                    &mut changed,
                ) {
                    return (LoopOutcome::Infeasible, false);
                }
                if changed {
                    self.ops.push(PostsolveOp::RestoreBound {
                        rounding: PriceRounding::for_bounds(old_lb, old_ub),
                        col: c as u32,
                        sides: TightenedSides {
                            lower: imp_lb_opt.is_some_and(|lb| lb > old_lb),
                            upper: imp_ub_opt.is_some_and(|ub| ub < old_ub),
                        },
                        row: r as u32,
                        terms: Arc::clone(&bound_terms),
                    });
                    progress = true;
                    self.enqueue_col(c as u32);
                    self.enqueue_rows_of_col(c);
                }
            }
        }

        (LoopOutcome::Continue, progress)
    }

    /// An improving direction proves unboundedness only after feasibility is
    /// established. Leave it for simplex while any row remains unresolved.
    fn ray_outcome(&self) -> LoopOutcome {
        if self.active_rows != 0 {
            LoopOutcome::Continue
        } else {
            LoopOutcome::Unbounded
        }
    }

    /// Process a single column from the queue: Rules 2, 3, 6a, 6b.
    fn process_col(&mut self, c: usize) -> (LoopOutcome, bool) {
        if !self.col_active[c] {
            return (LoopOutcome::Continue, false);
        }
        let cb = self.col_bounds[c];
        let (lb, ub) = (cb.lb, cb.ub);

        // Rule 3: Fixed column
        let width = ub - lb;
        if has_lb(lb)
            && has_ub(ub)
            && (lb == ub
                || ((0.0..=FIX_TOL).contains(&width)
                    && self.col_cost[c].abs() * width <= 1e-12
                    && self.col_entries[c]
                        .iter()
                        .all(|&e| self.entries[e as usize].val.abs() * width <= 1e-12)))
        {
            let val = lb + 0.5 * width;
            self.fix_col(c, val);
            self.stats.fixed_cols += 1;
            return (LoopOutcome::Continue, true);
        }

        let nnz = self.col_entries[c].len();
        let cost = self.col_cost[c];

        // Rule 2: Empty column
        if nnz == 0 {
            let val = if cost > 0.0 {
                if !has_lb(lb) {
                    return (self.ray_outcome(), false);
                }
                lb
            } else if cost < 0.0 {
                if !has_ub(ub) {
                    return (self.ray_outcome(), false);
                }
                ub
            } else if has_lb(lb) && has_ub(ub) {
                0.0f64.clamp(lb, ub)
            } else if has_lb(lb) {
                lb.max(0.0)
            } else if has_ub(ub) {
                ub.min(0.0)
            } else {
                0.0
            };
            self.fix_col(c, val);
            self.stats.empty_cols += 1;
            return (LoopOutcome::Continue, true);
        }

        // Rule 6a: A singleton can use the same checked substitution without
        // waiting for the global candidate pass. A doubleton equality transfers
        // bounds directly onto its partner in O(1) without scanning or budget.
        if nnz == 1 {
            let entry = self.entries[self.col_entries[c][0] as usize];
            let r = entry.row as usize;
            let row_len = self.row_entries[r].len();
            if self.is_eq_row(r) && row_len >= 2 {
                let rhs = self.row_bounds[r].lb;
                if row_len == 2 {
                    if self.aggregate(r, c, rhs, AGGREGATION_MAX_FILL) {
                        self.stats.dual_fixed_cols += 1;
                        return (LoopOutcome::Continue, true);
                    }
                } else if row_len <= self.substitution_scan_budget {
                    self.substitution_scan_budget -= row_len;
                    if (!has_lb(lb) || self.row_implies_bound(entry, (rhs, rhs), true, lb))
                        && (!has_ub(ub) || self.row_implies_bound(entry, (rhs, rhs), false, ub))
                        && self.aggregate(r, c, rhs, AGGREGATION_MAX_FILL)
                    {
                        self.stats.dual_fixed_cols += 1;
                        return (LoopOutcome::Continue, true);
                    }
                }
            }
        }

        // Rule 6b: Dual fixing
        let mut can_fix_lb = cost >= 0.0;
        let mut can_fix_ub = cost <= 0.0;
        if can_fix_lb || can_fix_ub {
            for &e in &self.col_entries[c] {
                let entry = self.entries[e as usize];
                let rb = self.row_bounds[entry.row as usize];
                let a = entry.val;
                if a > 0.0 {
                    if rb.has_lb() {
                        can_fix_lb = false;
                    }
                    if rb.has_ub() {
                        can_fix_ub = false;
                    }
                } else {
                    if rb.has_ub() {
                        can_fix_lb = false;
                    }
                    if rb.has_lb() {
                        can_fix_ub = false;
                    }
                }
                if !can_fix_lb && !can_fix_ub {
                    break;
                }
            }
            if can_fix_lb {
                if has_lb(lb) {
                    self.fix_col(c, lb);
                    self.stats.dual_fixed_cols += 1;
                    return (LoopOutcome::Continue, true);
                } else if cost > COST_TOL {
                    return (self.ray_outcome(), false);
                }
            }
            if can_fix_ub {
                if has_ub(ub) {
                    self.fix_col(c, ub);
                    self.stats.dual_fixed_cols += 1;
                    return (LoopOutcome::Continue, true);
                } else if cost < -COST_TOL {
                    return (self.ray_outcome(), false);
                }
            }
        }

        if self.try_inequality_substitution(c) {
            return (LoopOutcome::Continue, true);
        }
        (LoopOutcome::Continue, false)
    }

    /// Drain row & column queues until empty.
    fn drain_queues(&mut self) -> (LoopOutcome, bool) {
        let mut any_change = false;
        while !self.row_queue.is_empty() || !self.col_queue.is_empty() {
            while let Some(c) = self.col_queue.pop_front() {
                if expired(self.deadline) {
                    return (LoopOutcome::TimeLimit, any_change);
                }
                self.col_in_queue[c as usize] = false;
                let (out, ch) = self.process_col(c as usize);
                if out != LoopOutcome::Continue {
                    return (out, any_change);
                }
                if ch {
                    any_change = true;
                }
            }
            while let Some(r) = self.row_queue.pop_front() {
                if expired(self.deadline) {
                    return (LoopOutcome::TimeLimit, any_change);
                }
                self.row_in_queue[r as usize] = false;
                let (out, ch) = self.process_row(r as usize);
                if out != LoopOutcome::Continue {
                    return (out, any_change);
                }
                if ch {
                    any_change = true;
                }
                // Process newly queued fixed/empty cols promptly
                if !self.col_queue.is_empty() {
                    break;
                }
            }
        }
        (LoopOutcome::Continue, any_change)
    }

    /// For min c'x, a column without an upper bound implies A_j'y <= c_j.
    /// Without a lower bound it implies A_j'y >= c_j. Using just the row
    /// signs, every finite residual extremum excluding one term is zero.
    /// Count the infinite terms once per witness, including nonsingletons.
    fn run_dual_fixing(&mut self) -> (LoopOutcome, bool) {
        let mut bounds: Vec<_> = (0..self.num_row)
            .map(|r| {
                let rb = self.row_bounds[r];
                let lower = if rb.has_ub() { f64::NEG_INFINITY } else { 0.0 };
                let upper = if rb.has_lb() { f64::INFINITY } else { 0.0 };
                (lower, upper, u32::MAX, u32::MAX)
            })
            .collect();
        let mut tightened = false;
        for c in 0..self.num_col {
            if c % 256 == 0 && expired(self.deadline) {
                return (LoopOutcome::TimeLimit, false);
            }
            let cb = self.col_bounds[c];
            let le = !cb.has_ub();
            let ge = !cb.has_lb();
            if (!le && !ge) || self.col_entries[c].is_empty() {
                continue;
            }
            let unbounded = |entry: Entry| {
                let rb = self.row_bounds[entry.row as usize];
                let negative = rb.has_ub();
                let positive = rb.has_lb();
                if entry.val > 0.0 {
                    (negative, positive)
                } else {
                    (positive, negative)
                }
            };
            let mut min_inf = 0;
            let mut max_inf = 0;
            for &e in &self.col_entries[c] {
                let (lo, hi) = unbounded(self.entries[e as usize]);
                min_inf += usize::from(lo);
                max_inf += usize::from(hi);
                if (!le || min_inf > 1) && (!ge || max_inf > 1) {
                    break;
                }
            }
            if (!le || min_inf > 1) && (!ge || max_inf > 1) {
                continue;
            }
            for &e in &self.col_entries[c] {
                let entry = self.entries[e as usize];
                let (lo, hi) = unbounded(entry);
                let from_le = le && min_inf == usize::from(lo);
                let from_ge = ge && max_inf == usize::from(hi);
                let value = self.col_cost[c] / entry.val;
                if !value.is_finite() {
                    continue;
                }
                let (lower, upper, lower_source, upper_source) = &mut bounds[entry.row as usize];
                let (use_lower, use_upper) = if entry.val > 0.0 {
                    (from_ge, from_le)
                } else {
                    (from_le, from_ge)
                };
                // Round away from the feasible dual set, including underflow.
                if use_upper && value.next_up() < *upper {
                    *upper = value.next_up();
                    *upper_source = c as u32;
                    tightened = true;
                }
                if use_lower && value.next_down() > *lower {
                    *lower = value.next_down();
                    *lower_source = c as u32;
                    tightened = true;
                }
                if *lower > *upper {
                    // No feasible dual certificate; defer status to the solver.
                    return (LoopOutcome::Continue, false);
                }
            }
        }
        if !tightened {
            return (LoopOutcome::Continue, false);
        }
        let mut witnesses = vec![false; self.num_col];
        for &(_, _, lo, hi) in &bounds {
            if lo != u32::MAX {
                witnesses[lo as usize] = true;
            }
            if hi != u32::MAX {
                witnesses[hi as usize] = true;
            }
        }
        let mut changed = false;
        let mut shifted_rows = Vec::new();
        for (c, witness) in witnesses.into_iter().enumerate() {
            if c % 256 == 0 && expired(self.deadline) {
                return (LoopOutcome::TimeLimit, changed);
            }
            // Keeping all witnesses in the reduced LP makes the proof valid
            // for every returned dual, even after a batch of simultaneous fixes.
            if witness || self.col_entries[c].is_empty() {
                continue;
            }
            let (mut lo, mut hi) = (self.col_cost[c], self.col_cost[c]);
            for &e in &self.col_entries[c] {
                let entry = self.entries[e as usize];
                let (yl, yu, _, _) = bounds[entry.row as usize];
                let (min_y, max_y) = if entry.val > 0.0 { (yl, yu) } else { (yu, yl) };
                // An infinite interval endpoint always points outward. Stop
                // using an endpoint if even a finite partial sum overflows.
                if lo.is_finite() {
                    lo = (-entry.val).mul_add(max_y, lo).next_down();
                    if !lo.is_finite() {
                        lo = f64::NEG_INFINITY;
                    }
                }
                if hi.is_finite() {
                    hi = (-entry.val).mul_add(min_y, hi).next_up();
                    if !hi.is_finite() {
                        hi = f64::INFINITY;
                    }
                }
                if lo == f64::NEG_INFINITY && hi == f64::INFINITY {
                    break;
                }
            }
            let cb = self.col_bounds[c];
            let bound = if lo > COST_TOL && cb.has_lb() {
                cb.lb
            } else if hi < -COST_TOL && cb.has_ub() {
                cb.ub
            } else {
                continue;
            };
            if !self.can_shift_exactly(c, bound, &mut shifted_rows) {
                continue;
            }
            self.fix_col(c, bound);
            self.stats.dual_fixed_cols += 1;
            changed = true;
        }
        (LoopOutcome::Continue, changed)
    }

    /// A nonzero fixing must not round away a narrow row or turn an endpoint
    /// into the LP infinity sentinel. Check the arithmetic used by fix_col.
    fn can_shift_exactly(&self, c: usize, value: f64, shifted_rows: &mut Vec<u32>) -> bool {
        if value == 0.0 {
            return true;
        }
        let cost = self.col_cost[c];
        if !exact_product(cost, value, cost * value)
            || exact_sum(self.obj_offset.value(), cost * value).is_none()
        {
            return false;
        }
        shifted_rows.resize(self.num_row, u32::MAX);
        self.col_entries[c].iter().all(|&e| {
            let entry = self.entries[e as usize];
            let r = entry.row as usize;
            if shifted_rows[r] == c as u32 {
                return false;
            }
            shifted_rows[r] = c as u32;
            let delta = entry.val * value;
            let safe = |bound| exact_sum(bound, -delta).is_some_and(|b| b.abs() < INF_THRESH);
            let rb = self.row_bounds[r];
            exact_product(entry.val, value, delta)
                && (!rb.has_lb() || safe(rb.lb))
                && (!rb.has_ub() || safe(rb.ub))
        })
    }

    fn build_empty_model(&self) -> LpModel {
        LpModel {
            name: self.name.clone(),
            num_row: 0,
            num_col: 0,
            obj_offset: self.obj_offset.value(),
            col_cost: Vec::new(),
            col_lb: Vec::new(),
            col_ub: Vec::new(),
            col_is_int: Vec::new(),
            row_lb: Vec::new(),
            row_ub: Vec::new(),
            a_start: vec![0],
            a_index: Vec::new(),
            a_value: Vec::new(),
        }
    }

    fn finalize(mut self, status: PresolveStatus, start: Instant) -> Option<PresolveResult> {
        if expired(self.deadline) {
            return None;
        }
        if status == PresolveStatus::Infeasible || status == PresolveStatus::Unbounded {
            self.stats.time_secs = start.elapsed().as_secs_f64();
            let reduced_model = self.build_empty_model();
            return Some(PresolveResult {
                status,
                reduced_model,
                postsolve: PostsolveData {
                    orig_cols: self.num_col,
                    orig_rows: self.num_row,
                    red_to_orig_row: Vec::new(),
                    folded_rows: None,
                    red_to_orig_col: Vec::new(),
                    column_classes: None,
                    original_col_sides: Vec::new(),
                    ops: Vec::new(),
                    lifted_bounds: Vec::new(),
                },
                stats: self.stats,
            });
        }

        // Map active rows and active columns
        let mut orig_to_red_row = vec![u32::MAX; self.num_row];
        let mut row_lb = Vec::with_capacity(self.active_rows);
        let mut row_ub = Vec::with_capacity(self.active_rows);
        for r in 0..self.num_row {
            if r % 256 == 0 && expired(self.deadline) {
                return None;
            }
            if self.row_active[r] {
                let rb = self.row_bounds[r];
                if self.row_entries[r].is_empty() {
                    if !empty_row_feasible(rb.lb, rb.ub) {
                        return self.finalize(PresolveStatus::Infeasible, start);
                    }
                    self.delete_row(r);
                    self.stats.empty_rows += 1;
                    continue;
                }
                orig_to_red_row[r] = row_lb.len() as u32;
                row_lb.push(rb.lb);
                row_ub.push(rb.ub);
            }
        }

        let active_nnz = self.entries.len() - self.free_entries.len();
        let mut red_to_orig_col = Vec::with_capacity(self.active_cols);
        let mut col_cost = Vec::with_capacity(self.active_cols);
        let mut col_lb = Vec::with_capacity(self.active_cols);
        let mut col_ub = Vec::with_capacity(self.active_cols);
        let mut a_start = Vec::with_capacity(self.active_cols + 1);
        let mut a_index = Vec::with_capacity(active_nnz);
        let mut a_value = Vec::with_capacity(active_nnz);
        let mut col_buf: Vec<(usize, f64)> = Vec::new();

        a_start.push(0);
        for c in 0..self.num_col {
            if c % 256 == 0 && expired(self.deadline) {
                return None;
            }
            if !self.col_active[c] {
                continue;
            }
            red_to_orig_col.push(c as u32);
            col_cost.push(self.col_cost[c]);
            let cb = self.col_bounds[c];
            col_lb.push(cb.lb);
            col_ub.push(cb.ub);
            col_buf.clear();
            for &e in &self.col_entries[c] {
                let ent = self.entries[e as usize];
                let red_r = orig_to_red_row[ent.row as usize];
                debug_assert_ne!(red_r, u32::MAX);
                col_buf.push((red_r as usize, ent.val));
            }
            if !col_buf.windows(2).all(|w| w[0].0 < w[1].0) {
                col_buf.sort_unstable_by_key(|&(r, _)| r);
            }
            for &(r, v) in &col_buf {
                a_index.push(r);
                a_value.push(v);
            }
            a_start.push(a_index.len());
        }

        let red_rows = row_lb.len();
        let red_cols = red_to_orig_col.len();
        let red_nnz = a_index.len();
        let final_status = if red_cols == 0 {
            PresolveStatus::EmptyOptimal
        } else {
            PresolveStatus::Reduced
        };

        self.stats.red_rows = red_rows;
        self.stats.red_cols = red_cols;
        self.stats.red_nnz = red_nnz;
        self.stats.time_secs = start.elapsed().as_secs_f64();

        let reduced_model = LpModel {
            name: self.name,
            num_row: red_rows,
            num_col: red_cols,
            obj_offset: self.obj_offset.value(),
            col_cost,
            col_lb,
            col_ub,
            col_is_int: vec![false; red_cols],
            row_lb,
            row_ub,
            a_start,
            a_index,
            a_value,
        };

        // A reduced point may lie just outside a retained bound. An inverse
        // with coefficient 500 would turn a 1e-9 excursion into 5e-7.
        // Correct such inputs before replaying any dependent equations.
        let mut gain = vec![0.0_f64; self.num_col];
        for op in &self.ops {
            if let PostsolveOp::SubstCol {
                col,
                terms,
                pivot_a,
                ..
            } = op
            {
                let cb = self.col_bounds[*col as usize];
                if cb.has_lb() || cb.has_ub() {
                    for &(k, a) in terms {
                        gain[k as usize] = gain[k as usize].max((a / pivot_a).abs());
                    }
                }
            }
        }
        let mut lifted_bounds = Vec::new();
        for (j, &col) in red_to_orig_col.iter().enumerate() {
            if gain[col as usize] <= 1.0 {
                continue;
            }
            let entries = reduced_model.a_start[j]..reduced_model.a_start[j + 1];
            let scale = reduced_model.a_value[entries]
                .iter()
                .fold(1.0_f64, |m, a| m.max(a.abs()));
            if gain[col as usize] > scale {
                lifted_bounds.push(LiftedBound {
                    col,
                    lower: reduced_model.col_lb[j],
                    upper: reduced_model.col_ub[j],
                    max_correction: 1e-8 / scale,
                });
            }
        }
        let postsolve = PostsolveData {
            lifted_bounds,
            orig_cols: self.num_col,
            orig_rows: self.num_row,
            red_to_orig_row: orig_to_red_row
                .iter()
                .enumerate()
                .filter_map(|(r, &i)| (i != u32::MAX).then_some(r as u32))
                .collect(),
            folded_rows: None,
            red_to_orig_col,
            column_classes: None,
            original_col_sides: Vec::new(),
            ops: self.ops,
        };

        Some(PresolveResult {
            status: final_status,
            reduced_model,
            postsolve,
            stats: self.stats,
        })
    }

    #[cfg(test)]
    fn run(self, start: Instant) -> Option<PresolveResult> {
        self.run_with_config(&PresolveConfig::new(), start)
    }

    fn run_with_config(
        mut self,
        config: &PresolveConfig,
        start: Instant,
    ) -> Option<PresolveResult> {
        let status = self.reduce_with_config(config);
        let status = match status {
            LoopOutcome::TimeLimit => return None,
            LoopOutcome::Infeasible => PresolveStatus::Infeasible,
            LoopOutcome::Unbounded => PresolveStatus::Unbounded,
            LoopOutcome::Continue => PresolveStatus::Reduced,
        };
        self.finalize(status, start)
    }

    fn reduce_with_config(&mut self, config: &PresolveConfig) -> LoopOutcome {
        let mut manager = PresolvePassManager::new(config.clone());
        manager.reduce(self)
    }
}

pub fn presolve(model: &LpModel) -> PresolveResult {
    presolve_with_deadline(model, None).expect("unlimited presolve cannot time out")
}

/// Returns None on timeout. Partially transformed models are never published.
pub fn presolve_with_deadline(
    model: &LpModel,
    deadline: Option<Instant>,
) -> Option<PresolveResult> {
    let config = PresolveConfig::from_env(pass_manager::ENV_PREFIX);
    presolve_with_config(model, &config, deadline)
}

/// Run LP presolve with explicit pass configuration and optional outer deadline.
/// Returns None on timeout. Partially transformed models are never published.
pub fn presolve_with_config(
    model: &LpModel,
    config: &PresolveConfig,
    deadline: Option<Instant>,
) -> Option<PresolveResult> {
    let start = Instant::now();
    if expired(deadline) {
        return None;
    }
    let disable_folding = std::env::var_os("ZLP_NO_FOLDING").is_some_and(|v| v != "0");
    let mut result = if !disable_folding
        && model.num_row >= 5000
        && model.num_col >= 5000
        && let Some(folded) = folding::fold(model, deadline)
    {
        let mut result =
            Presolver::from_model(&folded.model, deadline)?.run_with_config(config, start)?;
        result.postsolve.folded_rows = Some(folded.rows);
        result.postsolve.column_classes = Some(folded.column_classes);
        result.stats.orig_rows = model.num_row;
        result.stats.orig_cols = model.num_col;
        result.stats.orig_nnz = model.a_value.len();
        result
    } else {
        Presolver::from_model(model, deadline)?.run_with_config(config, start)?
    };
    result.postsolve.original_col_sides = model
        .col_lb
        .iter()
        .zip(&model.col_ub)
        .map(|(&l, &u)| (has_lb(l), has_ub(u)))
        .collect();
    Some(result)
}
