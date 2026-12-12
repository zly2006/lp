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
    COST_TOL, PriceRounding, TightenedSides, folding, has_lb, has_ub, pivot_price, residual_sum,
};
use crate::ipm_form::{ProductSum, supported_price};
use crate::mps::LpModel;
use std::sync::Arc;

#[derive(Clone, Debug)]
pub(super) enum PostsolveOp {
    /// Column `col` was fixed to `val`.
    FixCol {
        col: u32,
        val: f64,
        cost: f64,
        column: Vec<(u32, f64)>,
    },
    /// Column `col` was substituted out via a binding row side:
    /// `pivot_a * x[col] + sum_{(c, a) in terms} a * x[c] = rhs`.
    SubstCol {
        rounding: PriceRounding,
        row: u32,
        cost: f64,
        column: Vec<(u32, f64)>,
        // Retained variable sides supplied by the eliminated variable.
        keep_bounds: Option<(u32, TightenedSides)>,
        col: u32,
        rhs: f64,
        pivot_a: f64,
        terms: Vec<(u32, f64)>,
    },
    /// A forcing row fixes every nonfixed term at its minimizing or maximizing bound.
    RestoreForcingRow {
        row: u32,
        minimum: bool,
        terms: Vec<(u32, f64, bool)>,
    },
    /// Undo a bound implied by a row, including a deleted singleton.
    RestoreBound {
        rounding: PriceRounding,
        col: u32,
        sides: TightenedSides,
        row: u32,
        terms: Arc<[(u32, f64)]>,
    },
    SplitParallelRow {
        keep: u32,
        removed: u32,
        alpha: f64,
        removed_lower: bool,
        removed_upper: bool,
        keep_rounding: PriceRounding,
    },
    /// Parallel columns `c1` and `c2` were merged into `c1` with `z = x[c1] + alpha * x[c2]`.
    SplitParallelCol {
        c1: u32,
        c2: u32,
        alpha: f64,
        lb1: f64,
        ub1: f64,
        lb2: f64,
        ub2: f64,
    },
}

/// A retained column whose bound error can grow when a substitution is undone.
#[derive(Clone, Debug)]
pub(super) struct LiftedBound {
    pub(super) col: u32,
    pub(super) lower: f64,
    pub(super) upper: f64,
    pub(super) max_correction: f64,
}

#[derive(Clone, Debug, Default)]
pub struct PostsolveData {
    pub(super) orig_cols: usize,
    pub(super) orig_rows: usize,
    pub(super) red_to_orig_row: Vec<u32>,
    pub(super) folded_rows: Option<folding::FoldedRows>,
    pub(super) red_to_orig_col: Vec<u32>,
    pub(super) column_classes: Option<Vec<usize>>,
    pub(super) original_col_sides: Vec<(bool, bool)>,
    pub(super) lifted_bounds: Vec<LiftedBound>,
    pub(super) ops: Vec<PostsolveOp>,
}

/// Project roundoff on missing row sides before lifting prices. A late
/// correction would change the stationarity of already-recovered columns.
pub(super) fn supported_row_prices<'a>(
    model: &LpModel,
    supplied: &'a [f64],
) -> std::borrow::Cow<'a, [f64]> {
    let mut prices = std::borrow::Cow::Borrowed(supplied);
    for (r, &price) in supplied.iter().enumerate() {
        let unsupported =
            (price > 0.0 && !has_lb(model.row_lb[r])) || (price < 0.0 && !has_ub(model.row_ub[r]));
        if unsupported && price.abs() <= COST_TOL {
            prices.to_mut()[r] = 0.0;
        }
    }
    if let std::borrow::Cow::Owned(normalized) = &mut prices {
        // A tiny multiplier on a large coefficient need not be noise.
        // Bound the total change in each reduced cost in original units.
        for c in 0..model.num_col {
            let entries = model.a_start[c]..model.a_start[c + 1];
            let change: f64 = entries
                .clone()
                .map(|k| {
                    let r = model.a_index[k];
                    (model.a_value[k] * (supplied[r] - normalized[r])).abs()
                })
                .sum();
            if change > COST_TOL {
                for k in entries {
                    let r = model.a_index[k];
                    normalized[r] = supplied[r];
                }
            }
        }
    }
    prices
}

impl PostsolveData {
    /// Recover original primal column values `Vec<f64>` (len == orig_cols) from reduced column values.
    pub fn recover_primal(&self, reduced_col_values: &[f64]) -> Vec<f64> {
        debug_assert_eq!(reduced_col_values.len(), self.red_to_orig_col.len());
        let mut x = vec![0.0f64; self.orig_cols];
        for (red_idx, &orig_col) in self.red_to_orig_col.iter().enumerate() {
            x[orig_col as usize] = reduced_col_values[red_idx];
        }
        for bound in &self.lifted_bounds {
            let value = &mut x[bound.col as usize];
            let projected = value.clamp(bound.lower, bound.upper);
            if (projected - *value).abs() <= bound.max_correction {
                *value = projected;
            }
        }
        for op in self.ops.iter().rev() {
            Self::undo_primal(op, &mut x);
        }
        if let Some(classes) = &self.column_classes {
            return classes.iter().map(|&group| x[group]).collect();
        }
        x
    }

    fn undo_primal(op: &PostsolveOp, x: &mut [f64]) {
        match op {
            PostsolveOp::RestoreForcingRow { .. }
            | PostsolveOp::RestoreBound { .. }
            | PostsolveOp::SplitParallelRow { .. } => {}
            PostsolveOp::FixCol { col, val, .. } => {
                x[*col as usize] = *val;
            }
            PostsolveOp::SubstCol {
                col,
                rhs,
                pivot_a,
                terms,
                ..
            } => {
                let sum = residual_sum(*rhs, terms.iter().map(|&(c, a)| (a, x[c as usize])));
                x[*col as usize] = sum.value() / *pivot_a;
            }
            PostsolveOp::SplitParallelCol {
                c1,
                c2,
                alpha,
                lb1,
                ub1,
                lb2,
                ub2,
            } => {
                let z = x[*c1 as usize];
                let a = *alpha;
                // Start at the removed variable's feasible value closest to zero.
                // If this exhausts a bound on the retained variable, keep that
                // endpoint exactly and solve the defining equation for x2.
                let mut x2 = 0.0f64.clamp(*lb2, *ub2);
                let mut x1 = (-a).mul_add(x2, z);
                if has_lb(*lb1) && x1 < *lb1 {
                    x1 = *lb1;
                    x2 = (z - x1) / a;
                } else if has_ub(*ub1) && x1 > *ub1 {
                    x1 = *ub1;
                    x2 = (z - x1) / a;
                }
                x[*c1 as usize] = x1;
                x[*c2 as usize] = x2;
            }
        }
    }

    /// Restore original row multipliers and column reduced costs without solving
    /// another LP. The convention is minimization: c = A^T y + z, with positive
    /// multipliers at lower bounds and negative multipliers at upper bounds.
    /// MPS MAX models already have their objective negated by the reader; multiply
    /// both returned vectors by the reader's sense to present MAX multipliers.
    pub fn recover_dual(
        &self,
        reduced_model: &LpModel,
        reduced_col_values: &[f64],
        reduced_row_duals: &[f64],
    ) -> (Vec<f64>, Vec<f64>) {
        assert_eq!(reduced_model.num_col, self.red_to_orig_col.len());
        assert_eq!(reduced_model.num_row, self.red_to_orig_row.len());
        assert_eq!(reduced_col_values.len(), reduced_model.num_col);
        assert_eq!(reduced_row_duals.len(), reduced_model.num_row);
        let reduced_row_duals = supported_row_prices(reduced_model, reduced_row_duals);
        let mut y = vec![0.0; self.orig_rows];
        // A fixed column can acquire and then shed a very large row price.
        // Keep the product tails until every undo that can touch it has run.
        let mut z = vec![ProductSum::default(); self.orig_cols];
        for (i, &c) in self.red_to_orig_col.iter().enumerate() {
            z[c as usize] = residual_sum(
                reduced_model.col_cost[i],
                (reduced_model.a_start[i]..reduced_model.a_start[i + 1]).map(|k| {
                    (
                        reduced_model.a_value[k],
                        reduced_row_duals[reduced_model.a_index[k]],
                    )
                }),
            );
        }
        for (i, &r) in self.red_to_orig_row.iter().enumerate() {
            y[r as usize] = reduced_row_duals[i];
        }
        for op in self.ops.iter().rev() {
            match op {
                PostsolveOp::FixCol {
                    col, cost, column, ..
                } => {
                    z[*col as usize] =
                        residual_sum(*cost, column.iter().map(|&(r, a)| (a, y[r as usize])));
                }
                PostsolveOp::SubstCol {
                    row,
                    col,
                    cost,
                    column,
                    pivot_a,
                    terms,
                    keep_bounds,
                    rounding,
                    ..
                } => {
                    let mut col_dual = 0.0;
                    if let Some((keep, sides)) = *keep_bounds {
                        let beta = -terms[0].1 / pivot_a;
                        let rc = z[keep as usize].value();
                        if sides.owns(rc) {
                            col_dual = rc / beta;
                        }
                    }
                    let mut price_sum =
                        residual_sum(*cost, column.iter().map(|&(r, a)| (a, y[r as usize])));
                    let mut numerator = price_sum.clone();
                    numerator.add_product(-1.0, col_dual);
                    let price = pivot_price(
                        numerator,
                        *pivot_a,
                        if col_dual == 0.0 {
                            *rounding
                        } else {
                            PriceRounding::Nearest
                        },
                    );
                    y[*row as usize] = price;
                    price_sum.add_product(-*pivot_a, price);
                    let col_dual = price_sum.value();
                    z[*col as usize] = price_sum;
                    // Substituted columns had c'_k = c_k - c_j*a_rk/a_rj.
                    // Their residual differs only by a_rk/a_rj times z_j.
                    for &(c, a) in terms {
                        z[c as usize].add_product(a / pivot_a, col_dual);
                    }
                }
                PostsolveOp::RestoreBound {
                    col,
                    sides,
                    row,
                    rounding,
                    terms,
                } => {
                    let rc = z[*col as usize].value();
                    if sides.owns(rc) {
                        let pivot = terms.iter().find(|&&(c, _)| c == *col).unwrap().1;
                        let old = y[*row as usize];
                        let mut numerator = z[*col as usize].clone();
                        numerator.add_product(pivot, old);
                        let new = pivot_price(numerator, pivot, *rounding);
                        y[*row as usize] = new;
                        for &(c, a) in terms.iter() {
                            z[c as usize].add_product(a, old);
                            z[c as usize].add_product(-a, new);
                        }
                    }
                }
                PostsolveOp::RestoreForcingRow {
                    row,
                    minimum,
                    terms,
                } => {
                    // At minimum activity each unfixed term requires y <= z/a.
                    // At maximum activity it requires y >= z/a. The binding
                    // side also fixes the sign of y.
                    let mut price = 0.0_f64;
                    for &(c, a, fixed) in terms {
                        if !fixed {
                            // The forced column can absorb the remaining price
                            // only on the side at which it was fixed.
                            let lower = (a > 0.0) == *minimum;
                            let limit = pivot_price(
                                z[c as usize].clone(),
                                a,
                                if lower {
                                    PriceRounding::NonnegativeResidual
                                } else {
                                    PriceRounding::NonpositiveResidual
                                },
                            );
                            price = if *minimum {
                                price.min(limit)
                            } else {
                                price.max(limit)
                            };
                        }
                    }
                    y[*row as usize] = price;
                    for &(c, a, _) in terms {
                        z[c as usize].add_product(-a, price);
                    }
                }
                PostsolveOp::SplitParallelRow {
                    keep,
                    removed,
                    alpha,
                    removed_lower,
                    removed_upper,
                    keep_rounding,
                } => {
                    let value = y[*keep as usize];
                    if (value > 0.0 && *removed_lower) || (value < 0.0 && *removed_upper) {
                        // Keep the division remainder on the surviving row so
                        // y_keep + alpha*y_removed still prices the original columns.
                        let price = pivot_price(
                            residual_sum(value, std::iter::empty()),
                            *alpha,
                            *keep_rounding,
                        );
                        y[*removed as usize] = price;
                        y[*keep as usize] = (-*alpha).mul_add(price, value);
                    }
                }
                PostsolveOp::SplitParallelCol { c1, c2, alpha, .. } => {
                    let mut sum = ProductSum::default();
                    sum.add_product(*alpha, z[*c1 as usize].value());
                    z[*c2 as usize] = sum;
                }
            }
        }
        let mut z: Vec<_> = z.into_iter().map(|sum| sum.value()).collect();
        if let Some(classes) = &self.column_classes {
            // Folded row i is the representative constraint of class i.
            // Its multiplier sums over that class alone, even when two
            // different classes happen to have the same folded coefficients.
            let rows = self.folded_rows.as_ref().expect("folded row partition");
            for (price, &divisor) in y.iter_mut().zip(&rows.dual_divisor) {
                *price /= divisor;
            }
            y = rows.classes.iter().map(|&r| y[r]).collect();
            let mut multiplicity = vec![0; self.orig_cols];
            for &g in classes {
                multiplicity[g] += 1;
            }
            z = classes
                .iter()
                .map(|&g| z[g] / multiplicity[g] as f64)
                .collect();
        }
        // Only project after all substitutions and folding have been undone.
        // A tiny intermediate price can still be amplified by the next pivot.
        let dual_tol = crate::ipm_api::Tolerances::default().dual_tol;
        for (price, &(lower, upper)) in z.iter_mut().zip(&self.original_col_sides) {
            *price = supported_price(*price, lower, upper, dual_tol);
        }
        (y, z)
    }
}

/// Recompute absolute feasibility and objective in the original, unscaled space.
/// Nonfinite values must fail explicitly: floating-point max/comparisons can hide NaNs.
pub fn original_solution_metrics(model: &LpModel, x: &[f64]) -> Option<(f64, f64)> {
    if x.len() != model.num_col || x.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let mut obj = residual_sum(model.obj_offset, std::iter::empty());
    let mut residual = 0.0f64;
    let mut activity = vec![ProductSum::default(); model.num_row];
    for c in 0..model.num_col {
        obj.add_product(model.col_cost[c], x[c]);
        if model.col_lb[c].is_nan() || model.col_ub[c].is_nan() {
            return None;
        }
        residual = residual
            .max(model.col_lb[c] - x[c])
            .max(x[c] - model.col_ub[c]);
        for k in model.a_start[c]..model.a_start[c + 1] {
            activity[model.a_index[k]].add_product(model.a_value[k], x[c]);
        }
    }
    for (r, value) in activity.iter().enumerate() {
        if model.row_lb[r].is_nan() || model.row_ub[r].is_nan() {
            return None;
        }
        residual = residual.max(value.bound_violation(model.row_lb[r], model.row_ub[r]));
    }
    let obj = obj.value();
    (obj.is_finite() && residual.is_finite()).then_some((obj, residual))
}

/// Gate an Optimal claim after postsolve. The reduced dual residual is a sanity
/// check; primal feasibility and agreement with the reduced objective are checked
/// again against the original model, independently of presolve's tolerances.
pub fn verify_postsolve(
    model: &LpModel,
    x: &[f64],
    reduced_objective: f64,
    dual_residual: f64,
    primal_tol: f64,
    dual_tol: f64,
) -> Option<(f64, f64)> {
    let (obj, residual) = original_solution_metrics(model, x)?;
    let obj_tol = dual_tol.max(1e-12) * obj.abs().max(reduced_objective.abs()).max(1.0);
    (residual <= primal_tol
        && reduced_objective.is_finite()
        && dual_residual.is_finite()
        && dual_residual >= 0.0
        && dual_residual <= dual_tol
        && (obj - reduced_objective).abs() <= obj_tol)
        .then_some((obj, residual))
}
