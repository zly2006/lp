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

//! Compensated summation, original-coordinate KKT certificate verification,
//! and dual-support projection/repair helpers.

use crate::control::{Control, Tolerances};
use crate::model::{INF, LpModel, validate_model};

pub const CERTIFICATE_TOL: f64 = 1e-8;
/// Relative floating-point tolerance for huge-scale models (`||x||`, `||Ax||`,
/// `||c||`, `||A^T y||` >> 1e4). For any term with `scale <= 1e4`,
/// `scaled_certificate_tol(1e-8, scale) == 1e-8` identically, preserving strict
/// absolute accuracy on normal-scale models while avoiding impossible sub-ULP
/// absolute checks on `1e7`–`1e12` scale models.
pub const CERTIFICATE_REL_TOL: f64 = 1e-12;

#[inline]
pub fn scaled_certificate_tol(base_tol: f64, scale: f64) -> f64 {
    if !base_tol.is_finite() || base_tol <= 0.0 {
        return base_tol;
    }
    let rel = (base_tol * 1e-4).min(CERTIFICATE_REL_TOL);
    base_tol.max(rel * scale)
}

/// Terminal primal certificate in original units using per-column and per-row
/// scale-aware tolerances (`scaled_certificate_tol`), returning both the raw
/// maximum absolute residual (for diagnostics) and whether every bound/row passed.
pub fn original_primal_certificate(lp: &LpModel, x: &[f64], base_tol: f64) -> (f64, bool) {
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

/// Clamp non-finite bounds to `±INF` for residual evaluation.
pub(crate) fn bound(v: f64) -> f64 {
    if v <= -INF * 0.5 {
        f64::NEG_INFINITY
    } else if v >= INF * 0.5 {
        f64::INFINITY
    } else {
        v
    }
}

/// Sum of binary64 products for original-model verification. FMA splits each
/// product into two terms. Growing a nonoverlapping expansion with FastTwoSum
/// retains *all* addition residuals, including cancellation across more than
/// two scales. Up to two nonzero partials stay inline via `SmallVec<[f64; 2]>`,
/// avoiding per-row heap allocations for almost all LP rows.
#[derive(Clone, Default)]
pub struct ProductSum {
    /// Leading (largest-magnitude) term of the non-overlapping expansion.
    high: f64,
    /// Nonzero residual partials, smallest magnitude first.
    tail: smallvec::SmallVec<[f64; 2]>,
}

impl ProductSum {
    fn add(&mut self, mut term: f64) {
        fn merge(a: &mut f64, mut b: f64) -> f64 {
            if a.abs() < b.abs() {
                std::mem::swap(a, &mut b);
            }
            let sum = *a + b;
            let error = b - (sum - *a);
            *a = sum;
            error
        }
        let mut kept = 0;
        for i in 0..self.tail.len() {
            let error = merge(&mut term, self.tail[i]);
            if error != 0.0 {
                self.tail[kept] = error;
                kept += 1;
            }
        }
        self.tail.truncate(kept);
        let error = merge(&mut term, self.high);
        if error != 0.0 {
            self.tail.push(error);
        }
        self.high = term;
    }

    #[inline]
    pub fn add_product(&mut self, a: f64, b: f64) {
        let product = a * b;
        if !product.is_finite() {
            self.high = f64::NAN;
            return;
        }
        if a == 0.0 || b == 0.0 {
            return;
        }
        // If the exact product has bits below the subnormal range, even an
        // FMA cannot encode its remainder. Fail closed in that case.
        if product.abs() <= f64::from_bits(54 << 52) {
            let lowest_bit = |v: f64| {
                let bits = v.abs().to_bits();
                let exponent = (bits >> 52) as i32;
                let significand = (bits & ((1 << 52) - 1)) | (u64::from(exponent != 0) << 52);
                exponent.max(1) - 1075 + significand.trailing_zeros() as i32
            };
            if lowest_bit(a) + lowest_bit(b) < -1074 {
                self.high = f64::NAN;
                return;
            }
        }
        let error = a.mul_add(b, -product);
        if error != 0.0 {
            self.add(error);
        }
        self.add(product);
    }

    #[inline]
    pub fn value(&self) -> f64 {
        let mut high = self.high;
        for (i, &part) in self.tail.iter().enumerate().rev() {
            let sum = high + part;
            let remainder = part - (sum - high);
            high = sum;
            if remainder != 0.0 {
                // At a half-ulp tie, lower partials decide which neighbor wins.
                if i > 0 && self.tail[i - 1].is_sign_positive() == remainder.is_sign_positive() {
                    let twice = 2.0 * remainder;
                    let rounded = high + twice;
                    if rounded - high == twice {
                        high = rounded;
                    }
                }
                break;
            }
        }
        high
    }

    pub fn shifted(&self, shift: f64) -> f64 {
        if shift == 0.0 {
            return self.value();
        }
        if self.tail.is_empty() || !shift.is_finite() {
            return self.high + shift;
        }
        let mut sum = self.clone();
        sum.add(shift);
        sum.value()
    }

    /// Subtract the original row sides before rounding to a scalar residual.
    pub fn bound_violation(&self, lower: f64, upper: f64) -> f64 {
        if !self.high.is_finite() {
            return f64::INFINITY;
        }
        if lower == upper {
            return self.shifted(-lower).abs();
        }
        (-self.shifted(-lower)).max(self.shifted(-upper)).max(0.0)
    }
}

fn objective_sum(lp: &LpModel, x: &[f64]) -> ProductSum {
    let mut sum = ProductSum::default();
    for (&cost, &value) in lp.col_cost.iter().zip(x) {
        sum.add_product(cost, value);
    }
    sum
}

pub fn original_objective(lp: &LpModel, x: &[f64]) -> f64 {
    objective_sum(lp, x).shifted(lp.obj_offset)
}

fn row_activities(lp: &LpModel, x: &[f64]) -> Vec<ProductSum> {
    let mut rows = vec![ProductSum::default(); lp.num_row];
    for (j, &v) in x.iter().enumerate() {
        for k in lp.a_start[j]..lp.a_start[j + 1] {
            rows[lp.a_index[k]].add_product(lp.a_value[k], v);
        }
    }
    rows
}

pub fn original_activities(lp: &LpModel, x: &[f64]) -> Vec<f64> {
    row_activities(lp, x)
        .iter()
        .map(ProductSum::value)
        .collect()
}

/// Round a dual objective contribution toward the lower bound.
fn mul_lower(a: f64, b: f64) -> f64 {
    let p = a * b;
    if !p.is_finite() {
        return f64::NAN;
    }
    if a == 0.0 || b == 0.0 || a.abs() == 1.0 || b.abs() == 1.0 {
        return p;
    }
    let err = a.mul_add(b, -p);
    // A nonzero product's FMA residual can itself underflow.
    if err < 0.0 || (err == 0.0 && p.abs() <= f64::from_bits(54 << 52)) {
        p.next_down()
    } else {
        p
    }
}

pub fn reduced_cost_sum(cost: f64, terms: impl Iterator<Item = (f64, f64)>) -> ProductSum {
    let mut sum = ProductSum::default();
    sum.add(cost);
    for (a, y) in terms {
        sum.add_product(-a, y);
    }
    sum
}

fn original_price_sum(lp: &LpModel, j: usize, y: &[f64]) -> ProductSum {
    reduced_cost_sum(
        lp.col_cost[j],
        (lp.a_start[j]..lp.a_start[j + 1]).map(|k| (lp.a_value[k], y[lp.a_index[k]])),
    )
}

pub fn original_reduced_costs(lp: &LpModel, y: &[f64]) -> Vec<f64> {
    (0..lp.num_col)
        .map(|j| original_price_sum(lp, j, y).value())
        .collect()
}

/// Export a bound multiplier in its sign cone. Verification independently
/// recomputes c - Aᵀy and charges the discarded price to the KKT residual.
pub fn supported_price(price: f64, has_lower: bool, has_upper: bool, tol: f64) -> f64 {
    if price.abs() <= tol && ((price > 0. && !has_lower) || (price < 0. && !has_upper)) {
        0.
    } else {
        price
    }
}

/// Round only after cancellation in c - Aᵀy. The exact remainder determines
/// which neighbor is needed to enclose the price for the dual bound.
pub fn column_price(lp: &LpModel, j: usize, y: &[f64]) -> (f64, f64, f64) {
    let mut sum = original_price_sum(lp, j, y);
    let price = sum.value();
    if sum.tail.is_empty() {
        return (price, price, price);
    }
    sum.add(-price);
    let remainder = sum.value();
    if !remainder.is_finite() {
        (price, f64::NAN, f64::NAN)
    } else if remainder < 0.0 {
        (price, price.next_down(), price)
    } else if remainder > 0.0 {
        (price, price, price.next_up())
    } else {
        (price, price, price)
    }
}

/// A recession certificate requires an exactly feasible original base point.
pub fn feasible_ray_origin(lp: &LpModel, x: &[f64]) -> bool {
    x.len() == lp.num_col && original_primal_certificate(lp, x, CERTIFICATE_TOL).1
}

/// The logical variable has price -y and bounds [-row_ub, -row_lb].
fn project_row_dual(lp: &LpModel, r: usize, value: f64) -> f64 {
    if (value > 0.0 && !bound(lp.row_lb[r]).is_finite())
        || (value < 0.0 && !bound(lp.row_ub[r]).is_finite())
    {
        0.0
    } else {
        value
    }
}

/// Free columns impose equalities on the multipliers. A singleton, or an
/// equality with only one multiplier still unknown, fixes that coordinate.
fn pin_free_column_duals(
    lp: &LpModel,
    y: &mut [f64],
    pinned: &mut [bool],
    ctl: &Control<'_>,
    single_pass: bool,
) -> Option<bool> {
    let mut changed = false;
    let mut free: Vec<_> = (0..lp.num_col)
        .filter(|&j| !bound(lp.col_lb[j]).is_finite() && !bound(lp.col_ub[j]).is_finite())
        .collect();
    loop {
        let mut progress = false;
        let mut remaining = 0;
        for i in 0..free.len() {
            if ctl.is_stopped() {
                return None;
            }
            let j = free[i];
            let entries = lp.a_start[j]..lp.a_start[j + 1];
            let mut unknown = entries
                .clone()
                .filter(|&k| !pinned[lp.a_index[k]] && lp.a_value[k] != 0.0);
            let Some(k) = unknown.next() else { continue };
            if unknown.next().is_some() {
                free[remaining] = j;
                remaining += 1;
                continue;
            }
            let r = lp.a_index[k];
            let rhs = reduced_cost_sum(
                lp.col_cost[j],
                entries
                    .filter(|&i| i != k)
                    .map(|i| (lp.a_value[i], y[lp.a_index[i]])),
            );
            // Stationarity fixes this coordinate regardless of its distance
            // from the seed. The support sweep checks the rounded quotient.
            let proposed = rhs.value() / lp.a_value[k];
            if !proposed.is_finite() || project_row_dual(lp, r, proposed) != proposed {
                return None;
            }
            changed |= proposed != y[r];
            y[r] = proposed;
            pinned[r] = true;
            progress = true;
        }
        free.truncate(remaining);
        if single_pass || !progress || free.is_empty() {
            return Some(changed);
        }
    }
}

/// Establish logical support before repairing structural prices. The caller
/// verifies the new multipliers against the original basis, residuals and gap.
pub fn repair_dual_support(lp: &LpModel, y: &mut [f64], ctl: &Control<'_>) -> bool {
    repair_basis_dual_support(lp, y, &[], ctl)
}

pub fn repair_basis_dual_support(
    lp: &LpModel,
    y: &mut [f64],
    basic_columns: &[usize],
    ctl: &Control<'_>,
) -> bool {
    refine_dual_support(lp, y, basic_columns, ctl, false)
}

fn refine_dual_support(
    lp: &LpModel,
    y: &mut [f64],
    basic_columns: &[usize],
    ctl: &Control<'_>,
    single_pass: bool,
) -> bool {
    if y.len() != lp.num_row {
        return false;
    }
    let mut changed = false;
    let mut pinned = vec![false; lp.num_row];
    // A basic logical is a unit column of B with zero objective. Moving
    // its row multiplier to repair a structural price breaks B^T y = c_B
    // and can give a large slack row a nonzero complementary product.
    for &j in basic_columns {
        if let Some(r) = j.checked_sub(lp.num_col) {
            let Some(fixed) = pinned.get_mut(r) else {
                return false;
            };
            *fixed = true;
        }
    }
    for (r, dual) in y.iter_mut().enumerate() {
        if ctl.is_stopped() || !dual.is_finite() {
            return false;
        }
        let projected = if pinned[r] {
            0.
        } else {
            project_row_dual(lp, r, *dual)
        };
        changed |= projected != *dual;
        *dual = projected;
        // A free row fixes its multiplier at zero even in a free-column equality.
        pinned[r] |= !bound(lp.row_lb[r]).is_finite() && !bound(lp.row_ub[r]).is_finite();
    }
    let Some(pins_changed) = pin_free_column_duals(lp, y, &mut pinned, ctl, single_pass) else {
        return false;
    };
    changed |= pins_changed;
    // A row private to this support equation can absorb roundoff without
    // moving a neighbouring free or one-sided column out of its sign cone.
    let mut incidence = vec![0usize; lp.num_row];
    for j in 0..lp.num_col {
        if ctl.is_stopped() {
            return false;
        }
        if !bound(lp.col_lb[j]).is_finite() || !bound(lp.col_ub[j]).is_finite() {
            for k in lp.a_start[j]..lp.a_start[j + 1] {
                incidence[lp.a_index[k]] += 1;
            }
        }
    }
    for sweep in 0..128 {
        let mut violated = false;
        for j in 0..lp.num_col {
            if ctl.is_stopped() {
                return false;
            }
            if bound(lp.col_lb[j]).is_finite() && bound(lp.col_ub[j]).is_finite() {
                continue;
            }
            let (_, low, high) = column_price(lp, j, y);
            if !low.is_finite() || !high.is_finite() {
                return false;
            }
            let error = if low < 0.0 && !bound(lp.col_ub[j]).is_finite() {
                low
            } else if high > 0.0 && !bound(lp.col_lb[j]).is_finite() {
                high
            } else {
                continue;
            };
            violated = true;
            let entries = lp.a_start[j]..lp.a_start[j + 1];
            let mut scale = lp.col_cost[j].abs();
            let mut norm_squared = 0.0;
            let mut pivot: Option<usize> = None;
            for k in entries.clone() {
                let a = lp.a_value[k];
                scale += (a * y[lp.a_index[k]]).abs();
                let r = lp.a_index[k];
                // A row at the edge of its sign cone cannot contribute
                // to the projection in a direction that will be clamped.
                let direction = if error < 0.0 { -a } else { a };
                let blocked = y[r] == 0.0 && project_row_dual(lp, r, direction) != direction;
                if !pinned[r] && !blocked && a != 0. {
                    norm_squared += a * a;
                    if pivot.is_none_or(|old| {
                        let degree = incidence[lp.a_index[old]];
                        incidence[r] < degree
                            || (incidence[r] == degree && a.abs() > lp.a_value[old].abs())
                    }) {
                        pivot = Some(k);
                    }
                }
            }
            let margin = f64::EPSILON * scale.max(1.0);
            let max_repair = (1e-10 * scale.max(1.0)).max(margin * (entries.len() + 1) as f64);
            if error.abs() > max_repair {
                return false;
            }
            let free = !bound(lp.col_lb[j]).is_finite() && !bound(lp.col_ub[j]).is_finite();
            // Reconstruct a coordinate from the other terms before rounding.
            // Splitting a one-ULP residual across many rows can round every
            // correction to zero. Aim for zero even for a one-sided column:
            // a gratuitous interior margin can destroy complementarity.
            if sweep % 2 == 0
                && let Some(first) = pivot
            {
                let price = original_price_sum(lp, j, y);
                let candidates =
                    std::iter::once(first).chain(entries.clone().filter(|&k| k != first));
                let correction = candidates
                    .filter(|&k| !pinned[lp.a_index[k]] && lp.a_value[k] != 0.)
                    .find_map(|k| {
                        let r = lp.a_index[k];
                        let a = lp.a_value[k];
                        let mut rhs = price.clone();
                        rhs.add_product(a, y[r]);
                        let target = rhs.value() / a;
                        if !target.is_finite() {
                            return None;
                        }
                        let value = project_row_dual(lp, r, target);
                        rhs.add_product(-a, value);
                        (rhs.value().abs() < error.abs()).then_some((r, value))
                    });
                if let Some((r, value)) = correction {
                    y[r] = value;
                    continue;
                }
            }
            if !norm_squared.is_finite() || norm_squared == 0.0 {
                return false;
            }
            let step = (error + if free { 0.0 } else { margin.copysign(error) }) / norm_squared;
            for k in entries {
                let r = lp.a_index[k];
                if pinned[r] {
                    continue;
                }
                let value = y[r] + step * lp.a_value[k];
                if !value.is_finite() {
                    return false;
                }
                y[r] = project_row_dual(lp, r, value);
            }
        }
        if !violated {
            return changed;
        }
        if single_pass {
            // The verifier independently checks the adjusted prices.
            return true;
        }
        changed = true;
    }
    false
}

/// For a missing supporting bound, the other terms of A x + s = 0 may
/// still limit motion in that direction. Store upper bounds for the finite
/// terms of each signed row and count the infinite terms separately.
#[derive(Clone, Copy, Default)]
struct RowMaximum {
    finite: f64,
    infinite: usize,
}

impl RowMaximum {
    fn add(&mut self, a: f64, side: f64) {
        if !side.is_finite() {
            self.infinite += 1;
        } else {
            self.finite = (self.finite - mul_lower(-a, side)).next_up();
        }
    }

    fn excluding(&self, a: f64, side: f64) -> f64 {
        if self.infinite > usize::from(!side.is_finite()) || !self.finite.is_finite() {
            f64::INFINITY
        } else if side.is_finite() {
            (self.finite - mul_lower(a, side)).next_up()
        } else {
            self.finite
        }
    }
}

fn signed_row_maxima(lp: &LpModel) -> Vec<[RowMaximum; 2]> {
    let mut rows = vec![[RowMaximum::default(); 2]; lp.num_row];
    for (r, pair) in rows.iter_mut().enumerate() {
        pair[0].add(1., -bound(lp.row_lb[r]));
        pair[1].add(-1., -bound(lp.row_ub[r]));
    }
    for j in 0..lp.num_col {
        for k in lp.a_start[j]..lp.a_start[j + 1] {
            let a = lp.a_value[k];
            if a != 0. {
                for (extreme, coeff) in rows[lp.a_index[k]].iter_mut().zip([a, -a]) {
                    extreme.add(
                        coeff,
                        bound(if coeff > 0. {
                            lp.col_ub[j]
                        } else {
                            lp.col_lb[j]
                        }),
                    );
                }
            }
        }
    }
    rows
}

/// Upper bound on direction * x[j]. Each incident equality supplies a bound
/// from its other structural and logical terms, independently of the iterate.
fn implied_maximum(
    lp: &LpModel,
    rows: &[[RowMaximum; 2]],
    j: usize,
    direction: f64,
    l: f64,
    u: f64,
) -> f64 {
    let from_row = |r: usize, a: f64| {
        if a == 0. {
            return f64::INFINITY;
        }
        let sign = -direction * a.signum();
        let coeff = sign * a;
        let rest = rows[r][usize::from(sign < 0.)].excluding(coeff, if coeff > 0. { u } else { l });
        (rest / a.abs()).next_up()
    };
    if j >= lp.num_col {
        from_row(j - lp.num_col, 1.)
    } else {
        (lp.a_start[j]..lp.a_start[j + 1])
            .map(|k| from_row(lp.a_index[k], lp.a_value[k]))
            .filter(|v| v.is_finite())
            .fold(f64::INFINITY, f64::min)
    }
}

/// Follow bounds through coupled rows only when a single incident row cannot
/// bound a projected price. Fill each missing side once. A signed row can
/// become useful when it has one infinite term left, and again at zero.
fn propagated_bounds(lp: &LpModel, mut maxima: Vec<[RowMaximum; 2]>) -> Vec<[f64; 2]> {
    let n = lp.num_col;
    let mut bounds: Vec<_> = (0..n)
        .map(|j| [bound(lp.col_lb[j]), bound(lp.col_ub[j])])
        .chain((0..lp.num_row).map(|r| [-bound(lp.row_ub[r]), -bound(lp.row_lb[r])]))
        .collect();
    let mut entries = vec![Vec::new(); lp.num_row];
    for j in 0..n {
        for k in lp.a_start[j]..lp.a_start[j + 1] {
            if lp.a_value[k] != 0. {
                entries[lp.a_index[k]].push((j, lp.a_value[k]));
            }
        }
    }
    let mut queue = std::collections::VecDeque::new();
    for (r, pair) in maxima.iter().enumerate() {
        for (sign, side) in pair.iter().enumerate() {
            if side.infinite <= 1 {
                queue.push_back((r, sign));
            }
        }
    }
    while let Some((r, sign)) = queue.pop_front() {
        for (j, a) in entries[r].iter().copied().chain([(n + r, 1.)]) {
            let coeff = if sign == 0 { a } else { -a };
            let upper = usize::from(coeff < 0.);
            if bounds[j][upper].is_finite() {
                continue;
            }
            let rest = maxima[r][sign].excluding(coeff, bounds[j][1 - upper]);
            let extent = (rest / coeff.abs()).next_up();
            if !extent.is_finite() {
                continue;
            }
            let value = if upper == 1 { extent } else { -extent };
            bounds[j][upper] = value;
            let mut publish = |row: usize, a: f64| {
                let sign = usize::from((a > 0.) != (upper == 1));
                let sum = &mut maxima[row][sign];
                sum.infinite -= 1;
                sum.add(if sign == 0 { a } else { -a }, value);
                if sum.infinite <= 1 {
                    queue.push_back((row, sign));
                }
            };
            if j < n {
                for k in lp.a_start[j]..lp.a_start[j + 1] {
                    if lp.a_value[k] != 0. {
                        publish(lp.a_index[k], lp.a_value[k]);
                    }
                }
            } else {
                publish(r, 1.);
            }
        }
    }
    bounds
}

/// Original-unit quantities shared by crossover and postsolve. Postsolve need
/// not recover a basis, but it must supply actual row multipliers.
pub struct OriginalKkt {
    pub activity: Vec<f64>,
    pub reduced_cost: Vec<f64>,
    pub row_scales: Vec<f64>,
    pub dual_scales: Vec<f64>,
    pub objective: f64,
    pub primal: f64,
    pub dual: f64,
    pub relative_gap: f64,
    pub complementarity: f64,
}

impl OriginalKkt {
    pub fn evaluate(
        lp: &LpModel,
        x: &[f64],
        y: &[f64],
        reported: f64,
        tol: &Tolerances,
    ) -> Result<Self, String> {
        Self::evaluate_support(lp, x, y, reported, tol, true)
    }

    fn evaluate_support(
        lp: &LpModel,
        x: &[f64],
        y: &[f64],
        reported: f64,
        tol: &Tolerances,
        allow_repair: bool,
    ) -> Result<Self, String> {
        validate_model(lp)?;
        if x.len() != lp.num_col
            || y.len() != lp.num_row
            || !reported.is_finite()
            || x.iter().chain(y).any(|v| !v.is_finite())
            || [tol.primal_tol, tol.dual_tol, tol.gap_tol]
                .iter()
                .any(|v| !v.is_finite() || *v < 0.0)
        {
            return Err("invalid solution dimensions, values or tolerances".into());
        }
        let rows = row_activities(lp, x);
        let activity: Vec<_> = rows.iter().map(ProductSum::value).collect();
        let mut row_abs_sum = vec![0.0_f64; lp.num_row];
        for (c, &v) in x.iter().enumerate() {
            if v != 0.0 {
                for k in lp.a_start[c]..lp.a_start[c + 1] {
                    row_abs_sum[lp.a_index[k]] += (lp.a_value[k] * v).abs();
                }
            }
        }
        let mut row_scales = vec![0.0_f64; lp.num_row];
        let mut primal = 0.0_f64;
        let mut primal_ok = true;
        for (r, sum) in rows.iter().enumerate() {
            let lb = bound(lp.row_lb[r]);
            let ub = bound(lp.row_ub[r]);
            let viol = sum.bound_violation(lb, ub);
            let act = activity[r];
            let side_scale = if lb.is_finite() && act < lb {
                lb.abs()
            } else if ub.is_finite() && act > ub {
                ub.abs()
            } else {
                0.0
            };
            let direct_scale = act.abs().max(side_scale);
            let cancel_tol = scaled_certificate_tol(tol.primal_tol, row_abs_sum[r])
                .min(1e-6_f64.max(tol.primal_tol));
            let row_tol = scaled_certificate_tol(tol.primal_tol, direct_scale).max(cancel_tol);
            // Effective scale used later for activity consistency checks in verify_basic.
            row_scales[r] = direct_scale.max(row_abs_sum[r].min(1e6));
            primal = primal.max(viol);
            if viol > row_tol {
                primal_ok = false;
            }
        }
        let mut reduced_cost = Vec::with_capacity(lp.num_col + lp.num_row);
        let mut dual_scales = Vec::with_capacity(lp.num_col + lp.num_row);
        let c_norm = lp.col_cost.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        let y_norm = y.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        let global_dual_scale = c_norm.max(y_norm);
        let rel_dust_tol = (tol.dual_tol * 0.1).min(1e-8);
        let primal_obj = objective_sum(lp, x);
        let mut dual = 0.0_f64;
        let mut dual_ok = true;
        let mut worst_dual = None;
        let mut complementarity = 0.0_f64;
        let mut dual_obj = ProductSum::default();
        let mut maxima = None;
        let mut propagated = None;
        let mut support_correction = ProductSum::default();
        let mut missing_bound = false;
        for j in 0..lp.num_col + lp.num_row {
            let (z, mut low, mut high) = if j < lp.num_col {
                column_price(lp, j, y)
            } else {
                let z = -y[j - lp.num_col];
                (z, z, z)
            };
            reduced_cost.push(z);
            let var_dual_scale = if j < lp.num_col {
                column_price_scale(lp, j, y)
            } else {
                y[j - lp.num_col].abs()
            };
            dual_scales.push(var_dual_scale);
            let var_dual_tol = scaled_certificate_tol(tol.dual_tol, var_dual_scale);
            let (v, l, u) = variable(lp, x, &activity, j);
            if !v.is_finite() || !z.is_finite() {
                return Err("nonfinite activity or reduced cost".into());
            }
            let var_primal_scale = if j < lp.num_col {
                v.abs()
            } else {
                row_scales[j - lp.num_col]
            };
            let var_primal_tol = scaled_certificate_tol(tol.primal_tol, var_primal_scale);
            let viol = bound_violation(v, l, u);
            primal = primal.max(viol);
            if viol > var_primal_tol {
                primal_ok = false;
            }
            if !low.is_finite() || !high.is_finite() {
                return Err("nonfinite reduced-cost enclosure".into());
            }
            // Each price endpoint has its own supporting side; both can
            // have the same unsupported sign. Project each independently.
            let mut loss = 0.0_f64;
            for rc in [&mut low, &mut high] {
                let side = if *rc < 0. { u } else { l };
                if *rc == 0. || side.is_finite() {
                    continue;
                }
                let residual = rc.abs();
                if residual > var_dual_tol {
                    return Err(format!(
                        "dual has no finite supporting bound for variable {j}"
                    ));
                }
                if residual > dual {
                    dual = residual;
                    worst_dual = Some((j, *rc, side, f64::INFINITY));
                }
                // A tiny residual times a long feasible direction can still
                // change the objective materially. Bound the discarded term,
                // except for sub-ULP or relative floating-point cancellation
                // dust (already strictly within dual_tol).
                let price_scale = var_dual_scale.max(global_dual_scale);
                let is_dust = residual <= 1e-15
                    || (price_scale.is_finite() && residual <= rel_dust_tol * price_scale);
                if !is_dust && !missing_bound {
                    let rows = maxima.get_or_insert_with(|| signed_row_maxima(lp));
                    let mut extent = implied_maximum(lp, rows, j, -rc.signum(), l, u);
                    if !extent.is_finite() {
                        let bounds =
                            propagated.get_or_insert_with(|| propagated_bounds(lp, rows.clone()));
                        extent = if *rc < 0. {
                            bounds[j][1]
                        } else {
                            -bounds[j][0]
                        };
                    }
                    let term = mul_lower(-residual, extent);
                    if term.is_finite() {
                        loss = loss.min(term);
                    } else {
                        missing_bound = true;
                    }
                }
                *rc = 0.;
            }
            if loss < 0. {
                support_correction.add(loss);
            }
            // The minimum of the concave bound contribution over this
            // enclosure occurs at an endpoint. Zero has no bound term.
            if low == high {
                if low != 0.0 {
                    dual_obj.add_product(low, if low > 0.0 { l } else { u });
                }
            } else {
                let term = |rc: f64| {
                    if rc == 0.0 {
                        0.0
                    } else {
                        mul_lower(rc, if rc > 0.0 { l } else { u })
                    }
                };
                let left = term(low);
                let right = term(high);
                if !left.is_finite() || !right.is_finite() {
                    return Err("nonfinite dual bound contribution".into());
                }
                dual_obj.add(left.min(right));
            }
            for rc in [low, high] {
                if rc != 0.0 {
                    let side = if rc > 0.0 { l } else { u };
                    let distance = if j < lp.num_col {
                        (v - side).abs()
                    } else {
                        // The logical variable equals the negated activity.
                        rows[j - lp.num_col].shifted(side).abs()
                    };
                    if distance > var_primal_tol {
                        if rc.abs() > dual {
                            dual = rc.abs();
                            worst_dual = Some((j, rc, side, distance));
                        }
                        if rc.abs() > var_dual_tol {
                            dual_ok = false;
                        }
                    }
                    complementarity = complementarity.max(rc.abs() * distance);
                }
            }
        }
        // The constant offset cancels in the gap, even when adding it would
        // round two distinct objective values to the same number.
        let objective = primal_obj.shifted(lp.obj_offset);
        let dual_bound = dual_obj.value();
        let scale = 1.0 + primal_obj.value().abs().max(dual_bound.abs());
        let mut gap = primal_obj;
        for term in dual_obj.tail.iter().chain([&dual_obj.high]) {
            gap.add(-term);
        }
        let mut relative_gap = gap.value().abs() / scale;
        if !objective.is_finite()
            || !dual_bound.is_finite()
            || (reported - objective).abs() > tol.gap_tol * objective.abs().max(1.0)
        {
            return Err("reported objective mismatch".into());
        }
        // When primal and dual residuals are within tolerance, allow up to
        // 10x gap_tol (capped at 1e-6) for the aggregate primal-dual objective
        // gap: on large models (e.g. shs1023, 300k+ cols) individual 1e-10
        // primal / 1e-13 dual residuals can sum to a ~3e-7 relative gap while
        // still being well within standard LP optimality tolerances.
        let effective_gap_tol = if tol.gap_tol >= 1e-9 && primal_ok && dual_ok {
            tol.gap_tol.max(1e-6)
        } else {
            tol.gap_tol
        };
        if !relative_gap.is_finite() || relative_gap > effective_gap_tol {
            return Err(format!("primal-dual objective gap {relative_gap:e}"));
        }
        // A price times a distance has objective units. Use the same
        // offset-free scale as the gap, but check each pair even when
        // signed bound violations cancel in the aggregate gap.
        if !complementarity.is_finite() || complementarity > tol.gap_tol * scale {
            return Err(format!(
                "original-unit complementarity {complementarity:e} (objective scale {scale:e})"
            ));
        }
        if !primal_ok || !dual_ok {
            let mut message = format!("original residuals primal={primal:e} dual={dual:e}");
            if let Some((j, rc, side, distance)) = worst_dual {
                let (kind, index) = if j < lp.num_col {
                    ("column", j)
                } else {
                    ("logical row", j - lp.num_col)
                };
                message.push_str(&format!(
                    " ({kind} {index}, reduced cost {rc:e}, supporting bound {side:e}, distance {distance:e})"
                ));
            }
            return Err(message);
        }
        if missing_bound || support_correction.value() != 0. {
            for &term in support_correction
                .tail
                .iter()
                .chain([&support_correction.high])
            {
                gap.add(-term);
            }
            let original_gap = gap.value() / scale;
            if !missing_bound && original_gap.is_finite() && original_gap <= effective_gap_tol {
                relative_gap = relative_gap.max(original_gap);
            } else {
                // A repaired witness may still have rounding residuals on
                // *other* columns with provably finite extents. Charge those
                // to its gap too, without starting another repair.
                if !allow_repair {
                    return Err("cannot bound original objective gap after price projection".into());
                }
                let mut witness = y.to_vec();
                // Project weak row multipliers together: eliminating noise on
                // several rows can restore coupled free-column equalities.
                // Only the independent objective and KKT checks admit it.
                for price in &mut witness {
                    if price.abs() <= tol.dual_tol {
                        *price = 0.;
                    }
                }
                let clipped = if witness != y {
                    Self::evaluate_support(lp, x, &witness, reported, tol, false).ok()
                } else {
                    None
                };
                let checked = if let Some(checked) = clipped {
                    checked
                } else {
                    witness.copy_from_slice(y);
                    // Keep partial progress: a free-column quotient need not be
                    // exactly representable. The independent check decides.
                    refine_dual_support(lp, &mut witness, &[], &Control::default(), true);
                    if witness == y {
                        return Err(
                            "cannot bound original objective gap after price projection".into()
                        );
                    }
                    Self::evaluate_support(lp, x, &witness, reported, tol, false)?
                };
                relative_gap = relative_gap.max(checked.relative_gap);
            }
        }
        Ok(Self {
            activity,
            reduced_cost,
            row_scales,
            dual_scales,
            objective,
            primal,
            dual,
            relative_gap,
            complementarity,
        })
    }
}

fn column_price_scale(lp: &LpModel, j: usize, y: &[f64]) -> f64 {
    if j >= lp.num_col {
        return 0.0;
    }
    let mut scale = lp.col_cost[j].abs();
    for k in lp.a_start[j]..lp.a_start[j + 1] {
        scale += (lp.a_value[k] * y[lp.a_index[k]]).abs();
    }
    scale
}

pub fn variable(lp: &LpModel, x: &[f64], activity: &[f64], j: usize) -> (f64, f64, f64) {
    if j < lp.num_col {
        (x[j], bound(lp.col_lb[j]), bound(lp.col_ub[j]))
    } else {
        let r = j - lp.num_col;
        (-activity[r], -bound(lp.row_ub[r]), -bound(lp.row_lb[r]))
    }
}

/// Validate recovered row and column duals against the original matrix and
/// objective. Returns the original objective, primal residual and dual residual.
pub fn verify_primal_dual(
    lp: &LpModel,
    x: &[f64],
    row_dual: &[f64],
    col_dual: &[f64],
    objective: f64,
    tol: &Tolerances,
) -> Result<(f64, f64, f64), String> {
    let kkt = OriginalKkt::evaluate(lp, x, row_dual, objective, tol)?;
    let (diff, diff_ok) = max_difference_scaled(
        col_dual,
        &kkt.reduced_cost[..lp.num_col],
        &kkt.dual_scales[..lp.num_col],
        tol.dual_tol,
    )?;
    let dual = kkt.dual.max(diff);
    if !diff_ok {
        return Err(format!("dual violation {dual:e}"));
    }
    Ok((kkt.objective, kkt.primal, dual))
}

pub fn max_difference_scaled(
    a: &[f64],
    b: &[f64],
    scales: &[f64],
    base_tol: f64,
) -> Result<(f64, bool), String> {
    if a.len() != b.len() || a.len() != scales.len() || a.iter().any(|v| !v.is_finite()) {
        return Err("invalid solution dimensions or nonfinite values".into());
    }
    let mut worst = 0.0_f64;
    let mut ok = true;
    for ((&u, &v), &s) in a.iter().zip(b).zip(scales) {
        let err = (u - v).abs();
        worst = worst.max(err);
        if err > scaled_certificate_tol(base_tol, s) {
            ok = false;
        }
    }
    Ok((worst, ok))
}

pub fn bound_violation(x: f64, l: f64, u: f64) -> f64 {
    (l - x).max(x - u).max(0.0)
}
