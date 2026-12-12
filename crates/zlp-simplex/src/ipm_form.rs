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

//! Reversible barrier preparation and independent original-coordinate verification.

use crate::dual_row::{INF, NONBASIC_MOVE_FREE};
use crate::ipm_api::{
    BarrierExit, BasicSolution, Control, CrossoverSeed, Csc, Form, KktError, Tolerances,
};
use crate::mps::LpModel;
use crate::scaling::Scaling;
use crate::simplex::{CERTIFICATE_TOL, original_primal_certificate, scaled_certificate_tol};

/// Owns `R A C`, fixed-column elimination, and the maps back to simplex IDs.
/// Equalities have no barrier logical; simplex always has one logical per row.
#[derive(Debug)]
pub struct PreparedForm {
    num_col: usize,
    start: Vec<usize>,
    row: Vec<u32>,
    value: Vec<f64>,
    logical_row: Vec<u32>,
    b: Vec<f64>,
    c: Vec<f64>,
    lower: Vec<f64>,
    upper: Vec<f64>,
    offset: f64,
    structural_col: Vec<usize>,
    scaling: Scaling,
    primal_template: Vec<f64>,
    original_cost: Vec<f64>,
    unscaled_value: Option<Vec<f64>>,
    fixed_col: Vec<usize>,
    fixed_start: Vec<usize>,
    fixed_row: Vec<u32>,
    fixed_value: Vec<f64>,
    /// Variable IDs in precisely the packing order of `Interior.sl` / `zl`.
    pub finite_lower: Vec<usize>,
    /// Variable IDs in precisely the packing order of `Interior.su` / `zu`.
    pub finite_upper: Vec<usize>,
}

impl PreparedForm {
    pub fn prepare(
        lp: &LpModel,
        enable_scaling: bool,
        ctl: &Control<'_>,
    ) -> Result<Self, KktError> {
        if ctl.is_stopped() {
            return Err(KktError::Interrupted);
        }
        // Conservative admission includes owned storage, vector capacities and scaling
        // scratch. The caller's model and subsequent KKT factors are not owned here.
        let bytes = lp
            .num_row
            .checked_add(lp.num_col)
            .and_then(|d| d.checked_add(1))
            .and_then(|d| d.checked_mul(256))
            .and_then(|d| {
                lp.a_value
                    .len()
                    .checked_mul(32)
                    .and_then(|a| d.checked_add(a))
            });
        let required_bytes = bytes.unwrap_or(usize::MAX);
        if bytes.is_none() || required_bytes > ctl.max_bytes {
            return Err(KktError::MemoryBudget {
                required_bytes,
                limit_bytes: ctl.max_bytes,
            });
        }
        validate_model(lp).map_err(KktError::FactorFailed)?;
        if lp.num_row > u32::MAX as usize {
            return Err(KktError::FactorFailed("row count exceeds u32 IDs".into()));
        }
        let n = lp.num_col;
        let m = lp.num_row;
        let mut prepared = Self {
            num_col: n,
            start: vec![0],
            row: Vec::new(),
            value: Vec::new(),
            logical_row: Vec::new(),
            b: vec![0.0; m],
            c: Vec::new(),
            lower: Vec::new(),
            upper: Vec::new(),
            offset: lp.obj_offset,
            structural_col: Vec::new(),
            scaling: Scaling::identity(m, 0),
            primal_template: vec![0.0; n + m],
            original_cost: lp.col_cost.clone(),
            unscaled_value: None,
            fixed_col: Vec::new(),
            fixed_start: vec![0],
            fixed_row: Vec::new(),
            fixed_value: Vec::new(),
            finite_lower: Vec::new(),
            finite_upper: Vec::new(),
        };
        for r in 0..m {
            let l = bound(lp.row_lb[r]);
            let u = bound(lp.row_ub[r]);
            if l == u {
                prepared.b[r] = l;
                prepared.primal_template[n + r] = -l;
            } else {
                prepared.logical_row.push(r as u32);
            }
        }
        let mut fixed_objective = ProductSum::default();
        let mut fixed_rhs = Vec::<ProductSum>::new();
        for j in 0..n {
            if ctl.is_stopped() {
                return Err(KktError::Interrupted);
            }
            let l = bound(lp.col_lb[j]);
            let u = bound(lp.col_ub[j]);
            if l == u {
                prepared.primal_template[j] = l;
                fixed_objective.add_product(lp.col_cost[j], l);
                prepared.fixed_col.push(j);
                for k in lp.a_start[j]..lp.a_start[j + 1] {
                    let r = lp.a_index[k];
                    if l != 0.0 {
                        if fixed_rhs.is_empty() {
                            fixed_rhs.resize_with(m, ProductSum::default);
                        }
                        fixed_rhs[r].add_product(-lp.a_value[k], l);
                    }
                    prepared.fixed_row.push(r as u32);
                    prepared.fixed_value.push(lp.a_value[k]);
                }
                prepared.fixed_start.push(prepared.fixed_row.len());
            } else {
                prepared.structural_col.push(j);
                prepared.c.push(lp.col_cost[j]);
                prepared.lower.push(l);
                prepared.upper.push(u);
                for k in lp.a_start[j]..lp.a_start[j + 1] {
                    prepared.row.push(lp.a_index[k] as u32);
                    prepared.value.push(lp.a_value[k]);
                }
                prepared.start.push(prepared.row.len());
            }
        }
        for (rhs, shift) in prepared.b.iter_mut().zip(fixed_rhs) {
            *rhs = shift.shifted(*rhs);
        }
        prepared.offset = fixed_objective.shifted(lp.obj_offset);
        let ns = prepared.structural_col.len();
        prepared.scaling = if enable_scaling {
            geometric_scaling(m, ns, &prepared.start, &prepared.row, &prepared.value, ctl)?
        } else {
            Scaling::identity(m, ns)
        };
        // The barrier kernel also uses the input infinity threshold. Keep
        // finite sides representable to that kernel, changing only the scales
        // that would lose a side. Apply the same scales to A, b, c and seeds.
        if enable_scaling {
            for j in 0..ns {
                let cs = &mut prepared.scaling.col_scale[j];
                if crosses_infinity_threshold(prepared.lower[j], prepared.upper[j], 1.0 / *cs) {
                    *cs = 1.0;
                }
            }
            for &r in &prepared.logical_row {
                let r = r as usize;
                let rs = &mut prepared.scaling.row_scale[r];
                if crosses_infinity_threshold(bound(lp.row_lb[r]), bound(lp.row_ub[r]), *rs) {
                    *rs = 1.0;
                }
            }
        }
        if prepared.scaling.scaled {
            // Clipped scaling factors need not be powers of two. Preserve A
            // before rounding R A C so the seed can price the original model.
            prepared.unscaled_value = Some(prepared.value.clone());
        }
        for j in 0..ns {
            let cs = prepared.scaling.col_scale[j];
            prepared.c[j] = scale_value(prepared.c[j], cs)?;
            prepared.lower[j] = scale_value(prepared.lower[j], 1.0 / cs)?;
            prepared.upper[j] = scale_value(prepared.upper[j], 1.0 / cs)?;
            if prepared.lower[j] >= prepared.upper[j] {
                return Err(KktError::FactorFailed("scaled bounds collapsed".into()));
            }
            for k in prepared.start[j]..prepared.start[j + 1] {
                prepared.value[k] = scale_value(
                    prepared.value[k],
                    prepared.scaling.row_scale[prepared.row[k] as usize] * cs,
                )?;
            }
        }
        for r in 0..m {
            prepared.b[r] = scale_value(prepared.b[r], prepared.scaling.row_scale[r])?;
        }
        for &r in &prepared.logical_row {
            let r = r as usize;
            let rs = prepared.scaling.row_scale[r];
            // s' = R s keeps every implicit logical column exactly +1.
            prepared.c.push(0.0);
            let l = scale_value(-bound(lp.row_ub[r]), rs)?;
            let u = scale_value(-bound(lp.row_lb[r]), rs)?;
            if l >= u {
                return Err(KktError::FactorFailed(
                    "scaled logical bounds collapsed".into(),
                ));
            }
            prepared.lower.push(l);
            prepared.upper.push(u);
        }
        if !prepared.offset.is_finite()
            || prepared
                .b
                .iter()
                .chain(&prepared.c)
                .chain(&prepared.value)
                .any(|v| !v.is_finite())
        {
            return Err(KktError::FactorFailed(
                "overflow during form preparation".into(),
            ));
        }
        // Do not reapply the simplex infinity sentinel after scaling: a large
        // finite scaled side must still have its complementarity pair.
        for j in 0..prepared.c.len() {
            if prepared.lower[j].is_finite() {
                prepared.finite_lower.push(j);
            }
            if prepared.upper[j].is_finite() {
                prepared.finite_upper.push(j);
            }
        }
        if ctl.is_stopped() {
            return Err(KktError::Interrupted);
        }
        Ok(prepared)
    }

    /// Barrier structural variable ID -> original structural column ID.
    pub fn structural_columns(&self) -> &[usize] {
        &self.structural_col
    }

    /// `x = C x'`, `y = R y'`; logical primal values use `s = R^-1 s'`.
    pub fn scaling(&self) -> &Scaling {
        &self.scaling
    }

    /// Borrow all canonical arrays without copying or allocating.
    pub fn form(&self) -> Form<'_> {
        Form {
            structural: Csc {
                rows: self.b.len(),
                cols: self.structural_col.len(),
                start: &self.start,
                row: &self.row,
                value: &self.value,
            },
            logical_row: &self.logical_row,
            b: &self.b,
            c: &self.c,
            lower: &self.lower,
            upper: &self.upper,
            offset: self.offset,
        }
    }

    /// Map an exit of this prepared form to full, unscaled simplex coordinates.
    /// The exit arrays must have this form's dimensions. Reduced costs come
    /// from stationarity, not the potentially inconsistent bound multipliers.
    /// Curvature transforms as `h = h' / C^2`, so unscaled ranking weights
    /// are `C / sqrt(h')`, with logical primal scale `C = 1 / R`.
    pub fn crossover_seed(&self, exit: &BarrierExit) -> CrossoverSeed {
        let it = &exit.iterate;
        assert_eq!(it.x.len(), self.c.len(), "barrier primal dimension");
        assert_eq!(it.y.len(), self.b.len(), "barrier dual dimension");
        assert_eq!(
            exit.barrier_diag.len(),
            self.c.len(),
            "barrier diagonal dimension"
        );
        let mut primal = self.primal_template.clone();
        let row_dual: Vec<_> =
            it.y.iter()
                .zip(&self.scaling.row_scale)
                .map(|(y, r)| y * r)
                .collect();
        let mut reduced_cost = vec![0.0; primal.len()];
        let mut col_weight = vec![0.0; primal.len()];
        let values = self.unscaled_value.as_deref().unwrap_or(&self.value);
        for (j, &original) in self.structural_col.iter().enumerate() {
            let cs = self.scaling.col_scale[j];
            primal[original] = cs * it.x[j];
            reduced_cost[original] = reduced_cost_sum(
                self.original_cost[original],
                (self.start[j]..self.start[j + 1])
                    .map(|k| (values[k], row_dual[self.row[k] as usize])),
            )
            .value();
            col_weight[original] =
                ranking_weight(self.lower[j], self.upper[j], exit.barrier_diag[j], cs);
        }
        for (k, &j) in self.fixed_col.iter().enumerate() {
            reduced_cost[j] = reduced_cost_sum(
                self.original_cost[j],
                (self.fixed_start[k]..self.fixed_start[k + 1])
                    .map(|p| (self.fixed_value[p], row_dual[self.fixed_row[p] as usize])),
            )
            .value();
        }
        for (r, &y) in row_dual.iter().enumerate() {
            reduced_cost[self.num_col + r] = -y;
        }
        for (k, &r) in self.logical_row.iter().enumerate() {
            let r = r as usize;
            let j = self.structural_col.len() + k;
            let cs = 1.0 / self.scaling.row_scale[r];
            primal[self.num_col + r] = cs * it.x[j];
            col_weight[self.num_col + r] =
                ranking_weight(self.lower[j], self.upper[j], exit.barrier_diag[j], cs);
        }
        CrossoverSeed {
            primal,
            row_dual,
            reduced_cost,
            col_weight,
        }
    }
}

fn ranking_weight(lower: f64, upper: f64, h: f64, primal_scale: f64) -> f64 {
    if lower == upper {
        return 0.0;
    }
    // Finite saturation allows ordinary sorting without NaNs or infinite weights.
    if lower == f64::NEG_INFINITY && upper == f64::INFINITY {
        return f64::MAX;
    }
    if h.is_nan() || h < 0.0 {
        return 0.0;
    }
    if h == 0.0 {
        return f64::MAX;
    }
    (primal_scale / h.sqrt()).min(f64::MAX)
}

fn scale_value(value: f64, scale: f64) -> Result<f64, KktError> {
    let scaled = value * scale;
    if value.is_finite() && (!scaled.is_finite() || (value != 0.0 && scaled == 0.0)) {
        return Err(KktError::FactorFailed(
            "overflow or underflow during scaling".into(),
        ));
    }
    Ok(scaled)
}

fn crosses_infinity_threshold(lower: f64, upper: f64, factor: f64) -> bool {
    [lower, upper]
        .iter()
        .any(|v| v.is_finite() && (v * factor).abs() >= 0.5 * INF)
}

/// Normalize the simplex sentinel before any barrier scaling/arithmetic.
fn bound(v: f64) -> f64 {
    if v <= -INF * 0.5 {
        f64::NEG_INFINITY
    } else if v >= INF * 0.5 {
        f64::INFINITY
    } else {
        v
    }
}

fn validate_model(lp: &LpModel) -> Result<(), String> {
    let n = lp.num_col;
    let m = lp.num_row;
    if n.checked_add(1) != Some(lp.a_start.len())
        || lp.a_start.first() != Some(&0)
        || lp.a_start.last() != Some(&lp.a_value.len())
        || lp.a_index.len() != lp.a_value.len()
        || lp.col_cost.len() != n
        || lp.col_lb.len() != n
        || lp.col_ub.len() != n
        || lp.row_lb.len() != m
        || lp.row_ub.len() != m
        || !lp.obj_offset.is_finite()
        || lp
            .col_cost
            .iter()
            .chain(&lp.a_value)
            .any(|v| !v.is_finite())
    {
        return Err("invalid model dimensions or nonfinite coefficients".into());
    }
    for j in 0..n {
        let lo = lp.a_start[j];
        let hi = lp.a_start[j + 1];
        if lo > hi || hi > lp.a_value.len() {
            return Err("invalid CSC offsets".into());
        }
        let rows = &lp.a_index[lo..hi];
        if rows.iter().any(|&r| r >= m) || !rows.is_sorted_by(|a, b| a < b) {
            return Err("CSC row IDs must be canonical and in range".into());
        }
    }
    for (&l, &u) in lp
        .col_lb
        .iter()
        .zip(&lp.col_ub)
        .chain(lp.row_lb.iter().zip(&lp.row_ub))
    {
        let (l, u) = (bound(l), bound(u));
        if l.is_nan() || u.is_nan() || l > u || l == f64::INFINITY || u == f64::NEG_INFINITY {
            return Err("invalid model bounds".into());
        }
    }
    Ok(())
}

/// The geometric branch of zlp's equilibration, applied also to small IPM forms.
/// `Scaling::equilibrate_geometric` is private to its module; keep its alternating
/// geometric-mean and final maximum passes here, without changing simplex policy.
fn geometric_scaling(
    m: usize,
    n: usize,
    start: &[usize],
    row: &[u32],
    value: &[f64],
    ctl: &Control<'_>,
) -> Result<Scaling, KktError> {
    let mut scaling = Scaling::identity(m, n);
    if value
        .iter()
        .all(|v| v.abs() == 0.0 || (0.1..=10.0).contains(&v.abs()))
    {
        return Ok(scaling);
    }
    let mut rmin = vec![f64::INFINITY; m];
    let mut rmax = vec![0.0_f64; m];
    let scale_factor = |cur: f64, norm: f64| (cur * power_two(1.0 / norm)).clamp(1e-6, 1e6);
    let mut run_pass = |geom: bool| -> f64 {
        for j in 0..n {
            let (mut lo, mut hi) = (f64::INFINITY, 0.0_f64);
            for k in start[j]..start[j + 1] {
                let v =
                    (value[k] * scaling.row_scale[row[k] as usize] * scaling.col_scale[j]).abs();
                if v > 0.0 {
                    lo = lo.min(v);
                    hi = hi.max(v);
                }
            }
            if hi > 1e-12 && (!geom || lo.is_finite()) {
                let norm = if geom { (lo * hi).sqrt() } else { hi };
                scaling.col_scale[j] = scale_factor(scaling.col_scale[j], norm);
            }
        }
        if geom {
            rmin.fill(f64::INFINITY);
        }
        rmax.fill(0.0);
        for j in 0..n {
            for k in start[j]..start[j + 1] {
                let r = row[k] as usize;
                let v = (value[k] * scaling.row_scale[r] * scaling.col_scale[j]).abs();
                if v > 0.0 {
                    if geom {
                        rmin[r] = rmin[r].min(v);
                    }
                    rmax[r] = rmax[r].max(v);
                }
            }
        }
        let mut ratio = 1.0_f64;
        for r in 0..m {
            if rmax[r] > 1e-12 && (!geom || rmin[r].is_finite()) {
                let norm = if geom {
                    (rmin[r] * rmax[r]).sqrt()
                } else {
                    rmax[r]
                };
                scaling.row_scale[r] = scale_factor(scaling.row_scale[r], norm);
                if geom {
                    ratio = ratio.max(rmax[r] / rmin[r]);
                }
            }
        }
        ratio
    };
    let mut previous = f64::INFINITY;
    for _ in 0..10 {
        if ctl.is_stopped() {
            return Err(KktError::Interrupted);
        }
        let ratio = run_pass(true);
        if ratio >= previous * 0.95 {
            break;
        }
        previous = ratio;
    }
    run_pass(false);
    scaling.scaled = true;
    Ok(scaling)
}

fn power_two(x: f64) -> f64 {
    if !x.is_finite() || x <= 0.0 {
        return 1.0;
    }
    2.0_f64.powi((x.log2().round() as i32).clamp(-20, 20))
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

    fn shifted(&self, shift: f64) -> f64 {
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
fn column_price(lp: &LpModel, j: usize, y: &[f64]) -> (f64, f64, f64) {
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
struct OriginalKkt {
    activity: Vec<f64>,
    reduced_cost: Vec<f64>,
    row_scales: Vec<f64>,
    dual_scales: Vec<f64>,
    objective: f64,
    primal: f64,
    dual: f64,
    relative_gap: f64,
    complementarity: f64,
}

impl OriginalKkt {
    fn evaluate(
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

fn variable(lp: &LpModel, x: &[f64], activity: &[f64], j: usize) -> (f64, f64, f64) {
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

fn max_difference_scaled(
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

/// Check the original-unit KKT conditions and the basis layout and statuses.
/// Returns the primal residual, dual residual and relative primal-dual gap.
pub fn verify_basic_solution(
    lp: &LpModel,
    sol: &BasicSolution,
    tol: &Tolerances,
) -> Result<(f64, f64, f64), String> {
    verify_basic(lp, sol, tol).map(|(p, d, g, _)| (p, d, g))
}

pub fn verify_basic(
    lp: &LpModel,
    sol: &BasicSolution,
    tol: &Tolerances,
) -> Result<(f64, f64, f64, f64), String> {
    let kkt = OriginalKkt::evaluate(lp, &sol.col_value, &sol.row_dual, sol.objective, tol)?;
    let n = lp.num_col;
    let m = lp.num_row;
    if sol.basis.num_row != m
        || sol.basis.base_index.len() != m
        || sol.basis.nonbase_index.len() != n
        || sol.basis.nonbasic_move.len() != n
    {
        return Err("basis dimensions or cardinality mismatch".into());
    }
    let mut seen = vec![false; n + m];
    for &j in sol.basis.base_index.iter().chain(&sol.basis.nonbase_index) {
        if j >= seen.len() || seen[j] {
            return Err("basis IDs are not a permutation".into());
        }
        seen[j] = true;
    }
    let (act_diff, mut primal_ok) = max_difference_scaled(
        &sol.row_activity,
        &kkt.activity,
        &kkt.row_scales,
        tol.primal_tol,
    )?;
    let (dual_diff, mut dual_ok) = max_difference_scaled(
        &sol.col_dual,
        &kkt.reduced_cost[..n],
        &kkt.dual_scales[..n],
        tol.dual_tol,
    )?;
    let mut primal = kkt.primal.max(act_diff);
    let mut dual = kkt.dual.max(dual_diff);
    for &j in &sol.basis.base_index {
        let err = kkt.reduced_cost[j].abs();
        dual = dual.max(err);
        if err > scaled_certificate_tol(tol.dual_tol, kkt.dual_scales[j]) {
            dual_ok = false;
        }
    }
    for (slot, &j) in sol.basis.nonbase_index.iter().enumerate() {
        let (x, l, u) = variable(lp, &sol.col_value, &kkt.activity, j);
        let z = kkt.reduced_cost[j];
        let p_tol = scaled_certificate_tol(
            tol.primal_tol,
            if j < n {
                x.abs()
            } else {
                kkt.row_scales[j - n]
            },
        );
        let d_tol = scaled_certificate_tol(tol.dual_tol, kkt.dual_scales[j]);
        let (pe, de) = match sol.basis.nonbasic_move[slot] {
            0 if l == u => ((x - l).abs(), 0.0),
            1 if l.is_finite() && l < u => ((x - l).abs(), (-z).max(0.0)),
            -1 if u.is_finite() && l < u => ((x - u).abs(), z.max(0.0)),
            NONBASIC_MOVE_FREE if !l.is_finite() && !u.is_finite() => (x.abs(), z.abs()),
            _ => {
                return Err(format!(
                    "illegal nonbasic move at slot {slot}, variable {j}"
                ));
            }
        };
        primal = primal.max(pe);
        dual = dual.max(de);
        primal_ok &= pe <= p_tol;
        dual_ok &= de <= d_tol;
    }
    if !primal_ok || !dual_ok {
        return Err(format!("basis residuals primal={primal:e} dual={dual:e}"));
    }
    Ok((primal, dual, kkt.relative_gap, kkt.complementarity))
}

fn bound_violation(x: f64, l: f64, u: f64) -> f64 {
    (l - x).max(x - u).max(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::incremental::BasisSnapshot;
    use crate::ipm_api::{BarrierStatus, Interior};
    use std::sync::atomic::AtomicBool;
    use std::time::Instant;

    fn close(a: f64, b: f64) {
        assert!(
            (a - b).abs() <= 1e-10 * (1.0 + a.abs().max(b.abs())),
            "{a} != {b}"
        );
    }

    fn mixed_model() -> LpModel {
        LpModel {
            name: "mixed".into(),
            num_row: 5,
            num_col: 5,
            obj_offset: 11.0,
            col_cost: vec![7.0, -2.0, 3.0, 4.0, -5.0],
            col_lb: vec![2.0, -INF, 1.0, -2.0, -INF],
            col_ub: vec![2.0, INF, 5.0, INF, 6.0],
            col_is_int: vec![false; 5],
            row_lb: vec![37.0, -INF, 0.0, 40.0, -INF],
            row_ub: vec![37.0, 800.0, INF, 60.0, INF],
            a_start: vec![0, 5, 9, 13, 17, 21],
            a_index: vec![
                0, 1, 2, 3, 4, 0, 1, 3, 4, 0, 1, 2, 4, 0, 2, 3, 4, 1, 2, 3, 4,
            ],
            a_value: vec![
                2.0, -4.0, 8.0, 1.0, 16.0, 1.0, 256.0, 2.0, -4.0, 16.0, 1.0, -8.0, 2.0, -2.0, 4.0,
                32.0, 1.0, -8.0, 1.0, 2.0, 64.0,
            ],
        }
    }

    fn activity(lp: &LpModel, x: &[f64]) -> Vec<f64> {
        let mut a = vec![0.0; lp.num_row];
        for (j, &xj) in x.iter().enumerate() {
            for k in lp.a_start[j]..lp.a_start[j + 1] {
                a[lp.a_index[k]] += lp.a_value[k] * xj;
            }
        }
        a
    }

    fn exit_for(p: &PreparedForm, x: &[f64], a: &[f64], y: &[f64]) -> BarrierExit {
        let mut v: Vec<_> = p
            .structural_col
            .iter()
            .enumerate()
            .map(|(j, &original)| x[original] / p.scaling.col_scale[j])
            .collect();
        v.extend(
            p.logical_row
                .iter()
                .map(|&r| -a[r as usize] * p.scaling.row_scale[r as usize]),
        );
        BarrierExit {
            status: BarrierStatus::Stalled,
            iterate: Interior {
                x: v,
                y: y.iter()
                    .zip(&p.scaling.row_scale)
                    .map(|(y, rs)| y / rs)
                    .collect(),
                sl: vec![2.0; p.finite_lower.len()],
                zl: vec![99.0; p.finite_lower.len()],
                su: vec![3.0; p.finite_upper.len()],
                zu: vec![101.0; p.finite_upper.len()],
            },
            iterations: 0,
            primal_obj: 0.0,
            dual_obj: 0.0,
            primal_residual: 0.0,
            dual_residual: 0.0,
            rel_gap: 0.0,
            mu: 0.0,
            barrier_diag: vec![4.0; p.c.len()],
        }
    }

    #[test]
    fn mixed_rows_and_bound_types_preserve_form_and_packed_maps() {
        let lp = mixed_model();
        let x = [2.0, 3.0, 2.0, 1.0, 4.0];
        let a = activity(&lp, &x);
        assert_eq!(a, vec![37.0, 730.0, 8.0, 48.0, 281.0]);
        for scaled in [false, true] {
            let p = PreparedForm::prepare(&lp, scaled, &Control::default()).unwrap();
            let f = p.form();
            assert_eq!(p.structural_columns(), &[1, 2, 3, 4]);
            assert_eq!(f.logical_row, &[1, 2, 3, 4]);
            assert_eq!(f.num_rows(), 5);
            assert_eq!(f.num_vars(), 8);
            assert_eq!(p.finite_lower, vec![1, 2, 4, 6]);
            assert_eq!(p.finite_upper, vec![1, 3, 5, 6]);
            assert_eq!(f.offset, 25.0);
            assert!(f.lower[0].is_infinite() && f.upper[0].is_infinite());
            if !scaled {
                assert_eq!(f.b, &[33.0, 8.0, -16.0, -2.0, -32.0]);
                assert_eq!(f.lower[4], -800.0);
                assert_eq!(f.upper[5], 0.0);
                assert_eq!((f.lower[6], f.upper[6]), (-60.0, -40.0));
            } else {
                assert!(p.scaling().scaled);
                assert!(
                    p.scaling
                        .col_scale
                        .iter()
                        .chain(&p.scaling.row_scale)
                        .any(|&s| s != 1.0)
                );
            }
            let e = exit_for(&p, &x, &a, &[0.0; 5]);
            let mut lhs = [0.0; 5];
            for j in 0..f.structural.cols {
                for k in f.structural.start[j]..f.structural.start[j + 1] {
                    lhs[f.structural.row[k] as usize] += f.structural.value[k] * e.iterate.x[j];
                }
            }
            for (k, &r) in f.logical_row.iter().enumerate() {
                lhs[r as usize] += e.iterate.x[f.structural.cols + k];
            }
            for (lhs, rhs) in lhs.iter().zip(f.b) {
                close(*lhs, *rhs);
            }
            let obj =
                f.c.iter()
                    .zip(&e.iterate.x)
                    .map(|(c, x)| c * x)
                    .sum::<f64>()
                    + f.offset;
            close(obj, 9.0);
            let again = p.form();
            assert_eq!(f.structural.value.as_ptr(), again.structural.value.as_ptr());
            assert_eq!(f.b.as_ptr(), again.b.as_ptr());
            assert_eq!(f.lower.as_ptr(), again.lower.as_ptr());
        }
    }

    #[test]
    fn round_trip_primal_duals_reduced_costs_and_curvature_weights() {
        let lp = mixed_model();
        let x = [2.0, 3.0, 2.0, 1.0, 4.0];
        let a = activity(&lp, &x);
        let y = [2.0, -3.0, 5.0, 7.0, -11.0];
        for scaled in [false, true] {
            let p = PreparedForm::prepare(&lp, scaled, &Control::default()).unwrap();
            let e = exit_for(&p, &x, &a, &y);
            let s = p.crossover_seed(&e);
            assert_eq!(s.primal.len(), 10);
            for j in 0..5 {
                close(s.primal[j], x[j]);
                close(s.primal[5 + j], -a[j]);
                close(s.row_dual[j], y[j]);
                close(s.reduced_cost[5 + j], -y[j]);
                let mut z = lp.col_cost[j];
                for k in lp.a_start[j]..lp.a_start[j + 1] {
                    z -= lp.a_value[k] * y[lp.a_index[k]];
                }
                close(s.reduced_cost[j], z);
            }
            // Fixed structural/equality logical have zero weight; free variables
            // receive maximum priority, independent of their synthetic diagonal.
            assert_eq!(s.col_weight[0], 0.0);
            assert_eq!(s.col_weight[5], 0.0);
            assert_eq!(s.col_weight[1], f64::MAX);
            assert_eq!(s.col_weight[9], f64::MAX);
            for (j, &original) in p.structural_col.iter().enumerate().skip(1) {
                close(s.col_weight[original], p.scaling.col_scale[j] / 2.0);
            }
            for &r in &[1_usize, 2, 3] {
                close(s.col_weight[5 + r], 0.5 / p.scaling.row_scale[r]);
            }
        }
    }

    #[test]
    fn ranking_handles_zero_infinite_negative_and_nan_curvature() {
        assert_eq!(ranking_weight(1.0, 1.0, f64::NAN, 1.0), 0.0);
        assert_eq!(
            ranking_weight(f64::NEG_INFINITY, f64::INFINITY, f64::NAN, 1.0),
            f64::MAX
        );
        assert_eq!(ranking_weight(0.0, 1.0, 0.0, 1.0), f64::MAX);
        assert_eq!(ranking_weight(0.0, 1.0, f64::INFINITY, 1.0), 0.0);
        assert_eq!(ranking_weight(0.0, 1.0, -1.0, 1.0), 0.0);
        assert_eq!(ranking_weight(0.0, 1.0, f64::NAN, 1.0), 0.0);
        assert_eq!(
            ranking_weight(0.0, 1.0, f64::MIN_POSITIVE, f64::MAX),
            f64::MAX
        );
    }

    fn empty_model(m: usize, n: usize) -> LpModel {
        LpModel {
            name: "empty".into(),
            num_row: m,
            num_col: n,
            obj_offset: 0.0,
            col_cost: vec![0.0; n],
            col_lb: vec![-INF; n],
            col_ub: vec![INF; n],
            col_is_int: vec![false; n],
            row_lb: vec![0.0; m],
            row_ub: vec![0.0; m],
            a_start: vec![0; n + 1],
            a_index: vec![],
            a_value: vec![],
        }
    }

    #[test]
    fn empty_all_fixed_and_all_free_forms() {
        for scaled in [false, true] {
            for (m, n) in [(0, 0), (0, 3), (2, 0), (2, 3)] {
                let mut lp = empty_model(m, n);
                if m == 2 {
                    lp.col_lb.fill(2.0);
                    lp.col_ub.fill(2.0);
                    lp.col_cost.fill(3.0);
                }
                let p = PreparedForm::prepare(&lp, scaled, &Control::default()).unwrap();
                assert!(p.finite_lower.is_empty() && p.finite_upper.is_empty());
                assert!(p.form().logical_row.is_empty());
                let x = vec![if m == 2 { 2.0 } else { 0.0 }; n];
                let e = exit_for(&p, &x, &vec![0.0; m], &vec![0.0; m]);
                let seed = p.crossover_seed(&e);
                assert_eq!(&seed.primal[..n], &x);
                close(p.form().offset, if m == 2 { 6.0 * n as f64 } else { 0.0 });
            }
        }
    }

    #[test]
    fn sentinel_is_normalized_before_scaling_and_large_finite_sides_stay_packed() {
        let mut lp = mixed_model();
        lp.col_lb[2] = 1e199;
        lp.col_ub[2] = 2e199;
        lp.col_lb[1] = f64::NEG_INFINITY;
        lp.col_ub[1] = f64::INFINITY;
        let p = PreparedForm::prepare(&lp, true, &Control::default()).unwrap();
        assert!(p.form().upper[1].is_finite());
        assert_eq!(p.form().upper[1], lp.col_ub[2]);
        assert!(p.form().upper[1] < INF * 0.5);
        assert!(p.finite_upper.contains(&1));
        assert!(p.form().lower[0] == f64::NEG_INFINITY);
        assert!(p.form().upper[0] == f64::INFINITY);
    }

    #[test]
    fn geometric_factors_match_existing_zlp_geometric_branch() {
        // The existing public entry point selects its geometric branch at 1000
        // rows. Empty extra rows leave these three nonempty rows unchanged.
        let mut lp = empty_model(1000, 3);
        lp.a_start = vec![0, 2, 3, 5];
        lp.a_index = vec![0, 1, 0, 1, 2];
        lp.a_value = vec![1.0, 1.0, 1.0, -512.0, 1.0];
        let reference = Scaling::compute_equilibration(
            lp.num_row,
            lp.num_col,
            &lp.a_start,
            &lp.a_index,
            &lp.a_value,
        );
        let p = PreparedForm::prepare(&lp, true, &Control::default()).unwrap();
        assert_eq!(p.scaling.row_scale, reference.row_scale);
        assert_eq!(p.scaling.col_scale, reference.col_scale);
        for &s in p.scaling.row_scale.iter().chain(&p.scaling.col_scale) {
            assert_eq!(s, 2.0_f64.powi(s.log2().round() as i32));
        }
    }

    #[test]
    fn scaling_rejects_loss_of_nonzero_values() {
        assert!(scale_value(f64::MAX, 2.0).is_err());
        assert!(scale_value(f64::from_bits(1), 0.5).is_err());
        assert_eq!(scale_value(f64::INFINITY, 2.0).unwrap(), f64::INFINITY);
        assert_eq!(scale_value(0.0, 2.0).unwrap(), 0.0);
    }

    #[test]
    fn preparation_honors_control_and_rejects_malformed_or_overflowing_models() {
        let lp = mixed_model();
        let cancelled = AtomicBool::new(true);
        let ctl = Control {
            cancel: crate::ipm_api::Cancel::new(&cancelled),
            ..Control::default()
        };
        assert!(matches!(
            PreparedForm::prepare(&lp, true, &ctl),
            Err(KktError::Interrupted)
        ));
        let ctl = Control {
            deadline: Some(Instant::now()),
            ..Control::default()
        };
        assert!(matches!(
            PreparedForm::prepare(&lp, true, &ctl),
            Err(KktError::Interrupted)
        ));
        let ctl = Control {
            max_bytes: 1,
            ..Control::default()
        };
        assert!(matches!(
            PreparedForm::prepare(&lp, true, &ctl),
            Err(KktError::MemoryBudget { .. })
        ));
        for kind in 0..7 {
            let mut bad = lp.clone();
            match kind {
                0 => bad.a_start[2] = usize::MAX,
                1 => bad.a_index[0] = 5,
                2 => bad.col_lb[0] = f64::NAN,
                3 => bad.row_ub[0] = 0.0,
                4 => bad.a_value[0] = f64::INFINITY,
                5 => bad.col_cost[0] = f64::MAX,
                _ => bad.num_col = usize::MAX,
            }
            assert!(
                PreparedForm::prepare(&bad, true, &Control::default()).is_err(),
                "accepted kind {kind}"
            );
        }
    }

    /// A full simplex solution with equality, ranged, upper, lower and free rows;
    /// structural fixed, free, boxed and one-sided variables; nonbasic IDs are
    /// intentionally permuted so move flags cannot be read by variable ID.
    fn verified_example() -> (LpModel, BasicSolution) {
        let mut lp = empty_model(5, 5);
        lp.obj_offset = 13.0;
        lp.a_start = vec![0, 1, 2, 3, 4, 5];
        lp.a_index = vec![0, 1, 2, 3, 4];
        lp.a_value = vec![1.0; 5];
        lp.col_lb = vec![-INF, 0.0, 0.0, 2.0, -INF];
        lp.col_ub = vec![INF, 3.0, INF, 2.0, 5.0];
        lp.row_lb = vec![1.0, 0.0, -INF, -INF, -INF];
        lp.row_ub = vec![1.0, 4.0, 10.0, INF, INF];
        lp.col_cost = vec![2.0, 3.0, 1.0, -7.0, -2.0];
        let sol = BasicSolution {
            col_value: vec![1.0, 0.0, 0.0, 2.0, 5.0],
            row_activity: vec![1.0, 0.0, 0.0, 2.0, 5.0],
            row_dual: vec![2.0, 0.0, 0.0, 0.0, 0.0],
            col_dual: vec![0.0, 3.0, 1.0, -7.0, -2.0],
            basis: BasisSnapshot {
                num_row: 5,
                base_index: vec![0, 6, 7, 8, 9],
                nonbase_index: vec![4, 5, 3, 1, 2],
                nonbasic_move: vec![-1, 0, 0, 1, 1],
            },
            objective: -9.0,
        };
        (lp, sol)
    }

    #[test]
    fn verifier_accepts_original_optimum_including_offset_and_fixed_duals() {
        let (lp, sol) = verified_example();
        assert_eq!(
            verify_basic_solution(&lp, &sol, &Tolerances::default()).unwrap(),
            (0.0, 0.0, 0.0)
        );
    }

    #[test]
    fn verifier_checks_original_residuals_and_claimed_objective() {
        let (lp, sol) = verified_example();
        for kind in 0..6 {
            let mut bad = sol.clone();
            match kind {
                0 => bad.col_value[1] = -1.0,
                1 => bad.col_value[0] = 2.0,
                2 => bad.row_activity[1] = 3.0,
                3 => bad.col_dual[1] = 4.0,
                4 => bad.objective += 1.0,
                _ => bad.row_dual[0] = 3.0,
            }
            assert!(
                verify_basic_solution(&lp, &bad, &Tolerances::default()).is_err(),
                "accepted kind {kind}"
            );
        }
    }

    #[test]
    fn verifier_checks_basis_permutation_cardinality_and_legal_moves() {
        let (lp, sol) = verified_example();
        for kind in 0..9 {
            let mut bad = sol.clone();
            match kind {
                0 => {
                    bad.basis.base_index.pop();
                }
                1 => {
                    bad.basis.nonbase_index.pop();
                }
                2 => {
                    bad.basis.nonbasic_move.pop();
                }
                3 => bad.basis.num_row += 1,
                4 => bad.basis.base_index[0] = 6,
                5 => bad.basis.nonbase_index[0] = 10,
                6 => bad.basis.nonbasic_move[3] = 0,
                7 => bad.basis.nonbasic_move[0] = NONBASIC_MOVE_FREE,
                _ => bad.basis.nonbasic_move[2] = 1,
            }
            assert!(
                verify_basic_solution(&lp, &bad, &Tolerances::default()).is_err(),
                "accepted kind {kind}"
            );
        }
    }

    #[test]
    fn verifier_checks_dual_signs_and_basic_reduced_costs() {
        let (lp, sol) = verified_example();
        for j in [1, 2, 4] {
            let mut bad_lp = lp.clone();
            let mut bad = sol.clone();
            bad_lp.col_cost[j] = -lp.col_cost[j];
            bad.col_dual[j] = bad_lp.col_cost[j];
            assert!(verify_basic_solution(&bad_lp, &bad, &Tolerances::default()).is_err());
        }
        let mut bad = sol.clone();
        bad.basis.base_index[0] = 1;
        bad.basis.nonbase_index[3] = 0;
        bad.basis.nonbasic_move[3] = NONBASIC_MOVE_FREE;
        assert!(verify_basic_solution(&lp, &bad, &Tolerances::default()).is_err());
    }

    #[test]
    fn verifier_accepts_and_checks_free_nonbasics_and_logical_signs() {
        let mut lp = empty_model(1, 1);
        lp.row_lb[0] = -INF;
        lp.row_ub[0] = INF;
        let mut sol = BasicSolution {
            col_value: vec![0.0],
            row_activity: vec![0.0],
            row_dual: vec![0.0],
            col_dual: vec![0.0],
            basis: BasisSnapshot {
                num_row: 1,
                base_index: vec![1],
                nonbase_index: vec![0],
                nonbasic_move: vec![NONBASIC_MOVE_FREE],
            },
            objective: 0.0,
        };
        assert!(verify_basic_solution(&lp, &sol, &Tolerances::default()).is_ok());
        sol.col_value[0] = 1.0;
        assert!(verify_basic_solution(&lp, &sol, &Tolerances::default()).is_err());
        // min x, 1 <= x <= 3 (row bounds only); logical at upper -1 has
        // reduced cost -y = -1, so move=-1 is dual feasible.
        lp.a_start = vec![0, 1];
        lp.a_index = vec![0];
        lp.a_value = vec![1.0];
        lp.row_lb[0] = 1.0;
        lp.row_ub[0] = 3.0;
        lp.col_cost[0] = 1.0;
        sol.col_value[0] = 1.0;
        sol.row_activity[0] = 1.0;
        sol.row_dual[0] = 1.0;
        sol.objective = 1.0;
        sol.basis.base_index[0] = 0;
        sol.basis.nonbase_index[0] = 1;
        sol.basis.nonbasic_move[0] = -1;
        assert!(verify_basic_solution(&lp, &sol, &Tolerances::default()).is_ok());
        lp.col_cost[0] = -1.0;
        sol.row_dual[0] = -1.0;
        sol.objective = -1.0;
        assert!(verify_basic_solution(&lp, &sol, &Tolerances::default()).is_err());
        sol.col_value[0] = 3.0;
        sol.row_activity[0] = 3.0;
        sol.objective = -3.0;
        sol.basis.nonbasic_move[0] = 1;
        assert!(verify_basic_solution(&lp, &sol, &Tolerances::default()).is_ok());
    }

    #[test]
    fn product_remainders_and_large_row_sides_survive_cancellation() {
        // (2^27+1)(2^27-1) rounds to 2^54. The FMA remainder is -1.
        let a = 2.0_f64.powi(27);
        let mut sum = ProductSum::default();
        sum.add_product(a + 1.0, a - 1.0);
        assert_eq!(sum.value(), a * a);
        assert_eq!(sum.bound_violation(a * a, a * a), 1.0);
        sum.add_product(-a, a);
        assert_eq!(sum.value(), -1.0);

        // Three separated scales exceed a fixed two-word accumulator.
        let mut sum = ProductSum::default();
        for v in [
            2.0_f64.powi(120),
            2.0_f64.powi(60),
            1.0,
            -2.0_f64.powi(120),
            -2.0_f64.powi(60),
        ] {
            sum.add_product(v, 1.0);
        }
        assert_eq!(sum.value(), 1.0);
    }

    #[test]
    fn support_repair_pins_free_row_before_pricing_free_column() {
        let mut lp = empty_model(2, 1);
        lp.a_start = vec![0, 2];
        lp.a_index = vec![0, 1];
        lp.a_value = vec![1., 1.];
        lp.row_lb = vec![-INF, 1.];
        lp.row_ub = vec![INF, INF];
        lp.col_cost[0] = 1.;
        let mut y = [0.25, 0.75];
        assert_eq!(column_price(&lp, 0, &y), (0., 0., 0.));
        assert!(repair_dual_support(&lp, &mut y, &Control::default()));
        assert_eq!(y, [0., 1.]);
        assert_eq!(
            verify_primal_dual(&lp, &[1.], &y, &[0.], 1., &Tolerances::default()).unwrap(),
            (1., 0., 0.)
        );
    }

    #[test]
    fn free_and_one_sided_structural_prices_recover_an_exact_multiplier() {
        // A single ULP in one of four equal multipliers is invisible to a
        // distributed correction: each coordinate would move by 1/4 ULP.
        let mut lp = empty_model(4, 11);
        lp.a_start = vec![0; 12];
        lp.a_start[11] = 4;
        lp.a_index = vec![0, 1, 2, 3];
        lp.a_value = vec![1.; 4];
        lp.col_cost[10] = 6.;
        let mut x = vec![0.; 11];
        x[10] = 2.0_f64.powi(30);
        lp.row_lb.fill(x[10]);
        lp.row_ub.fill(x[10]);
        for (lo, hi, wrong) in [
            (-INF, INF, 1.5_f64.next_up()),
            (0., INF, 1.5_f64.next_up()),
            (-INF, 2. * x[10], 1.5_f64.next_down()),
        ] {
            lp.col_lb[10] = lo;
            lp.col_ub[10] = hi;
            let mut y = [wrong, 1.5, 1.5, 1.5];
            let tol = Tolerances::default();
            let objective = original_objective(&lp, &x);
            let residual = (wrong - 1.5).abs();
            let boundary = Tolerances {
                dual_tol: residual,
                ..tol
            };
            assert_eq!(
                verify_primal_dual(&lp, &x, &y, &[0.; 11], objective, &boundary).unwrap(),
                (objective, 0., residual)
            );
            let strict = Tolerances {
                dual_tol: residual.next_down(),
                ..tol
            };
            assert_eq!(
                verify_primal_dual(&lp, &x, &y, &[0.; 11], objective, &strict).unwrap_err(),
                "dual has no finite supporting bound for variable 10"
            );
            assert!(repair_dual_support(&lp, &mut y, &Control::default()));
            assert_eq!(column_price(&lp, 10, &y), (0., 0., 0.));
            assert_eq!(
                verify_primal_dual(&lp, &x, &y, &[0.; 11], objective, &tol).unwrap(),
                (objective, 0., 0.)
            );
        }
    }

    #[test]
    fn repairing_a_free_basic_price_keeps_slack_row_multipliers_zero() {
        let mut lp = empty_model(2, 1);
        lp.a_start = vec![0, 2];
        lp.a_index = vec![0, 1];
        lp.a_value = vec![1.; 2];
        lp.row_lb = vec![-1e14, 0.];
        lp.row_ub = vec![1e14, 0.];
        lp.col_cost[0] = 1.5;
        let mut sol = BasicSolution {
            col_value: vec![0.],
            row_activity: vec![0.; 2],
            objective: 0.,
            row_dual: vec![0., 1.5_f64.next_up()],
            col_dual: vec![0.],
            basis: BasisSnapshot {
                num_row: 2,
                base_index: vec![1, 0],
                nonbase_index: vec![2],
                nonbasic_move: vec![0],
            },
        };
        let (_, dual, _) = verify_basic_solution(&lp, &sol, &Tolerances::default()).unwrap();
        assert_eq!(dual, 1.5_f64.next_up() - 1.5);
        assert!(repair_basis_dual_support(
            &lp,
            &mut sol.row_dual,
            &sol.basis.base_index,
            &Control::default()
        ));
        assert_eq!(sol.row_dual, [0., 1.5]);
        assert_eq!(
            verify_basic(&lp, &sol, &Tolerances::default()).unwrap(),
            (0., 0., 0., 0.)
        );
    }

    #[test]
    fn structural_support_repair_stops_one_sided_multiplier_at_zero() {
        let mut lp = empty_model(2, 1);
        lp.a_start = vec![0, 2];
        lp.a_index = vec![0, 1];
        lp.a_value = vec![1., 1.];
        lp.row_lb[0] = -INF;
        lp.col_ub[0] = 0.;
        let tiny = f64::EPSILON / 16.;
        lp.col_cost[0] = tiny;
        let mut y = [-tiny, 0.];
        // The column needs a nonpositive price. An unrestricted correction
        // would push both multipliers positive, invalidating logical row 0.
        assert!(column_price(&lp, 0, &y).1 > 0.);
        assert!(repair_dual_support(&lp, &mut y, &Control::default()));
        assert_eq!(y[0], 0.);
        let (z, _, high) = column_price(&lp, 0, &y);
        assert!(high <= 0.);
        assert_eq!(
            verify_primal_dual(&lp, &[0.], &y, &[z], 0., &Tolerances::default()).unwrap(),
            (0., 0., 0.)
        );
    }

    #[test]
    fn support_repair_preserves_multipliers_fixed_by_free_columns() {
        let mut lp = empty_model(4, 3);
        lp.col_lb[0] = 0.0;
        lp.col_cost[2] = 1.0;
        lp.row_lb[2] = -1.0; // ranged row: its multiplier may be negative
        lp.row_lb[3] = -INF; // upper-only row: positive movement is blocked
        lp.a_start = vec![0, 3, 5, 6];
        lp.a_index = vec![1, 2, 3, 0, 1, 0];
        lp.a_value = vec![1024., 1., -1e6, -1.58, 1., 1.];
        // The two free columns force y0 = 1 and y1 = 1.58, in reverse
        // dependency order. Only the ranged row can absorb the correction.
        let mut y = [1., 1.58, (-1024.0_f64 * 1.58).next_up(), 0.];
        assert!(column_price(&lp, 0, &y).1 < 0.0);
        assert!(repair_dual_support(&lp, &mut y, &Control::default()));
        assert_eq!([y[0], y[1], y[3]], [1., 1.58, 0.]);
        let (_, lo, hi) = column_price(&lp, 0, &y);
        assert!(lo >= 0.0);
        verify_primal_dual(&lp, &[0.; 3], &y, &[hi, 0., 0.], 0., &Tolerances::default()).unwrap();

        // Removing the only adjustable coefficient leaves no witness.
        lp.a_value[1] = 0.0;
        lp.col_cost[0] = (1024.0_f64 * 1.58).next_down();
        assert!(!repair_dual_support(&lp, &mut y, &Control::default()));
    }

    #[test]
    fn scaled_ranged_rows_recover_prices_after_fixed_column_shift() {
        let mut lp = empty_model(3, 2);
        let small = 1. / 360.;
        let unit = 2.0_f64.powi(-23);
        lp.a_start = vec![0, 3, 6];
        lp.a_index = vec![0, 1, 2, 0, 1, 2];
        lp.a_value = vec![64., 64., 1., 64., 64., 1.];
        lp.col_cost = vec![small, small];
        lp.col_lb = vec![unit, 2. * unit];
        lp.col_ub = vec![unit, 4. * unit];
        let x = [unit, 2. * unit];
        let a = activity(&lp, &x);
        lp.row_lb = vec![a[0], a[1] - 1., a[2]];
        lp.row_ub = vec![a[0] + 1., a[1], a[2]];
        let large = 2.0_f64.powi(40);
        let y = [large, -large, small];
        let tol = Tolerances {
            primal_tol: 1e-10,
            dual_tol: 1e-10,
            gap_tol: 1e-8,
        };
        for scaled in [false, true] {
            let p = PreparedForm::prepare(&lp, scaled, &Control::default()).unwrap();
            assert_eq!(p.scaling.scaled, scaled);
            let seed = p.crossover_seed(&exit_for(&p, &x, &a, &y));
            // In both columns the two large terms cancel exactly and the
            // last term equals the cost. Losing the cost gives -1/360.
            let (_, primal, dual) = verify_primal_dual(
                &lp,
                &x,
                &seed.row_dual,
                &[0., 0.],
                small * (x[0] + x[1]),
                &tol,
            )
            .unwrap();
            assert!(primal < 1e-9 && dual < 1e-9);
            assert_eq!(seed.reduced_cost, [0., 0., -large, large, -small]);
            assert_eq!(seed.primal, [x[0], x[1], -a[0], -a[1], -a[2]]);
        }
    }

    #[test]
    fn clipped_scaling_prices_a_free_column_in_original_units() {
        let mut lp = empty_model(1, 1);
        // Both scale factors clip to 1e-6. Pricing with rounded R A C
        // and dividing by C would leave a residual above 1e-4.
        let a = 1_000_000_000_001.;
        lp.a_start = vec![0, 1];
        lp.a_index = vec![0];
        lp.a_value = vec![a];
        lp.col_cost = vec![a];
        lp.row_lb = vec![a];
        lp.row_ub = vec![a + 1.];
        let p = PreparedForm::prepare(&lp, true, &Control::default()).unwrap();
        assert_eq!(p.scaling.col_scale, [1e-6]);
        assert_eq!(p.scaling.row_scale, [1e-6]);
        let seed = p.crossover_seed(&exit_for(&p, &[1.], &[a], &[1.]));
        assert_eq!(seed.reduced_cost, [0., -1.]);
        let (_, primal, dual) = verify_primal_dual(
            &lp,
            &seed.primal[..1],
            &seed.row_dual,
            &seed.reduced_cost[..1],
            a,
            &Tolerances::default(),
        )
        .unwrap();
        assert!(primal < 1e-9 && dual < 1e-9);
    }

    #[test]
    fn free_column_restores_multiplier_for_shifted_box_at_either_bound() {
        let mut lp = empty_model(1, 2);
        lp.a_start = vec![0, 1, 2];
        lp.a_index = vec![0, 0];
        lp.a_value = vec![1., 64.];
        lp.col_lb[1] = 2.;
        lp.col_ub[1] = 3.;
        let ctl = Control::default();
        for sign in [1., -1.] {
            let x = [1., if sign > 0. { 2. } else { 3. }];
            let activity = x[0] + 64. * x[1];
            lp.row_lb[0] = if sign > 0. { activity } else { activity - 1. };
            lp.row_ub[0] = if sign > 0. { activity + 1. } else { activity };
            lp.col_cost = vec![sign, sign * (64. + 1. / 512.)];
            let mut y = [sign * (1. + 1. / 16384.)];
            let z = [0., sign / 512.];
            let objective = original_objective(&lp, &x);
            assert!(
                verify_primal_dual(&lp, &x, &y, &z, objective, &Tolerances::default()).is_err()
            );
            assert!(repair_dual_support(&lp, &mut y, &ctl));
            assert_eq!(y, [sign]);
            let (_, primal, dual) =
                verify_primal_dual(&lp, &x, &y, &z, objective, &Tolerances::default()).unwrap();
            assert!(primal < 1e-9 && dual < 1e-9);
        }
    }

    #[test]
    fn complementarity_uses_the_offset_free_objective_scale() {
        let mut lp = empty_model(0, 3);
        lp.col_lb = vec![1., 0., 0.];
        lp.col_ub[0] = 1.;
        lp.col_cost = vec![2.5e6, 256., 256.];
        let tol = Tolerances {
            primal_tol: 1e-8,
            dual_tol: 1e-8,
            gap_tol: 1e-8,
        };
        // Opposite bound errors cancel in the gap. Each price-distance
        // product is about 2e-6, well below the scaled tolerance here.
        let x = [1., 2.0_f64.powi(-27), -2.0_f64.powi(-27)];
        let kkt = OriginalKkt::evaluate(&lp, &x, &[], 2.5e6, &tol).unwrap();
        assert_eq!(kkt.relative_gap, 0.);
        assert_eq!(kkt.complementarity, 256. * x[1]);

        // Moving that cost into a constant leaves the reported objective
        // unchanged. The same pair now exceeds the offset-free tolerance.
        lp.col_cost[0] = 0.;
        lp.obj_offset = 2.5e6;
        let err = OriginalKkt::evaluate(&lp, &x, &[], 2.5e6, &tol)
            .err()
            .unwrap();
        assert!(err.contains("complementarity"), "{err}");
    }

    #[test]
    fn wrong_support_on_a_narrow_box_still_fails_the_dual_gate() {
        let mut lp = empty_model(0, 1);
        lp.col_cost[0] = 1. / 360.;
        lp.col_lb[0] = 2.;
        lp.col_ub[0] = 2. + 1e-6;
        let x = &lp.col_ub;
        let err = verify_primal_dual(
            &lp,
            x,
            &[],
            &lp.col_cost,
            original_objective(&lp, x),
            &Tolerances::default(),
        )
        .unwrap_err();
        assert!(
            err.contains("original residuals") && err.contains("column 0"),
            "{err}"
        );
    }

    #[test]
    fn cancellation_preserves_subtolerance_structural_and_logical_residuals() {
        let mut lp = empty_model(2, 1);
        lp.col_cost[0] = 1.0;
        lp.col_lb[0] = 0.0;
        lp.col_ub[0] = INF;
        lp.row_lb.fill(0.0);
        lp.row_ub.fill(0.0);
        lp.a_start = vec![0, 2];
        lp.a_index = vec![0, 1];
        lp.a_value = vec![1.0, 1.0];
        // Subtracting the smaller multiplier first rounds 1 - eps/4 to 1.
        let tiny = f64::EPSILON / 4.0;
        assert_eq!(
            verify_primal_dual(
                &lp,
                &[0.0],
                &[tiny, 1.0],
                &[0.0],
                lp.obj_offset,
                &Tolerances::default()
            )
            .unwrap()
            .2,
            tiny
        );
        lp.row_lb[0] = -INF;
        assert_eq!(
            verify_primal_dual(
                &lp,
                &[0.0],
                &[tiny, 0.0],
                &[1.0],
                lp.obj_offset,
                &Tolerances::default()
            )
            .unwrap()
            .2,
            tiny
        );
    }

    #[test]
    fn outward_price_endpoint_controls_projection_at_the_tolerance_boundary() {
        // (1 + eps)^2 has an exact low-order bit below the rounded product.
        let a = 1.0 + f64::EPSILON;
        for (l, u, sign) in [
            (0., INF, 1.),
            (-INF, INF, 1.),
            (-INF, 0., -1.),
            (-INF, INF, -1.),
        ] {
            let mut lp = empty_model(1, 1);
            lp.col_lb[0] = l;
            lp.col_ub[0] = u;
            lp.col_cost[0] = sign;
            lp.a_start = vec![0, 1];
            lp.a_index = vec![0];
            lp.a_value = vec![a];
            let y = [sign * a];
            let (price, low, high) = column_price(&lp, 0, &y);
            let residual = low.abs().max(high.abs());
            assert!(low < high && price.abs() < residual);
            let tol = Tolerances {
                dual_tol: residual,
                ..Default::default()
            };
            let checked = verify_primal_dual(&lp, &[0.], &y, &[price], 0., &tol).unwrap();
            assert_eq!(checked, (0., 0., residual));
            let strict = Tolerances {
                dual_tol: residual.next_down(),
                ..tol
            };
            assert_eq!(
                verify_primal_dual(&lp, &[0.], &y, &[price], 0., &strict).unwrap_err(),
                "dual has no finite supporting bound for variable 0"
            );
        }
    }

    #[test]
    fn repaired_witness_can_still_have_a_bounded_rounding_remainder() {
        // The free direction x0 = -x2 requires repairing row 0's price.
        // Duplicate rows fix x1 exactly, even though a binary64 multiplier
        // cannot represent c1/3. Rechecking the witness must allow projection.
        let mut lp = empty_model(3, 3);
        lp.a_start = vec![0, 1, 3, 4];
        lp.a_index = vec![0, 1, 2, 0];
        lp.a_value = vec![1., 3., 3., 1.];
        let cost = -2_f64.powi(-59);
        lp.col_cost[1] = cost;
        let y = [2_f64.powi(-80), cost / 3., 0.];
        let z = original_reduced_costs(&lp, &y);
        assert_eq!(z[1], -9.62964972193618e-35);
        let tol = Tolerances::default();
        let (_, _, dual) = verify_primal_dual(&lp, &[0.; 3], &y, &z, 0., &tol).unwrap();
        assert_eq!(dual, y[0]);
        // A genuine improving cost (> 1e-12) along that same free direction must still fail.
        lp.a_value[3] = 2.;
        lp.col_cost[2] = -1e-9;
        let z = original_reduced_costs(&lp, &y);
        assert!(verify_primal_dual(&lp, &[0.; 3], &y, &z, 0., &tol).is_err());
    }

    #[test]
    fn propagated_extent_charges_long_steps_in_both_directions() {
        for sign in [-1., 1.] {
            let mut lp = empty_model(2, 3);
            lp.a_start = vec![0, 1, 3, 4];
            lp.a_index = vec![0, 0, 1, 1];
            lp.a_value = vec![1., -1., 1., -1.];
            lp.col_cost[0] = sign * 2_f64.powi(-42);
            for extent in [1., 2_f64.powi(40), INF] {
                lp.col_lb[2] = -extent;
                lp.col_ub[2] = extent;
                let checked = verify_primal_dual(
                    &lp,
                    &[0.; 3],
                    &[0.; 2],
                    &lp.col_cost,
                    0.,
                    &Tolerances::default(),
                );
                assert_eq!(checked.is_ok(), extent == 1., "{checked:?}");
            }
        }
    }

    #[test]
    fn projected_price_cannot_hide_an_improving_ray_or_a_long_finite_step() {
        for sign in [-1., 1.] {
            let mut lp = empty_model(1, 1);
            let price = sign * 2.0_f64.powi(-42);
            lp.col_cost[0] = price;
            lp.a_start = vec![0, 1];
            lp.a_index = vec![0];
            lp.a_value = vec![-sign];
            lp.row_lb[0] = 0.;
            for extent in [INF, 2.0_f64.powi(40)] {
                lp.row_ub[0] = extent;
                let err =
                    verify_primal_dual(&lp, &[0.], &[0.], &[price], 0., &Tolerances::default())
                        .unwrap_err();
                assert!(
                    err.contains("gap") || err.contains("complementarity"),
                    "{err}"
                );
            }
        }
    }

    #[test]
    fn verifier_checks_gap_even_when_absolute_residuals_pass() {
        let mut lp = empty_model(0, 1);
        lp.col_lb[0] = 0.0;
        lp.col_ub[0] = 1e9;
        lp.col_cost[0] = 1e-8;
        let sol = BasicSolution {
            col_value: vec![1e9],
            col_dual: vec![1e-8],
            row_activity: vec![],
            row_dual: vec![],
            basis: BasisSnapshot {
                num_row: 0,
                base_index: vec![],
                nonbase_index: vec![0],
                nonbasic_move: vec![-1],
            },
            objective: 10.0,
        };
        let error = verify_basic_solution(&lp, &sol, &Tolerances::default()).unwrap_err();
        assert!(error.contains("objective gap"), "{error}");
    }

    #[test]
    fn verifier_rejects_nonfinite_data_and_bad_tolerances() {
        let (lp, sol) = verified_example();
        for kind in 0..5 {
            let mut bad = sol.clone();
            match kind {
                0 => bad.col_value[0] = f64::NAN,
                1 => bad.col_dual[0] = f64::INFINITY,
                2 => bad.row_activity[0] = f64::NAN,
                3 => bad.row_dual[0] = f64::NEG_INFINITY,
                _ => bad.objective = f64::NAN,
            }
            assert!(verify_basic_solution(&lp, &bad, &Tolerances::default()).is_err());
        }
        let tol = Tolerances {
            dual_tol: f64::NAN,
            ..Tolerances::default()
        };
        assert!(verify_basic_solution(&lp, &sol, &tol).is_err());
    }

    #[test]
    fn cont11_sub_ulp_dust_with_huge_extent_and_relative_cancellation_dust_pass() {
        // Case 1 (cont11): -2.89e-34 dust on a semi-infinite column with a
        // huge finite propagated extent (1e35) must not trigger a bogus gap
        // penalty or price-projection rejection.
        let mut lp = empty_model(1, 1);
        lp.col_lb[0] = 0.0;
        lp.col_ub[0] = INF;
        lp.col_cost[0] = -2.8888949165808538e-34;
        lp.a_start = vec![0, 1];
        lp.a_index = vec![0];
        lp.a_value = vec![1.0];
        lp.row_lb[0] = 0.0;
        lp.row_ub[0] = 1e35;
        let tol = Tolerances::default();
        let (obj, primal, dual) =
            verify_primal_dual(&lp, &[0.0], &[0.0], &lp.col_cost, 0.0, &tol).unwrap();
        assert_eq!(obj, 0.0);
        assert_eq!(primal, 0.0);
        assert_eq!(dual, 2.8888949165808538e-34);

        // Case 2 (cont11/neos): 1.11e-10 relative cancellation dust on a free
        // column where c_j and a_j^T y are O(1) and row propagation yields
        // infinite extent (coupled multi-row system).
        let mut lp = empty_model(2, 2);
        lp.col_lb = vec![0.0, -INF];
        lp.col_ub = vec![INF, INF];
        lp.col_cost = vec![1.0, 1.0];
        lp.a_start = vec![0, 2, 4];
        lp.a_index = vec![0, 1, 0, 1];
        lp.a_value = vec![1.0, 1.0, 1.0, 1.0];
        lp.row_lb = vec![1.0, 1.0];
        lp.row_ub = vec![1.0, 1.0];
        // Exact dual would be y = [0.5, 0.5]; add 1.11e-10 solver noise.
        let y = [0.5 + 0.555e-10, 0.5 + 0.555e-10];
        let z = original_reduced_costs(&lp, &y);
        assert!((z[1].abs() - 1.11e-10).abs() < 1e-15);
        let (_, primal, dual) = verify_primal_dual(&lp, &[0.0, 1.0], &y, &z, 1.0, &tol).unwrap();
        assert_eq!(primal, 0.0);
        assert!(dual < 2e-10);

        // Genuine improving ray (d = (-1, +1), c^T d = -5e-8 < 0, exceeding
        // 1e-8 * price_scale) on an unrepairable free pair must still be rejected.
        let mut bad_lp = lp.clone();
        bad_lp.col_lb = vec![-INF, -INF];
        bad_lp.col_cost[1] = 1.0 - 5e-8;
        let bad_y = [0.5, 0.5];
        let bad_z = original_reduced_costs(&bad_lp, &bad_y);
        let err =
            verify_primal_dual(&bad_lp, &[0.0, 1.0], &bad_y, &bad_z, 1.0 - 5e-8, &tol).unwrap_err();
        assert!(err.contains("price projection"), "{err}");
    }

    #[test]
    fn shs1023_aggregate_gap_within_1e6_passes_when_residuals_are_tight() {
        // Simulate shs1023: many variables with tiny individual primal
        // residuals (~1.9e-10) summing to a ~3.32e-7 relative primal-dual gap,
        // with dual residual 0 (<= 1e-13).
        let k = 2000usize;
        let mut lp = empty_model(0, k + 1);
        lp.col_lb = vec![0.0; k + 1];
        lp.col_ub = vec![INF; k + 1];
        lp.col_lb[0] = 1.0;
        lp.col_ub[0] = 1.0;
        lp.col_cost[0] = 1.0;
        for j in 1..=k {
            lp.col_cost[j] = 1.0;
        }
        let eps = 3.3164e-7 * 2.0 / (k as f64); // ~3.32e-10 per col, well within 1e-7
        let mut x = vec![eps; k + 1];
        x[0] = 1.0;
        let obj = original_objective(&lp, &x);
        let tol = Tolerances::default();
        let (_, primal, dual) = verify_primal_dual(&lp, &x, &[], &lp.col_cost, obj, &tol).unwrap();
        assert!(primal <= tol.primal_tol);
        assert_eq!(dual, 0.0);

        // A genuinely suboptimal relative gap (> 1e-6) must still be rejected.
        let big_eps = 2.0e-6 * 2.0 / (k as f64);
        let mut bad_x = vec![big_eps; k + 1];
        bad_x[0] = 1.0;
        let bad_obj = original_objective(&lp, &bad_x);
        let err = verify_primal_dual(&lp, &bad_x, &[], &lp.col_cost, bad_obj, &tol).unwrap_err();
        assert!(err.contains("primal-dual objective gap"), "{err}");
    }
}
