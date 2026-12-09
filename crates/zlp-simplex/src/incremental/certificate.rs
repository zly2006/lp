use crate::dual_row::INF;
use crate::mps::LpModel;

#[derive(Clone, Copy)]
pub(super) struct CertMatrix<'a> {
    pub col_start: &'a [usize],
    pub row_index: &'a [u32],
    pub value: &'a [f64],
}

impl<'a> CertMatrix<'a> {
    #[inline]
    pub fn num_col(&self) -> usize {
        self.col_start.len().saturating_sub(1)
    }

    #[inline]
    pub fn col_slices(&self, col: usize) -> (&'a [u32], &'a [f64]) {
        let start = self.col_start[col];
        let end = self.col_start[col + 1];
        (&self.row_index[start..end], &self.value[start..end])
    }
}

#[derive(Clone, Copy)]
pub(super) struct Bounds<'a> {
    pub col_lower: &'a [f64],
    pub col_upper: &'a [f64],
    pub row_lower: &'a [f64],
    pub row_upper: &'a [f64],
}

impl Bounds<'_> {
    fn get(self, col: usize) -> (f64, f64) {
        if col < self.col_lower.len() {
            (self.col_lower[col], self.col_upper[col])
        } else {
            let row = col - self.col_lower.len();
            (-self.row_upper[row], -self.row_lower[row])
        }
    }

    fn intersect(self, col: usize, implied: Option<&CertificateBounds>) -> (f64, f64) {
        let (lb, ub) = self.get(col);
        implied.map_or((lb, ub), |bounds| {
            (lb.max(bounds.lower[col]), ub.min(bounds.upper[col]))
        })
    }
}

/// Implied bounds used only to price residuals in the original objective.
/// In particular, a small wrong-sign reduced cost on a one-sided variable
/// cannot be discarded just because it falls below the simplex tolerance.
pub(super) struct CertificateBounds {
    lower: Vec<f64>,
    upper: Vec<f64>,
    source_lower: Vec<f64>,
    source_upper: Vec<f64>,
}

#[derive(Clone, Copy, Default)]
struct Activity {
    sum: f64,
    unbounded: usize,
}

impl Activity {
    // Accumulate lower endpoints. The negated row gives the upper endpoints.
    fn add(&mut self, term: Option<f64>) {
        if let Some(term) = term {
            self.sum = add_down(self.sum, term);
        } else {
            self.unbounded += 1;
        }
    }

    fn excluding(self, term: Option<f64>) -> Option<f64> {
        match (self.unbounded, term) {
            (0, Some(value)) => Some(add_down(self.sum, -value)),
            (1, None) => Some(self.sum),
            _ => None,
        }
    }
}

fn lower_term(coefficient: f64, lower: f64, upper: f64) -> Option<f64> {
    if coefficient == 0.0 {
        return Some(0.0);
    }
    let endpoint = if coefficient > 0.0 { lower } else { upper };
    (endpoint.abs() < INF * 0.5).then(|| mul_down(coefficient, endpoint))
}

impl CertificateBounds {
    pub fn new(matrix: CertMatrix<'_>, bounds: Bounds<'_>) -> Self {
        let num_col = matrix.num_col();
        let lower: Vec<_> = bounds
            .col_lower
            .iter()
            .copied()
            .chain(bounds.row_upper.iter().map(|&value| -value))
            .collect();
        let upper: Vec<_> = bounds
            .col_upper
            .iter()
            .copied()
            .chain(bounds.row_lower.iter().map(|&value| -value))
            .collect();
        let mut result = Self {
            lower: lower.clone(),
            upper: upper.clone(),
            source_lower: lower,
            source_upper: upper,
        };
        let num_row = bounds.row_lower.len();
        let mut activities = vec![[Activity::default(); 2]; num_row];
        // Each pass propagates finite endpoints through the row equations A x + s = 0.
        for _ in 0..16 {
            activities.fill([Activity::default(); 2]);
            for col in 0..num_col {
                let lo = result.lower[col];
                let hi = result.upper[col];
                let (rows, vals) = matrix.col_slices(col);
                for (&row, &coefficient) in rows.iter().zip(vals.iter()) {
                    let row = row as usize;
                    activities[row][0].add(lower_term(coefficient, lo, hi));
                    activities[row][1].add(lower_term(-coefficient, lo, hi));
                }
            }
            let mut col_changed = false;
            for (row, [positive, negative]) in activities.iter_mut().enumerate() {
                let slack = num_col + row;
                let lo = result.lower[slack];
                let hi = result.upper[slack];
                if lo <= -INF * 0.5 && negative.unbounded == 0 && negative.sum.is_finite() {
                    result.lower[slack] = negative.sum;
                }
                if hi >= INF * 0.5 && positive.unbounded == 0 && positive.sum.is_finite() {
                    result.upper[slack] = -positive.sum;
                }
                positive.add(lower_term(1.0, result.lower[slack], result.upper[slack]));
                negative.add(lower_term(-1.0, result.lower[slack], result.upper[slack]));
            }
            for col in 0..num_col {
                let lo = result.lower[col];
                let hi = result.upper[col];
                if lo > -INF * 0.5 && hi < INF * 0.5 {
                    continue;
                }
                let mut implied_lo = lo;
                let mut implied_hi = hi;
                let (rows, vals) = matrix.col_slices(col);
                for (&row, &coefficient) in rows.iter().zip(vals.iter()) {
                    let [positive, negative] = activities[row as usize];
                    for (a, activity) in [(coefficient, positive), (-coefficient, negative)] {
                        if a == 0.0 {
                            continue;
                        }
                        if let Some(rest) = activity.excluding(lower_term(a, lo, hi)) {
                            let bound = -rest / a;
                            if bound.is_finite() && a > 0.0 && hi >= INF * 0.5 {
                                implied_hi = implied_hi.min(bound.next_up());
                            }
                            if bound.is_finite() && a < 0.0 && lo <= -INF * 0.5 {
                                implied_lo = implied_lo.max(bound.next_down());
                            }
                        }
                    }
                }
                col_changed |= lo != implied_lo || hi != implied_hi;
                result.lower[col] = implied_lo;
                result.upper[col] = implied_hi;
            }
            if !col_changed {
                break;
            }
        }
        result
    }

    pub fn covers(&self, col: usize, lower: f64, upper: f64) -> bool {
        lower >= self.source_lower[col] && upper <= self.source_upper[col]
    }
}

/// For any finite y and every feasible (x, s), A x + s = 0 gives
/// c'x + offset = (c - A'y)'x - y's + offset. Minimize each term over
/// its bounds using an outward enclosure of the exact reduced cost.
/// An empty cost vector gives a bound on the zero objective for infeasibility checks.
pub(super) fn multiplier_bound(
    matrix: CertMatrix<'_>,
    cost: &[f64],
    offset: f64,
    bounds: Bounds<'_>,
    implied: Option<&CertificateBounds>,
    multipliers: &[f64],
    denominator: f64,
) -> Option<f64> {
    let num_col = matrix.num_col();
    let mut bound = mul_down(offset, denominator);
    for col in 0..num_col {
        let (lb, ub) = bounds.intersect(col, implied);
        if lb == 0.0 && ub == 0.0 {
            continue;
        }
        let c = cost.get(col).copied().unwrap_or(0.0);
        let (rows, vals) = matrix.col_slices(col);
        let contrib = if denominator == 1.0 {
            let (lo, hi) = residual_interval_fast(rows, vals, multipliers, c);
            if let Some(term) = contribution(lo, hi, lb, ub) {
                term
            } else {
                // Fall back to exact outward interval arithmetic if the fast
                // running error bound triggered an unbounded-direction screen
                // or overflow/underflow edge case.
                let (lo, hi) = residual_interval_exact(rows, vals, multipliers, (c, c));
                contribution(lo, hi, lb, ub)?
            }
        } else {
            let initial = product_interval(c, denominator);
            let (lo, hi) = residual_interval_exact(rows, vals, multipliers, initial);
            contribution(lo, hi, lb, ub)?
        };
        if contrib != 0.0 {
            bound = add_down(bound, contrib);
        }
    }
    for (row, &y) in multipliers.iter().enumerate() {
        if y != 0.0 {
            let (lb, ub) = bounds.intersect(num_col + row, implied);
            let contrib = contribution(-y, -y, lb, ub)?;
            if contrib != 0.0 {
                bound = add_down(bound, contrib);
            }
        }
    }
    if denominator != 1.0 && bound != 0.0 {
        bound = (bound / denominator).next_down();
    }
    bound.is_finite().then_some(bound)
}

/// Verified zero-objective witness in the original row and column units.
pub struct FarkasRay<'a> {
    pub(super) matrix: CertMatrix<'a>,
    pub(super) row_lower: &'a [f64],
    pub(super) row_upper: &'a [f64],
    pub(super) multipliers: &'a [f64],
}

impl FarkasRay<'_> {
    pub fn multipliers(&self) -> &[f64] {
        self.multipliers
    }

    /// Lower enclosure of min (-A'y)'x - y's over the supplied column box
    /// and all current row-slack bounds. No node-implied endpoints are used.
    /// A strictly positive result proves this box infeasible.
    pub fn lower_bound(&self, lower: &[f64], upper: &[f64]) -> Option<f64> {
        if lower.len() != self.matrix.num_col()
            || upper.len() != lower.len()
            || !lower.iter().zip(upper).all(|(lo, hi)| lo <= hi)
        {
            return None;
        }
        multiplier_bound(
            self.matrix,
            &[],
            0.0,
            Bounds {
                col_lower: lower,
                col_upper: upper,
                row_lower: self.row_lower,
                row_upper: self.row_upper,
            },
            None,
            self.multipliers,
            1.0,
        )
    }

    /// Outward enclosure of the exact coefficient `-(A'y)[col]`.
    pub fn column_coefficient(&self, col: usize) -> (f64, f64) {
        let (rows, values) = self.matrix.col_slices(col);
        residual_interval_exact(rows, values, self.multipliers, (0.0, 0.0))
    }
}

/// A positive lower bound on the zero objective proves the model infeasible.
pub(crate) fn certifies_infeasibility(model: &LpModel, rows: &[u32], y: &[f64]) -> bool {
    let matrix = CertMatrix {
        col_start: &model.a_start,
        row_index: rows,
        value: &model.a_value,
    };
    let bounds = Bounds {
        col_lower: &model.col_lb,
        col_upper: &model.col_ub,
        row_lower: &model.row_lb,
        row_upper: &model.row_ub,
    };
    multiplier_bound(matrix, &[], 0.0, bounds, None, y, 1.0).is_some_and(|bound| bound > 0.0)
}

/// Check recession directions and strict objective descent in original units.
pub fn certifies_primal_ray(model: &LpModel, ray: &[f64]) -> bool {
    let ray_norm = ray.iter().fold(0.0_f64, |acc, &d| acc.max(d.abs()));
    if !ray_norm.is_finite() || ray_norm == 0.0 {
        return false;
    }
    let col_tol = 1e-8 * ray_norm;
    let mut activity = vec![(0.0, 0.0); model.num_row];
    let mut row_abs_sum = vec![0.0_f64; model.num_row];
    let mut cost_upper = 0.0;
    for (col, &delta) in ray.iter().enumerate() {
        if delta == 0.0 {
            continue;
        }
        if !delta.is_finite()
            || (delta < -col_tol && model.col_lb[col] > -INF * 0.5)
            || (delta > col_tol && model.col_ub[col] < INF * 0.5)
        {
            return false;
        }
        let (_, cost) = product_interval(model.col_cost[col], delta);
        cost_upper = -add_down(-cost_upper, -cost);
        for k in model.a_start[col]..model.a_start[col + 1] {
            let row = model.a_index[k];
            let a = model.a_value[k];
            let (lo, hi) = product_interval(a, delta);
            let (lower, upper) = &mut activity[row];
            *lower = add_down(*lower, lo);
            *upper = -add_down(-*upper, -hi);
            row_abs_sum[row] += (a * delta).abs();
        }
    }
    cost_upper < 0.0
        && activity.iter().enumerate().all(|(r, &(lo, hi))| {
            let row_tol = 1e-8 * row_abs_sum[r];
            lo.is_finite()
                && hi.is_finite()
                && (model.row_lb[r] <= -INF * 0.5 || lo >= -row_tol)
                && (model.row_ub[r] >= INF * 0.5 || hi <= row_tol)
        })
}

/// Same outward-certified lower bound as `multiplier_bound` with `denominator = 1.0`,
/// also writing each structural column's outward reduced-cost interval `(rc_lo, rc_hi)`
/// into `rc_intervals` (or `(0.0, 0.0)` if the column relied on implied bounds).
pub(super) fn multiplier_bound_with_residuals(
    matrix: CertMatrix<'_>,
    cost: &[f64],
    offset: f64,
    bounds: Bounds<'_>,
    implied: Option<&CertificateBounds>,
    multipliers: &[f64],
    rc_intervals: &mut Vec<(f64, f64)>,
) -> Option<f64> {
    let num_col = matrix.num_col();
    rc_intervals.clear();
    rc_intervals.reserve(num_col);
    let mut bound = offset;
    for col in 0..num_col {
        let (lb, ub) = bounds.intersect(col, implied);
        if lb == 0.0 && ub == 0.0 {
            rc_intervals.push((0.0, 0.0));
            continue;
        }
        let c = cost.get(col).copied().unwrap_or(0.0);
        let (rows, vals) = matrix.col_slices(col);
        let (lo, hi, contrib) = {
            let (lo, hi) = residual_interval_fast(rows, vals, multipliers, c);
            if let Some(term) = contribution(lo, hi, lb, ub) {
                (lo, hi, term)
            } else {
                let (lo, hi) = residual_interval_exact(rows, vals, multipliers, (c, c));
                let term = contribution(lo, hi, lb, ub)?;
                (lo, hi, term)
            }
        };
        if lb == bounds.col_lower[col] && ub == bounds.col_upper[col] {
            rc_intervals.push((lo, hi));
        } else {
            rc_intervals.push((0.0, 0.0));
        }
        if contrib != 0.0 {
            bound = add_down(bound, contrib);
        }
    }
    for (row, &y) in multipliers.iter().enumerate() {
        if y != 0.0 {
            let (lb, ub) = bounds.intersect(num_col + row, implied);
            let contrib = contribution(-y, -y, lb, ub)?;
            if contrib != 0.0 {
                bound = add_down(bound, contrib);
            }
        }
    }
    bound.is_finite().then_some(bound)
}

/// Certify a lower bound over an arbitrary column box without implied bounds,
/// recording exact outward reduced-cost intervals `(lo, hi)` for EVERY column
/// (including columns fixed at 0). Used by global dual-proof conflict learning.
pub(super) fn multiplier_bound_with_all_residuals(
    matrix: CertMatrix<'_>,
    cost: &[f64],
    offset: f64,
    bounds: Bounds<'_>,
    multipliers: &[f64],
    rc_intervals: &mut Vec<(f64, f64)>,
) -> Option<f64> {
    let num_col = matrix.num_col();
    rc_intervals.clear();
    rc_intervals.reserve(num_col);
    let mut bound = offset;
    for col in 0..num_col {
        let lb = bounds.col_lower[col];
        let ub = bounds.col_upper[col];
        let c = cost.get(col).copied().unwrap_or(0.0);
        let (rows, vals) = matrix.col_slices(col);
        let (lo, hi) = {
            let (lo, hi) = residual_interval_fast(rows, vals, multipliers, c);
            if contribution(lo, hi, lb, ub).is_some() {
                (lo, hi)
            } else {
                residual_interval_exact(rows, vals, multipliers, (c, c))
            }
        };
        let contrib = contribution(lo, hi, lb, ub)?;
        rc_intervals.push((lo, hi));
        if contrib != 0.0 {
            bound = add_down(bound, contrib);
        }
    }
    for (row, &y) in multipliers.iter().enumerate() {
        if y != 0.0 {
            let (lb, ub) = bounds.get(num_col + row);
            let contrib = contribution(-y, -y, lb, ub)?;
            if contrib != 0.0 {
                bound = add_down(bound, contrib);
            }
        }
    }
    bound.is_finite().then_some(bound)
}

#[inline]
fn residual_interval_fast(rows: &[u32], vals: &[f64], pi: &[f64], c: f64) -> (f64, f64) {
    let k = rows.len();
    if k == 0 {
        return (c, c);
    }
    // Higham's a priori dot-product error bound requires (k + 1) * u << 1;
    // fall back to exact interval arithmetic for astronomically dense columns.
    if k >= (1 << 20) {
        return (f64::NAN, f64::NAN);
    }
    let (r_chunks, r_rem) = rows.as_chunks::<4>();
    let (v_chunks, v_rem) = vals.as_chunks::<4>();
    let mut dot0 = 0.0_f64;
    let mut dot1 = 0.0_f64;
    let mut abs0 = 0.0_f64;
    let mut abs1 = 0.0_f64;
    for (rc, vc) in r_chunks.iter().zip(v_chunks) {
        let p0 = vc[0] * pi[rc[0] as usize];
        let p1 = vc[1] * pi[rc[1] as usize];
        let p2 = vc[2] * pi[rc[2] as usize];
        let p3 = vc[3] * pi[rc[3] as usize];
        dot0 += p0 + p2;
        dot1 += p1 + p3;
        abs0 += p0.abs() + p2.abs();
        abs1 += p1.abs() + p3.abs();
    }
    let mut dot = dot0 + dot1;
    let mut abs_dot = abs0 + abs1;
    for (&row, &a) in r_rem.iter().zip(v_rem) {
        let p = a * pi[row as usize];
        dot += p;
        abs_dot += p.abs();
    }
    if abs_dot == 0.0 {
        // Confirm no nonzero product underflowed to zero before returning exact (c, c).
        if rows.iter().all(|&r| pi[r as usize] == 0.0)
            || rows
                .iter()
                .zip(vals.iter())
                .all(|(&r, &a)| a == 0.0 || pi[r as usize] == 0.0)
        {
            return (c, c);
        }
    }
    let sum = c - dot;
    let abs_sum = c.abs() + abs_dot;
    // Higham Lemma 3.1: every term undergoes at most k + 1 roundings, so
    // |fl(c - dot) - (c - A_j' pi)| <= gamma_{k+1} * (|c| + sum |a_i pi_i|) + k * eta.
    // Using (k + 4) * f64::EPSILON (= 2 * (k + 4) * u) provides >2x safety margin
    // over gamma_{k+1} / (1 - u)^{k+1}, absorbing all rounding in `abs_sum`, `err`,
    // and the final `sum - err` / `sum + err` operations without needing `next_down`/`next_up`.
    let err = ((k + 4) as f64 * f64::EPSILON) * abs_sum + ((k + 1) as f64) * f64::MIN_POSITIVE;
    if !sum.is_finite() || !err.is_finite() {
        return (f64::NAN, f64::NAN);
    }
    (sum - err, sum + err)
}

fn residual_interval_exact(
    rows: &[u32],
    vals: &[f64],
    pi: &[f64],
    (mut lo, mut hi): (f64, f64),
) -> (f64, f64) {
    for (&row, &a) in rows.iter().zip(vals.iter()) {
        let y = -pi[row as usize];
        if y != 0.0 {
            let (product_lower, product_upper) = product_interval(a, y);
            lo = add_down(lo, product_lower);
            hi = -add_down(-hi, -product_upper);
        }
    }
    (lo, hi)
}

#[inline]
fn contribution(residual_lower: f64, residual_upper: f64, lb: f64, ub: f64) -> Option<f64> {
    if !residual_lower.is_finite() || !residual_upper.is_finite() {
        return None;
    }
    if residual_lower >= 0.0 {
        if residual_upper == 0.0 {
            return Some(0.0);
        }
        if lb <= -INF * 0.5 {
            return None;
        }
        if lb == 0.0 {
            return Some(0.0);
        }
        let v = mul_down(
            lb,
            if lb < 0.0 {
                residual_upper
            } else {
                residual_lower
            },
        );
        return (!v.is_nan()).then_some(v);
    }
    if residual_upper <= 0.0 {
        if ub >= INF * 0.5 {
            return None;
        }
        if ub == 0.0 {
            return Some(0.0);
        }
        let v = mul_down(
            ub,
            if ub < 0.0 {
                residual_upper
            } else {
                residual_lower
            },
        );
        return (!v.is_nan()).then_some(v);
    }
    // Interval straddles 0: both finite bounds are required.
    if lb <= -INF * 0.5 || ub >= INF * 0.5 {
        return None;
    }
    let at_lower = if lb == 0.0 {
        0.0
    } else {
        mul_down(
            lb,
            if lb < 0.0 {
                residual_upper
            } else {
                residual_lower
            },
        )
    };
    let at_upper = if ub == 0.0 {
        0.0
    } else {
        mul_down(
            ub,
            if ub < 0.0 {
                residual_upper
            } else {
                residual_lower
            },
        )
    };
    (!at_lower.is_nan() && !at_upper.is_nan()).then(|| at_lower.min(at_upper))
}

/// Propose local dual corrections for small residuals on unbounded columns.
/// The caller must validate the resulting multipliers against all columns.
pub(super) fn repair_unbounded_residuals(
    matrix: CertMatrix<'_>,
    costs: &[f64],
    bounds: Bounds<'_>,
    implied: Option<&CertificateBounds>,
    pi: &mut [f64],
) -> bool {
    let num_col = matrix.num_col();
    let mut changed = false;
    for col in 0..num_col {
        let (lb, ub) = bounds.intersect(col, implied);
        let unbounded_below = lb <= -INF * 0.5;
        let unbounded_above = ub >= INF * 0.5;
        if !unbounded_below && !unbounded_above {
            continue;
        }
        let c = costs[col];
        let (rows, vals) = matrix.col_slices(col);
        let (lo, hi) = residual_interval_exact(rows, vals, pi, (c, c));
        if !(unbounded_below && hi > 0.0 || unbounded_above && lo < 0.0) {
            continue;
        }

        let residual = if unbounded_above && lo < 0.0 { lo } else { hi };
        let mut best: Option<(usize, f64, f64)> = None;
        for (&row, &a) in rows.iter().zip(vals.iter()) {
            let row = row as usize;
            if a == 0.0 {
                continue;
            }
            let (slack_lb, slack_ub) = bounds.intersect(num_col + row, implied);
            let y = pi[row];
            let margin = if unbounded_below && unbounded_above {
                0.0
            } else {
                8.0 * f64::EPSILON * (y.abs() * a.abs() + c.abs()).max(1.0)
            };
            let adjusted = y + (residual + residual.signum() * margin) / a;
            if !adjusted.is_finite()
                || adjusted == y
                || (adjusted < 0.0 && slack_lb <= -INF * 0.5)
                || (adjusted > 0.0 && slack_ub >= INF * 0.5)
            {
                continue;
            }
            if best.is_none_or(|(_, _, size)| a.abs() > size) {
                best = Some((row, adjusted, a.abs()));
            }
        }
        if let Some((row, adjusted, _)) = best {
            pi[row] = adjusted;
            changed = true;
        }
    }
    changed
}

#[inline]
fn add_down(a: f64, b: f64) -> f64 {
    let sum = a + b;
    if !sum.is_finite() {
        return f64::NAN;
    }
    let b_rounded = sum - a;
    let error = (a - (sum - b_rounded)) + (b - b_rounded);
    // TwoSum's intermediates can overflow even when the rounded sum is
    // finite. In that case one downward ulp still encloses the exact sum.
    if error < 0.0 || !error.is_finite() {
        sum.next_down()
    } else {
        sum
    }
}

#[inline]
fn mul_down(a: f64, b: f64) -> f64 {
    let product = a * b;
    if !product.is_finite() {
        return f64::NAN;
    }
    if a == 0.0 || b == 0.0 || a.abs() == 1.0 || b.abs() == 1.0 {
        return product;
    }
    let error = a.mul_add(b, -product);
    if error == 0.0 && product.abs() <= f64::from_bits(54 << 52) {
        return if a.is_sign_negative() == b.is_sign_negative() {
            product.next_down().max(0.0)
        } else {
            product.next_down()
        };
    }
    if error < 0.0 {
        product.next_down()
    } else {
        product
    }
}

#[inline]
fn product_interval(a: f64, b: f64) -> (f64, f64) {
    let product = a * b;
    if !product.is_finite() {
        return (f64::NAN, f64::NAN);
    }
    if a == 0.0 || b == 0.0 || a.abs() == 1.0 || b.abs() == 1.0 {
        return (product, product);
    }
    let error = a.mul_add(b, -product);
    // Near and below 2^-969 the exact product error can underflow to zero: the
    // product of two binary64 significands has up to 106 bits.
    if error == 0.0 && product.abs() <= f64::from_bits(54 << 52) {
        return if a.is_sign_negative() == b.is_sign_negative() {
            (product.next_down().max(0.0), product.next_up())
        } else {
            (product.next_down(), product.next_up().min(0.0))
        };
    }
    (
        if error < 0.0 {
            product.next_down()
        } else {
            product
        },
        if error > 0.0 {
            product.next_up()
        } else {
            product
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_cert_csc(entries: &[Vec<(usize, f64)>]) -> (Vec<usize>, Vec<u32>, Vec<f64>) {
        let mut start = Vec::with_capacity(entries.len() + 1);
        let mut rows = Vec::new();
        let mut vals = Vec::new();
        start.push(0);
        for col in entries {
            for &(r, v) in col {
                rows.push(r as u32);
                vals.push(v);
            }
            start.push(rows.len());
        }
        (start, rows, vals)
    }

    #[test]
    fn rounding_cannot_erase_a_violation_in_an_unbounded_direction() {
        let (col_start, row_index, value) = build_cert_csc(&[vec![(0, 1.0), (1, 1.0)]]);
        let matrix = CertMatrix {
            col_start: &col_start,
            row_index: &row_index,
            value: &value,
        };
        let bounds = Bounds {
            col_lower: &[0.0],
            col_upper: &[INF],
            row_lower: &[1.0, 0.0],
            row_upper: &[INF, INF],
        };
        // The rounded dot product is 1.0, but the exact residual is negative.
        assert_eq!(
            multiplier_bound(
                matrix,
                &[1.0],
                0.0,
                bounds,
                None,
                &[1.0, f64::EPSILON / 4.0],
                1.0
            ),
            None
        );
    }

    #[test]
    fn integer_numerators_preserve_cancellation_on_a_free_column() {
        let (col_start, row_index, value) = build_cert_csc(&[vec![(0, 3.0)]]);
        let matrix = CertMatrix {
            col_start: &col_start,
            row_index: &row_index,
            value: &value,
        };
        let bounds = Bounds {
            col_lower: &[-INF],
            col_upper: &[INF],
            row_lower: &[6.0],
            row_upper: &[6.0],
        };
        assert_eq!(
            multiplier_bound(matrix, &[1.0], 0.0, bounds, None, &[1.0 / 3.0], 1.0),
            None
        );
        let bound = multiplier_bound(matrix, &[1.0], 0.0, bounds, None, &[1.0], 3.0)
            .expect("the residual cancels exactly");
        assert!(bound > 2.0 - 1e-14 && bound <= 2.0);
    }

    #[test]
    fn finite_sum_is_rounded_down_when_twosum_overflows() {
        let a = -3.0 * 2.0_f64.powi(970);
        let b = f64::MAX;
        // The exact sum is halfway between MAX-1ulp and MAX-2ulp.
        // Ties-to-even rounds up, and (sum - a) overflows.
        assert_eq!(a + b, b.next_down());
        assert_eq!(add_down(a, b), b.next_down().next_down());
    }

    #[test]
    fn primal_ray_accepts_floating_point_equality_noise_and_rejects_infeasible_ray() {
        // Equality row: 0.3 * d0 - 0.1 * d1 = 0, c = [-1, 0], d0 >= 0, d1 >= 0.
        // True ray d = [1/3, 1] has non-exact f64 representation (0.3 * (1/3) - 0.1 != 0 in interval).
        let model = LpModel {
            name: "fp-eq-ray".into(),
            num_row: 1,
            num_col: 2,
            col_is_int: vec![false; 2],
            obj_offset: 0.0,
            col_cost: vec![-1.0, 0.0],
            col_lb: vec![0.0, 0.0],
            col_ub: vec![INF, INF],
            row_lb: vec![0.0],
            row_ub: vec![0.0],
            a_start: vec![0, 1, 2],
            a_index: vec![0, 0],
            a_value: vec![0.3, -0.1],
        };
        assert!(certifies_primal_ray(&model, &[1.0 / 3.0, 1.0]));
        // Materially infeasible ray (equality violation 1e-4) must still be rejected.
        assert!(!certifies_primal_ray(&model, &[1.0 / 3.0 + 1e-3, 1.0]));
        // Non-descending direction must still be rejected.
        assert!(!certifies_primal_ray(&model, &[0.0, 0.0]));
    }

    #[test]
    fn rounds_products_down_even_below_the_smallest_subnormal() {
        let tiny = f64::from_bits(1);
        assert_eq!(product_interval(-tiny, 0.25), (-tiny, 0.0));
        assert_eq!(product_interval(tiny, 0.25), (0.0, tiny));
    }

    #[test]
    fn residual_interval_fast_encloses_underflow_and_exact_zero_pi() {
        // Exact zero multipliers return exact (c, c).
        assert_eq!(
            residual_interval_fast(&[0, 1], &[2.5, -3.0], &[0.0, 0.0], 1.25),
            (1.25, 1.25)
        );
        // Nonzero product underflowing to 0.0 must still produce a strictly
        // outward enclosure around c (never collapsing to exact (c, c)).
        let (lo, hi) = residual_interval_fast(&[0], &[1e-200], &[1e-200], 0.0);
        assert!(lo < 0.0 && hi > 0.0);
        // Exact enclosure when c - A'pi cancels near 0.
        let (lo2, hi2) = residual_interval_fast(
            &[0, 1, 2, 3, 4],
            &[1.0, 1e-16, 1.0, -1.0, 0.1],
            &[1.0, 1.0, 0.3, 0.3, 1.0],
            1.1,
        );
        let (ex_lo, ex_hi) = residual_interval_exact(
            &[0, 1, 2, 3, 4],
            &[1.0, 1e-16, 1.0, -1.0, 0.1],
            &[1.0, 1.0, 0.3, 0.3, 1.0],
            (1.1, 1.1),
        );
        assert!(lo2 <= ex_lo && hi2 >= ex_hi);
    }
}
