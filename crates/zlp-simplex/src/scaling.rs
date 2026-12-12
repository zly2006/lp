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

//! Power-of-two Ruiz and geometric equilibration for LP matrices.

use crate::dual_row::INF;
use crate::mps::LpModel;

/// A row and a column together can shift a coefficient by at most 40 bits.
const MAX_FACTOR: f64 = (1_u64 << 20) as f64;
const MAX_PRODUCT: f64 = MAX_FACTOR * MAX_FACTOR;
const WELL_SCALED: std::ops::RangeInclusive<f64> = 0.2..=5.0;

#[derive(Clone, Copy)]
struct Magnitudes {
    min: f64,
    max: f64,
}

impl Magnitudes {
    const EMPTY: Self = Self {
        min: f64::INFINITY,
        max: 0.0,
    };

    fn include(&mut self, magnitude: f64) {
        self.min = self.min.min(magnitude);
        self.max = self.max.max(magnitude);
    }

    fn factor(self, current: f64, pass: Pass) -> f64 {
        if self.max == 0.0 {
            return current;
        }
        let norm = match pass {
            Pass::Ruiz => self.max.sqrt(),
            Pass::Geometric => (self.min * self.max).sqrt(),
            Pass::Maximum => self.max,
        };
        (current * nearest_power_of_two(1.0 / norm)).clamp(1.0 / MAX_FACTOR, MAX_FACTOR)
    }
}

#[derive(Clone, Copy)]
enum Pass {
    Ruiz,
    Geometric,
    Maximum,
}

fn nearest_power_of_two(x: f64) -> f64 {
    2.0_f64.powi(x.log2().round() as i32)
}

fn estimate(value: f64) -> f64 {
    // Limit an outlier's leverage on the geometric mean. Only the statistics
    // are clipped; apply() multiplies the original coefficient.
    value.abs().clamp(1.0 / MAX_PRODUCT, MAX_PRODUCT)
}

fn reversible(value: f64, factor: f64) -> bool {
    let scaled = value * factor;
    scaled.is_finite() && scaled / factor == value
}

#[derive(Clone, Debug)]
pub struct Scaling {
    pub row_scale: Vec<f64>,
    pub col_scale: Vec<f64>,
    pub scaled: bool,
}

impl Scaling {
    pub fn identity(num_row: usize, num_col: usize) -> Self {
        Self {
            row_scale: vec![1.0; num_row],
            col_scale: vec![1.0; num_col],
            scaled: false,
        }
    }

    /// Compute matrix-only factors when costs and bounds are unavailable.
    pub fn compute_equilibration(
        num_row: usize,
        num_col: usize,
        a_start: &[usize],
        a_index: &[usize],
        a_value: &[f64],
    ) -> Self {
        Self::compute(num_row, num_col, a_start, a_index, a_value, None)
    }

    /// Include small objective coefficients as an extra row in column
    /// equilibration, as in HiGHS. The objective stays in its original units.
    pub fn for_model(lp: &LpModel) -> Self {
        let mut scaling = Self::compute(
            lp.num_row,
            lp.num_col,
            &lp.a_start,
            &lp.a_index,
            &lp.a_value,
            Some(&lp.col_cost),
        );
        if scaling.scaled {
            // Keep finite sides on the finite side of the simplex infinity sentinel.
            let sides_ok = |lb: f64, ub: f64, factor: f64| {
                (lb <= -INF * 0.5 || (lb * factor > -INF * 0.5 && reversible(lb, factor)))
                    && (ub >= INF * 0.5 || (ub * factor < INF * 0.5 && reversible(ub, factor)))
            };
            let cols_ok = (0..lp.num_col).all(|c| {
                let cs = scaling.col_scale[c];
                reversible(lp.col_cost[c], cs) && sides_ok(lp.col_lb[c], lp.col_ub[c], 1.0 / cs)
            });
            if !cols_ok
                || !(0..lp.num_row)
                    .all(|r| sides_ok(lp.row_lb[r], lp.row_ub[r], scaling.row_scale[r]))
            {
                scaling.clear();
            }
        }
        scaling
    }

    fn clear(&mut self) {
        self.col_scale.fill(1.0);
        self.row_scale.fill(1.0);
        self.scaled = false;
    }

    fn compute(
        num_row: usize,
        num_col: usize,
        a_start: &[usize],
        a_index: &[usize],
        a_value: &[f64],
        costs: Option<&[f64]>,
    ) -> Self {
        let mut scaling = Self::identity(num_row, num_col);
        if a_value
            .iter()
            .all(|v| *v == 0.0 || WELL_SCALED.contains(&v.abs()))
        {
            return scaling;
        }
        let costs = costs.filter(|v| v.iter().any(|c| *c != 0.0 && c.abs() < 0.1));

        // Dense output requires O(rows + cols) initialization. Each subsequent
        // pass visits only stored entries and their incident rows and columns.
        let mut columns = Vec::new();
        let mut rows = Vec::new();
        let mut row_range = vec![Magnitudes::EMPTY; num_row];
        for c in 0..num_col {
            let mut nonempty = false;
            for k in a_start[c]..a_start[c + 1] {
                if a_value[k] == 0.0 {
                    continue;
                }
                nonempty = true;
                let r = a_index[k];
                if row_range[r].max == 0.0 {
                    rows.push(r);
                    row_range[r].max = 1.0;
                }
            }
            if nonempty {
                columns.push(c);
            }
        }

        let geometric = num_row >= 1000 || costs.is_some();
        let mut previous_range = Magnitudes::EMPTY;
        let mut run_pass = |pass: Pass| {
            for &r in &rows {
                row_range[r] = Magnitudes::EMPTY;
            }
            let mut changed = false;
            for &c in &columns {
                let old = scaling.col_scale[c];
                let mut col = Magnitudes::EMPTY;
                if let Some(costs) = costs
                    && costs[c] != 0.0
                {
                    col.include(estimate(costs[c]) * old);
                }
                let entries = a_start[c]..a_start[c + 1];
                for k in entries.clone() {
                    if a_value[k] == 0.0 {
                        continue;
                    }
                    let r = a_index[k];
                    let v = estimate(a_value[k]) * (scaling.row_scale[r] * old);
                    col.include(v);
                    if matches!(pass, Pass::Ruiz) {
                        row_range[r].include(v);
                    }
                }
                let new = col.factor(old, pass);
                scaling.col_scale[c] = new;
                changed |= old != new;
                // Ruiz updates both axes simultaneously. Alternating passes
                // measure rows using the freshly computed column scale.
                if !matches!(pass, Pass::Ruiz) {
                    for k in entries {
                        if a_value[k] == 0.0 {
                            continue;
                        }
                        let r = a_index[k];
                        row_range[r].include(estimate(a_value[k]) * (scaling.row_scale[r] * new));
                    }
                }
            }
            let measure_range = matches!(pass, Pass::Geometric) && costs.is_none();
            let mut range = Magnitudes::EMPTY;
            for &r in &rows {
                let old = scaling.row_scale[r];
                let new = row_range[r].factor(old, pass);
                scaling.row_scale[r] = new;
                changed |= new != old;
                if measure_range {
                    let ratio = new / old;
                    range.min = range.min.min(row_range[r].min * ratio);
                    range.max = range.max.max(row_range[r].max * ratio);
                }
            }
            // Further powers-of-two updates can change pivot choices without
            // improving either extreme. Use the same band as the entry check,
            // and only stop on actual matrix magnitudes (not clipped estimates).
            let disable_plateau =
                std::env::var_os("ZLP_NO_PLATEAU_SCALE").is_some_and(|v| v != "0");
            if !disable_plateau
                && changed
                && WELL_SCALED.contains(&range.min)
                && WELL_SCALED.contains(&range.max)
                && range.min == previous_range.min
                && range.max == previous_range.max
                && a_value
                    .iter()
                    .all(|v| *v == 0.0 || (1.0 / MAX_PRODUCT..=MAX_PRODUCT).contains(&v.abs()))
            {
                return false;
            }
            previous_range = range;
            changed
        };
        if geometric {
            for _ in 0..10 {
                if !run_pass(Pass::Geometric) {
                    break;
                }
            }
            run_pass(Pass::Maximum);
        } else {
            for _ in 0..6 {
                if !run_pass(Pass::Ruiz) {
                    break;
                }
            }
        }

        if costs.is_none() {
            scaling.preserve_cost_units(&rows, &columns);
        }

        // Normal inputs have at least 40 spare exponent bits either way.
        // For values near binary64's limits, check the actual transform before
        // returning factors: a subnormal can lose bits even if it stays nonzero.
        for &c in &columns {
            for k in a_start[c]..a_start[c + 1] {
                let v = a_value[k];
                if !(f64::MIN_POSITIVE * MAX_PRODUCT..=f64::MAX / MAX_PRODUCT).contains(&v.abs())
                    && !reversible(v, scaling.col_scale[c] * scaling.row_scale[a_index[k]])
                {
                    scaling.clear();
                    return scaling;
                }
            }
        }
        scaling.scaled = rows.iter().any(|&r| scaling.row_scale[r] != 1.0)
            || columns.iter().any(|&c| scaling.col_scale[c] != 1.0);
        scaling
    }

    /// Transfer any shared column amplification/attenuation to the rows. This
    /// preserves every entry of R A C while bringing c_j C_j closer to c_j.
    fn preserve_cost_units(&mut self, rows: &[usize], columns: &[usize]) {
        if rows.is_empty() {
            return;
        }
        let mut col_factors = Magnitudes::EMPTY;
        let mut row_factors = Magnitudes::EMPTY;
        for &c in columns {
            col_factors.include(self.col_scale[c]);
        }
        for &r in rows {
            row_factors.include(self.row_scale[r]);
        }
        let shift = 1.0_f64.clamp(col_factors.min, col_factors.max).clamp(
            (1.0 / MAX_FACTOR) / row_factors.min,
            MAX_FACTOR / row_factors.max,
        );
        if shift != 1.0 {
            for &c in columns {
                self.col_scale[c] /= shift;
            }
            for &r in rows {
                self.row_scale[r] *= shift;
            }
        }
    }

    pub fn apply(
        &self,
        num_row: usize,
        num_col: usize,
        a_start: &[usize],
        a_index: &[usize],
        a_value: &mut [f64],
        col_cost: &mut [f64],
        col_lb: &mut [f64],
        col_ub: &mut [f64],
        row_lb: &mut [f64],
        row_ub: &mut [f64],
    ) {
        if !self.scaled {
            return;
        }
        for c in 0..num_col {
            let cs = self.col_scale[c];
            for k in a_start[c]..a_start[c + 1] {
                let r = a_index[k];
                a_value[k] *= self.row_scale[r] * cs;
            }
            col_cost[c] *= cs;
            if col_lb[c] > -INF * 0.5 {
                col_lb[c] /= cs;
            }
            if col_ub[c] < INF * 0.5 {
                col_ub[c] /= cs;
            }
        }
        for r in 0..num_row {
            let rs = self.row_scale[r];
            if row_lb[r] > -INF * 0.5 {
                row_lb[r] *= rs;
            }
            if row_ub[r] < INF * 0.5 {
                row_ub[r] *= rs;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn geometric_plateau_preserves_column_units_after_the_final_maximum_pass() {
        // Both geometric iterates have the same well-scaled extrema. Continuing
        // would double the second column's scale, including its objective cost.
        let s = Scaling::compute_equilibration(
            1000,
            3,
            &[0, 1, 3, 6],
            &[2, 0, 1, 0, 1, 2],
            &[1.0, 2.0, 4.0, 128.0, 4.0, 2.0],
        );
        assert_eq!(&s.row_scale[..3], &[0.125, 0.5, 1.0]);
        assert_eq!(s.col_scale, [1.0, 0.5, 0.0625]);
    }

    #[test]
    fn geometric_mean_equilibration_balances_mixed_magnitude_rows_and_cols() {
        // Mimics a unit-commitment block:
        //   row 0 (demand):   p1 + p2 = 750
        //   row 1 (capacity): p1 - 512 * u1 <= 0
        //   row 2 (min-up):   u1 <= 1
        // Cols: 0=p1, 1=p2, 2=u1
        let a_start = vec![0, 2, 3, 5];
        let a_index = vec![0, 1, 0, 1, 2];
        let a_value = vec![1.0, 1.0, 1.0, -512.0, 1.0];

        let scaling = Scaling::compute_equilibration(1000, 3, &a_start, &a_index, &a_value);

        // Every scale factor must be an exact power of two.
        for &s in scaling.row_scale.iter().chain(&scaling.col_scale) {
            assert!(s > 0.0 && s.is_finite());
            let exp = s.log2().round() as i32;
            assert!((s - 2.0f64.powi(exp)).abs() == 0.0);
        }

        // Scaled matrix entries should have a dramatically tighter dynamic range
        // than the original 512x ratio (specifically <= 4x on this 3x3 block).
        let mut min_abs = f64::INFINITY;
        let mut max_abs = 0.0f64;
        for c in 0..3 {
            for k in a_start[c]..a_start[c + 1] {
                let r = a_index[k];
                let v = (a_value[k] * scaling.row_scale[r] * scaling.col_scale[c]).abs();
                min_abs = min_abs.min(v);
                max_abs = max_abs.max(v);
            }
        }
        assert!(
            max_abs / min_abs <= 4.0,
            "expected tight scaled range, got [{}, {}] (ratio={})",
            min_abs,
            max_abs,
            max_abs / min_abs
        );
    }

    fn model(m: usize, start: Vec<usize>, row: Vec<usize>, value: Vec<f64>) -> LpModel {
        let n = start.len() - 1;
        LpModel {
            name: String::new(),
            num_row: m,
            num_col: n,
            obj_offset: 0.0,
            col_cost: vec![1.0; n],
            col_lb: vec![-INF; n],
            col_ub: vec![INF; n],
            col_is_int: vec![false; n],
            row_lb: vec![-INF; m],
            row_ub: vec![INF; m],
            a_start: start,
            a_index: row,
            a_value: value,
        }
    }

    fn apply(s: &Scaling, lp: &mut LpModel) {
        s.apply(
            lp.num_row,
            lp.num_col,
            &lp.a_start,
            &lp.a_index,
            &mut lp.a_value,
            &mut lp.col_cost,
            &mut lp.col_lb,
            &mut lp.col_ub,
            &mut lp.row_lb,
            &mut lp.row_ub,
        );
    }

    #[test]
    fn equilibration_reduces_infinity_norm_condition_number() {
        // ||A||_inf * ||adj(A)||_inf / |det(A)| for a nonsingular 2x2 block in CSC.
        // The rest of the large matrix is an identity block.
        fn condition(a: &[f64], has_identity: bool) -> f64 {
            let [a, c, b, d] = [a[0], a[1], a[2], a[3]];
            let norm = (a.abs() + b.abs()).max(c.abs() + d.abs());
            let inv = (d.abs() + b.abs()).max(c.abs() + a.abs()) / (a * d - b * c).abs();
            let identity_norm = f64::from(has_identity);
            norm.max(identity_norm) * inv.max(identity_norm)
        }
        for n in [2, 1000] {
            let mut start = vec![0, 2, 4];
            let mut row = vec![0, 1, 0, 1];
            // The old 1e-12 cutoff skipped both the first row and first column.
            let tiny = 2.0_f64.powi(-40);
            let mut value = vec![0.75 * tiny, 0.625 * tiny, -0.75 * tiny, 1.125 / tiny];
            for i in 2..n {
                row.push(i);
                value.push(1.0);
                start.push(value.len());
            }
            let mut lp = model(n, start, row, value);
            let before = condition(&lp.a_value, n > 2);
            let s = Scaling::compute_equilibration(n, n, &lp.a_start, &lp.a_index, &lp.a_value);
            apply(&s, &mut lp);
            let after = condition(&lp.a_value, n > 2);
            assert!(lp.a_value[4..].iter().all(|&v| v == 1.0));
            assert!(
                before > 1e24 && after < 2.0,
                "n={n}, condition {before:e} -> {after:e}"
            );
        }
    }

    #[test]
    fn clipped_factors_preserve_matrix_cost_bound_and_solution_bits() {
        let mantissa = f64::from_bits(1.0_f64.to_bits() + 0x5abc_def1_2345);
        for m in [2, 1000] {
            let mut lp = model(
                m,
                vec![0, 2, 3],
                vec![0, 1, 1],
                vec![
                    -mantissa * 2.0_f64.powi(-80),
                    -0.0,
                    mantissa * 2.0_f64.powi(80),
                ],
            );
            lp.col_cost = vec![-mantissa, mantissa];
            lp.col_lb[0] = -mantissa;
            lp.col_ub[1] = mantissa;
            lp.row_lb[0] = -mantissa;
            lp.row_ub[1] = mantissa;
            let original = lp.clone();
            let s = Scaling::for_model(&lp);
            assert_eq!(&s.row_scale[..2], &[MAX_FACTOR, 1.0 / MAX_FACTOR]);
            assert_eq!(s.col_scale, [MAX_FACTOR, 1.0 / MAX_FACTOR]);
            apply(&s, &mut lp);
            for c in 0..2 {
                let cs = s.col_scale[c];
                for k in lp.a_start[c]..lp.a_start[c + 1] {
                    let rc = s.row_scale[lp.a_index[k]] * cs;
                    assert_eq!(
                        (lp.a_value[k] / rc).to_bits(),
                        original.a_value[k].to_bits()
                    );
                }
                assert_eq!(
                    (lp.col_cost[c] / cs).to_bits(),
                    original.col_cost[c].to_bits()
                );
                let x = original.col_cost[c];
                assert_eq!(((x / cs) * cs).to_bits(), x.to_bits());
                assert_eq!(lp.col_cost[c] * (x / cs), original.col_cost[c] * x);
            }
            assert_eq!(
                (lp.col_lb[0] * s.col_scale[0]).to_bits(),
                (-mantissa).to_bits()
            );
            assert_eq!(
                (lp.col_ub[1] * s.col_scale[1]).to_bits(),
                mantissa.to_bits()
            );
            assert_eq!(
                (lp.row_lb[0] / s.row_scale[0]).to_bits(),
                (-mantissa).to_bits()
            );
            assert_eq!(
                (lp.row_ub[1] / s.row_scale[1]).to_bits(),
                mantissa.to_bits()
            );
            assert_eq!(
                (lp.col_lb[1], lp.col_ub[0], lp.row_lb[1], lp.row_ub[0]),
                (-INF, INF, -INF, INF)
            );
        }
    }

    #[test]
    fn equilibrating_small_costs_preserves_objective_units() {
        let mut lp = model(1, vec![0, 1, 2], vec![0, 0], vec![64.0; 2]);
        lp.col_cost = vec![1.0 / 256.0, -1.0 / 256.0];
        let s = Scaling::for_model(&lp);
        let x = [1.25, -2.75];
        let obj = lp.col_cost[0] * x[0] + lp.col_cost[1] * x[1];
        apply(&s, &mut lp);
        assert_eq!(lp.a_value, [1.0, 1.0]);
        assert!(lp.col_cost.iter().all(|v| (0.5..=2.0).contains(&v.abs())));
        assert_eq!(
            lp.col_cost[0] * (x[0] / s.col_scale[0]) + lp.col_cost[1] * (x[1] / s.col_scale[1]),
            obj
        );

        // Without costs, put the common column multiplier in the row.
        let matrix_only = Scaling::compute_equilibration(1, 2, &[0, 1, 2], &[0, 0], &[64.0; 2]);
        assert_eq!(matrix_only.col_scale, [1.0, 1.0]);
        assert_eq!(matrix_only.row_scale, [1.0 / 64.0]);
    }

    #[test]
    fn well_scaled_and_empty_axes_keep_identity_factors() {
        let s =
            Scaling::compute_equilibration(5, 4, &[0, 1, 1, 2, 3], &[1, 3, 4], &[0.2, -5.0, -0.0]);
        assert!(!s.scaled);
        assert_eq!(s.row_scale, [1.0; 5]);
        assert_eq!(s.col_scale, [1.0; 4]);

        let s =
            Scaling::compute_equilibration(5, 3, &[0, 1, 1, 2], &[0, 3], &[2.0_f64.powi(-48), 0.0]);
        assert!(s.scaled);
        assert_eq!(&s.row_scale[1..], &[1.0; 4]);
        assert_eq!(&s.col_scale[1..], &[1.0, 1.0]);
    }

    #[test]
    fn exponent_limits_do_not_silently_round_away_data() {
        // Shrinking this subnormal would leave a nonzero result with fewer bits.
        let lp = model(
            2,
            vec![0, 2, 4],
            vec![0, 1, 0, 1],
            vec![
                MAX_PRODUCT,
                MAX_PRODUCT,
                MAX_PRODUCT,
                f64::from_bits((1 << 42) + 1),
            ],
        );
        assert!(!Scaling::for_model(&lp).scaled);

        let mut lp = model(
            2,
            vec![0, 1, 2],
            vec![0, 1],
            vec![1.0 / MAX_PRODUCT, MAX_PRODUCT],
        );
        assert!(Scaling::for_model(&lp).scaled);
        lp.col_cost[0] = f64::MAX;
        assert!(!Scaling::for_model(&lp).scaled);
        lp.col_cost[0] = 1.0;
        lp.row_ub[0] = INF * 0.25;
        assert!(!Scaling::for_model(&lp).scaled);
    }
}
