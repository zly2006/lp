//! Exact LP dualization for tall-and-narrow models (`m >> n`).
//!
//! Given a minimization LP:
//!   min  c^T x + c_0
//!   s.t. L_r <= A x <= U_r,   l <= x <= u
//!
//! When `m >> n`, solving the dual LP shrinks the row dimension from `m` to `n`
//! (at most), reducing both IPM Normal Equations (`A^T D A` of order `n` instead
//! of `A D A^T` of order `m`) and simplex/crossover basis size (`n x n` instead
//! of `m x m`).
//!
//! Strong duality recovers the primal solution from the dual's row duals (`x = s - pi_D`)
//! and the primal row duals from the dual's primal variables (`y = y_D`), which are
//! subsequently verified independently in original coordinates.

use crate::dual_row::INF;
use crate::mps::LpModel;

const INF_THRESH: f64 = INF * 0.5;
const MAX_SAFE_SHIFT: f64 = 1e8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RowDualMap {
    /// Free primal row (`-inf < a_i^T x < +inf`): dual multiplier is identically 0.
    Free,
    /// Single dual column index `k`: `y_i = y_D[k]`.
    Single(usize),
    /// Ranged primal row (`L_r < U_r`): `y_i = y_D[k_pos] + y_D[k_neg]`.
    Ranged(usize, usize),
}

/// Constructed dual LP together with the exact coordinate map back to the primal.
#[derive(Debug)]
pub struct DualizedLp {
    pub dual_model: LpModel,
    /// Shift `s_j` subtracted from each primal column (`x_j = s_j + x'_j`).
    col_shift: Vec<f64>,
    /// Dual row index for each non-fixed primal column (`None` if fixed).
    col_to_dual_row: Vec<Option<usize>>,
    /// Mapping from each primal row to its dual column(s).
    row_to_dual_col: Vec<RowDualMap>,
}

#[inline]
fn is_finite_bound(v: f64) -> bool {
    v.is_finite() && v.abs() < INF_THRESH
}

impl DualizedLp {
    /// Attempt to construct the exact dual LP of `lp`.
    ///
    /// Returns `None` if `lp` has invalid/inconsistent bounds, would require an
    /// unsafe shift (`> 1e8`), overflows, or if ranged rows would expand `nnz`
    /// beyond `1.5 * lp.a_value.len() + 2 * lp.num_col`.
    pub fn build(lp: &LpModel) -> Option<Self> {
        let m = lp.num_row;
        let n = lp.num_col;
        if m == 0 || n == 0 {
            return None;
        }

        // 1. Classify columns and compute shifts so every non-free variable has a
        //    zero bound on at least one side.
        #[derive(Clone, Copy)]
        enum ShiftedColKind {
            Fixed,
            Free,
            NonNeg,            // [0, +inf)
            NonPos,            // (-inf, 0]
            PosBox(f64),       // [0, u'], u' > 0
            NegBox(f64),       // [l', 0], l' < 0
        }

        let mut col_shift = vec![0.0_f64; n];
        let mut col_kind = Vec::with_capacity(n);
        let mut col_to_dual_row = vec![None; n];
        let mut dual_num_row = 0usize;
        let mut num_boxed = 0usize;

        for j in 0..n {
            let lb = lp.col_lb[j];
            let ub = lp.col_ub[j];
            if lb.is_nan() || ub.is_nan() || !lp.col_cost[j].is_finite() {
                return None;
            }
            let has_lb = is_finite_bound(lb);
            let has_ub = is_finite_bound(ub);
            if has_lb && has_ub && lb > ub {
                return None;
            }
            let (shift, kind) = match (has_lb, has_ub) {
                (true, true) if lb == ub => (lb, ShiftedColKind::Fixed),
                (true, true) => {
                    if lb.abs() <= ub.abs() {
                        (lb, ShiftedColKind::PosBox(ub - lb))
                    } else {
                        (ub, ShiftedColKind::NegBox(lb - ub))
                    }
                }
                (true, false) => (lb, ShiftedColKind::NonNeg),
                (false, true) => (ub, ShiftedColKind::NonPos),
                (false, false) => (0.0, ShiftedColKind::Free),
            };
            if shift.abs() > MAX_SAFE_SHIFT || !shift.is_finite() {
                return None;
            }
            col_shift[j] = shift;
            if !matches!(kind, ShiftedColKind::Fixed) {
                col_to_dual_row[j] = Some(dual_num_row);
                dual_num_row += 1;
                if matches!(kind, ShiftedColKind::PosBox(_) | ShiftedColKind::NegBox(_)) {
                    num_boxed += 1;
                }
            }
            col_kind.push(kind);
        }

        if dual_num_row == 0 {
            return None;
        }

        // 2. Shift row bounds and objective offset, and count entries per primal row
        //    (for building CSC of A^T in one pass).
        let mut row_shift = vec![0.0_f64; m];
        let mut row_nnz = vec![0usize; m];
        let mut shifted_offset = lp.obj_offset;
        if !shifted_offset.is_finite() {
            return None;
        }
        for j in 0..n {
            let s = col_shift[j];
            if s != 0.0 {
                shifted_offset += lp.col_cost[j] * s;
            }
            let is_active = col_to_dual_row[j].is_some();
            for k in lp.a_start[j]..lp.a_start[j + 1] {
                let r = lp.a_index[k];
                let v = lp.a_value[k];
                if !v.is_finite() {
                    return None;
                }
                if s != 0.0 {
                    row_shift[r] += v * s;
                }
                if is_active && v != 0.0 {
                    row_nnz[r] += 1;
                }
            }
        }
        if !shifted_offset.is_finite() {
            return None;
        }

        // 3. Classify primal rows and check nnz growth (ranged rows duplicate their row).
        let mut total_dual_cols = 0usize;
        let mut total_dual_nnz = num_boxed;
        let mut row_to_dual_col = Vec::with_capacity(m);
        let mut shifted_rl = vec![-INF; m];
        let mut shifted_ru = vec![INF; m];

        for i in 0..m {
            let rl = lp.row_lb[i];
            let ru = lp.row_ub[i];
            if rl.is_nan() || ru.is_nan() {
                return None;
            }
            let has_rl = is_finite_bound(rl);
            let has_ru = is_finite_bound(ru);
            if has_rl && has_ru && rl > ru {
                return None;
            }
            let sh = row_shift[i];
            if !sh.is_finite() {
                return None;
            }
            if has_rl {
                let v = rl - sh;
                if !is_finite_bound(v) {
                    return None;
                }
                shifted_rl[i] = v;
            }
            if has_ru {
                let v = ru - sh;
                if !is_finite_bound(v) {
                    return None;
                }
                shifted_ru[i] = v;
            }
            match (has_rl, has_ru) {
                (false, false) => {
                    row_to_dual_col.push(RowDualMap::Free);
                }
                (true, true) if rl != ru => {
                    row_to_dual_col.push(RowDualMap::Ranged(total_dual_cols, total_dual_cols + 1));
                    total_dual_cols += 2;
                    total_dual_nnz += 2 * row_nnz[i];
                }
                _ => {
                    row_to_dual_col.push(RowDualMap::Single(total_dual_cols));
                    total_dual_cols += 1;
                    total_dual_nnz += row_nnz[i];
                }
            }
        }
        total_dual_cols += num_boxed;

        // Guard against ranged-row nnz blowup.
        let max_allowed_nnz = (lp.a_value.len() * 3) / 2 + 2 * n + 64;
        if total_dual_nnz > max_allowed_nnz {
            return None;
        }

        // 4. Build CSR of active A (= CSC of A^T) for each primal row.
        let mut row_start = vec![0usize; m + 1];
        for i in 0..m {
            row_start[i + 1] = row_start[i] + row_nnz[i];
        }
        let active_nnz = row_start[m];
        let mut csr_col = vec![0usize; active_nnz];
        let mut csr_val = vec![0.0_f64; active_nnz];
        let mut cursor = row_start[..m].to_vec();
        for j in 0..n {
            let Some(dr) = col_to_dual_row[j] else {
                continue;
            };
            for k in lp.a_start[j]..lp.a_start[j + 1] {
                let v = lp.a_value[k];
                if v == 0.0 {
                    continue;
                }
                let r = lp.a_index[k];
                let pos = cursor[r];
                csr_col[pos] = dr;
                csr_val[pos] = v;
                cursor[r] = pos + 1;
            }
        }

        // 5. Assemble dual CSC matrix, costs, and column bounds.
        let mut a_start = Vec::with_capacity(total_dual_cols + 1);
        let mut a_index = Vec::with_capacity(total_dual_nnz);
        let mut a_value = Vec::with_capacity(total_dual_nnz);
        let mut col_cost = Vec::with_capacity(total_dual_cols);
        let mut col_lb = Vec::with_capacity(total_dual_cols);
        let mut col_ub = Vec::with_capacity(total_dual_cols);
        a_start.push(0);

        for i in 0..m {
            let rl_finite = is_finite_bound(lp.row_lb[i]);
            let ru_finite = is_finite_bound(lp.row_ub[i]);
            let r_beg = row_start[i];
            let r_end = row_start[i + 1];
            match row_to_dual_col[i] {
                RowDualMap::Free => {}
                RowDualMap::Single(_) => {
                    let (cost, lb, ub) = if rl_finite && ru_finite {
                        // Equality a_i^T x' = b'_i => y_i free, min -b'_i y_i
                        (-shifted_rl[i], -INF, INF)
                    } else if rl_finite {
                        // a_i^T x' >= L'_i => y_i >= 0, min -L'_i y_i
                        (-shifted_rl[i], 0.0, INF)
                    } else {
                        // a_i^T x' <= U'_i => y_i <= 0, min -U'_i y_i
                        (-shifted_ru[i], -INF, 0.0)
                    };
                    col_cost.push(cost);
                    col_lb.push(lb);
                    col_ub.push(ub);
                    a_index.extend_from_slice(&csr_col[r_beg..r_end]);
                    a_value.extend_from_slice(&csr_val[r_beg..r_end]);
                    a_start.push(a_index.len());
                }
                RowDualMap::Ranged(_, _) => {
                    // y_i^+ >= 0 with cost -L'_i
                    col_cost.push(-shifted_rl[i]);
                    col_lb.push(0.0);
                    col_ub.push(INF);
                    a_index.extend_from_slice(&csr_col[r_beg..r_end]);
                    a_value.extend_from_slice(&csr_val[r_beg..r_end]);
                    a_start.push(a_index.len());
                    // y_i^- <= 0 with cost -U'_i
                    col_cost.push(-shifted_ru[i]);
                    col_lb.push(-INF);
                    col_ub.push(0.0);
                    a_index.extend_from_slice(&csr_col[r_beg..r_end]);
                    a_value.extend_from_slice(&csr_val[r_beg..r_end]);
                    a_start.push(a_index.len());
                }
            }
        }

        // Dual rows (one per non-fixed primal column) + singleton columns for boxed bounds.
        let mut row_lb = Vec::with_capacity(dual_num_row);
        let mut row_ub = Vec::with_capacity(dual_num_row);
        for j in 0..n {
            let Some(dr) = col_to_dual_row[j] else {
                continue;
            };
            let cj = lp.col_cost[j];
            match col_kind[j] {
                ShiftedColKind::Fixed => unreachable!(),
                ShiftedColKind::Free => {
                    // (A^T y)_j = c_j
                    row_lb.push(cj);
                    row_ub.push(cj);
                }
                ShiftedColKind::NonNeg => {
                    // (A^T y)_j <= c_j
                    row_lb.push(-INF);
                    row_ub.push(cj);
                }
                ShiftedColKind::NonPos => {
                    // (A^T y)_j >= c_j
                    row_lb.push(cj);
                    row_ub.push(INF);
                }
                ShiftedColKind::PosBox(u_prime) => {
                    // (A^T y)_j - w_j <= c_j, w_j >= 0, cost +u' w_j
                    row_lb.push(-INF);
                    row_ub.push(cj);
                    col_cost.push(u_prime);
                    col_lb.push(0.0);
                    col_ub.push(INF);
                    a_index.push(dr);
                    a_value.push(-1.0);
                    a_start.push(a_index.len());
                }
                ShiftedColKind::NegBox(l_prime) => {
                    // (A^T y)_j + w_j >= c_j, w_j >= 0, cost -l' w_j (note -l' > 0)
                    row_lb.push(cj);
                    row_ub.push(INF);
                    col_cost.push(-l_prime);
                    col_lb.push(0.0);
                    col_ub.push(INF);
                    a_index.push(dr);
                    a_value.push(1.0);
                    a_start.push(a_index.len());
                }
            }
        }

        let dual_model = LpModel {
            name: format!("{}_dual", lp.name),
            num_row: dual_num_row,
            num_col: total_dual_cols,
            obj_offset: -shifted_offset,
            col_cost,
            col_lb,
            col_ub,
            col_is_int: vec![false; total_dual_cols],
            row_lb,
            row_ub,
            a_start,
            a_index,
            a_value,
        };

        Some(Self {
            dual_model,
            col_shift,
            col_to_dual_row,
            row_to_dual_col,
        })
    }

    /// Recover the primal variables `x`, primal row duals `y`, and primal objective
    /// from an optimal solution `(y_dual, pi_dual, obj_dual)` of `self.dual_model`.
    pub fn recover_primal_dual(
        &self,
        y_dual: &[f64],
        pi_dual: &[f64],
        obj_dual: f64,
    ) -> Option<(Vec<f64>, Vec<f64>, f64)> {
        if y_dual.len() != self.dual_model.num_col || pi_dual.len() != self.dual_model.num_row {
            return None;
        }
        let mut x = Vec::with_capacity(self.col_shift.len());
        for (j, &shift) in self.col_shift.iter().enumerate() {
            let val = match self.col_to_dual_row[j] {
                None => shift,
                Some(dr) => shift - pi_dual[dr],
            };
            if !val.is_finite() {
                return None;
            }
            x.push(val);
        }
        let mut y = Vec::with_capacity(self.row_to_dual_col.len());
        for &rmap in &self.row_to_dual_col {
            let val = match rmap {
                RowDualMap::Free => 0.0,
                RowDualMap::Single(k) => y_dual[k],
                RowDualMap::Ranged(kp, kn) => y_dual[kp] + y_dual[kn],
            };
            if !val.is_finite() {
                return None;
            }
            y.push(val);
        }
        Some((x, y, -obj_dual))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simplex::{DualSimplexOptions, LpStatus, solve_lp_with_dual};

    fn assert_primal_dual_match(lp: &LpModel) {
        let opts = DualSimplexOptions::default();
        let (p_res, _p_dual) = solve_lp_with_dual(lp, &opts);
        assert_eq!(p_res.status, LpStatus::Optimal, "primal failed");

        let dualized = DualizedLp::build(lp).expect("dualize should succeed");
        let (d_res, d_dual) = solve_lp_with_dual(&dualized.dual_model, &opts);
        assert_eq!(d_res.status, LpStatus::Optimal, "dual failed");
        let pi_d = d_dual.expect("dual row duals missing");

        let (x, y, obj) = dualized
            .recover_primal_dual(&d_res.col_value, &pi_d, d_res.objective)
            .expect("recovery failed");

        assert!(
            (obj - p_res.objective).abs() <= 1e-6 * (1.0 + p_res.objective.abs()),
            "obj mismatch: dual_recovered={obj} vs primal={}",
            p_res.objective
        );
        // Check primal feasibility
        let mut ax = vec![0.0; lp.num_row];
        for j in 0..lp.num_col {
            assert!(
                x[j] >= lp.col_lb[j] - 1e-6 && x[j] <= lp.col_ub[j] + 1e-6,
                "col {j} bound violated: x={} not in [{}, {}]",
                x[j],
                lp.col_lb[j],
                lp.col_ub[j]
            );
            for k in lp.a_start[j]..lp.a_start[j + 1] {
                ax[lp.a_index[k]] += lp.a_value[k] * x[j];
            }
        }
        for i in 0..lp.num_row {
            assert!(
                ax[i] >= lp.row_lb[i] - 1e-6 && ax[i] <= lp.row_ub[i] + 1e-6,
                "row {i} violated: ax={} not in [{}, {}]",
                ax[i],
                lp.row_lb[i],
                lp.row_ub[i]
            );
        }
        // Check dual feasibility & complementary slackness
        let mut dual_obj = lp.obj_offset;
        for i in 0..lp.num_row {
            if y[i] > 1e-7 {
                assert!(is_finite_bound(lp.row_lb[i]));
                dual_obj += y[i] * lp.row_lb[i];
            } else if y[i] < -1e-7 {
                assert!(is_finite_bound(lp.row_ub[i]));
                dual_obj += y[i] * lp.row_ub[i];
            }
        }
        for j in 0..lp.num_col {
            let mut rc = lp.col_cost[j];
            for k in lp.a_start[j]..lp.a_start[j + 1] {
                rc -= lp.a_value[k] * y[lp.a_index[k]];
            }
            if rc > 1e-7 {
                assert!(is_finite_bound(lp.col_lb[j]));
                dual_obj += rc * lp.col_lb[j];
            } else if rc < -1e-7 {
                assert!(is_finite_bound(lp.col_ub[j]));
                dual_obj += rc * lp.col_ub[j];
            }
        }
        assert!(
            (dual_obj - obj).abs() <= 1e-6 * (1.0 + obj.abs()),
            "strong duality gap: dual_obj={dual_obj} vs obj={obj}"
        );
    }

    #[test]
    fn dualize_all_bound_and_row_types_exact() {
        // Exercises:
        // - col 0: positive box [1.5, 4.0] (nonzero lower shift)
        // - col 1: negative box [-5.0, -1.0] (|ub| < |lb| -> negative box shift)
        // - col 2: non-negative [0, +inf)
        // - col 3: non-positive (-inf, -0.5]
        // - col 4: free (-inf, +inf)
        // - col 5: fixed [2.0, 2.0]
        // Rows:
        // - row 0: equality == 3.0
        // - row 1: >= 1.0
        // - row 2: <= 10.0
        // - row 3: ranged [-2.0, 5.0]
        // - row 4: free (-inf, +inf)
        let lp = LpModel {
            name: "mixed-all-types".into(),
            num_row: 5,
            num_col: 6,
            obj_offset: 7.25,
            col_cost: vec![2.0, -3.0, 4.0, -1.5, 0.5, 1.0],
            col_lb: vec![1.5, -5.0, 0.0, -INF, -INF, 2.0],
            col_ub: vec![4.0, -1.0, INF, -0.5, INF, 2.0],
            col_is_int: vec![false; 6],
            // At x0 = [2.0, -2.0, 1.0, -1.0, 0.0, 2.0]:
            // row 0: 1*2 + (-1)*(-2) + 2*1 + 1*0 + 0.5*2 = 7.0
            // row 1: 2*2 + 1*(-2) + (-1)*(-1) + (-1)*0 = 3.0
            // row 2: 1*2 + 2*(-2) + 1*1 + 1*(-1) + 1.5*2 = 1.0
            // row 3: -1*2 + 1*1 + 2*(-1) + 1*0 = -3.0
            // row 4: 3*(-2) = -6.0
            row_lb: vec![7.0, 1.0, -INF, -5.0, -INF],
            row_ub: vec![7.0, INF, 5.0, 2.0, INF],
            a_start: vec![0, 4, 8, 11, 14, 17, 19],
            a_index: vec![
                0, 1, 2, 3, // col 0
                0, 1, 2, 4, // col 1
                0, 2, 3, // col 2
                1, 2, 3, // col 3
                0, 1, 3, // col 4
                0, 2, // col 5
            ],
            a_value: vec![
                1.0, 2.0, 1.0, -1.0, // col 0
                -1.0, 1.0, 2.0, 3.0, // col 1
                2.0, 1.0, 1.0, // col 2
                -1.0, 1.0, 2.0, // col 3
                1.0, -1.0, 1.0, // col 4
                0.5, 1.5, // col 5
            ],
        };
        assert_primal_dual_match(&lp);
    }

    #[test]
    fn dualize_tall_lp_shrinks_rows() {
        let m = 200;
        let n = 10;
        let mut a_start = vec![0];
        let mut a_index = Vec::new();
        let mut a_value = Vec::new();
        for j in 0..n {
            for i in 0..m {
                if (i + j) % 5 == 0 {
                    a_index.push(i);
                    a_value.push(1.0 + ((i + j) % 3) as f64);
                }
            }
            a_start.push(a_index.len());
        }
        let lp = LpModel {
            name: "tall-200x10".into(),
            num_row: m,
            num_col: n,
            obj_offset: 0.0,
            col_cost: (0..n).map(|j| 1.0 + j as f64 * 0.3).collect(),
            col_lb: vec![0.0; n],
            col_ub: vec![5.0; n],
            col_is_int: vec![false; n],
            row_lb: vec![1.0; m],
            row_ub: vec![INF; m],
            a_start,
            a_index,
            a_value,
        };
        let dualized = DualizedLp::build(&lp).unwrap();
        assert_eq!(dualized.dual_model.num_row, n);
        assert_primal_dual_match(&lp);
    }
}
