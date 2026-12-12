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

use super::*;

fn assert_kkt(model: &LpModel, x: &[f64], y: &[f64], z: &[f64]) -> (f64, f64) {
    assert_eq!(y.len(), model.num_row);
    assert_eq!(z.len(), model.num_col);
    let primal = original_solution_metrics(model, x).unwrap().1;
    let mut dual = 0.0f64;
    let mut activity = vec![0.0; model.num_row];
    for c in 0..model.num_col {
        let mut residual = model.col_cost[c] - z[c];
        for k in model.a_start[c]..model.a_start[c + 1] {
            let r = model.a_index[k];
            residual -= model.a_value[k] * y[r];
            activity[r] += model.a_value[k] * x[c];
        }
        assert!(residual.is_finite() && z[c].is_finite());
        dual = dual.max(residual.abs());
        let bound = if z[c] > 0.0 {
            model.col_lb[c]
        } else {
            model.col_ub[c]
        };
        if z[c] != 0.0 {
            let exists = if z[c] > 0.0 {
                has_lb(bound)
            } else {
                has_ub(bound)
            };
            dual = dual.max(if exists {
                (z[c] * (x[c] - bound)).abs()
            } else {
                z[c].abs()
            });
        }
    }
    for r in 0..model.num_row {
        assert!(y[r].is_finite());
        let bound = if y[r] > 0.0 {
            model.row_lb[r]
        } else {
            model.row_ub[r]
        };
        if y[r] != 0.0 {
            let exists = if y[r] > 0.0 {
                has_lb(bound)
            } else {
                has_ub(bound)
            };
            dual = dual.max(if exists {
                (y[r] * (activity[r] - bound)).abs()
            } else {
                y[r].abs()
            });
        }
    }
    assert!(primal < 1e-9, "{}: primal={primal:e}, x={x:?}", model.name);
    assert!(
        dual < 1e-9,
        "{}: dual={dual:e}, x={x:?}, y={y:?}, z={z:?}",
        model.name
    );
    (primal, dual)
}

fn solve_and_check(result: &PresolveResult, model: &LpModel) -> (f64, f64) {
    solve_and_check_at(result, model, None)
}

fn solve_and_check_at(
    result: &PresolveResult,
    model: &LpModel,
    exact_original: Option<&[f64]>,
) -> (f64, f64) {
    use crate::incremental::{IncLpStatus, IncrementalDualSimplex};
    let (mut x, y) = if result.status == PresolveStatus::EmptyOptimal {
        (Vec::new(), Vec::new())
    } else {
        assert_eq!(result.status, PresolveStatus::Reduced);
        let mut solver = IncrementalDualSimplex::new(&result.reduced_model, true);
        let solved = solver.solve(10000, None);
        assert_eq!(solved.status, IncLpStatus::Optimal, "{}", model.name);
        (
            solver.col_values(),
            (0..result.reduced_model.num_row)
                .map(|r| solver.row_dual(r))
                .collect(),
        )
    };
    if let Some(original) = exact_original {
        // The incremental solver uses a 1e-7 feasibility tolerance. These
        // generated LPs supply an exact optimum, isolating inverse-transform
        // error from that independent solver tolerance.
        let mut current = original.to_vec();
        for op in &result.postsolve.ops {
            if let PostsolveOp::SplitParallelCol { c1, c2, alpha, .. } = op {
                current[*c1 as usize] += alpha * current[*c2 as usize];
            }
        }
        x = result
            .postsolve
            .red_to_orig_col
            .iter()
            .map(|&c| current[c as usize])
            .collect();
        assert!(
            original_solution_metrics(&result.reduced_model, &x)
                .unwrap()
                .1
                < 1e-9
        );
    }
    let primal = result.postsolve.recover_primal(&x);
    let (rows, columns) = result.postsolve.recover_dual(&result.reduced_model, &x, &y);
    let metrics = assert_kkt(model, &primal, &rows, &columns);
    let objective = original_solution_metrics(model, &primal).unwrap().0;
    let reduced_objective = result
        .reduced_model
        .col_cost
        .iter()
        .zip(x)
        .fold(result.reduced_model.obj_offset, |sum, (c, v)| sum + c * v);
    assert!((objective - reduced_objective).abs() < 1e-9);
    metrics
}

#[test]
fn multi_entry_aggregation_recovers_primal_and_dual() {
    for (lb, ub) in [(-INF, INF), (-10.0, 10.0)] {
        let model = build_model(
            vec![2.0, 5.0, -1.0],
            vec![lb, 0.0, 0.0],
            vec![ub, 2.0, 3.0],
            vec![4.0, 1.0, -INF],
            vec![4.0, 6.0, 10.0],
            &[
                (0, 0, 1.0),
                (0, 1, 2.0),
                (0, 2, -1.0),
                (1, 0, 1.0),
                (1, 1, 3.0),
                (1, 2, -1.0),
                (2, 0, 2.0),
                (2, 1, 1.0),
                (2, 2, -1.0),
            ],
        );
        let mut worker = Presolver::from_model(&model, None).unwrap();
        let before = worker.entries.len() - worker.free_entries.len();
        let mut budget = 1000;
        assert!(worker.bounds_implied_on_face(
            worker.entries[worker.col_entries[0][0] as usize],
            worker.row_bounds[0].lb,
            &mut budget
        ));
        assert!(worker.aggregate(0, 0, worker.row_bounds[0].lb, 0));
        assert!(worker.entries.len() - worker.free_entries.len() <= before);
        let result = worker.run(Instant::now()).unwrap();
        assert!(result.stats.aggregations >= 1);
        solve_and_check(&result, &model);
    }
}

#[test]
fn independent_ranged_row_proves_a_boxed_pivot_implied_free() {
    let model = build_model(
        vec![1.0, 0.0, 0.0, 0.0],
        vec![0.0, -INF, -INF, -1.0],
        vec![6.0, INF, INF, 0.0],
        vec![0.0, 0.0],
        vec![0.0, 5.0],
        &[
            (0, 0, 1.0),
            (0, 1, -1.0),
            (0, 2, -1.0),
            (1, 0, 1.0),
            (1, 3, 1.0),
        ],
    );
    let mut worker = Presolver::from_model(&model, None).unwrap();
    assert!(!worker.row_implies_bound(
        worker.entries[worker.col_entries[0][0] as usize],
        (0.0, 0.0),
        true,
        0.0
    ));
    let mut budget = 1000;
    assert!(worker.bounds_implied_on_face(
        worker.entries[worker.col_entries[0][0] as usize],
        worker.row_bounds[0].lb,
        &mut budget
    ));
    assert!(worker.run_aggregator().1);
    let result = worker.run(Instant::now()).unwrap();
    solve_and_check(&result, &model);
}

#[test]
fn high_degree_doubleton_transfers_active_bounds_and_duals() {
    for cost in [-2.0, 2.0] {
        for sign in [-1.0, 1.0] {
            let mut entries = vec![(0, 0, 1.0), (0, 1, sign)];
            for r in 1..66 {
                entries.extend([(r, 0, 1.0), (r, 1, sign * (r as f64 + 1.0))]);
            }
            let mut lower = vec![-1000.0; 66];
            lower[0] = 3.0;
            let mut upper = vec![1000.0; 66];
            upper[0] = 3.0;
            let model = build_model(
                vec![cost, 0.0],
                vec![0.0, -10.0],
                vec![1.0, 10.0],
                lower,
                upper,
                &entries,
            );
            let mut worker = Presolver::from_model(&model, None).unwrap();
            assert!(worker.col_entries.iter().all(|col| col.len() > 32));
            assert!(worker.run_aggregator().1);
            assert_eq!(worker.stats.doubleton_eqs, 1);
            let result = worker.run(Instant::now()).unwrap();
            solve_and_check(&result, &model);
        }
    }
}

#[test]
fn fill_budget_counts_insertions_cancellations_and_deleted_pivot() {
    let mut entries = vec![(0, 0, 1.0), (0, 1, 1.0), (0, 2, 1.0)];
    for r in 1..7 {
        entries.extend([(r, 0, 1.0), (r, r + 2, 1.0)]);
    }
    let model = build_model(
        vec![0.0; 9],
        vec![-INF; 9],
        vec![INF; 9],
        vec![0.0; 7],
        vec![0.0; 7],
        &entries,
    );
    let mut worker = Presolver::from_model(&model, None).unwrap();
    let before = worker.entries.len();
    assert!(!worker.aggregate(0, 0, worker.row_bounds[0].lb, 0));
    assert_eq!(worker.stats.aggregation_rejected_fill, 1);
    assert_eq!(worker.entries.len(), before);
    assert!(worker.row_active.iter().all(|&v| v));
    assert!(worker.ops.is_empty());
    assert!(worker.aggregate(0, 0, worker.row_bounds[0].lb, 3));
    assert_eq!(worker.entries.len() - worker.free_entries.len(), before + 3);
    let result = worker.run(Instant::now()).unwrap();
    solve_and_check(&result, &model);
}

#[test]
fn aggregation_counts_late_cancellations_and_rejects_unsafe_bounds_and_overflow() {
    let mut entries = vec![(0, 0, 1.0), (0, 1, 1.0), (0, 2, 1.0)];
    for r in 1..7 {
        entries.extend([(r, 0, 1.0), (r, r + 2, 1.0)]);
    }
    for r in 7..10 {
        entries.extend([(r, 0, 1.0), (r, 1, 1.0), (r, 2, 1.0)]);
    }
    let model = build_model(
        vec![0.0; 9],
        vec![-INF; 9],
        vec![INF; 9],
        vec![0.0; 10],
        vec![0.0; 10],
        &entries,
    );
    let mut worker = Presolver::from_model(&model, None).unwrap();
    let before = worker.entries.len();
    assert!(worker.aggregate(0, 0, worker.row_bounds[0].lb, 0));
    assert_eq!(worker.entries.len() - worker.free_entries.len(), before - 6);

    let boxed = build_model(
        vec![0.0; 3],
        vec![-1.0; 3],
        vec![1.0; 3],
        vec![0.0],
        vec![0.0],
        &entries[..3],
    );
    let mut worker = Presolver::from_model(&boxed, None).unwrap();
    assert!(!worker.run_aggregator().1);
    assert_eq!(worker.stats.aggregation_rejected_bounds, 3);
    assert!(worker.ops.is_empty());

    let overflow = build_model(
        vec![0.0; 3],
        vec![-INF; 3],
        vec![INF; 3],
        vec![0.0, 0.0],
        vec![0.0, 0.0],
        &[
            (0, 0, 1.0),
            (0, 1, 1.0),
            (0, 2, 1.0),
            (1, 0, 1e308),
            (1, 1, -1e308),
        ],
    );
    let mut worker = Presolver::from_model(&overflow, None).unwrap();
    assert!(!worker.aggregate(0, 0, worker.row_bounds[0].lb, 0));
    assert_eq!(worker.stats.aggregation_rejected_numerical, 1);
    assert!(worker.ops.is_empty());
    assert!(worker.row_active.iter().all(|&active| active));
}

#[test]
fn markowitz_threshold_applies_to_doubletons_and_singletons() {
    for pivot in [0.000999, 0.001] {
        let model = build_model(
            vec![1.0, 0.0],
            vec![-INF, 0.0],
            vec![INF, 1.0],
            vec![1.0],
            vec![1.0],
            &[(0, 0, pivot), (0, 1, 1.0)],
        );
        let mut worker = Presolver::from_model(&model, None).unwrap();
        assert_eq!(
            worker.aggregate(0, 0, worker.row_bounds[0].lb, 0),
            pivot >= 0.001
        );
        let mut worker = Presolver::from_model(&model, None).unwrap();
        worker.process_col(0);
        assert_eq!(!worker.col_active[0], pivot >= 0.001);
    }
    let epsilon = 2.0f64.powi(-40);
    let model = build_model(
        vec![1.0, 2.0],
        vec![-INF; 2],
        vec![INF; 2],
        vec![1.0, 1.0 + epsilon],
        vec![1.0, 1.0 + epsilon],
        &[(0, 0, 1.0), (0, 1, 1.0), (1, 0, 1.0), (1, 1, 1.0 + epsilon)],
    );
    let mut worker = Presolver::from_model(&model, None).unwrap();
    assert!(worker.aggregate(0, 0, worker.row_bounds[0].lb, 0));
    assert_eq!(
        worker.entries[worker.row_entries[1][0] as usize].val,
        epsilon
    );
    let result = worker.run(Instant::now()).unwrap();
    solve_and_check(&result, &model);
}

#[test]
fn max_mps_ranged_free_and_boxed_postsolve() {
    let mps = b"NAME MAXRANGE
OBJSENSE
 MAX
ROWS
 N OBJ
 E EQ
 L RANGE
COLUMNS
 X OBJ 2 EQ 1
 X RANGE 1
 Y OBJ 3 EQ 1
 Y RANGE 2
 Z OBJ 1 EQ 1
 Z RANGE 1
RHS
 RHS EQ 4 RANGE 6
RANGES
 RNG RANGE 5
BOUNDS
 FR BND X
 UP BND Y 2
 UP BND Z 3
ENDATA
";
    let (model, sense) = LpModel::from_mps_reader_with_sense(std::io::Cursor::new(mps)).unwrap();
    assert_eq!(sense, -1.0);
    let result = presolve(&model);
    assert!(result.stats.aggregations > 0);
    solve_and_check(&result, &model);
    // MAX presentation changes the signs of objective and all multipliers.
    let x = result.postsolve.recover_primal(&[]);
    assert_eq!(
        sense * original_solution_metrics(&model, &x).unwrap().0,
        10.0
    );
}

#[test]
fn synthetic_kkt_covers_bound_forcing_parallel_and_aggregation_chains() {
    // Generate LPs with a known KKT witness, including negative coefficients,
    // ranged rows, fixed columns, free columns and degenerate optima.
    for seed in 0..80u64 {
        let n = 6;
        let m = 7;
        let mut rng = seed + 1;
        let mut next = || {
            rng = splitmix64(rng);
            rng
        };
        let x: Vec<_> = (0..n).map(|_| (next() % 3) as f64).collect();
        let mut lb = vec![0.0; n];
        let mut ub = vec![2.0; n];
        if seed % 2 == 0 {
            lb[0] = -INF;
            ub[0] = INF;
        }
        if seed % 3 == 0 {
            lb[1] = x[1];
            ub[1] = x[1];
        }
        let mut cost = vec![0.0; n];
        for c in 0..n {
            if lb[c] == ub[c] {
                cost[c] = 1.0;
            } else if x[c] == lb[c] {
                cost[c] = 2.0;
            } else if x[c] == ub[c] {
                cost[c] = -2.0;
            }
        }
        let mut entries = Vec::new();
        let mut lower = Vec::new();
        let mut upper = Vec::new();
        for r in 0..m {
            let mut act = 0.0;
            let mut row = Vec::new();
            for c in 0..n {
                let a = (next() % 7) as f64 - 3.0;
                if a != 0.0 {
                    act += a * x[c];
                    row.push((r, c, a));
                }
            }
            let (lo, hi, dual) = match r % 4 {
                0 => (act, act, 2.0),
                1 => (act, act + 3.0, 1.0),
                2 => (act - 3.0, act, -1.0),
                _ => (act - 2.0, act + 2.0, 0.0),
            };
            for &(_, c, a) in &row {
                cost[c] += a * dual;
            }
            entries.extend(row);
            lower.push(lo);
            upper.push(hi);
        }
        let mut model = build_model(cost, lb, ub, lower, upper, &entries);
        model.name = format!("synthetic-kkt-{seed}");
        solve_and_check_at(&presolve(&model), &model, Some(&x));
    }
}

#[test]
#[ignore = "requires ZLP_PRESOLVE_MPS_DIR with real Netlib MPS fixtures"]
fn real_mps_primal_and_dual_postsolve() {
    let root = std::path::PathBuf::from(std::env::var_os("ZLP_PRESOLVE_MPS_DIR").unwrap());
    for name in ["afiro", "adlittle", "blending", "smalllp", "standata"] {
        let model = LpModel::from_mps_file(root.join(format!("{name}.mps"))).unwrap();
        let result = presolve(&model);
        let (primal, dual) = solve_and_check(&result, &model);
        eprintln!(
            "{name}: {}x{}/{} -> {}x{}/{}, aggregations={}, primal={primal:e}, dual={dual:e}",
            model.num_row,
            model.num_col,
            model.a_value.len(),
            result.reduced_model.num_row,
            result.reduced_model.num_col,
            result.reduced_model.a_value.len(),
            result.stats.aggregations
        );
    }
}

#[test]
fn tiny_nonzero_singleton_remains_feasible() {
    let model = build_model(
        vec![1.0],
        vec![0.0],
        vec![INF],
        vec![1.0],
        vec![INF],
        &[(0, 0, 1e-13)],
    );
    let pre = presolve(&model);
    assert_eq!(pre.status, PresolveStatus::EmptyOptimal);
    let x = pre.postsolve.recover_primal(&[]);
    assert_eq!(x, [1e13]);
    assert_eq!(original_solution_metrics(&model, &x), Some((1e13, 0.0)));
}

#[test]
fn narrow_column_is_not_fixed_when_activity_range_is_large() {
    let model = build_model(
        vec![0.0],
        vec![0.0],
        vec![1e-9],
        vec![1000.0],
        vec![1000.0],
        &[(0, 0, 1e12)],
    );
    let mut worker = Presolver::from_model(&model, None).unwrap();
    worker.process_col(0);
    assert_eq!(worker.stats.fixed_cols, 0);
    let pre = presolve(&model);
    assert_eq!(pre.status, PresolveStatus::EmptyOptimal);
    let x = pre.postsolve.recover_primal(&[]);
    assert_eq!(x, [1e-9]);
    assert!(original_solution_metrics(&model, &x).unwrap().1 <= 1e-7);
}

#[test]
fn midpoint_fixing_requires_small_activity_and_objective_errors() {
    let small = build_model(
        vec![0.0],
        vec![0.0],
        vec![1e-13],
        vec![-INF],
        vec![INF],
        &[(0, 0, 1.0)],
    );
    let mut worker = Presolver::from_model(&small, None).unwrap();
    worker.process_col(0);
    assert_eq!(worker.stats.fixed_cols, 1);
    let fixed = build_model(
        vec![0.0],
        vec![1e-9],
        vec![1e-9],
        vec![-INF],
        vec![INF],
        &[(0, 0, 1e12)],
    );
    let mut worker = Presolver::from_model(&fixed, None).unwrap();
    worker.process_col(0);
    assert_eq!(worker.stats.fixed_cols, 1);
}

#[test]
fn near_parallel_rows_with_wide_domain_are_not_merged() {
    let model = build_model(
        vec![0.0; 2],
        vec![-INF, 0.0],
        vec![INF, 1e12],
        vec![-INF, 1.0],
        vec![0.0, INF],
        &[(0, 0, 1.0), (0, 1, 2e-12), (1, 0, 1.0), (1, 1, 4e-12)],
    );
    // The decimal witness is on both row sides. With binary64 input
    // coefficients, the second activity falls just short of its lower side.
    let violation = (-4e-12_f64).mul_add(5e11, 2.0);
    assert_eq!(
        original_solution_metrics(&model, &[-1.0, 5e11]),
        Some((0.0, violation))
    );
    let mut worker = Presolver::from_model(&model, None).unwrap();
    let (outcome, changed) = worker.run_parallel(ParallelAxis::Row);
    assert!(outcome == LoopOutcome::Continue);
    assert!(!changed);
    assert_eq!(worker.stats.parallel_rows, 0);
    assert_ne!(presolve(&model).status, PresolveStatus::Infeasible);
}

#[test]
fn empty_column_uses_exact_cost_sign_at_large_and_infinite_bounds() {
    for (cost, lb, ub, value) in [(-1e-11, 0.0, 1e12, 1e12), (1e-11, -1e12, 0.0, -1e12)] {
        let model = build_model(vec![cost], vec![lb], vec![ub], vec![], vec![], &[]);
        let pre = presolve(&model);
        assert_eq!(pre.status, PresolveStatus::EmptyOptimal);
        assert_eq!(pre.postsolve.recover_primal(&[]), [value]);
        assert_eq!(pre.reduced_model.obj_offset, -10.0);
    }
    for (cost, lb, ub) in [(-1e-11, 0.0, INF), (1e-11, -INF, 0.0)] {
        let model = build_model(vec![cost], vec![lb], vec![ub], vec![], vec![], &[]);
        assert_eq!(presolve(&model).status, PresolveStatus::Unbounded);
    }
}

#[test]
fn infeasible_rows_take_precedence_over_empty_column_rays() {
    for rhs in [1.0, -1.0] {
        let model = build_model(vec![-1.0], vec![0.0], vec![INF], vec![rhs], vec![rhs], &[]);
        assert_eq!(presolve(&model).status, PresolveStatus::Infeasible);
    }
    // Also defer a ray until nonempty contradictory rows have been checked.
    let model = build_model(
        vec![-1.0, 0.0],
        vec![0.0, 0.0],
        vec![INF, 1.0],
        vec![2.0],
        vec![INF],
        &[(0, 1, 1.0)],
    );
    assert_eq!(presolve(&model).status, PresolveStatus::Infeasible);
}

#[test]
fn postsolve_gate_rejects_original_space_residual_and_nonfinite_values() {
    let model = build_model(
        vec![1.0],
        vec![0.0],
        vec![1.0],
        vec![10000000500.0],
        vec![INF],
        &[(0, 0, 1e10)],
    );
    let pre = presolve(&model);
    assert_eq!(pre.status, PresolveStatus::EmptyOptimal);
    let x = pre.postsolve.recover_primal(&[]);
    assert!((original_solution_metrics(&model, &x).unwrap().1 - 250.0).abs() < 1e-5);
    assert!(verify_postsolve(&model, &x, pre.reduced_model.obj_offset, 0.0, 1e-7, 1e-7).is_none());
    let good = build_model(vec![1.0], vec![0.0], vec![1.0], vec![], vec![], &[]);
    for (x, obj, dual) in [
        (vec![f64::NAN], 0.0, 0.0),
        (vec![f64::INFINITY], 0.0, 0.0),
        (vec![0.0], f64::NAN, 0.0),
        (vec![0.0], 0.0, f64::NAN),
        (vec![0.0], 1.0, 0.0),
        (vec![0.0], 0.0, 1.0),
        (vec![], 0.0, 0.0),
    ] {
        assert!(verify_postsolve(&good, &x, obj, dual, 1e-7, 1e-7).is_none());
    }
    assert_eq!(
        verify_postsolve(&good, &[0.0], 0.0, 0.0, 1e-7, 1e-7),
        Some((0.0, 0.0))
    );
}

#[test]
fn expired_presolve_discards_partial_work() {
    let lp = build_model(
        vec![1.0; 2],
        vec![0.0; 2],
        vec![1.0; 2],
        vec![1.0],
        vec![1.0],
        &[(0, 0, 1.0), (0, 1, 1.0)],
    );
    let past = Some(Instant::now());
    assert!(presolve_with_deadline(&lp, past).is_none());
    assert!(folding::fold(&lp, past).is_none());
    let mut presolver = Presolver::from_model(&lp, None).unwrap();
    presolver.deadline = past;
    assert!(presolver.drain_queues().0 == LoopOutcome::TimeLimit);
    assert!(presolver.run(Instant::now()).is_none());
}

#[test]
fn bounded_singletons_share_a_linear_scan_budget() {
    let n = 256;
    let entries: Vec<_> = (0..n).map(|c| (0, c, 1.0)).collect();
    let lp = build_model(
        vec![1.0; n],
        vec![0.0; n],
        vec![1.0; n],
        vec![128.0],
        vec![128.0],
        &entries,
    );
    let mut presolver = Presolver::from_model(&lp, None).unwrap();
    for col in 0..n {
        assert!(presolver.process_col(col) == (LoopOutcome::Continue, false));
    }
    assert_eq!(presolver.substitution_scan_budget, 0);
    let result = presolver.run(Instant::now()).unwrap();
    assert_eq!(result.status, PresolveStatus::EmptyOptimal);
    verify_primal(&lp, &result.postsolve.recover_primal(&[]), Some(128.0));
}

#[test]
fn folds_and_expands_a_large_cycle() {
    const N: usize = 5000;
    let entries: Vec<_> = (0..N)
        .flat_map(|j| [(j, j, 1.0), ((j + 1) % N, j, 1.0)])
        .collect();
    let lp = build_model(
        vec![1.0; N],
        vec![0.0; N],
        vec![1.0; N],
        vec![1.0; N],
        vec![1.0; N],
        &entries,
    );
    let result = presolve(&lp);
    assert_eq!(result.status, PresolveStatus::EmptyOptimal);
    assert!(result.postsolve.column_classes.is_some());
    let x = result.postsolve.recover_primal(&[]);
    assert_eq!(x, vec![0.5; N]);
    verify_primal(&lp, &x, Some(2500.0));
    solve_and_check(&result, &lp);
}

fn verify_lift(
    model: &LpModel,
    pre: &PresolveResult,
    x: &[f64],
    y: &[f64],
    obj: f64,
) -> (Vec<f64>, Vec<f64>) {
    let primal = pre.postsolve.recover_primal(x);
    let (rows, cols) = pre.postsolve.recover_dual(&pre.reduced_model, x, y);
    let tol = crate::ipm_api::Tolerances {
        primal_tol: 1e-8,
        dual_tol: 1e-8,
        gap_tol: 1e-8,
    };
    let (objective, p, d) =
        crate::ipm_form::verify_primal_dual(model, &primal, &rows, &cols, obj, &tol).unwrap();
    assert!(p <= 1e-8 && d <= 1e-8 && (objective - obj).abs() <= 1e-8);
    (rows, cols)
}

#[test]
fn postsolve_projects_free_column_division_remainder() {
    // Lifting the row price for 3*x1 = 3 requires rounding c1/3.
    // The exact dot-product remainder equals the cont11 diagnostic.
    let cost = -2_f64.powi(-59);
    let lp = build_model(
        vec![0., cost],
        vec![0., -INF],
        vec![0., INF],
        vec![3.],
        vec![3.],
        &[(0, 1, 3.)],
    );
    let pre = presolve(&lp);
    assert_eq!(pre.status, PresolveStatus::EmptyOptimal);
    let (y, z) = pre.postsolve.recover_dual(&pre.reduced_model, &[], &[]);
    let noise = -9.62964972193618e-35;
    assert_eq!((-3_f64).mul_add(y[0], cost), noise);
    assert_eq!(z, [0., 0.]);
    let x = pre.postsolve.recover_primal(&[]);
    let (_, _, residual) =
        crate::ipm_form::verify_primal_dual(&lp, &x, &y, &z, cost, &Default::default()).unwrap();
    assert_eq!(residual, noise.abs());
}

#[test]
fn redundant_singleton_keeps_a_tiny_price_on_the_column() {
    // ex10: -x <= 0 duplicates x >= 0. A crossover point slightly inside
    // the box can carry a tiny price. The redundant row can always use y=0.
    let lp = build_model(
        vec![-2e-13],
        vec![0.],
        vec![0.25],
        vec![-INF],
        vec![0.],
        &[(0, 0, -1.)],
    );
    let mut worker = Presolver::from_model(&lp, None).unwrap();
    worker.process_row(0);
    let pre = worker
        .finalize(PresolveStatus::Reduced, Instant::now())
        .unwrap();
    let x = [1e-10];
    let obj = lp.col_cost[0] * x[0];
    let tol = crate::ipm_api::Tolerances {
        primal_tol: 1e-8,
        dual_tol: 1e-8,
        gap_tol: 1e-8,
    };
    crate::ipm_form::verify_primal_dual(&pre.reduced_model, &x, &[], &lp.col_cost, obj, &tol)
        .unwrap();
    assert_eq!(
        verify_lift(&lp, &pre, &x, &[], obj),
        (vec![0.], lp.col_cost)
    );
}

#[test]
fn implied_upper_bound_cannot_own_a_lower_bound_price() {
    let lp = build_model(
        vec![1e-13, 0.],
        vec![0.; 2],
        vec![2.; 2],
        vec![-INF],
        vec![1.],
        &[(0, 0, 1.), (0, 1, 1.)],
    );
    let mut worker = Presolver::from_model(&lp, None).unwrap();
    worker.process_row(0);
    assert!(worker.col_bounds.iter().all(|b| b.ub < 2.));
    let pre = worker
        .finalize(PresolveStatus::Reduced, Instant::now())
        .unwrap();
    let x = [0.25, 0.25];
    // Crossover can leave a small supported price on an interior column.
    // Moving it to this upper-only row would give it the forbidden sign.
    assert_eq!(
        verify_lift(&lp, &pre, &x, &[0.], 0.25e-13),
        (vec![0.], lp.col_cost)
    );
}

#[test]
fn singleton_uses_the_tightening_side_and_a_supported_rounded_price() {
    for sign in [1.0, -1.0] {
        let (lb, ub) = if sign > 0.0 { (0., INF) } else { (-INF, 0.) };
        let lp = build_model(
            vec![-sign],
            vec![lb],
            vec![ub],
            vec![-INF],
            vec![3.],
            &[(0, 0, 3. * sign)],
        );
        let pre = presolve(&lp);
        assert_eq!(pre.status, PresolveStatus::EmptyOptimal);
        let (y, _) = verify_lift(&lp, &pre, &[], &[], -1.);
        // Rounding -1/3 to nearest gives the forbidden sign for c - A'y.
        assert_eq!(y[0], (-1.0_f64 / 3.).next_down());
    }
    // A relative active-set test treats both lower bounds as tight here.
    let lb = 1e12;
    let lp = build_model(
        vec![1.],
        vec![lb],
        vec![INF],
        vec![lb + 0.5],
        vec![INF],
        &[(0, 0, 1.)],
    );
    let pre = presolve(&lp);
    assert_eq!(
        verify_lift(&lp, &pre, &[], &[], lb + 0.5),
        (vec![1.], vec![0.])
    );
}

#[test]
fn eliminated_objective_contributions_cancel_before_rounding() {
    let large = 2.0_f64.powi(54);
    let mut lp = build_model(
        vec![large, -large],
        vec![1.; 2],
        vec![1.; 2],
        vec![],
        vec![],
        &[],
    );
    lp.obj_offset = 1.;
    let pre = presolve(&lp);
    assert_eq!(pre.reduced_model.obj_offset, 1.);
    assert_eq!(original_solution_metrics(&lp, &[1., 1.]), Some((1., 0.)));
    verify_lift(&lp, &pre, &[], &[], pre.reduced_model.obj_offset);
}

#[test]
fn implied_free_inverse_preserves_cancellation_in_primal_and_dual() {
    // x + u + v = 1, x + q = x + s = 1. The inverse needs the
    // unit term after cancellation of two large terms in both x and y0.
    let large = 2.0_f64.powi(54);
    let lp = build_model(
        vec![1., 1., 1., large, -large],
        vec![-INF; 5],
        vec![INF; 5],
        vec![1.; 3],
        vec![1.; 3],
        &[
            (0, 0, 1.),
            (1, 0, 1.),
            (2, 0, 1.),
            (0, 1, 1.),
            (0, 2, 1.),
            (1, 3, 1.),
            (2, 4, 1.),
        ],
    );
    let mut worker = Presolver::from_model(&lp, None).unwrap();
    assert!(worker.aggregate(0, 0, 1., 0));
    let pre = worker
        .finalize(PresolveStatus::Reduced, Instant::now())
        .unwrap();
    let values = [large, -large, 0., 0.];
    assert_eq!(pre.postsolve.recover_primal(&values)[0], 1.);
    let (prices, _) = verify_lift(&lp, &pre, &values, &[large, -large], 1.);
    assert_eq!(prices, [1., large, -large]);
}

#[test]
fn scaled_parallel_row_retains_the_division_remainder() {
    // Both columns are free. Even a tiny residual in y0 + 3*y1 = 5
    // has no finite supporting bound. Both original multipliers must be >= 0.
    let lp = build_model(
        vec![5., 5.],
        vec![-INF; 2],
        vec![INF; 2],
        vec![0., 3.],
        vec![INF; 2],
        &[(0, 0, 1.), (0, 1, 1.), (1, 0, 3.), (1, 1, 3.)],
    );
    let mut worker = Presolver::from_model(&lp, None).unwrap();
    assert!(worker.merge_parallel_rows(0, 1, 3.).1);
    let pre = worker
        .finalize(PresolveStatus::Reduced, Instant::now())
        .unwrap();
    let (y, _) = verify_lift(&lp, &pre, &[1., 0.], &[5.], 5.);
    assert!(y[0] > 0. && y[1] > 0.);
}

#[test]
fn equal_folded_rows_retain_their_distinct_equitable_classes() {
    // x1+x2 >= 2 and 2xi >= 2 have the same folded row but different
    // original supports. Pooling their multipliers produces 5/3, which
    // rounds upward and gives both unbounded-above columns a negative price.
    let lp = build_model(
        vec![5.; 2],
        vec![0.; 2],
        vec![INF; 2],
        vec![2.; 3],
        vec![INF; 3],
        &[(0, 0, 1.), (0, 1, 1.), (1, 0, 2.), (2, 1, 2.)],
    );
    let fold = folding::fold(&lp, None).unwrap();
    assert_eq!(fold.rows.classes, [0, 1, 1]);
    let mut pre = Presolver::from_model(&fold.model, None)
        .unwrap()
        .run(Instant::now())
        .unwrap();
    pre.postsolve.column_classes = Some(fold.column_classes);
    pre.postsolve.folded_rows = Some(fold.rows);
    verify_lift(&lp, &pre, &[], &[], 10.);
}

#[test]
fn odd_folded_row_multiplicity_preserves_one_sided_dual_support() {
    // With the unscaled quotient the exact folded price is 5. Dividing by
    // three rounds upward, making 5 - 3*y strictly negative with no upper
    // bound. The normalized quotient has an exactly liftable witness.
    let lp = build_model(
        vec![5.; 5001],
        vec![0.; 5001],
        vec![INF; 5001],
        vec![3.; 5001],
        vec![INF; 5001],
        &(0..5001).map(|c| (c, c, 3.)).collect::<Vec<_>>(),
    );
    let pre = presolve(&lp);
    assert_eq!(pre.status, PresolveStatus::EmptyOptimal);
    assert!(pre.postsolve.folded_rows.is_some());
    let (y, _) = verify_lift(&lp, &pre, &[], &[], 5. * 5001.);
    assert!(y.iter().all(|&price| (-3.0_f64).mul_add(price, 5.) >= 0.0));
}

#[test]
fn folding_refines_classes_across_multiple_graph_edges() {
    let entries: Vec<_> = (0..8)
        .flat_map(|j| [(j, j, 1.0), ((j + 1) % 8, j, 2.0)])
        .collect();
    let mut rhs = vec![3.0; 8];
    rhs[0] = 2.0;
    let lp = build_model(
        vec![0.0; 8],
        vec![0.0; 8],
        vec![1.0; 8],
        rhs.clone(),
        rhs,
        &entries,
    );
    assert!(folding::fold(&lp, None).is_none());
}

fn build_model(
    col_cost: Vec<f64>,
    col_lb: Vec<f64>,
    col_ub: Vec<f64>,
    row_lb: Vec<f64>,
    row_ub: Vec<f64>,
    triplets: &[(usize, usize, f64)], // (row, col, val)
) -> LpModel {
    let num_row = row_lb.len();
    let num_col = col_cost.len();
    let mut cols: Vec<Vec<(usize, f64)>> = vec![Vec::new(); num_col];
    for &(r, c, v) in triplets {
        cols[c].push((r, v));
    }
    let mut a_start = Vec::with_capacity(num_col + 1);
    let mut a_index = Vec::new();
    let mut a_value = Vec::new();
    a_start.push(0);
    for mut col in cols {
        col.sort_unstable_by_key(|&(r, _)| r);
        for (r, v) in col {
            a_index.push(r);
            a_value.push(v);
        }
        a_start.push(a_index.len());
    }
    LpModel {
        name: "test".to_string(),
        num_row,
        num_col,
        obj_offset: 0.0,
        col_cost,
        col_lb,
        col_ub,
        col_is_int: vec![false; num_col],
        row_lb,
        row_ub,
        a_start,
        a_index,
        a_value,
    }
}

fn verify_primal(model: &LpModel, x: &[f64], expected_obj: Option<f64>) {
    assert_eq!(x.len(), model.num_col);
    for c in 0..model.num_col {
        assert!(x[c].is_finite(), "x[{}] is not finite: {}", c, x[c]);
        if has_lb(model.col_lb[c]) {
            assert!(
                x[c] >= model.col_lb[c] - 1e-10,
                "x[{}]={} < lb={}",
                c,
                x[c],
                model.col_lb[c]
            );
        }
        if has_ub(model.col_ub[c]) {
            assert!(
                x[c] <= model.col_ub[c] + 1e-10,
                "x[{}]={} > ub={}",
                c,
                x[c],
                model.col_ub[c]
            );
        }
    }
    let mut row_act = vec![0.0f64; model.num_row];
    for c in 0..model.num_col {
        for k in model.a_start[c]..model.a_start[c + 1] {
            row_act[model.a_index[k]] += model.a_value[k] * x[c];
        }
    }
    for r in 0..model.num_row {
        if has_lb(model.row_lb[r]) {
            assert!(
                row_act[r] >= model.row_lb[r] - 1e-10,
                "row {} act={} < lb={}",
                r,
                row_act[r],
                model.row_lb[r]
            );
        }
        if has_ub(model.row_ub[r]) {
            assert!(
                row_act[r] <= model.row_ub[r] + 1e-10,
                "row {} act={} > ub={}",
                r,
                row_act[r],
                model.row_ub[r]
            );
        }
    }
    if let Some(exp) = expected_obj {
        let mut obj = model.obj_offset;
        for c in 0..model.num_col {
            obj += model.col_cost[c] * x[c];
        }
        assert!(
            (obj - exp).abs() <= 1e-10 * (1.0 + exp.abs()),
            "obj={} != expected={}",
            obj,
            exp
        );
    }
}

#[test]
fn test_empty_rows_and_infeasible() {
    let m_ok = build_model(vec![1.0], vec![0.0], vec![5.0], vec![-1.0], vec![2.0], &[]);
    let res = presolve(&m_ok);
    assert_eq!(res.status, PresolveStatus::EmptyOptimal);
    assert_eq!(res.stats.empty_rows, 1);
    assert_eq!(res.stats.empty_cols, 1);
    let x = res.postsolve.recover_primal(&[]);
    verify_primal(&m_ok, &x, Some(0.0));

    let m_inf = build_model(vec![1.0], vec![0.0], vec![5.0], vec![1.0], vec![2.0], &[]);
    let res_inf = presolve(&m_inf);
    assert_eq!(res_inf.status, PresolveStatus::Infeasible);
}

#[test]
fn test_empty_col_unbounded() {
    let m = build_model(vec![-2.0], vec![0.0], vec![INF], vec![], vec![], &[]);
    let res = presolve(&m);
    assert_eq!(res.status, PresolveStatus::Unbounded);

    let m2 = build_model(vec![2.0], vec![-INF], vec![10.0], vec![], vec![], &[]);
    let res2 = presolve(&m2);
    assert_eq!(res2.status, PresolveStatus::Unbounded);
}

#[test]
fn test_fixed_col_and_singleton_row() {
    // min 3*x0 + 2*x1
    // s.t. x0 = 4 (fixed), 2*x0 + 3*x1 = 17 => x1 = 3
    let m = build_model(
        vec![3.0, 2.0],
        vec![4.0, 0.0],
        vec![4.0, 10.0],
        vec![17.0],
        vec![17.0],
        &[(0, 0, 2.0), (0, 1, 3.0)],
    );
    let res = presolve(&m);
    assert_eq!(res.status, PresolveStatus::EmptyOptimal);
    assert_eq!(res.stats.fixed_cols, 2);
    assert_eq!(res.stats.singleton_rows, 1);
    let x = res.postsolve.recover_primal(&[]);
    verify_primal(&m, &x, Some(18.0));
    assert!((x[0] - 4.0).abs() < 1e-12);
    assert!((x[1] - 3.0).abs() < 1e-12);
    solve_and_check(&res, &m);
}

#[test]
fn binding_inequalities_restore_singleton_and_doubleton_column_duals() {
    for degree in [1, 2] {
        for sign in [-1.0, 1.0] {
            for row_sign in [-1.0, 1.0] {
                // With t = sign*x, the chosen side is t+u+v=4.
                // For degree two, increasing t relaxes t+w >= 5.
                let mut entries = vec![(0, 0, row_sign * sign), (0, 1, row_sign), (0, 2, row_sign)];
                let (lower, upper) = if row_sign > 0.0 {
                    (-2.0, 4.0)
                } else {
                    (-4.0, 2.0)
                };
                let mut row_lb = vec![lower];
                let mut row_ub = vec![upper];
                if degree == 2 {
                    entries.extend([(1, 0, sign), (1, 3, 1.0)]);
                    row_lb.push(5.0);
                    row_ub.push(INF);
                }
                // The second row and w <= 3 imply t >= 2 even though
                // t = 4-u-v alone only implies t >= 0.
                let min_t = if degree == 2 { 2.0 } else { -4.0 };
                let (lb, ub) = if sign > 0.0 {
                    (min_t, 4.0)
                } else {
                    (-4.0, -min_t)
                };
                let model = build_model(
                    vec![-sign, 2.0, 2.0, 2.0],
                    vec![lb, 0.0, 0.0, 0.0],
                    vec![ub, 2.0, 2.0, 3.0],
                    row_lb,
                    row_ub,
                    &entries,
                );
                let mut worker = Presolver::from_model(&model, None).unwrap();
                assert!(worker.process_col(0) == (LoopOutcome::Continue, true));
                assert!(!worker.row_active[0] && !worker.col_active[0]);
                assert_eq!(worker.stats.aggregations, 1);
                let pre = worker.run(Instant::now()).unwrap();
                assert_eq!(pre.status, PresolveStatus::EmptyOptimal);
                let x = pre.postsolve.recover_primal(&[]);
                let (y, z) = pre.postsolve.recover_dual(&pre.reduced_model, &[], &[]);
                assert_eq!(x[0], 4.0 * sign);
                assert_eq!(z[0], 0.0);
                let other_dual = if degree == 2 { 2.0 } else { 0.0 };
                assert_eq!(y[0], (-1.0 - other_dual) * row_sign);
                assert_kkt(&model, &x, &y, &z);
            }
        }
    }
}

#[test]
fn binding_face_with_four_incident_rows_restores_exact_duals() {
    // t = sign*x. The face t+u=4 implies t<=4. Of three other rows,
    // only t+w>=5 proves the lower column bound t>=2 (since w<=3).
    for sign in [-1.0, 1.0] {
        for orientation in [-1.0, 1.0] {
            for cost in [-1.0, 0.0] {
                let (face_lb, face_ub) = if orientation > 0.0 {
                    (-2.0, 4.0)
                } else {
                    (-4.0, 2.0)
                };
                let model = build_model(
                    vec![cost * sign, 2.0, 2.0, 1.0],
                    vec![if sign > 0.0 { 2.0 } else { -4.0 }, 0.0, 0.0, 0.0],
                    vec![if sign > 0.0 { 4.0 } else { -2.0 }, 3.0, 3.0, 3.0],
                    vec![face_lb, 3.0, 5.0, -INF],
                    vec![face_ub, INF, INF, 1.0],
                    &[
                        (0, 0, orientation * sign),
                        (0, 1, orientation),
                        (1, 0, sign),
                        (1, 1, 2.0),
                        (2, 0, sign),
                        (2, 2, 1.0),
                        (3, 0, -sign),
                        (3, 3, 1.0),
                    ],
                );
                let mut lp = Presolver::from_model(&model, None).unwrap();
                assert!(lp.process_col(0) == (LoopOutcome::Continue, true));
                assert!(!lp.row_active[0] && !lp.col_active[0]);
                let result = lp
                    .finalize(PresolveStatus::Reduced, Instant::now())
                    .unwrap();
                let reduced_x = [0.0, 1.0, 0.0];
                let x = result.postsolve.recover_primal(&reduced_x);
                let (y, z) = result.postsolve.recover_dual(
                    &result.reduced_model,
                    &reduced_x,
                    &[0.0, 2.0, 0.0],
                );
                assert_eq!(x, [4.0 * sign, 0.0, 1.0, 0.0]);
                assert_eq!(y, [(cost - 2.0) * orientation, 0.0, 2.0, 0.0]);
                assert_eq!(z[0], 0.0);
                assert_eq!(assert_kkt(&model, &x, &y, &z), (0.0, 0.0));
            }
        }
    }
}

#[test]
fn inexact_product_only_certifies_an_implied_bound_with_sufficient_slack() {
    // With y=3, the real product 0.1*y lies below the rounded 0.3... .
    // The rounded side thus permits a strictly positive x.
    let rounded = 0.1 * 3.0;
    let model = build_model(
        vec![-1.0, 0.0],
        vec![-INF, 3.0],
        vec![0.0, 3.0],
        vec![-INF],
        vec![rounded],
        &[(0, 0, 1.0), (0, 1, 0.1)],
    );
    let lp = Presolver::from_model(&model, None).unwrap();
    let pivot = lp.entries[lp.col_entries[0][0] as usize];
    assert!(!lp.row_implies_bound(pivot, (-INF, rounded), false, 0.0));
    assert!(lp.row_implies_bound(pivot, (-INF, rounded.next_down()), false, 0.0));
}

#[test]
fn late_blocking_row_and_exhausted_scan_budget_leave_column_intact() {
    let mut model = build_model(
        vec![-1.0, 1.0],
        vec![-INF, 0.0],
        vec![INF, 2.0],
        vec![-INF, 0.0, 0.0],
        vec![3.0, INF, 4.0],
        &[
            (0, 0, 1.0),
            (0, 1, 1.0),
            (1, 0, 1.0),
            (1, 1, -1.0),
            (2, 0, 1.0),
            (2, 1, 2.0),
        ],
    );
    let mut lp = Presolver::from_model(&model, None).unwrap();
    assert!(!lp.try_inequality_substitution(0));
    assert!(lp.ops.is_empty());
    model.row_ub[2] = INF;
    let mut lp = Presolver::from_model(&model, None).unwrap();
    lp.substitution_scan_budget = 2;
    assert!(!lp.try_inequality_substitution(0));
    assert_eq!(lp.substitution_scan_budget, 0);
    assert!(lp.ops.is_empty());
    lp.substitution_scan_budget = 24;
    assert!(lp.try_inequality_substitution(0));
}

#[test]
fn a_blocking_bound_or_second_row_prevents_binding_substitution() {
    for (ub, second_ub) in [(1.0, INF), (INF, 3.0)] {
        let model = build_model(
            vec![-1.0, 0.0],
            vec![-INF, 0.0],
            vec![ub, 1.0],
            vec![-INF, -INF],
            vec![4.0, second_ub],
            &[(0, 0, 1.0), (0, 1, 1.0), (1, 0, 1.0)],
        );
        let mut worker = Presolver::from_model(&model, None).unwrap();
        assert!(!worker.try_inequality_substitution(0));
        assert!(worker.ops.is_empty());
    }
}

#[test]
fn binding_substitution_rejects_a_rounded_objective_update() {
    let mut model = build_model(
        vec![-1.0, 0.0],
        vec![-INF, 0.0],
        vec![INF, 1.0],
        vec![-INF],
        vec![1.0],
        &[(0, 0, 1.0), (0, 1, 1.0)],
    );
    model.obj_offset = 1e20;
    let mut worker = Presolver::from_model(&model, None).unwrap();
    assert!(!worker.try_inequality_substitution(0));
    assert_eq!(worker.stats.aggregation_rejected_numerical, 1);
    assert!(worker.ops.is_empty() && worker.row_active[0] && worker.col_active[0]);
}

#[test]
fn a_rounded_activity_cannot_prove_a_forcing_equality() {
    let tiny = 2.0f64.powi(-55);
    let model = build_model(
        vec![0.0, -1e18],
        vec![1.0, -tiny],
        vec![INF; 2],
        vec![-INF],
        vec![1.0],
        &[(0, 0, 1.0), (0, 1, 1.0)],
    );
    let mut worker = Presolver::from_model(&model, None).unwrap();
    worker.process_row(0);
    assert_eq!(worker.stats.forcing_rows, 0);
    assert!(worker.row_active[0]);
}

#[test]
fn positive_forcing_slack_preserves_primal_and_dual_optimum() {
    for (cost, slack) in [(-1e11, 1e-10), (-1e14, 1e-13)] {
        for sign in [1.0, -1.0] {
            let model = build_model(
                vec![cost; 2],
                vec![0.0; 2],
                vec![INF; 2],
                vec![if sign < 0.0 { -slack } else { -INF }],
                vec![if sign > 0.0 { slack } else { INF }],
                &[(0, 0, sign), (0, 1, sign)],
            );
            let mut worker = Presolver::from_model(&model, None).unwrap();
            worker.process_row(0);
            assert_eq!(worker.stats.forcing_rows, 0);

            let pre = presolve(&model);
            assert_eq!(pre.status, PresolveStatus::EmptyOptimal);
            let x = pre.postsolve.recover_primal(&[]);
            let (y, z) = pre.postsolve.recover_dual(&pre.reduced_model, &[], &[]);
            assert_eq!(original_solution_metrics(&model, &x), Some((-10.0, 0.0)));
            assert_eq!(pre.reduced_model.obj_offset, -10.0);
            assert_eq!(y, [cost / sign]);
            assert_eq!(z, [0.0, 0.0]);
            assert_kkt(&model, &x, &y, &z);
        }
    }
}

#[test]
fn test_forcing_and_redundant_rows() {
    // x0 in [1, 3], x1 in [2, 5], negative costs so dual fixing cannot fix to lb
    // Row 0: x0 + x1 <= 10 (max_act = 8 <= 10 => redundant)
    // Row 1: x0 + x1 <= 3  (min_act = 3 => forcing x0=1, x1=2)
    let m = build_model(
        vec![-5.0, -1.0],
        vec![1.0, 2.0],
        vec![3.0, 5.0],
        vec![-INF, -INF],
        vec![10.0, 3.0],
        &[(0, 0, 1.0), (0, 1, 1.0), (1, 0, 1.0), (1, 1, 1.0)],
    );
    let res = presolve(&m);
    assert_eq!(res.status, PresolveStatus::EmptyOptimal);
    assert_eq!(res.stats.forcing_rows, 1);
    assert_eq!(res.stats.redundant_rows, 1);
    let x = res.postsolve.recover_primal(&[]);
    verify_primal(&m, &x, Some(-7.0));
    assert!((x[0] - 1.0).abs() < 1e-12);
    assert!((x[1] - 2.0).abs() < 1e-12);
    solve_and_check(&res, &m);
}

#[test]
fn test_dual_fixing() {
    // min 4*x0 - 3*x1 + 1*x2
    // s.t. x0 + x2 <= 10 (no lb)
    //      x1 - x2 >= 2  (no ub)
    // x0 in [1, 5], x1 in [0, 6], x2 in [0, 4]
    // x0: cost=4 >= 0, a00=+1 in <= row => fix x0 = 1
    // x1: cost=-3 <= 0, a11=+1 in >= row => fix x1 = 6
    // Then row 0: x2 <= 9 (redundant), row 1: -x2 >= -4 => x2 <= 4 (redundant), x2 fixed to 0!
    let m = build_model(
        vec![4.0, -3.0, 1.0],
        vec![1.0, 0.0, 0.0],
        vec![5.0, 6.0, 4.0],
        vec![-INF, 2.0],
        vec![10.0, INF],
        &[(0, 0, 1.0), (0, 2, 1.0), (1, 1, 1.0), (1, 2, -1.0)],
    );
    let res = presolve(&m);
    assert_eq!(res.status, PresolveStatus::EmptyOptimal);
    assert!(res.stats.dual_fixed_cols >= 2);
    let x = res.postsolve.recover_primal(&[]);
    verify_primal(&m, &x, Some(4.0 * 1.0 - 3.0 * 6.0));
    assert!((x[0] - 1.0).abs() < 1e-12);
    assert!((x[1] - 6.0).abs() < 1e-12);
    assert!((x[2] - 0.0).abs() < 1e-12);
    solve_and_check(&res, &m);
}

#[test]
fn test_implied_free_singleton_col() {
    // min 2*x0 + 5*x1 + 3*x2
    // s.t. x0 + 2*x1 + x2 = 10   (x0 is free singleton in eq row!)
    //      x1 + x2 >= 3
    // x0 free, x1 in [0, 4], x2 in [0, 4]
    // Substituting x0 = 10 - 2*x1 - x2 into obj:
    //   obj = 20 + (5 - 4)*x1 + (3 - 2)*x2 = 20 + x1 + x2
    // Optimal on reduced: x1 + x2 = 3 => obj = 23.
    let m = build_model(
        vec![2.0, 5.0, 3.0],
        vec![-INF, 0.0, 0.0],
        vec![INF, 4.0, 4.0],
        vec![10.0, 3.0],
        vec![10.0, INF],
        &[
            (0, 0, 1.0),
            (0, 1, 2.0),
            (0, 2, 1.0),
            (1, 1, 1.0),
            (1, 2, 1.0),
        ],
    );
    let res = presolve(&m);
    // After substituting x0, x1 and x2 are parallel cols with cost=1, a=1 in row 1!
    // So x1 and x2 merge into one col z in [0, 8] with z >= 3 => z = 3!
    assert_eq!(res.status, PresolveStatus::EmptyOptimal);
    let x = res.postsolve.recover_primal(&[]);
    verify_primal(&m, &x, Some(23.0));
    solve_and_check(&res, &m);
}

#[test]
fn test_doubleton_equality() {
    // min 3*x0 + 2*x1 + 4*x2
    // s.t. 2*x0 + x1 = 10          (doubleton eq!)
    //      x0 + x2 >= 4
    //      x1 + 2*x2 >= 5
    //      x0 + 3*x2 <= 15
    // x0 in [0, 6], x1 in [0, 8], x2 in [0, 10]
    // Eliminating x0 = 5 - 0.5*x1 (bounds x0 in [0,6] => x1 in [-2, 10], intersected with [0,8] => [0,8])
    let m = build_model(
        vec![3.0, 2.0, 4.0],
        vec![0.0, 0.0, 0.0],
        vec![6.0, 8.0, 10.0],
        vec![10.0, 4.0, 5.0, -INF],
        vec![10.0, INF, INF, 15.0],
        &[
            (0, 0, 2.0),
            (0, 1, 1.0),
            (1, 0, 1.0),
            (1, 2, 1.0),
            (2, 1, 1.0),
            (2, 2, 2.0),
            (3, 0, 1.0),
            (3, 2, 3.0),
        ],
    );
    let res = presolve(&m);
    assert_eq!(res.status, PresolveStatus::Reduced);
    assert_eq!(res.stats.doubleton_eqs, 1);
    assert_eq!(res.reduced_model.num_col, 2);

    // Pick a feasible point for reduced model: e.g. x1=2, x2=2 => x0=4
    // Check reduced_model col order (orig cols 1 and 2, or 0 and 2)
    // Plugging in the known optimal solution: x0=4, x1=2, x2=1.5? Wait:
    // row1: x0+x2 >= 4; row2: x1+2*x2 >= 5; row3: x0+3*x2 <= 15.
    // At x1=5, x0=2.5, x2=1.5: row1=4, row2=8, row3=7 -> feasible!
    let mut red_x = vec![0.0; res.reduced_model.num_col];
    for (idx, &orig) in res.postsolve.red_to_orig_col.iter().enumerate() {
        red_x[idx] = match orig {
            0 => 2.5,
            1 => 5.0,
            2 => 1.5,
            _ => unreachable!(),
        };
    }
    let x = res.postsolve.recover_primal(&red_x);
    verify_primal(&m, &x, Some(3.0 * 2.5 + 2.0 * 5.0 + 4.0 * 1.5));
    assert!((x[0] - 2.5).abs() < 1e-12);
    assert!((x[1] - 5.0).abs() < 1e-12);
    assert!((x[2] - 1.5).abs() < 1e-12);
    solve_and_check(&res, &m);
}

#[test]
fn test_parallel_rows() {
    // Row 0: x0 + 2*x1 in [2, 10]
    // Row 1: -2*x0 - 4*x1 in [-16, -6]  => x0 + 2*x1 in [3, 8]
    // Row 2: x0 - x1 in [-1, 4]
    let m = build_model(
        vec![1.0, 3.0],
        vec![0.0, 0.0],
        vec![10.0, 10.0],
        vec![2.0, -16.0, -1.0],
        vec![10.0, -6.0, 4.0],
        &[
            (0, 0, 1.0),
            (0, 1, 2.0),
            (1, 0, -2.0),
            (1, 1, -4.0),
            (2, 0, 1.0),
            (2, 1, -1.0),
        ],
    );
    let res = presolve(&m);
    assert_eq!(res.status, PresolveStatus::Reduced);
    assert_eq!(res.stats.parallel_rows, 1);
    assert_eq!(res.reduced_model.num_row, 2);
    // Check merged row bounds [3, 8]
    let has_merged = (0..res.reduced_model.num_row).any(|r| {
        (res.reduced_model.row_lb[r] - 3.0).abs() < 1e-12
            && (res.reduced_model.row_ub[r] - 8.0).abs() < 1e-12
    });
    assert!(has_merged);
    solve_and_check(&res, &m);
}

#[test]
fn test_parallel_cols_positive_and_negative_alpha() {
    // col 0: a = [1, 2], cost = 2, bounds [1, 4]
    // col 1: a = [2, 4] (alpha=+2), cost = 4, bounds [0, 5]
    // col 2: a = [-1, -2] (alpha=-1), cost = -2, bounds [0, 3]
    // col 3: a = [3, -1], cost = 1, bounds [0, 10]
    // row 0: in [5, 20], row 1: in [2, 30]
    let m = build_model(
        vec![2.0, 4.0, -2.0, 1.0],
        vec![1.0, 0.0, 0.0, 0.0],
        vec![4.0, 5.0, 3.0, 10.0],
        vec![5.0, 2.0],
        vec![20.0, 30.0],
        &[
            (0, 0, 1.0),
            (1, 0, 2.0),
            (0, 1, 2.0),
            (1, 1, 4.0),
            (0, 2, -1.0),
            (1, 2, -2.0),
            (0, 3, 3.0),
            (1, 3, -1.0),
        ],
    );
    let res = presolve(&m);
    assert_eq!(res.status, PresolveStatus::Reduced);
    assert_eq!(res.stats.parallel_cols, 2);
    assert_eq!(res.reduced_model.num_col, 2);
    // Combined variable z = x0 + 2*x1 - x2 has bounds [1 + 0 - 3, 4 + 10 - 0] = [-2, 14].
    // Test recovery at z = 6.0, x3 = 1.0:
    // row0 = 6 + 3 = 9 in [5, 20], row1 = 12 - 1 = 11 in [2, 30].
    // Objective = 2*z + 1*x3 = 13.0.
    let mut red_x = vec![0.0; 2];
    for (idx, &orig) in res.postsolve.red_to_orig_col.iter().enumerate() {
        red_x[idx] = if orig == 3 { 1.0 } else { 6.0 };
    }
    let x = res.postsolve.recover_primal(&red_x);
    verify_primal(&m, &x, Some(13.0));
    assert!((x[0] + 2.0 * x[1] - x[2] - 6.0).abs() < 1e-12);
    solve_and_check(&res, &m);
}

#[test]
fn normalized_signatures_find_late_duplicates_on_identical_support() {
    const N: usize = 40;
    for axis in [ParallelAxis::Row, ParallelAxis::Column] {
        let mut entries = Vec::new();
        for i in 0..2 * N {
            let scale = if i < N { 1.0 } else { -3.0 };
            for (j, a) in [(0, scale), (1, scale * (1 + i % N) as f64)] {
                entries.push(if axis == ParallelAxis::Row {
                    (i, j, a)
                } else {
                    (j, i, a)
                });
            }
        }
        let (m, n) = if axis == ParallelAxis::Row {
            (2 * N, 2)
        } else {
            (2, 2 * N)
        };
        let lp = build_model(
            vec![0.0; n],
            vec![-1.0; n],
            vec![1.0; n],
            vec![-60.0; m],
            vec![60.0; m],
            &entries,
        );
        let mut worker = Presolver::from_model(&lp, None).unwrap();
        // Deleting a non-final entry uses swap_remove and can scramble order.
        match axis {
            ParallelAxis::Row => worker.row_entries[N].reverse(),
            ParallelAxis::Column => worker.col_entries[N].reverse(),
        }
        // Restore the adjacency positions of the two permuted entries.
        for (pos, e) in axis.support(&worker, N).to_vec().into_iter().enumerate() {
            match axis {
                ParallelAxis::Row => worker.entries[e as usize].row_pos = pos as u32,
                ParallelAxis::Column => worker.entries[e as usize].col_pos = pos as u32,
            }
        }
        assert!(worker.run_parallel(axis) == (LoopOutcome::Continue, true));
        assert_eq!(worker.stats.parallel_rows + worker.stats.parallel_cols, N);
        let result = worker
            .finalize(PresolveStatus::Reduced, Instant::now())
            .unwrap();
        let red = &result.reduced_model;
        let x = vec![0.0; red.num_col];
        let (y, z) = result
            .postsolve
            .recover_dual(red, &x, &vec![0.0; red.num_row]);
        assert_kkt(&lp, &result.postsolve.recover_primal(&x), &y, &z);
    }
}

#[test]
fn unrepresentable_first_box_still_allows_later_parallel_columns_to_merge() {
    let big = 2.0f64.powi(55);
    for cost in [-2.0, 2.0] {
        let model = build_model(
            vec![cost, cost, -cost],
            vec![0.0, 0.0, -1.0],
            vec![big, 1.0, 0.0],
            vec![-INF; 2],
            vec![INF; 2],
            &[
                (0, 0, 1.0),
                (1, 0, -2.0),
                (0, 1, 1.0),
                (1, 1, -2.0),
                (0, 2, -1.0),
                (1, 2, 2.0),
            ],
        );
        let mut lp = Presolver::from_model(&model, None).unwrap();
        assert!(lp.run_parallel(ParallelAxis::Column).1);
        assert_eq!(lp.stats.parallel_cols, 1);
        assert_eq!([lp.col_bounds[0].ub, lp.col_bounds[1].ub], [big, 2.0]);
        let result = lp
            .finalize(PresolveStatus::Reduced, Instant::now())
            .unwrap();
        let reduced = if cost < 0.0 { [big, 2.0] } else { [0.0, 0.0] };
        let x = result.postsolve.recover_primal(&reduced);
        let (y, z) = result
            .postsolve
            .recover_dual(&result.reduced_model, &reduced, &[0.0; 2]);
        assert_eq!(z, model.col_cost);
        assert_eq!(x[1] - x[2], reduced[1]);
        assert_eq!(assert_kkt(&model, &x, &y, &z), (0.0, 0.0));
    }
}

#[test]
fn weaker_nonrepresentable_side_does_not_hide_a_tighter_exact_side() {
    for sign in [-1.0, 1.0] {
        let (lb, ub) = if sign > 0.0 { (1.0, 9.0) } else { (-9.0, -1.0) };
        let model = build_model(
            vec![-3.0, -3.0],
            vec![-INF; 2],
            vec![INF; 2],
            vec![1.0, lb],
            vec![6.0, ub],
            &[
                (0, 0, 1.0),
                (0, 1, 1.0),
                (1, 0, 3.0 * sign),
                (1, 1, 3.0 * sign),
            ],
        );
        let mut lp = Presolver::from_model(&model, None).unwrap();
        assert!(lp.run_parallel(ParallelAxis::Row).1);
        assert_eq!((lp.row_bounds[0].lb, lp.row_bounds[0].ub), (1.0, 3.0));
        let result = lp
            .finalize(PresolveStatus::Reduced, Instant::now())
            .unwrap();
        let x = result.postsolve.recover_primal(&[2.0, 1.0]);
        let (y, z) = result
            .postsolve
            .recover_dual(&result.reduced_model, &x, &[-3.0]);
        assert_eq!(y, [0.0, -sign]);
        assert_eq!(assert_kkt(&model, &x, &y, &z), (0.0, 0.0));
    }
}

#[test]
fn signed_nonparallel_row_dominance_uses_both_box_extrema() {
    // -2*(2x+y) + y is in [-8,1] when 0<=2x+y<=4 and 0<=y<=1.
    // The upper endpoint 1 is attainable at x=-1/2,y=1.
    for (ub, dominated) in [(1.0, true), (1.0f64.next_down(), false)] {
        let model = build_model(
            vec![2.0, 1.0],
            vec![-INF, 0.0],
            vec![INF, 1.0],
            vec![0.0, -8.0],
            vec![4.0, ub],
            &[(0, 0, 2.0), (0, 1, 1.0), (1, 0, -4.0), (1, 1, -1.0)],
        );
        let mut lp = Presolver::from_model(&model, None).unwrap();
        assert_eq!(lp.run_parallel(ParallelAxis::Row).1, dominated);
        assert_eq!(lp.stats.redundant_rows, usize::from(dominated));
        if dominated {
            let result = lp
                .finalize(PresolveStatus::Reduced, Instant::now())
                .unwrap();
            let x = result.postsolve.recover_primal(&[-0.5, 1.0]);
            let (y, z) = result
                .postsolve
                .recover_dual(&result.reduced_model, &x, &[1.0]);
            assert_eq!(y, [1.0, 0.0]);
            assert_eq!(assert_kkt(&model, &x, &y, &z), (0.0, 0.0));
        }
    }
}

#[test]
fn max_parallel_columns_and_negative_ranged_row_restore_both_sides() {
    let mps = b"NAME PARMAX
OBJSENSE
 MAX
ROWS
 N OBJ
 L WIDE
 L TIGHT
COLUMNS
 X OBJ 3 WIDE 1
 X TIGHT -2
 Q OBJ -6 WIDE -2
 Q TIGHT 4
RHS
 RHS WIDE 10 TIGHT -4
RANGES
 RNG WIDE 9 TIGHT 8
BOUNDS
 FR BND X
 UP BND Q 4
ENDATA
";
    let (mut lp, sense) = LpModel::from_mps_reader_with_sense(std::io::Cursor::new(mps)).unwrap();
    assert_eq!(sense, -1.0);
    for (obj, expected_y) in [(18.0, -1.5), (-6.0, 1.5)] {
        let mut worker = Presolver::from_model(&lp, None).unwrap();
        assert!(worker.run_parallel(ParallelAxis::Row).1);
        assert!(worker.run_parallel(ParallelAxis::Column).1);
        let result = worker.run(Instant::now()).unwrap();
        solve_and_check(&result, &lp);
        assert_eq!(result.status, PresolveStatus::EmptyOptimal);
        let x = result.postsolve.recover_primal(&[]);
        let (y, _) = result
            .postsolve
            .recover_dual(&result.reduced_model, &[], &[]);
        assert_eq!(sense * original_solution_metrics(&lp, &x).unwrap().0, obj);
        assert_eq!(y[0], 0.0);
        assert_eq!(sense * y[1], expected_y);
        for c in &mut lp.col_cost {
            *c = -*c;
        }
    }
}

#[test]
fn parallel_row_bound_ownership_survives_sub_tolerance_gaps() {
    let lo = 1e9;
    let tight = lo + 0.0001;
    let lp = build_model(
        vec![1.0, 1.0],
        vec![-INF; 2],
        vec![INF; 2],
        vec![lo, -INF],
        vec![INF, -2.0 * tight],
        &[(0, 0, 1.0), (0, 1, 1.0), (1, 0, -2.0), (1, 1, -2.0)],
    );
    let mut worker = Presolver::from_model(&lp, None).unwrap();
    assert!(worker.run_parallel(ParallelAxis::Row).1);
    let result = worker
        .finalize(PresolveStatus::Reduced, Instant::now())
        .unwrap();
    let x = [tight, 0.0];
    let (y, z) = result
        .postsolve
        .recover_dual(&result.reduced_model, &x, &[1.0]);
    assert_eq!(y, [0.0, -0.5]);
    assert_kkt(&lp, &x, &y, &z);
    let mut separated = lp;
    separated.row_ub[0] = lo;
    separated.row_ub[1] = -2.0 * lo.next_up();
    let mut worker = Presolver::from_model(&separated, None).unwrap();
    assert!(worker.run_parallel(ParallelAxis::Row).0 == LoopOutcome::Infeasible);
}

#[test]
fn rounded_coefficients_costs_and_unrepresentable_bounds_are_rejected() {
    let rounded = 3.0 * 0.1;
    assert!(!exact_product(3.0, 0.1, rounded));
    for axis in [ParallelAxis::Row, ParallelAxis::Column] {
        let lp = build_model(
            vec![0.0; 2],
            vec![-INF; 2],
            vec![INF; 2],
            vec![-INF; 2],
            vec![3.0; 2],
            &[(0, 0, 1.0), (0, 1, 0.1), (1, 0, 3.0), (1, 1, rounded)],
        );
        let mut worker = Presolver::from_model(&lp, None).unwrap();
        assert!(!worker.run_parallel(axis).1);
    }
    let mut lp = build_model(
        vec![0.1, rounded],
        vec![0.0; 2],
        vec![1.0; 2],
        vec![0.0; 2],
        vec![1.0; 2],
        &[(0, 0, 1.0), (1, 0, 1.0), (0, 1, 3.0), (1, 1, 3.0)],
    );
    let mut worker = Presolver::from_model(&lp, None).unwrap();
    assert!(!worker.run_parallel(ParallelAxis::Column).1);
    lp.col_cost.fill(0.0);
    lp.col_ub = vec![2.0f64.powi(55), 1.0];
    let mut worker = Presolver::from_model(&lp, None).unwrap();
    assert!(!worker.run_parallel(ParallelAxis::Column).1);
    lp.col_ub = vec![0.4 * INF, 0.1 * INF];
    let mut worker = Presolver::from_model(&lp, None).unwrap();
    assert!(!worker.run_parallel(ParallelAxis::Column).1);
    lp.a_value = vec![1.0, 3.0, 1.0, 3.0];
    let mut worker = Presolver::from_model(&lp, None).unwrap();
    assert!(!worker.run_parallel(ParallelAxis::Row).1);
    assert!(worker.ops.is_empty());
}

#[test]
fn nonsingleton_dual_witness_fixes_both_bounds_with_exact_postsolve() {
    // s>=0 has cost -2 and column (-2,1), hence -2*y0+y1 <= -2.
    // The second row gives y1>=0, so y0>=1 even on the ranged first row.
    let lp = build_model(
        vec![-2.0, 3.0, -3.0],
        vec![0.0, 2.0, 0.0],
        vec![INF, 8.0, 7.0],
        vec![3.0, 0.0],
        vec![8.0, INF],
        &[(0, 0, -2.0), (1, 0, 1.0), (0, 1, -1.0), (0, 2, 1.0)],
    );
    let mut worker = Presolver::from_model(&lp, None).unwrap();
    assert!(worker.run_dual_fixing() == (LoopOutcome::Continue, true));
    assert_eq!(worker.col_active, [true, false, false]);
    assert_eq!(worker.stats.dual_fixed_cols, 2);
    let result = worker
        .finalize(PresolveStatus::Reduced, Instant::now())
        .unwrap();
    let x = result.postsolve.recover_primal(&[1.0]);
    assert_eq!(x, [1.0, 2.0, 7.0]);
    let (y, z) = result
        .postsolve
        .recover_dual(&result.reduced_model, &[1.0], &[1.0, 0.0]);
    assert_eq!(z, [0.0, 4.0, -4.0]);
    assert_kkt(&lp, &x, &y, &z);
    let full = presolve(&lp);
    assert!(full.stats.dual_fixed_cols >= 2);
    solve_and_check(&full, &lp);
}

#[test]
fn strongest_dual_witness_remains_after_dominated_witnesses_are_fixed() {
    let lp = build_model(
        vec![4.0, 3.0, 2.0],
        vec![0.0; 3],
        vec![INF; 3],
        vec![1.0],
        vec![3.0],
        &[(0, 0, 1.0), (0, 1, 1.0), (0, 2, 1.0)],
    );
    let mut worker = Presolver::from_model(&lp, None).unwrap();
    assert!(worker.run_dual_fixing().1);
    assert_eq!(worker.col_active, [false, false, true]);
    let result = worker
        .finalize(PresolveStatus::Reduced, Instant::now())
        .unwrap();
    solve_and_check(&result, &lp);
}

#[test]
fn split_parallel_columns_restore_nonzero_reduced_costs_at_each_endpoint() {
    for (cost, endpoint) in [(2.0, -5.0), (-3.0, 21.0)] {
        let lp = build_model(
            vec![cost, 3.0 * cost, -2.0 * cost],
            vec![-2.0, 1.0, -1.0],
            vec![4.0, 5.0, 3.0],
            vec![-100.0],
            vec![100.0],
            &[(0, 0, 1.0), (0, 1, 3.0), (0, 2, -2.0)],
        );
        let mut worker = Presolver::from_model(&lp, None).unwrap();
        assert!(worker.run_parallel(ParallelAxis::Column).1);
        assert_eq!(worker.stats.parallel_cols, 2);
        let result = worker
            .finalize(PresolveStatus::Reduced, Instant::now())
            .unwrap();
        let x = result.postsolve.recover_primal(&[endpoint]);
        let (y, z) = result
            .postsolve
            .recover_dual(&result.reduced_model, &[endpoint], &[0.0]);
        assert_eq!(z, lp.col_cost);
        assert_kkt(&lp, &x, &y, &z);
    }
}

#[test]
#[ignore = "large deterministic presolve scaling fixture"]
fn million_parallel_ranged_rows_postsolve() {
    const N: usize = 1_000_000;
    let lp = LpModel {
        name: "million-parallel-rows".into(),
        num_row: N,
        num_col: 2,
        obj_offset: 0.0,
        col_cost: vec![1.0, 1.0],
        col_lb: vec![-INF; 2],
        col_ub: vec![INF; 2],
        col_is_int: vec![false; 2],
        row_lb: (0..N).map(|r| if r + 1 == N { 3.0 } else { 1.0 }).collect(),
        row_ub: vec![6.0; N],
        a_start: vec![0, N, 2 * N],
        a_index: (0..N).chain(0..N).collect(),
        a_value: vec![1.0; 2 * N],
    };
    let result = presolve(&lp);
    assert_eq!(result.status, PresolveStatus::EmptyOptimal);
    assert_eq!(result.stats.parallel_rows, N - 1);
    assert_eq!(result.stats.parallel_cols, 1);
    let x = result.postsolve.recover_primal(&[]);
    let (y, z) = result
        .postsolve
        .recover_dual(&result.reduced_model, &[], &[]);
    assert_eq!(y[N - 1], 1.0);
    assert_kkt(&lp, &x, &y, &z);
}

#[test]
fn dual_fixing_never_uses_a_boxed_or_circular_witness() {
    let mut lp = build_model(
        vec![1.0, 1.0, 0.0],
        vec![0.0; 3],
        vec![INF, INF, 2.0],
        vec![1.0],
        vec![2.0],
        &[(0, 0, 1.0), (0, 1, 1.0), (0, 2, 1.0)],
    );
    let mut worker = Presolver::from_model(&lp, None).unwrap();
    assert!(!worker.run_dual_fixing().1);
    // Once both cheap columns are boxed they impose no global cap on y.
    lp.col_ub = vec![1.0, 1.0, 10.0];
    lp.col_cost[2] = 100.0;
    lp.row_lb[0] = 3.0;
    lp.row_ub[0] = 4.0;
    let mut worker = Presolver::from_model(&lp, None).unwrap();
    assert!(!worker.run_dual_fixing().1);
    solve_and_check(&presolve(&lp), &lp);
}

#[test]
fn affine_inverse_does_not_amplify_a_reduced_bound_excursion() {
    // On the binding face x = 768*u + 512*v the objective is zero.
    // A certified point with u slightly negative used to lift to x < -6e-7.
    let model = build_model(
        vec![1.0, -768.0, -512.0],
        vec![0.0; 3],
        vec![INF, 1.0, 1.0],
        vec![0.0],
        vec![INF],
        &[(0, 0, 1.0), (0, 1, -768.0), (0, 2, -512.0)],
    );
    let mut worker = Presolver::from_model(&model, None).unwrap();
    assert!(worker.try_inequality_substitution(0));
    let pre = worker
        .finalize(PresolveStatus::Reduced, Instant::now())
        .unwrap();
    let reduced_x = [-8.6e-10, 0.0];
    let tol = crate::ipm_api::Tolerances {
        primal_tol: 1e-8,
        dual_tol: 1e-8,
        gap_tol: 1e-8,
    };
    crate::ipm_form::verify_primal_dual(&pre.reduced_model, &reduced_x, &[], &[0.0; 2], 0.0, &tol)
        .unwrap();
    assert_eq!(pre.postsolve.recover_primal(&reduced_x), [0.0; 3]);
    verify_lift(&model, &pre, &reduced_x, &[], 0.0);
}

#[test]
fn missing_row_side_price_is_corrected_only_with_small_column_impact() {
    let model = build_model(
        vec![0.0; 2],
        vec![0.0; 2],
        vec![1.0; 2],
        vec![-INF, 0.0, -INF, -INF],
        vec![0.0, INF, 0.0, 0.0],
        &[(0, 0, 1.0), (1, 0, 1.0), (2, 1, 1e8), (3, 1, 1.0)],
    );
    let prices = [1e-13, -1e-13, 1e-13, -2.0];
    assert_eq!(
        &*supported_row_prices(&model, &prices),
        &[0.0, 0.0, 1e-13, -2.0]
    );
}

#[test]
fn fixed_singleton_chain_leaves_roundoff_on_the_active_original_bound() {
    /// Weak links processed first can require prices growing like 3^n
    /// even though the unit links certify the very same fixed variables.
    const N: usize = 64;
    let mut entries = vec![(0, 0, 1.0)];
    for c in 1..N {
        for (r, gain) in [(2 * c - 1, 3.0), (2 * c, 1.0)] {
            entries.extend([(r, c, 1.0), (r, c - 1, -gain)]);
        }
    }
    for sign in [1.0, -1.0] {
        let signed = entries
            .iter()
            .map(|&(r, c, a)| (r, c, sign * a))
            .collect::<Vec<_>>();
        let model = build_model(
            vec![-sign; N],
            vec![0.0_f64.min(sign); N],
            vec![0.0_f64.max(sign); N],
            vec![-INF; 2 * N - 1],
            vec![0.0; 2 * N - 1],
            &signed,
        );
        let pre = presolve(&model);
        assert_eq!(pre.status, PresolveStatus::EmptyOptimal);
        verify_lift(&model, &pre, &[], &[], 0.0);
    }
}

#[test]
fn test_implied_bounds_tightening() {
    // x0 in [0, 100], x1 in [0, 2], x2 in [0, 3]
    // Row 0: x0 + x1 + x2 <= 5 => implies x0 <= 5
    // Row 1: x0 - x1 >= 4      => implies x0 >= 4, and with x0 <= 5 implies x1 <= 1
    // Negative cost on x1 prevents dual fixing of x1; positive cost on x2 dual-fixes x2 = 0.
    let m = build_model(
        vec![-1.0, -2.0, 3.0],
        vec![0.0, 0.0, 0.0],
        vec![100.0, 2.0, 3.0],
        vec![-INF, 4.0],
        vec![5.0, INF],
        &[
            (0, 0, 1.0),
            (0, 1, 1.0),
            (0, 2, 1.0),
            (1, 0, 1.0),
            (1, 1, -1.0),
        ],
    );
    let mut worker = Presolver::from_model(&m, None).unwrap();
    worker.process_row(0);
    worker.process_row(1);
    assert!(worker.col_bounds[0].lb >= 4.0 - 1e-6);
    assert!(worker.col_bounds[0].ub <= 5.0 + 1e-6);
    assert!(worker.col_bounds[1].ub <= 1.0 + 1e-6);

    let res = presolve(&m);
    assert_eq!(res.status, PresolveStatus::EmptyOptimal);
    assert_eq!(res.postsolve.recover_primal(&[]), [4.5, 0.5, 0.0]);
    assert_eq!(res.reduced_model.obj_offset, -5.5);
    solve_and_check(&res, &m);
}

#[test]
fn dense_matrix_presolve_completes_rapidly() {
    // Synthetic 500 x 5000 dense equality matrix (~1,000,000 nonzeros, avg 2,000 nnz/row,
    // 200 nnz/col), mirroring square47's dense structure that previously triggered
    // multi-second blowups in aggregator, dependent_eq, parallel, and queue rescans.
    let num_row = 500usize;
    let num_col = 5000usize;
    let col_deg = 200usize;
    let nnz = num_col * col_deg;

    let mut a_start = Vec::with_capacity(num_col + 1);
    let mut a_index = Vec::with_capacity(nnz);
    let mut a_value = Vec::with_capacity(nnz);
    a_start.push(0);
    for c in 0..num_col {
        let base = (c * 37) % num_row;
        let mut rows: Vec<usize> = (0..col_deg).map(|k| (base + k * 2) % num_row).collect();
        rows.sort_unstable();
        rows.dedup();
        for (i, &r) in rows.iter().enumerate() {
            a_index.push(r);
            a_value.push(if (c + i) % 5 == 0 { 2.0 } else { 1.0 });
        }
        a_start.push(a_index.len());
    }
    let model = LpModel {
        name: "dense_500x5000".to_string(),
        num_row,
        num_col,
        obj_offset: 0.0,
        col_cost: (0..num_col).map(|c| 1.0 + (c % 17) as f64).collect(),
        col_lb: vec![0.0; num_col],
        col_ub: vec![1.0; num_col],
        col_is_int: vec![false; num_col],
        row_lb: vec![50.0; num_row],
        row_ub: vec![50.0; num_row],
        a_start,
        a_index,
        a_value,
    };

    let t0 = Instant::now();
    let res = presolve(&model);
    let elapsed = t0.elapsed().as_secs_f64();
    assert_eq!(res.status, PresolveStatus::Reduced);
    assert_eq!(res.stats.red_rows, num_row);
    assert_eq!(res.stats.red_cols, num_col);
    assert!(
        elapsed < 2.0,
        "dense 500x5000 presolve took {elapsed:.3}s (expected < 2.0s)"
    );
}

#[test]
fn parallel_col_dominance_fixes_dominated_column_with_exact_kkt() {
    // Column 0 (unbounded above, cost 1) and Column 1 (bounded [0, 5], cost 5)
    // have proportional matrix columns `A_1 = 2 * A_0` (`c_1 = 5 >= 2 * c_0 = 2`).
    // Parallel-column dominance fixes x_1 = 0 while preserving exact primal & dual KKT.
    let m = build_model(
        vec![1.0, 5.0, 2.0, 3.0],
        vec![0.0, 0.0, 0.0, 0.0],
        vec![INF, 5.0, INF, INF],
        vec![4.0, 3.0],
        vec![INF, 10.0],
        &[
            (0, 0, 1.0),
            (1, 0, 1.0),
            (0, 1, 2.0),
            (1, 1, 2.0),
            (0, 2, 1.0),
            (1, 2, -1.0),
            (0, 3, -1.0),
            (1, 3, 2.0),
        ],
    );
    let res = presolve(&m);
    assert!(
        res.stats.red_cols < m.num_col,
        "expected dominated parallel column to be fixed: {:?}",
        res.stats
    );
    solve_and_check(&res, &m);
}

#[test]
fn singleton_doubleton_inequality_survives_exhausted_scan_budget() {
    // Even if `substitution_scan_budget == 0` (exhausted by earlier wide rows,
    // mirroring neos-873061), an O(1) column singleton in a doubleton inequality
    // row with a multi-row partner must still substitute cleanly with exact KKT.
    let m = build_model(
        vec![0.0, 0.0, 5.0],
        vec![0.0, 0.0, 0.0],
        vec![1.0, 1.0, 1.0],
        vec![0.5, 0.25, -INF],
        vec![INF, INF, 0.0],
        &[
            (0, 0, 1.0),
            (0, 1, 1.0),
            (1, 0, 1.0),
            (1, 1, -1.0),
            (2, 0, 1.0),
            (2, 2, -1.0),
        ],
    );
    let mut worker = Presolver::from_model(&m, None).unwrap();
    worker.substitution_scan_budget = 0;
    assert!(
        worker.try_inequality_substitution(2),
        "O(1) singleton-doubleton substitution must not be starved by scan budget"
    );
    let res = presolve(&m);
    assert!(res.stats.red_rows < m.num_row);
    solve_and_check(&res, &m);
}

#[test]
fn singleton_doubleton_equality_eliminates_in_local_queue() {
    // Column 2 is a column singleton in doubleton equality `x_0 + x_2 = 1`
    // whose own bounds [0.2, 0.8] are NOT implied by x_0 in [0, 2]; Rule 6a
    // still eliminates it in O(1) by transferring bounds onto x_0.
    let m = build_model(
        vec![1.0, 2.0, 4.0],
        vec![0.0, 0.0, 0.2],
        vec![2.0, 2.0, 0.8],
        vec![1.0, 0.5, 1.0],
        vec![INF, INF, 1.0],
        &[
            (0, 0, 1.0),
            (0, 1, 1.0),
            (1, 0, 2.0),
            (1, 1, -1.0),
            (2, 0, 1.0),
            (2, 2, 1.0),
        ],
    );
    let res = presolve(&m);
    assert!(res.stats.red_rows <= 2 && res.stats.red_cols <= 2);
    solve_and_check(&res, &m);
}
