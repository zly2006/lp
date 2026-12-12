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

use std::path::PathBuf;
use zlp::dual_row::INF;
use zlp::incremental::{IncLpStatus, IncrementalDualSimplex};
use zlp::mps::LpModel;
use zlp::presolve::{PresolveStatus, presolve};
use zlp::simplex::{DualSimplexOptions, LpStatus, solve_lp};

fn single_column(cost: f64, row_lower: f64, row_upper: f64) -> LpModel {
    LpModel {
        name: "single-column".to_owned(),
        num_row: 1,
        num_col: 1,
        obj_offset: 0.0,
        col_cost: vec![cost],
        col_lb: vec![0.0],
        col_ub: vec![INF],
        col_is_int: vec![false],
        row_lb: vec![row_lower],
        row_ub: vec![row_upper],
        a_start: vec![0, 1],
        a_index: vec![0],
        a_value: vec![1.0],
    }
}

#[test]
fn restores_real_bounds_after_dual_phase_one() {
    let lp = single_column(-1.0, 1.0, 2.0);
    let result = solve_lp(&lp, &DualSimplexOptions::default());
    assert_eq!(result.status, LpStatus::Optimal);
    assert!((result.objective + 2.0).abs() < 1e-10);
    assert!(result.primal_residual < 1e-10);
}

#[test]
fn distinguishes_primal_infeasibility_from_an_improving_ray() {
    let feasible = single_column(-1.0, 1.0, INF);
    let infeasible = single_column(-1.0, -INF, -1.0);
    let opts = DualSimplexOptions::default();

    assert_eq!(solve_lp(&feasible, &opts).status, LpStatus::Unbounded);
    assert_eq!(solve_lp(&infeasible, &opts).status, LpStatus::Infeasible);
}

#[test]
fn retries_a_small_pivot_before_declaring_infeasibility() {
    let mut lp = single_column(1.0, 1.0, 1.0);
    lp.a_value[0] = 1e-9;
    let opts = DualSimplexOptions {
        enable_scaling: false,
        ..DualSimplexOptions::default()
    };
    let result = solve_lp(&lp, &opts);
    assert_eq!(result.status, LpStatus::Optimal);
    assert!((result.objective - 1e9).abs() < 1e-6);
}

#[test]
#[ignore = "requires ZLP_NETLIB_DIR and the external Netlib MPS fixtures"]
fn hard_netlib_phase_transition() {
    let dataset = PathBuf::from(std::env::var_os("ZLP_NETLIB_DIR").expect("set ZLP_NETLIB_DIR"));
    for (name, reference) in [
        ("greenbea", -72_555_248.130_f64),
        ("pilot87", 301.710_347_33),
    ] {
        let model = LpModel::from_mps_file(dataset.join(format!("{name}.mps"))).unwrap();
        let reduced = presolve(&model);
        assert!(matches!(reduced.status, PresolveStatus::Reduced));
        let result = solve_lp(&reduced.reduced_model, &DualSimplexOptions::default());
        assert_eq!(result.status, LpStatus::Optimal, "{name}: {result:?}");
        let x = reduced.postsolve.recover_primal(&result.col_value);
        let obj = model
            .col_cost
            .iter()
            .zip(x)
            .fold(model.obj_offset, |sum, (cost, value)| sum + cost * value);
        let relative_error = (obj - reference).abs() / reference.abs().max(1.0);
        assert!(
            relative_error <= 1e-7,
            "{name}: objective {obj}, relative error {relative_error}"
        );
    }
}

#[test]
#[ignore = "requires ZLP_NETLIB_DIR and the external Netlib MPS fixtures"]
fn incremental_hard_netlib_phase_transition() {
    use std::time::{Duration, Instant};

    let dataset = PathBuf::from(std::env::var_os("ZLP_NETLIB_DIR").expect("set ZLP_NETLIB_DIR"));
    for (name, reference) in [
        ("greenbea", -72_555_248.130_f64),
        ("pilot87", 301.710_347_33),
    ] {
        let model = LpModel::from_mps_file(dataset.join(format!("{name}.mps"))).unwrap();
        let reduced = presolve(&model);
        assert!(matches!(reduced.status, PresolveStatus::Reduced));

        let mut solver = IncrementalDualSimplex::new(&reduced.reduced_model, true);
        let result = solver.solve_with_deadline(
            100_000,
            None,
            Some(Instant::now() + Duration::from_secs(30)),
        );
        assert_eq!(result.status, IncLpStatus::Optimal, "{name}: {result:?}");
        let objective = model
            .col_cost
            .iter()
            .zip(reduced.postsolve.recover_primal(&solver.col_values()))
            .fold(model.obj_offset, |sum, (cost, value)| sum + cost * value);
        let tolerance = reference.abs().max(1.0) * 1e-7;
        assert!(
            (objective - reference).abs() <= tolerance,
            "{name}: {objective}"
        );
        assert!(
            result.dual_bound <= reference + tolerance
                && result.dual_bound == solver.certified_dual_bound(),
            "{name}: {result:?}"
        );
    }
}

#[test]
#[ignore = "requires ZLP_TESTEASY_DIR and the external MPS fixtures"]
fn triangular_primal_matches_dual_on_testeasy_relaxations() {
    use zlp::simplex::SimplexMethod;

    let dataset =
        PathBuf::from(std::env::var_os("ZLP_TESTEASY_DIR").expect("set ZLP_TESTEASY_DIR"));
    for name in ["air03", "mod010", "dcmulti", "fiber"] {
        let model = LpModel::from_mps_file(dataset.join(format!("{name}.mps"))).unwrap();
        let solve = |method| {
            let opts = DualSimplexOptions {
                method,
                ..Default::default()
            };
            let result = solve_lp(&model, &opts);
            assert_eq!(result.status, LpStatus::Optimal, "{name} {method:?}");
            assert!(
                result.primal_residual <= opts.primal_tol,
                "{name} {method:?}"
            );
            let objective = model
                .col_cost
                .iter()
                .zip(&result.col_value)
                .fold(model.obj_offset, |sum, (c, x)| sum + c * x);
            assert_eq!(result.objective, objective);
            result
        };
        let primal = solve(SimplexMethod::Primal);
        let dual = solve(SimplexMethod::Dual);
        eprintln!(
            "{name}: primal={:.17}, dual={:.17}, iterations={}/{}",
            primal.objective, dual.objective, primal.iterations, dual.iterations
        );
        assert_eq!(
            primal.objective.to_bits(),
            dual.objective.to_bits(),
            "{name}"
        );
    }
}
