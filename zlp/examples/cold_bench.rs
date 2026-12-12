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

//! Experiment harness: cold incremental dual simplex vs the command line's
//! from-scratch dual route on the same `LpModel`.
//!
//! Usage: `cargo run --release --example cold_bench --offline -- <mps-path> [routes]`
//! Routes (default "a,b"): a = CLI dual (no presolve), b = incremental cold
//! (scaling on), c = incremental cold (scaling off), w = warm-start sequence on
//! top of route b's solve (bound changes + row additions, re-solves counted).
use std::time::{Duration, Instant};

use zlp::dual_row::INF;
use zlp::incremental::{IncLpStatus, IncrementalDualSimplex};
use zlp::mps::LpModel;
use zlp::simplex::{DualSimplexOptions, SimplexMethod, solve_lp};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: cold_bench <mps-path> [routes] [max-iter]");
        std::process::exit(1);
    }
    let path = &args[1];
    let routes = args
        .get(2)
        .map(|s| s.to_owned())
        .unwrap_or_else(|| "a,b".into());
    let max_iter: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(200_000);

    let t0 = Instant::now();
    let lp = LpModel::from_mps_file(path).expect("load mps");
    eprintln!(
        "loaded {path}: rows={} cols={} nnz={} in {:.2}s",
        lp.num_row,
        lp.num_col,
        lp.a_value.len(),
        t0.elapsed().as_secs_f64()
    );

    for route in routes.split(',') {
        match route.trim() {
            "a" => route_cli_dual(&lp, max_iter),
            "b" => route_incremental(&lp, true, max_iter),
            "c" => route_incremental(&lp, false, max_iter),
            "w" => route_warm_sequence(&lp),
            other => eprintln!("unknown route {other}"),
        }
    }
}

fn route_cli_dual(lp: &LpModel, max_iter: usize) {
    let opts = DualSimplexOptions {
        method: SimplexMethod::Dual,
        max_iter,
        ..DualSimplexOptions::default()
    };
    let t = Instant::now();
    let res = solve_lp(lp, &opts);
    let p = &res.profile;
    println!(
        "route=a cli_dual      status={:?} iters={} time={:.2}s obj={:.6} factor={:.2}s refactors={} phase1_pivots={} degenerate={} cost_pert={} bound_pert={} bfrt_ftrans={} dse_ftrans={}",
        res.status,
        res.iterations,
        t.elapsed().as_secs_f64(),
        res.objective,
        p.factor_secs,
        p.refactor_count,
        p.dual_phase1_pivots,
        p.degenerate_pivots,
        p.cost_perturbations,
        p.bound_perturbations,
        p.bfrt_ftrans,
        p.dse_ftrans,
    );
}

fn route_incremental(lp: &LpModel, scaling: bool, max_iter: usize) {
    let t_setup = Instant::now();
    let mut solver = IncrementalDualSimplex::new(lp, scaling);
    let setup = t_setup.elapsed().as_secs_f64();
    let t = Instant::now();
    let res = solver.solve_with_deadline(
        max_iter,
        None,
        Some(Instant::now() + Duration::from_secs(3600)),
    );
    println!(
        "route={} incremental(scaling={scaling}) status={:?} iters={} time={:.2}s obj={:.6} setup={setup:.2}s refactors={}",
        if scaling { "b" } else { "c" },
        res.status,
        res.iterations,
        t.elapsed().as_secs_f64(),
        res.objective,
        solver.refactor_count(),
    );
}

/// Warm-start evidence: after the cold solve, apply a series of bound changes
/// and row additions (the MIP-style re-solve workflow) and count re-solve
/// iterations. Primal/step scale does not matter; only relative counts do.
fn route_warm_sequence(lp: &LpModel) {
    let mut solver = IncrementalDualSimplex::new(lp, true);
    let cold = solver.solve_with_deadline(
        200_000,
        None,
        Some(Instant::now() + Duration::from_secs(3600)),
    );
    println!(
        "route=w warm_sequence cold status={:?} iters={} obj={:.6}",
        cold.status, cold.iterations, cold.objective
    );
    if cold.status != IncLpStatus::Optimal {
        return;
    }

    // 1. Tighten every structural lower bound by 0.1 (bounded columns only).
    let mut total = 0usize;
    for c in 0..lp.num_col {
        let (lb, ub) = solver.var_bounds(c);
        if lb.is_finite() && ub.is_finite() && lb < ub {
            solver.set_col_bounds(c, lb + 0.1, ub);
        }
    }
    let r1 = solver.solve_with_deadline(
        200_000,
        None,
        Some(Instant::now() + Duration::from_secs(3600)),
    );
    println!(
        "route=w warm_sequence after_bounds status={:?} iters={}",
        r1.status, r1.iterations
    );
    total += r1.iterations;

    // 2. Append 5 rows with ~1% dense support, re-solve after each.
    let step = (lp.num_col / 100).max(1);
    for batch in 0..5usize {
        let cols: Vec<usize> = (0..lp.num_col)
            .filter(|&j| (j / step) % (batch + 2) == 0)
            .collect();
        let vals: Vec<f64> = cols
            .iter()
            .map(|&j| if j % 2 == 0 { 1.0 } else { 0.5 })
            .collect();
        solver
            .add_row_cut(&cols, &vals, -INF, 1e6 + batch as f64)
            .expect("add cut");
        let r = solver.solve_with_deadline(
            200_000,
            None,
            Some(Instant::now() + Duration::from_secs(3600)),
        );
        println!(
            "route=w warm_sequence after_cut_batch{} status={:?} iters={}",
            batch, r.status, r.iterations
        );
        total += r.iterations;
    }
    println!("route=w warm_sequence total_warm_iters={total}");
}
