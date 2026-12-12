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

//! Run with cargo test -p zlp --profile dev-rel --test wide_pivot -- --ignored --nocapture
use zlp::dual_row::INF;
use zlp::mps::LpModel;
use zlp::simplex::{DualSimplexOptions, LpStatus, SimplexMethod, solve_lp};

fn wide_lp(m: usize, n: usize) -> LpModel {
    let mut seed = 7891u64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let mut lp = LpModel {
        name: "wide-pivot".into(),
        num_row: m,
        num_col: n,
        obj_offset: 0.0,
        col_cost: Vec::with_capacity(n),
        col_lb: vec![0.0; n],
        col_ub: vec![1.0; n],
        col_is_int: vec![false; n],
        row_lb: vec![1.0; m],
        row_ub: vec![INF; m],
        a_start: vec![0],
        a_index: Vec::with_capacity(4 * n),
        a_value: Vec::with_capacity(4 * n),
    };
    // A dense linking row and three entries in disjoint row bands per column.
    lp.row_lb[0] = -INF;
    lp.row_ub[0] = 180.0;
    for _ in 0..n {
        lp.col_cost.push((next() % 1000) as f64 / 997.0);
        lp.a_index.push(0);
        lp.a_value.push(1.0);
        for band in 0..3 {
            let start = 1 + band * (m - 1) / 3;
            let end = 1 + (band + 1) * (m - 1) / 3;
            lp.a_index
                .push(start + (next() % (end - start) as u64) as usize);
            lp.a_value.push(0.5 + (next() % 16) as f64 / 16.0);
        }
        lp.a_start.push(lp.a_index.len());
    }
    lp
}

#[test]
#[ignore = "wide LP pivot/update timing benchmark"]
fn wide_pivot_profile() {
    let lp = wide_lp(500, 40_000);
    let opts = DualSimplexOptions {
        method: SimplexMethod::Primal,
        max_iter: 1000,
        ..Default::default()
    };
    let res = solve_lp(&lp, &opts);
    assert_eq!(res.status, LpStatus::MaxIterations);
    assert_eq!(res.iterations, opts.max_iter);
    let profile = &res.profile;
    println!(
        "iterations={} objective_bits={:x} pivot_row={:.6}s update={:.6}s combined={:.6}s",
        res.iterations,
        res.objective.to_bits(),
        profile.pivot_row_secs,
        profile.update_secs,
        profile.pivot_row_secs + profile.update_secs
    );
}

#[test]
#[ignore = "isolated Dual pivot-row timing benchmark"]
fn wide_collection_profile() {
    use std::{hint::black_box, time::Instant};
    use zlp::{matrix::SparseMatrix, vector::SparseVec};

    let lp = wide_lp(500, 40_000);
    let (m, n) = (lp.num_row, lp.num_col);
    let mut matrix = SparseMatrix::from_csc(m, n, lp.a_start, lp.a_index, lp.a_value);
    let inverse: Vec<_> = (0..n as i32).chain(vec![-1; m]).collect();
    matrix.rebuild_partition(&inverse);
    let mut output = SparseVec::new(n);
    for count in [1, 31, 300] {
        let mut input = SparseVec::new(m);
        // Permute the input traversal and retain the dense linking row only
        // in the dense-input case.
        for k in 0..count {
            let r = 1 + (67 * k) % (m - 1);
            input.index[k] = r;
            input.array[r] = (k % 3) as f64 - 1.25;
        }
        if count >= m / 2 {
            input.array[input.index[0]] = 0.0;
            input.index[0] = 0;
            input.array[0] = 0.5;
        }
        input.count = count;
        let start = Instant::now();
        for _ in 0..200 {
            matrix.collect_nonbasic_row(black_box(&input), &inverse, &mut output, false);
            black_box(&output);
        }
        println!(
            "input_nnz={count} output_nnz={} 200_collections={:.6}s",
            output.count,
            start.elapsed().as_secs_f64()
        );
    }
}

#[test]
fn wide_solve_matches_two_pass_update_bits() {
    // Reference results use separate reduced-cost and Devex update passes
    // with the same pricing rule as the fused solver.
    // Include interrupted solves so a changed pivot path can't hide at optimum.
    let lp = wide_lp(32, 1025);
    use SimplexMethod::{Dual, Primal};
    let cases = [
        (
            Primal,
            7,
            7,
            0x3fdc00d285be791a,
            0x3ca0000000000000,
            0xf3dc7592aba6d6f3,
        ),
        (
            Primal,
            2000,
            59,
            0x3fca4c6dd88bbd5f,
            0x3cb0000000000000,
            0xcce9a0e030942949,
        ),
        (
            Dual,
            7,
            7,
            0x3fb2624d72062a66,
            0x3ff2200000000000,
            0x7ab92c0a7ac09b1f,
        ),
        (
            Dual,
            2000,
            27,
            0x3fca4c6dd88bbd5f,
            0x3ca0000000000000,
            0xd7b3a8e0f45e4f48,
        ),
    ];
    for (method, max_iter, iterations, obj, residual, hash) in cases {
        let res = solve_lp(
            &lp,
            &DualSimplexOptions {
                method,
                max_iter,
                ..Default::default()
            },
        );
        let status = if max_iter == iterations {
            LpStatus::MaxIterations
        } else {
            LpStatus::Optimal
        };
        assert_eq!(res.status, status);
        assert_eq!(res.iterations, iterations);
        let solution_hash = res.col_value.iter().fold(0xcbf29ce484222325u64, |h, v| {
            (h ^ v.to_bits()).wrapping_mul(0x100000001b3)
        });
        assert_eq!(
            (
                res.objective.to_bits(),
                res.primal_residual.to_bits(),
                res.dual_residual.to_bits(),
                solution_hash
            ),
            (obj, residual, 0, hash),
            "{method:?} with {max_iter} iterations"
        );
    }
}
