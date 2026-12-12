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

//! Independent two-row blocks with exactly representable coefficients.
//! Every twentieth pivot has an L edge and every twentieth U column has
//! an off-diagonal and a non-unit pivot. Q swaps the two slots in each block.
use super::*;

fn block_factor(m: usize) -> LuFactor {
    let mut f = LuFactor::new(m);
    for i in 0..m {
        f.l_pivot_index.push(i as u32);
        f.l_pivot_lookup[i] = i as u32;
        f.u_pivot_index.push(i as i32);
        f.u_pivot_lookup[i] = i as u32;
        f.l_start.push(f.l_index.len());
        f.u_start.push(f.u_index.len());
        if i % 20 == 0 {
            f.l_index.push((i + 1) as u32);
            f.l_value.push(0.5);
            f.col_to_row.swap(i, i + 1);
            f.row_to_col.swap(i, i + 1);
        }
        let diag = if i % 20 == 1 {
            f.u_index.push((i - 1) as u32);
            f.u_value.push(0.25);
            2.0
        } else {
            1.0
        };
        f.u_lastp.push(f.u_index.len());
        f.u_pivot_value.push(diag);
        f.u_pivot_inv.push(1.0 / diag);
    }
    f.l_start.push(f.l_index.len());
    f.has_col_perm = true;
    f.u_pivot_count = m;
    f.build_lr();
    f.build_ur();
    f
}

fn check(v: &SparseVec, expected: &[f64]) {
    assert_eq!(v.array, expected);
    let mut indices = v.index[..v.count].to_vec();
    indices.sort_unstable();
    assert!(
        indices
            .into_iter()
            .eq((0..v.size).filter(|&i| expected[i] != 0.0))
    );
    assert!(v.marks.iter().all(|&mark| mark == 0));
}

#[test]
fn hypersparse_block_solves() {
    let m = 100_000;
    let mut f = block_factor(m);
    let mut rhs = SparseVec::new(m);
    let mut saved = SparseVec::new(m);
    let mut input = vec![0.0; m];
    for i in (0..m).step_by(37) {
        input[i] = 8.0;
    }
    for hist in [0.01, 0.08, 1.0] {
        rhs.copy_from_slice(&input);
        f.ftran_save_mid(&mut rhs, &mut saved, hist);
        let mut mid = input.clone();
        let mut x = input.clone();
        for i in (0..m).step_by(20) {
            mid[i + 1] -= 0.5 * input[i];
            x[i] = mid[i + 1] / 2.0;
            x[i + 1] = mid[i] - 0.25 * x[i];
        }
        check(&rhs, &x);
        check(&saved, &mid);

        rhs.copy_from_slice(&input);
        f.btran_save_u(&mut rhs, &mut saved, hist);
        for i in (0..m).step_by(20) {
            mid[i] = input[i + 1];
            mid[i + 1] = (input[i] - 0.25 * mid[i]) / 2.0;
            x[i + 1] = mid[i + 1];
            x[i] = mid[i] - 0.5 * x[i + 1];
        }
        check(&rhs, &x);
        check(&saved, &mid);
        // The full DSE solve uses B^-1 applied to the BTRAN output.
        f.ftran(&mut rhs, hist);
        for i in (0..m).step_by(20) {
            let second = (x[i + 1] - 0.5 * x[i]) / 2.0;
            x[i + 1] = x[i] - 0.25 * second;
            x[i] = second;
        }
        check(&rhs, &x);
    }
}

#[test]
#[ignore = "run explicitly with --ignored --nocapture for CPU timings"]
fn benchmark_hypersparse_ftran_dse() {
    use std::{hint::black_box, time::Instant};
    let m = 100_000;
    let mut f = block_factor(m);
    let mut rhs = SparseVec::new(m);
    let mut mid = SparseVec::new(m);
    let mut rho = SparseVec::new(m);
    let mut dse = SparseVec::new(m);
    for hist in [0.01, 0.08] {
        for saved in [true, false] {
            let mut samples = Vec::new();
            for _ in 0..7 {
                let mut elapsed = std::time::Duration::ZERO;
                for k in 0..256 {
                    let i = (k * 397 % (m / 20)) * 20;
                    rhs.set_unit(i);
                    rho.set_unit(i);
                    f.btran(&mut rho, hist);
                    dse.clear();
                    for &j in &rho.index[..rho.count] {
                        dse.array[j] = rho.array[j];
                    }
                    dse.count = rho.count;
                    dse.index[..rho.count].copy_from_slice(&rho.index[..rho.count]);
                    let start = Instant::now();
                    if saved {
                        f.ftran_save_mid(black_box(&mut rhs), black_box(&mut mid), hist);
                    } else {
                        f.ftran(black_box(&mut dse), hist);
                    }
                    elapsed += start.elapsed();
                }
                samples.push(elapsed.as_secs_f64() * 1e6 / 256.0);
            }
            samples.sort_by(f64::total_cmp);
            eprintln!(
                "history={hist} {} {:.3} us/solve",
                if saved { "FTRAN+save" } else { "DSE FTRAN" },
                samples[3]
            );
        }
    }
}

#[test]
fn sparse_ft_updates_keep_transpose_rows_and_cancelled_support_in_sync() {
    // Start with I. Replace slot 2 by e2 + 2e0, then slot 0 by 2e0 + e1.
    // The second update removes an old UR edge and creates a row ETA.
    let mut f = LuFactor::new(4);
    let matrix = SparseMatrix::from_csc(4, 0, vec![0], vec![], vec![]);
    f.build(&matrix, &mut [0, 1, 2, 3], &mut [], &mut [-1; 4])
        .unwrap();
    f.hyper_history_density = 0.0;
    f.dense_vector_density = 2.0;
    let mut rhs = SparseVec::new(4);
    let mut mid = SparseVec::new(4);
    let mut rho = SparseVec::new(4);
    let mut u = SparseVec::new(4);

    rhs.copy_from_slice(&[2.0, 0.0, 1.0, 0.0]);
    f.update(&mut rhs, 2).unwrap();
    rhs.copy_from_slice(&[2.0, 1.0, 0.0, 0.0]);
    f.ftran_save_mid(&mut rhs, &mut mid, 0.2);
    rho.set_unit(0);
    f.btran_save_u(&mut rho, &mut u, 0.2);
    check(&rho, &[1.0, 0.0, -2.0, 0.0]);
    f.update_precomputed(&mid, &u, 0).unwrap();

    // B columns are [2,1,0,0], e1, [2,0,1,0], e3.
    rhs.copy_from_slice(&[2.0, 0.0, 1.0, TINY]);
    f.ftran_save_mid(&mut rhs, &mut mid, 0.2);
    check(&rhs, &[0.0, 0.0, 1.0, 0.0]);
    rhs.set_unit(2);
    f.ftran(&mut rhs, 0.2);
    check(&rhs, &[-1.0, 1.0, 1.0, 0.0]);
    rhs.set_unit(1);
    f.btran(&mut rhs, 0.2);
    check(&rhs, &[-0.5, 1.0, 1.0, 0.0]);
}

#[test]
fn interrupted_factor_can_rebuild() {
    // A dense, strictly diagonally dominant core takes many Schur updates.
    // Give the factorizer a short budget, then reuse it for a full non-slack build.
    let m = 512;
    let starts = (0..=m).map(|i| i * m).collect();
    let rows = (0..m).flat_map(|_| 0..m).collect();
    let values = (0..m)
        .flat_map(|c| (0..m).map(move |r| if r == c { 2.0 } else { 1.0 / 1024.0 }))
        .collect();
    let matrix = SparseMatrix::from_csc(m, m, starts, rows, values);
    let mut f = LuFactor::new(m);
    let mut basis: Vec<_> = (0..m).collect();
    let mut nonbasis: Vec<_> = (m..2 * m).collect();
    let mut inverse: Vec<_> = (0..2 * m)
        .map(|i| if i < m { -1 } else { (i - m) as i32 })
        .collect();
    let end = Instant::now() + std::time::Duration::from_millis(5);
    assert_eq!(
        f.build_with_deadline(&matrix, &mut basis, &mut nonbasis, &mut inverse, Some(end))
            .unwrap_err(),
        "Factorization time limit"
    );
    let identity = SparseMatrix::from_csc(m, m, (0..=m).collect(), (0..m).collect(), vec![1.0; m]);
    assert_eq!(
        f.build(&identity, &mut basis, &mut nonbasis, &mut inverse),
        Ok(0)
    );
    let mut rhs = SparseVec::new(m);
    rhs.set_unit(m - 1);
    f.ftran(&mut rhs, 0.08);
    assert_eq!((rhs.count, rhs.index[0], rhs.array[m - 1]), (1, m - 1, 1.0));
}
