// Copyright (c) 2026 Liyan Zhao <i@zly2006.me>
//
// Selected barrier algorithms in this file are Rust ports adapted from HiGHS
// (HiPO / IPX, MIT License, Copyright (c) ERGO-Code).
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

//! Infeasible-start Mehrotra barrier with Gondzio centrality corrections.
//!
//! Bound slacks are independent variables until feasibility is attained. All
//! Newton right-hand sides use the signed saddle-point contract in `api`.

use super::api::{
    BarrierExit, BarrierStatus, Control, FactorStats, Form, Interior, IpmOptions, KktError,
    KktOptions, NewtonSystem, Reg, Tolerances,
};
use super::kkt::{CsrMatrix, PARALLEL_SPMV_NNZ, spmv_row_tasks};
use pulp::{Arch, Simd, WithSimd};
use rayon::prelude::*;
use std::sync::LazyLock;
use std::time::{Duration, Instant};

/// Cached runtime SIMD architecture descriptor for `pulp` vector dispatch.
static SIMD_ARCH: LazyLock<Arch> = LazyLock::new(Arch::new);

/// Returns whether barrier phase profiling is enabled via `ZLP_IPM_PROFILE`.
fn barrier_profile_enabled() -> bool {
    static ENABLED: LazyLock<bool> =
        LazyLock::new(|| std::env::var_os("ZLP_IPM_PROFILE").is_some());
    *ENABLED
}

const MAX_FACTOR_RETRIES: usize = 6;
const RECENTER_AFTER: usize = 5;
const PAR_VEC_LEN: usize = 65_536;
/// Threshold below which positive barrier diagonal entries `h_j = z_l/s_l + z_u/s_u`
/// are geometrically damped (`sqrt(THETA_DAMP_THRESHOLD * h_j)`), following HiPO
/// (`Iterate.cpp:95`), to slow late-barrier `theta = (h_j + r_p)^{-1}` blowup while
/// keeping `0.0` (free variables) and all `h_j >= 1e-12` bit-identical.
const THETA_DAMP_THRESHOLD: f64 = 1e-12;
/// Maximum Gondzio multiple centrality correctors allowed on heavy-factor KKT systems
/// (matching HiPO's `kMaxCorrectors = 10` in `Parameters.h:17`).
const HIPO_MAX_CORRECTORS: usize = 10;

/// Smoothly damp tiny positive barrier diagonal entries (`0 < h < 1e-12`) via
/// HiPO's geometric mean `sqrt(1e-12 * h)`. Leaves `0.0` (free variables) and all
/// `h >= 1e-12` bit-identical.
#[inline]
fn damp_barrier_diag(h: f64) -> f64 {
    if h > 0.0 && h < THETA_DAMP_THRESHOLD {
        (THETA_DAMP_THRESHOLD * h).sqrt()
    } else {
        h
    }
}

#[inline]
fn par_workers(len: usize, threads: usize) -> Option<usize> {
    (threads > 1 && len >= PAR_VEC_LEN)
        .then(|| threads.min(rayon::current_num_threads()))
        .filter(|&w| w > 1)
}

#[inline]
fn vec_chunk(len: usize, workers: usize) -> usize {
    (len / (workers * 4)).clamp(1024, 16_384)
}

/// Partition `slice` into strictly contiguous disjoint mutable row slices matching `row_chunks`.
#[inline]
fn split_row_chunks_mut<'a>(
    mut slice: &'a mut [f64],
    row_chunks: &[(usize, usize)],
) -> Vec<(usize, &'a mut [f64])> {
    let mut out = Vec::with_capacity(row_chunks.len());
    let mut cursor = 0usize;
    for &(r0, r1) in row_chunks {
        debug_assert_eq!(r0, cursor);
        let (head, tail) = slice.split_at_mut(r1 - r0);
        out.push((r0, head));
        slice = tail;
        cursor = r1;
    }
    debug_assert!(slice.is_empty());
    out
}

/// Partition two equal-length slices into contiguous disjoint mutable row-chunk pairs.
#[inline]
fn split_row_chunks_mut2<'a>(
    mut a: &'a mut [f64],
    mut b: &'a mut [f64],
    row_chunks: &[(usize, usize)],
) -> Vec<(usize, &'a mut [f64], &'a mut [f64])> {
    let mut out = Vec::with_capacity(row_chunks.len());
    let mut cursor = 0usize;
    for &(r0, r1) in row_chunks {
        debug_assert_eq!(r0, cursor);
        let len = r1 - r0;
        let (a_head, a_tail) = a.split_at_mut(len);
        let (b_head, b_tail) = b.split_at_mut(len);
        out.push((r0, a_head, b_head));
        a = a_tail;
        b = b_tail;
        cursor = r1;
    }
    debug_assert!(a.is_empty() && b.is_empty());
    out
}

struct Bounds {
    lower: Vec<usize>,
    upper: Vec<usize>,
}

impl Bounds {
    fn new(f: Form<'_>) -> Self {
        Self {
            lower: (0..f.num_vars())
                .filter(|&j| f.lower[j].is_finite())
                .collect(),
            upper: (0..f.num_vars())
                .filter(|&j| f.upper[j].is_finite())
                .collect(),
        }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    fn diagonal(&self, p: &Interior, h: &mut [f64]) {
        self.diagonal_par(p, h, 1);
    }

    fn diagonal_par(&self, p: &Interior, h: &mut [f64], threads: usize) {
        if let Some(w) = par_workers(h.len(), threads) {
            let chunk = vec_chunk(h.len(), w);
            let (lo_idx, hi_idx) = (&self.lower, &self.upper);
            h.par_chunks_mut(chunk).enumerate().for_each(|(ci, h_ch)| {
                h_ch.fill(0.0);
                let j0 = ci * chunk;
                let j1 = j0 + h_ch.len();
                let lo0 = lo_idx.partition_point(|&j| j < j0);
                let lo1 = lo0 + lo_idx[lo0..].partition_point(|&j| j < j1);
                for k in lo0..lo1 {
                    h_ch[lo_idx[k] - j0] += p.zl[k] / p.sl[k];
                }
                let hi0 = hi_idx.partition_point(|&j| j < j0);
                let hi1 = hi0 + hi_idx[hi0..].partition_point(|&j| j < j1);
                for k in hi0..hi1 {
                    h_ch[hi_idx[k] - j0] += p.zu[k] / p.su[k];
                }
                for v in h_ch.iter_mut() {
                    *v = damp_barrier_diag(*v);
                }
            });
        } else {
            h.fill(0.0);
            for (idx, s, z) in [(&self.lower, &p.sl, &p.zl), (&self.upper, &p.su, &p.zu)] {
                for (k, &j) in idx.iter().enumerate() {
                    h[j] += z[k] / s[k];
                }
            }
            for v in h.iter_mut() {
                *v = damp_barrier_diag(*v);
            }
        }
    }
}

#[cfg(test)]
fn multiply(f: Form<'_>, x: &[f64], result: &mut [f64]) {
    multiply_par(f, x, result, 1);
}

fn multiply_par(f: Form<'_>, x: &[f64], result: &mut [f64], threads: usize) {
    let mut tmp = Vec::new();
    multiply_par_buf(f, x, result, None, &mut tmp, threads);
}

fn multiply_par_buf(
    f: Form<'_>,
    x: &[f64],
    result: &mut [f64],
    csr: Option<&CsrMatrix>,
    par_buf: &mut Vec<Vec<f64>>,
    threads: usize,
) {
    let (a, m) = (f.structural, result.len());
    if threads > 1
        && let Some(csr) = csr
    {
        split_row_chunks_mut(result, &csr.row_chunks)
            .into_par_iter()
            .for_each(|(r0, out)| {
                for (off, dst) in out.iter_mut().enumerate() {
                    let i = r0 + off;
                    let (s, e) = (csr.row_ptr[i], csr.row_ptr[i + 1]);
                    let mut acc = 0.0;
                    for (&j, &v) in csr.col_idx[s..e].iter().zip(&csr.value[s..e]) {
                        acc = v.mul_add(x[j as usize], acc);
                    }
                    *dst = acc;
                }
            });
    } else {
        result.fill(0.0);
        let tasks = spmv_row_tasks(m, a.cols, a.row.len(), threads);
        if tasks > 1 {
            let chunk_cols = a.cols.div_ceil(tasks);
            let n_chunks = a.cols.div_ceil(chunk_cols);
            if par_buf.len() < n_chunks {
                par_buf.resize_with(n_chunks, || vec![0.0; m]);
            }
            par_buf[..n_chunks]
                .par_iter_mut()
                .enumerate()
                .for_each(|(task, local)| {
                    local.fill(0.0);
                    let start = task * chunk_cols;
                    let end = (start + chunk_cols).min(a.cols);
                    for j in start..end {
                        let xj = x[j];
                        for k in a.start[j]..a.start[j + 1] {
                            local[a.row[k] as usize] += a.value[k] * xj;
                        }
                    }
                });
            for local in &par_buf[..n_chunks] {
                add(result, local, 1.0);
            }
        } else {
            for (j, &xj) in x.iter().take(a.cols).enumerate() {
                for k in a.start[j]..a.start[j + 1] {
                    result[a.row[k] as usize] += a.value[k] * xj;
                }
            }
        }
    }
    for (k, &row) in f.logical_row.iter().enumerate() {
        result[row as usize] += x[a.cols + k];
    }
}

#[cfg(test)]
fn transpose(f: Form<'_>, y: &[f64], result: &mut [f64]) {
    transpose_par(f, y, result, 1);
}

fn transpose_par(f: Form<'_>, y: &[f64], result: &mut [f64], threads: usize) {
    let a = f.structural;
    if threads > 1 && a.row.len() >= PARALLEL_SPMV_NNZ && a.cols >= 256 {
        let chunk_cols = (a.cols / (threads.min(rayon::current_num_threads()) * 4)).clamp(64, 4096);
        result[..a.cols]
            .par_chunks_mut(chunk_cols)
            .enumerate()
            .for_each(|(ci, out)| {
                let base = ci * chunk_cols;
                for (off, val) in out.iter_mut().enumerate() {
                    let j = base + off;
                    let mut sum = 0.0;
                    for k in a.start[j]..a.start[j + 1] {
                        sum += a.value[k] * y[a.row[k] as usize];
                    }
                    *val = sum;
                }
            });
    } else {
        for (j, val) in result.iter_mut().take(a.cols).enumerate() {
            let mut sum = 0.0;
            for k in a.start[j]..a.start[j + 1] {
                sum += a.value[k] * y[a.row[k] as usize];
            }
            *val = sum;
        }
    }
    for (k, &row) in f.logical_row.iter().enumerate() {
        result[a.cols + k] = y[row as usize];
    }
}

/// Absolute dot-product scales give componentwise certificate checks. An
/// absolute epsilon alone would silently discard a small but nonzero column.
fn row_product_scales(f: Form<'_>, x: &[f64], result: &mut [f64], threads: usize) {
    result.fill(0.0);
    let (a, m) = (f.structural, result.len());
    let tasks = spmv_row_tasks(m, a.cols, a.row.len(), threads);
    if tasks > 1 {
        let chunk_cols = a.cols.div_ceil(tasks);
        let partials: Vec<Vec<f64>> = (0..tasks)
            .into_par_iter()
            .map(|task| {
                let start = task * chunk_cols;
                let end = (start + chunk_cols).min(a.cols);
                let mut local = vec![0.0; m];
                for j in start..end {
                    let xj = x[j];
                    for k in a.start[j]..a.start[j + 1] {
                        local[a.row[k] as usize] += (a.value[k] * xj).abs();
                    }
                }
                local
            })
            .collect();
        for local in &partials {
            add(result, local, 1.0);
        }
    } else {
        for (j, &xj) in x.iter().take(a.cols).enumerate() {
            for k in a.start[j]..a.start[j + 1] {
                result[a.row[k] as usize] += (a.value[k] * xj).abs();
            }
        }
    }
    for (k, &row) in f.logical_row.iter().enumerate() {
        result[row as usize] += x[a.cols + k].abs();
    }
}

fn column_product_scales(f: Form<'_>, y: &[f64], result: &mut [f64], threads: usize) {
    let a = f.structural;
    if threads > 1 && a.row.len() >= PARALLEL_SPMV_NNZ && a.cols >= 256 {
        let chunk_cols = (a.cols / (threads.min(rayon::current_num_threads()) * 4)).clamp(64, 4096);
        result[..a.cols]
            .par_chunks_mut(chunk_cols)
            .enumerate()
            .for_each(|(ci, out)| {
                let base = ci * chunk_cols;
                for (off, val) in out.iter_mut().enumerate() {
                    let j = base + off;
                    let mut sum = 0.0;
                    for k in a.start[j]..a.start[j + 1] {
                        sum += (a.value[k] * y[a.row[k] as usize]).abs();
                    }
                    *val = sum;
                }
            });
    } else {
        for (j, val) in result.iter_mut().take(a.cols).enumerate() {
            let mut sum = 0.0;
            for k in a.start[j]..a.start[j + 1] {
                sum += (a.value[k] * y[a.row[k] as usize]).abs();
            }
            *val = sum;
        }
    }
    for (k, &row) in f.logical_row.iter().enumerate() {
        result[a.cols + k] = y[row as usize].abs();
    }
}

fn componentwise_zero(residual: &[f64], scales: &[f64], tol: f64, threads: usize) -> bool {
    if let Some(w) = par_workers(residual.len(), threads) {
        let chunk = vec_chunk(residual.len(), w);
        residual
            .par_chunks(chunk)
            .zip(scales.par_chunks(chunk))
            .all(|(r_ch, s_ch)| {
                r_ch.iter()
                    .zip(s_ch)
                    .all(|(r, s)| r.is_finite() && s.is_finite() && r.abs() <= tol * s)
            })
    } else {
        residual
            .iter()
            .zip(scales)
            .all(|(r, s)| r.is_finite() && s.is_finite() && r.abs() <= tol * s)
    }
}

/// Runtime-dispatched 4-accumulator SIMD infinity norm (`max_i |v_i|`).
struct SimdNorm<'a>(&'a [f64]);

impl WithSimd for SimdNorm<'_> {
    type Output = f64;

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> f64 {
        let (head, tail) = S::as_simd_f64s(self.0);
        let zero = simd.splat_f64s(0.0);
        let (mut a0, mut a1, mut a2, mut a3) = (zero, zero, zero, zero);
        let mut chunks = head.chunks_exact(4);
        for c in chunks.by_ref() {
            a0 = simd.max_f64s(a0, simd.abs_f64s(c[0]));
            a1 = simd.max_f64s(a1, simd.abs_f64s(c[1]));
            a2 = simd.max_f64s(a2, simd.abs_f64s(c[2]));
            a3 = simd.max_f64s(a3, simd.abs_f64s(c[3]));
        }
        for &v in chunks.remainder() {
            a0 = simd.max_f64s(a0, simd.abs_f64s(v));
        }
        let merged = simd.max_f64s(simd.max_f64s(a0, a1), simd.max_f64s(a2, a3));
        let mut acc = simd.reduce_max_f64s(merged);
        for &v in tail {
            acc = acc.max(v.abs());
        }
        acc
    }
}

/// Runtime-dispatched 4-accumulator SIMD minimum against zero (`min(0, min_i v_i)`).
struct SimdMinZero<'a>(&'a [f64]);

impl WithSimd for SimdMinZero<'_> {
    type Output = f64;

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> f64 {
        let (head, tail) = S::as_simd_f64s(self.0);
        let zero = simd.splat_f64s(0.0);
        let (mut a0, mut a1, mut a2, mut a3) = (zero, zero, zero, zero);
        let mut chunks = head.chunks_exact(4);
        for c in chunks.by_ref() {
            a0 = simd.min_f64s(a0, c[0]);
            a1 = simd.min_f64s(a1, c[1]);
            a2 = simd.min_f64s(a2, c[2]);
            a3 = simd.min_f64s(a3, c[3]);
        }
        for &v in chunks.remainder() {
            a0 = simd.min_f64s(a0, v);
        }
        let merged = simd.min_f64s(simd.min_f64s(a0, a1), simd.min_f64s(a2, a3));
        let mut acc = simd.reduce_min_f64s(merged);
        for &v in tail {
            acc = acc.min(v);
        }
        acc
    }
}

/// Runtime-dispatched 4-accumulator SIMD absolute dot product (`sum_i |a_i * b_i|`).
struct SimdAbsDot<'a>(&'a [f64], &'a [f64]);

impl WithSimd for SimdAbsDot<'_> {
    type Output = f64;

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> f64 {
        let n = self.0.len().min(self.1.len());
        let (ah, at) = S::as_simd_f64s(&self.0[..n]);
        let (bh, bt) = S::as_simd_f64s(&self.1[..n]);
        let zero = simd.splat_f64s(0.0);
        let (mut a0, mut a1, mut a2, mut a3) = (zero, zero, zero, zero);
        let mut ach = ah.chunks_exact(4);
        let mut bch = bh.chunks_exact(4);
        for (ac, bc) in ach.by_ref().zip(bch.by_ref()) {
            a0 = simd.add_f64s(a0, simd.abs_f64s(simd.mul_f64s(ac[0], bc[0])));
            a1 = simd.add_f64s(a1, simd.abs_f64s(simd.mul_f64s(ac[1], bc[1])));
            a2 = simd.add_f64s(a2, simd.abs_f64s(simd.mul_f64s(ac[2], bc[2])));
            a3 = simd.add_f64s(a3, simd.abs_f64s(simd.mul_f64s(ac[3], bc[3])));
        }
        for (&av, &bv) in ach.remainder().iter().zip(bch.remainder()) {
            a0 = simd.add_f64s(a0, simd.abs_f64s(simd.mul_f64s(av, bv)));
        }
        let merged = simd.add_f64s(simd.add_f64s(a0, a1), simd.add_f64s(a2, a3));
        let mut acc = simd.reduce_sum_f64s(merged);
        for (&av, &bv) in at.iter().zip(bt) {
            acc += (av * bv).abs();
        }
        acc
    }
}

/// Runtime-dispatched bit-exact SIMD AXPY update (`a[i] += weight * b[i]`).
struct SimdAdd<'a>(&'a mut [f64], &'a [f64], f64);

impl WithSimd for SimdAdd<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) {
        let n = self.0.len().min(self.1.len());
        let (ah, at) = S::as_mut_simd_f64s(&mut self.0[..n]);
        let (bh, bt) = S::as_simd_f64s(&self.1[..n]);
        let w = simd.splat_f64s(self.2);
        for (av, &bv) in ah.iter_mut().zip(bh) {
            *av = simd.add_f64s(*av, simd.mul_f64s(w, bv));
        }
        for (av, &bv) in at.iter_mut().zip(bt) {
            *av += self.2 * bv;
        }
    }
}

/// Compute the infinity norm `max_i |v_i|` using runtime-dispatched SIMD.
fn norm(v: &[f64]) -> f64 {
    SIMD_ARCH.dispatch(SimdNorm(v))
}

fn norm_par(v: &[f64], threads: usize) -> f64 {
    if let Some(w) = par_workers(v.len(), threads) {
        let chunk = vec_chunk(v.len(), w);
        v.par_chunks(chunk).map(norm).reduce(|| 0.0_f64, f64::max)
    } else {
        norm(v)
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn dot_par(a: &[f64], b: &[f64], threads: usize) -> f64 {
    if let Some(w) = par_workers(a.len(), threads) {
        let chunk = vec_chunk(a.len(), w);
        a.par_chunks(chunk)
            .zip(b.par_chunks(chunk))
            .map(|(ac, bc)| dot(ac, bc))
            .sum()
    } else {
        dot(a, b)
    }
}

fn finite(v: &[f64]) -> bool {
    v.iter().all(|v| v.is_finite())
}

fn finite_par(v: &[f64], threads: usize) -> bool {
    if let Some(w) = par_workers(v.len(), threads) {
        let chunk = vec_chunk(v.len(), w);
        v.par_chunks(chunk).all(finite)
    } else {
        finite(v)
    }
}

fn positive(v: &[f64]) -> bool {
    v.iter().all(|v| v.is_finite() && *v > 0.0)
}

fn positive_par(v: &[f64], threads: usize) -> bool {
    if let Some(w) = par_workers(v.len(), threads) {
        let chunk = vec_chunk(v.len(), w);
        v.par_chunks(chunk).all(positive)
    } else {
        positive(v)
    }
}

#[cfg_attr(not(test), allow(dead_code))]
fn usable(p: &Interior) -> bool {
    usable_par(p, 1)
}

fn usable_par(p: &Interior, threads: usize) -> bool {
    finite_par(&p.x, threads)
        && finite_par(&p.y, threads)
        && positive_par(&p.sl, threads)
        && positive_par(&p.su, threads)
        && positive_par(&p.zl, threads)
        && positive_par(&p.zu, threads)
}

fn copy_slice_par(dst: &mut [f64], src: &[f64], threads: usize) {
    if let Some(w) = par_workers(dst.len(), threads) {
        let chunk = vec_chunk(dst.len(), w);
        dst.par_chunks_mut(chunk)
            .zip(src.par_chunks(chunk))
            .for_each(|(d, s)| d.copy_from_slice(s));
    } else {
        dst.copy_from_slice(src);
    }
}

fn fill_par(dst: &mut [f64], val: f64, threads: usize) {
    if let Some(w) = par_workers(dst.len(), threads) {
        let chunk = vec_chunk(dst.len(), w);
        dst.par_chunks_mut(chunk).for_each(|d| d.fill(val));
    } else {
        dst.fill(val);
    }
}

fn stop_status(ctl: &Control<'_>) -> BarrierStatus {
    if ctl.is_cancelled() {
        BarrierStatus::Cancelled
    } else {
        BarrierStatus::TimeLimit
    }
}

fn error_status(error: KktError, ctl: &Control<'_>) -> BarrierStatus {
    if error == KktError::Interrupted || ctl.is_stopped() {
        stop_status(ctl)
    } else {
        BarrierStatus::NumericalError
    }
}

/// The barrier diagonal penalizes dx in the stationarity equations, while
/// the row shift penalizes dy in the primal equations. Let each shift decay
/// with its own residual and with relative complementarity. A successful
/// retry carries over for one decade at a time to avoid repeated refactors.
fn regularization(
    r: &Residuals,
    initial_mu: f64,
    previous: Reg,
    prev_retried: bool,
    y: &[f64],
) -> Reg {
    let rel_mu = if initial_mu > 0.0 {
        r.mu / initial_mu
    } else {
        0.0
    };
    // When the previous iteration had to escalate regularization to pass
    // factorization/refinement, keep that floor for one iteration instead of
    // immediately decaying by 10x and triggering a wasted refactor+retry loop.
    let decay = if prev_retried { 1.0 } else { 0.1 };
    let shift = |base: f64, res: f64, last: f64| {
        (base * rel_mu.max(res).min(1.0))
            .max(1e-14)
            .max(decay * last)
    };
    let base = Reg::default();
    Reg {
        primal: shift(base.primal, r.dual, previous.primal),
        // Nearly dependent rows can need large multipliers. Limit the row
        // perturbation reg.dual * dy relative to the scale of the RHS.
        dual: shift(
            base.dual / (1.0 + norm(y) / r.b_scale),
            r.primal,
            previous.dual,
        ),
    }
}

fn retry_regularization(
    reg: &mut Reg,
    error: &KktError,
    attempt: usize,
    used_augmented: bool,
) -> bool {
    if !matches!(
        error,
        KktError::FactorFailed(_) | KktError::InaccurateSolve { .. }
    ) {
        return false;
    }
    // Two conservative retries usually suffice. From the late-barrier floor
    // of 1e-14, six decade steps would stop at 1e-8, never reaching the
    // admissible 1e-4 shift even after persistent inertia or solve failures.
    let factor_failed = matches!(error, KktError::FactorFailed(_));
    let growth = if attempt < 2 { 10.0 } else { 100.0 };
    let next_primal = (growth * reg.primal).min(1e-4);
    // In NormalEquations `A (H + r_p I)^{-1} A^T + r_d I`, late-barrier
    // InaccurateSolve typically stems from `z/s -> 0` making `(H + r_p)^{-1}`
    // blow up; escalating `reg.primal` first (before raising `reg.dual` above
    // `2e-10`) avoids systematic `r_d * dy` primal error that stalls `r_b^T y`
    // (the duality gap) on large full-rank LPs. In Augmented KKT, `H` is not
    // inverted into normal equations and near-dependent rows genuinely need
    // balanced `reg.dual`, so escalate both sides symmetrically.
    let next_dual = if !used_augmented && !factor_failed && attempt < 2 && reg.dual >= 2e-10 {
        reg.dual
    } else if !used_augmented && !factor_failed && reg.dual > reg.primal * 4.0 && reg.dual >= 2e-10
    {
        reg.dual.clamp(next_primal, 1e-4)
    } else {
        (growth * reg.dual).min(1e-4)
    };
    let next = Reg {
        primal: next_primal,
        dual: next_dual,
    };
    if next == *reg {
        return false;
    }
    *reg = next;
    true
}

/// Retry the whole set of right-hand sides using the new factors. Mixing
/// directions from different regularized systems invalidates Mehrotra's term.
/// Returns `(result, attempts_used)` so the caller knows whether escalation happened.
fn solve_regularized<T>(
    kkt: &mut dyn NewtonSystem,
    h: &[f64],
    reg: &mut Reg,
    ctl: &Control<'_>,
    mut solve: impl FnMut(&mut dyn NewtonSystem, Reg, FactorStats) -> Result<T, KktError>,
) -> Result<(T, usize), KktError> {
    let mut last_used_augmented = false;
    for attempt in 0..=MAX_FACTOR_RETRIES {
        if ctl.is_stopped() {
            return Err(KktError::Interrupted);
        }
        match kkt.refactor(h, *reg, ctl).and_then(|stats| {
            last_used_augmented = stats.used_augmented;
            solve(kkt, *reg, stats)
        }) {
            Err(e)
                if attempt < MAX_FACTOR_RETRIES
                    && retry_regularization(reg, &e, attempt, last_used_augmented) => {}
            Ok(v) => return Ok((v, attempt)),
            Err(e) => return Err(e),
        }
    }
    unreachable!()
}

/// The two identity-weight solves project onto the row space without changing
/// the matrix pattern. The same factors serve both starting-point right sides.
fn starting_point(
    f: Form<'_>,
    bounds: &Bounds,
    p: &mut Interior,
    work: &mut StepWork,
    rb: &mut [f64],
    identity: &[f64],
    kkt: &mut dyn NewtonSystem,
    ctl: &Control<'_>,
) -> Result<(), KktError> {
    let threads = ctl.threads;
    multiply_par_buf(
        f,
        &p.x,
        rb,
        work.refinement.csr.as_ref(),
        &mut work.refinement.par_rb,
        threads,
    );
    // Following HiPO (`Solver.cpp:704, 788`), perturb near-zero RHS or objective
    // vectors (`||b||_2 < 1e-6` or `||c||_2 < 1e-6`) by `+1e-3` strictly inside
    // the temporary starting-point projections so homogeneous or feasibility-only
    // LPs receive a well-centered interior seed without altering normal LPs.
    let b_tiny = !f.b.is_empty() && dot_par(f.b, f.b, threads) < 1e-12;
    for (v, &b) in rb.iter_mut().zip(f.b) {
        let b_eff = if b_tiny { b + 1e-3 } else { b };
        *v = b_eff - *v;
    }
    let has_bounds = !(bounds.lower.is_empty() && bounds.upper.is_empty());
    let (dx, reduced, cnorm) = (&mut work.d.x, &mut work.trial.x, norm_par(f.c, threads));
    // Preserve the single-solve fast path when `c` is identically zero (`y = 0`,
    // `zl = zu >= 1.5` is already strictly dual feasible and centered on boxes),
    // while applying HiPO's `+1e-3` projection perturbation (`Solver.cpp:788`) to
    // tiny nonzero objectives (`0 < ||c||_2 < 1e-6`) without adding extra solves.
    let c_proj: Option<Vec<f64>> =
        (has_bounds && cnorm != 0.0 && dot_par(f.c, f.c, threads) < 1e-12)
            .then(|| f.c.iter().map(|&v| v + 1e-3).collect());
    solve_regularized(kkt, identity, &mut Reg::default(), ctl, |kkt, _, _| {
        kkt.solve(&work.rhs.rc, rb, dx, &mut p.y, ctl)?;
        if let Some(ref c_vec) = c_proj {
            kkt.solve(c_vec, &work.rhs.rb, reduced, &mut p.y, ctl)?;
        } else if cnorm != 0.0 {
            kkt.solve(f.c, &work.rhs.rb, reduced, &mut p.y, ctl)?;
        }
        Ok(())
    })?;
    add_par(&mut p.x, dx, 1.0, threads);
    let c_eff: &[f64] = c_proj.as_deref().unwrap_or(f.c);
    let c_eff_norm = if c_proj.is_some() {
        norm_par(c_eff, threads)
    } else {
        cnorm
    };
    if c_eff_norm == 0.0 {
        p.y.fill(0.0);
        fill_par(reduced, 0.0, threads);
    } else {
        transpose_par(f, &p.y, reduced, threads);
        if let Some(w) = par_workers(reduced.len(), threads) {
            let chunk = vec_chunk(reduced.len(), w);
            reduced
                .par_chunks_mut(chunk)
                .zip(c_eff.par_chunks(chunk))
                .for_each(|(r_ch, c_ch)| {
                    for (v, &c) in r_ch.iter_mut().zip(c_ch) {
                        *v = c - *v;
                    }
                });
        } else {
            for (v, c) in reduced.iter_mut().zip(c_eff) {
                *v = c - *v;
            }
        }
        // IPX backs away from a nearly complementary dual projection when
        // feasibility still has to be restored. Keep c - A'y consistent.
        if has_bounds && norm_par(reduced, threads) < 0.05 * c_eff_norm {
            for y in &mut p.y {
                *y *= 0.95;
            }
            if let Some(w) = par_workers(reduced.len(), threads) {
                let chunk = vec_chunk(reduced.len(), w);
                reduced
                    .par_chunks_mut(chunk)
                    .zip(c_eff.par_chunks(chunk))
                    .for_each(|(r_ch, c_ch)| {
                        for (v, &c) in r_ch.iter_mut().zip(c_ch) {
                            *v = 0.95 * *v + 0.05 * c;
                        }
                    });
            } else {
                for (v, c) in reduced.iter_mut().zip(c_eff) {
                    *v = 0.95 * *v + 0.05 * c;
                }
            }
        }
    }
    // A boxed column can absorb either sign. Its reduced cost should not
    // force a large positivity shift onto every other column.
    if let Some(w) = par_workers(bounds.lower.len(), threads) {
        let chunk = vec_chunk(bounds.lower.len(), w);
        p.sl.par_chunks_mut(chunk)
            .zip(p.zl.par_chunks_mut(chunk))
            .zip(bounds.lower.par_chunks(chunk))
            .for_each(|((sl_ch, zl_ch), idx_ch)| {
                for ((sl, zl), &j) in sl_ch.iter_mut().zip(zl_ch.iter_mut()).zip(idx_ch) {
                    *sl = p.x[j] - f.lower[j];
                    *zl = if f.upper[j].is_finite() {
                        reduced[j].max(0.0)
                    } else {
                        reduced[j]
                    };
                }
            });
    } else {
        for (k, &j) in bounds.lower.iter().enumerate() {
            p.sl[k] = p.x[j] - f.lower[j];
            p.zl[k] = if f.upper[j].is_finite() {
                reduced[j].max(0.0)
            } else {
                reduced[j]
            };
        }
    }
    if let Some(w) = par_workers(bounds.upper.len(), threads) {
        let chunk = vec_chunk(bounds.upper.len(), w);
        p.su.par_chunks_mut(chunk)
            .zip(p.zu.par_chunks_mut(chunk))
            .zip(bounds.upper.par_chunks(chunk))
            .for_each(|((su_ch, zu_ch), idx_ch)| {
                for ((su, zu), &j) in su_ch.iter_mut().zip(zu_ch.iter_mut()).zip(idx_ch) {
                    *su = f.upper[j] - p.x[j];
                    *zu = if f.lower[j].is_finite() {
                        (-reduced[j]).max(0.0)
                    } else {
                        -reduced[j]
                    };
                }
            });
    } else {
        for (k, &j) in bounds.upper.iter().enumerate() {
            p.su[k] = f.upper[j] - p.x[j];
            p.zu[k] = if f.lower[j].is_finite() {
                (-reduced[j]).max(0.0)
            } else {
                -reduced[j]
            };
        }
    }
    let min_zero = |v: &[f64]| {
        if let Some(w) = par_workers(v.len(), threads) {
            let chunk = vec_chunk(v.len(), w);
            v.par_chunks(chunk)
                .map(|c| SIMD_ARCH.dispatch(SimdMinZero(c)))
                .reduce(|| 0.0_f64, f64::min)
        } else {
            SIMD_ARCH.dispatch(SimdMinZero(v))
        }
    };
    let sum_slice = |v: &[f64]| -> f64 {
        if let Some(w) = par_workers(v.len(), threads) {
            let chunk = vec_chunk(v.len(), w);
            v.par_chunks(chunk).map(|c| c.iter().sum::<f64>()).sum()
        } else {
            v.iter().sum()
        }
    };
    // Cap the global Mehrotra positivity shifts so a single huge bound or
    // outlier one-sided reduced cost does not inflate every unrelated variable,
    // while lifting each individually violated component by Mehrotra's exact
    // `1.0 + 0.5 * (-raw)` floor so `s_k / (s_k - raw_s) >= 1/3` and
    // `z_k / (z_k - raw_z) >= 1/3` on step 0 (avoiding tiny 0.003–0.02 blocked
    // steps on large-scale or dualized LPs while staying bit-identical on
    // moderate problems where `raw_min >= -2.0`).
    const MAX_GLOBAL_SHIFT: f64 = 4.0;
    let raw_p_min = min_zero(&p.sl).min(min_zero(&p.su));
    let raw_d_min = min_zero(&p.zl).min(min_zero(&p.zu));
    let primal_shift = (1.0 - 1.5 * raw_p_min).min(MAX_GLOBAL_SHIFT);
    let dual_shift = (1.0 - 1.5 * raw_d_min).min(MAX_GLOBAL_SHIFT);
    let shift_primal = |v: &mut [f64]| {
        if let Some(w) = par_workers(v.len(), threads) {
            let chunk = vec_chunk(v.len(), w);
            v.par_chunks_mut(chunk).for_each(|c| {
                for x in c {
                    let raw = *x;
                    *x = (raw + primal_shift).max(1.0 + (-raw).max(0.0) * 0.5);
                }
            });
        } else {
            for x in v {
                let raw = *x;
                *x = (raw + primal_shift).max(1.0 + (-raw).max(0.0) * 0.5);
            }
        }
    };
    shift_primal(&mut p.sl);
    shift_primal(&mut p.su);
    // Dampen the small global dual shift gently (`1 / sqrt(s_max) >= 1e-3`) for
    // columns with huge finite slacks (> 1e3) so `s_j * z_j` stays moderate
    // without crushing the opposite bound's dual slack or squaring `H = z/s`
    // condition number on iteration 0. Always lift violated one-sided reduced
    // costs (`raw < 0`) to `1.0 + 0.5 * (-raw)` so step 0 is never blocked.
    let dual_scale_for = |j: usize| -> f64 {
        let mut s_max = 1.0_f64;
        if f.lower[j].is_finite() {
            s_max = s_max.max(p.x[j] - f.lower[j]);
        }
        if f.upper[j].is_finite() {
            s_max = s_max.max(f.upper[j] - p.x[j]);
        }
        if s_max > 1e3 {
            (1.0 / s_max.sqrt()).max(1e-3)
        } else {
            1.0
        }
    };
    let shift_dual_init = |z: &mut [f64], idx: &[usize]| {
        if let Some(w) = par_workers(z.len(), threads) {
            let chunk = vec_chunk(z.len(), w);
            z.par_chunks_mut(chunk)
                .zip(idx.par_chunks(chunk))
                .for_each(|(zc, ic)| {
                    for (zv, &j) in zc.iter_mut().zip(ic) {
                        let raw = *zv;
                        let d = dual_shift * dual_scale_for(j);
                        *zv = if raw < 0.0 {
                            (raw + d).max(1.0 + (-raw) * 0.5)
                        } else {
                            (raw + d).max(d)
                        };
                    }
                });
        } else {
            for (zv, &j) in z.iter_mut().zip(idx) {
                let raw = *zv;
                let d = dual_shift * dual_scale_for(j);
                *zv = if raw < 0.0 {
                    (raw + d).max(1.0 + (-raw) * 0.5)
                } else {
                    (raw + d).max(d)
                };
            }
        }
    };
    shift_dual_init(&mut p.zl, &bounds.lower);
    shift_dual_init(&mut p.zu, &bounds.upper);
    let sum_s = 1.0 + sum_slice(&p.sl) + sum_slice(&p.su);
    let sum_z = 1.0 + sum_slice(&p.zl) + sum_slice(&p.zu);
    let products = 1.0 + dot_par(&p.sl, &p.zl, threads) + dot_par(&p.su, &p.zu, threads);
    // Cap global complementarity balancing shifts at `MAX_GLOBAL_SHIFT` (matching
    // `primal_shift` / `dual_shift`). Violated components have already been
    // lifted individually via Mehrotra's `1 + 0.5 * |raw|` floor; an uncapped
    // global `bal_s` / `bal_z` lets a 1% heavy tail of large-cost columns
    // (common in dualized scheduling LPs with sparse `b` and wide `c`) inject a
    // huge non-canceling shift onto every one-sided unit-scale dual variable.
    let bal_s = (0.5 * products / sum_z).min(MAX_GLOBAL_SHIFT);
    let bal_z = (0.5 * products / sum_s).min(MAX_GLOBAL_SHIFT);
    let add_const = |v: &mut [f64], delta: f64| {
        if let Some(w) = par_workers(v.len(), threads) {
            let chunk = vec_chunk(v.len(), w);
            v.par_chunks_mut(chunk).for_each(|c| {
                for x in c {
                    *x += delta;
                }
            });
        } else {
            for x in v {
                *x += delta;
            }
        }
    };
    add_const(&mut p.sl, bal_s);
    add_const(&mut p.su, bal_s);
    let add_dual_bal = |z: &mut [f64], idx: &[usize]| {
        if let Some(w) = par_workers(z.len(), threads) {
            let chunk = vec_chunk(z.len(), w);
            z.par_chunks_mut(chunk)
                .zip(idx.par_chunks(chunk))
                .for_each(|(zc, ic)| {
                    for (zv, &j) in zc.iter_mut().zip(ic) {
                        *zv += bal_z * dual_scale_for(j);
                    }
                });
        } else {
            for (zv, &j) in z.iter_mut().zip(idx) {
                *zv += bal_z * dual_scale_for(j);
            }
        }
    };
    add_dual_bal(&mut p.zl, &bounds.lower);
    add_dual_bal(&mut p.zu, &bounds.upper);
    if !usable_par(p, threads) {
        return Err(KktError::InaccurateSolve {
            residual: f64::INFINITY,
        });
    }
    Ok(())
}

struct Residuals {
    rb: Vec<f64>,
    rc: Vec<f64>,
    rl: Vec<f64>,
    ru: Vec<f64>,
    b_scale: f64,
    c_scale: f64,
    primal: f64,
    dual: f64,
    primal_obj: f64,
    dual_obj: f64,
    gap: f64,
    mu: f64,
}

impl Residuals {
    fn new(f: Form<'_>, bounds: &Bounds) -> Self {
        Self {
            rb: vec![0.0; f.num_rows()],
            rc: vec![0.0; f.num_vars()],
            rl: vec![0.0; bounds.lower.len()],
            ru: vec![0.0; bounds.upper.len()],
            b_scale: 1.0 + norm(f.b),
            c_scale: 1.0 + norm(f.c),
            primal: 0.0,
            dual: 0.0,
            primal_obj: 0.0,
            dual_obj: 0.0,
            gap: 0.0,
            mu: 0.0,
        }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    fn evaluate(&mut self, f: Form<'_>, bounds: &Bounds, p: &Interior) {
        self.evaluate_par(f, bounds, p, 1);
    }

    fn evaluate_par(&mut self, f: Form<'_>, bounds: &Bounds, p: &Interior, threads: usize) {
        let mut tmp = Vec::new();
        self.evaluate_par_with_aty(f, bounds, p, None, &mut tmp, None, threads);
    }

    #[allow(clippy::too_many_arguments)]
    fn evaluate_par_with_aty(
        &mut self,
        f: Form<'_>,
        bounds: &Bounds,
        p: &Interior,
        csr: Option<&CsrMatrix>,
        par_rb: &mut Vec<Vec<f64>>,
        aty_out: Option<&mut [f64]>,
        threads: usize,
    ) {
        multiply_par_buf(f, &p.x, &mut self.rb, csr, par_rb, threads);
        if let Some(w) = par_workers(self.rb.len(), threads) {
            let chunk = vec_chunk(self.rb.len(), w);
            self.rb
                .par_chunks_mut(chunk)
                .zip(f.b.par_chunks(chunk))
                .for_each(|(r_ch, b_ch)| {
                    for (v, &b) in r_ch.iter_mut().zip(b_ch) {
                        *v = b - *v;
                    }
                });
        } else {
            for (v, b) in self.rb.iter_mut().zip(f.b) {
                *v = b - *v;
            }
        }
        let aty_slice: &[f64] = if let Some(buf) = aty_out {
            transpose_par(f, &p.y, buf, threads);
            buf
        } else {
            transpose_par(f, &p.y, &mut self.rc, threads);
            &[]
        };
        let mut primal = norm_par(&self.rb, threads) / self.b_scale;
        let primal_obj = dot_par(f.c, &p.x, threads);
        let mut dual_obj = dot_par(f.b, &p.y, threads);
        let eval_bound_side = |sign: f64,
                               idx: &[usize],
                               bnd: &[f64],
                               s: &[f64],
                               z: &[f64],
                               r_out: &mut [f64]|
         -> (f64, f64) {
            if let Some(w) = par_workers(idx.len(), threads) {
                let chunk = vec_chunk(idx.len(), w);
                r_out
                    .par_chunks_mut(chunk)
                    .enumerate()
                    .map(|(ci, ch)| {
                        let base = ci * chunk;
                        let (mut loc_p, mut loc_d) = (0.0_f64, 0.0_f64);
                        for (off, rv) in ch.iter_mut().enumerate() {
                            let k = base + off;
                            let j = idx[k];
                            let bj = bnd[j];
                            let scale = 1.0 + bj.abs();
                            let r = bj - p.x[j] + sign * s[k];
                            *rv = r;
                            loc_p = loc_p
                                .max(r.abs() / scale)
                                .max((sign * (bj - p.x[j])).max(0.0) / scale);
                            loc_d += sign * bj * z[k];
                        }
                        (loc_p, loc_d)
                    })
                    .reduce(|| (0.0_f64, 0.0_f64), |a, b| (a.0.max(b.0), a.1 + b.1))
            } else {
                let (mut loc_p, mut loc_d) = (0.0_f64, 0.0_f64);
                for (k, &j) in idx.iter().enumerate() {
                    let bj = bnd[j];
                    let scale = 1.0 + bj.abs();
                    let r = bj - p.x[j] + sign * s[k];
                    r_out[k] = r;
                    loc_p = loc_p
                        .max(r.abs() / scale)
                        .max((sign * (bj - p.x[j])).max(0.0) / scale);
                    loc_d += sign * bj * z[k];
                }
                (loc_p, loc_d)
            }
        };
        let (p_lo, d_lo) = eval_bound_side(1.0, &bounds.lower, f.lower, &p.sl, &p.zl, &mut self.rl);
        let (p_hi, d_hi) =
            eval_bound_side(-1.0, &bounds.upper, f.upper, &p.su, &p.zu, &mut self.ru);
        primal = primal.max(p_lo).max(p_hi);
        dual_obj += d_lo + d_hi;
        // Fuse `rc = c - A^T y - zl + zu` and `norm(rc)` into one cache-local pass.
        let rc_norm = if let Some(w) = par_workers(self.rc.len(), threads) {
            let chunk = vec_chunk(self.rc.len(), w);
            let (lo_idx, hi_idx) = (&bounds.lower, &bounds.upper);
            self.rc
                .par_chunks_mut(chunk)
                .enumerate()
                .map(|(ci, rc_ch)| {
                    let j0 = ci * chunk;
                    let j1 = j0 + rc_ch.len();
                    if aty_slice.is_empty() {
                        for (v, &c) in rc_ch.iter_mut().zip(&f.c[j0..j1]) {
                            *v = c - *v;
                        }
                    } else {
                        for ((v, &c), &aty) in
                            rc_ch.iter_mut().zip(&f.c[j0..j1]).zip(&aty_slice[j0..j1])
                        {
                            *v = c - aty;
                        }
                    }
                    let lo0 = lo_idx.partition_point(|&j| j < j0);
                    let lo1 = lo0 + lo_idx[lo0..].partition_point(|&j| j < j1);
                    for k in lo0..lo1 {
                        rc_ch[lo_idx[k] - j0] -= p.zl[k];
                    }
                    let hi0 = hi_idx.partition_point(|&j| j < j0);
                    let hi1 = hi0 + hi_idx[hi0..].partition_point(|&j| j < j1);
                    for k in hi0..hi1 {
                        rc_ch[hi_idx[k] - j0] += p.zu[k];
                    }
                    norm(rc_ch)
                })
                .reduce(|| 0.0_f64, f64::max)
        } else {
            if aty_slice.is_empty() {
                for (v, &c) in self.rc.iter_mut().zip(f.c) {
                    *v = c - *v;
                }
            } else {
                for ((v, &c), &aty) in self.rc.iter_mut().zip(f.c).zip(aty_slice) {
                    *v = c - aty;
                }
            }
            for (k, &j) in bounds.lower.iter().enumerate() {
                self.rc[j] -= p.zl[k];
            }
            for (k, &j) in bounds.upper.iter().enumerate() {
                self.rc[j] += p.zu[k];
            }
            norm(&self.rc)
        };
        self.dual = rc_norm / self.c_scale;
        // The offset cancels from the gap and must not make a bad gap look small.
        self.gap = (primal_obj - dual_obj).abs() / (1.0 + primal_obj.abs() + dual_obj.abs());
        let pairs = bounds.lower.len() + bounds.upper.len();
        self.mu = if pairs == 0 {
            0.0
        } else {
            (dot_par(&p.sl, &p.zl, threads) + dot_par(&p.su, &p.zu, threads)) / pairs as f64
        };
        self.primal = primal;
        self.primal_obj = primal_obj + f.offset;
        self.dual_obj = dual_obj + f.offset;
    }

    fn score(&self, tol: &Tolerances) -> f64 {
        self.primal / tol.primal_tol + self.dual / tol.dual_tol + self.gap / tol.gap_tol
    }

    fn is_finite_par(&self, threads: usize) -> bool {
        finite_par(&self.rb, threads)
            && finite_par(&self.rc, threads)
            && finite_par(&self.rl, threads)
            && finite_par(&self.ru, threads)
            && finite(&[
                self.primal,
                self.dual,
                self.primal_obj,
                self.dual_obj,
                self.gap,
                self.mu,
            ])
    }
}

/// The original RHS stays intact while refinement solves for six-block defects.
struct NewtonRhs {
    rb: Vec<f64>,
    rc: Vec<f64>,
    rl: Vec<f64>,
    ru: Vec<f64>,
    cl: Vec<f64>,
    cu: Vec<f64>,
}

impl NewtonRhs {
    fn new(f: Form<'_>, bounds: &Bounds) -> Self {
        Self {
            rb: vec![0.0; f.num_rows()],
            rc: vec![0.0; f.num_vars()],
            rl: vec![0.0; bounds.lower.len()],
            ru: vec![0.0; bounds.upper.len()],
            cl: vec![0.0; bounds.lower.len()],
            cu: vec![0.0; bounds.upper.len()],
        }
    }

    fn set_linear(&mut self, r: &Residuals, threads: usize) {
        copy_slice_par(&mut self.rb, &r.rb, threads);
        copy_slice_par(&mut self.rc, &r.rc, threads);
        copy_slice_par(&mut self.rl, &r.rl, threads);
        copy_slice_par(&mut self.ru, &r.ru, threads);
    }

    fn clear_linear(&mut self, threads: usize) {
        fill_par(&mut self.rb, 0.0, threads);
        fill_par(&mut self.rc, 0.0, threads);
        fill_par(&mut self.rl, 0.0, threads);
        fill_par(&mut self.ru, 0.0, threads);
    }

    /// Eliminate the two bound and two complementarity equations, then recover
    /// their directions using the same RHS. Time only the backend solve.
    fn solve(
        &self,
        bounds: &Bounds,
        p: &Interior,
        rx: &mut [f64],
        d: &mut Interior,
        kkt: &mut dyn NewtonSystem,
        ctl: &Control<'_>,
    ) -> Result<Duration, KktError> {
        let threads = ctl.threads;
        let rx_ok = if let Some(w) = par_workers(rx.len(), threads) {
            let chunk = vec_chunk(rx.len(), w);
            let (lo_idx, hi_idx) = (&bounds.lower, &bounds.upper);
            rx.par_chunks_mut(chunk).enumerate().all(|(ci, rx_ch)| {
                let j0 = ci * chunk;
                let j1 = j0 + rx_ch.len();
                rx_ch.copy_from_slice(&self.rc[j0..j1]);
                let lo0 = lo_idx.partition_point(|&j| j < j0);
                let lo1 = lo0 + lo_idx[lo0..].partition_point(|&j| j < j1);
                for k in lo0..lo1 {
                    rx_ch[lo_idx[k] - j0] -= p.zl[k].mul_add(self.rl[k], self.cl[k]) / p.sl[k];
                }
                let hi0 = hi_idx.partition_point(|&j| j < j0);
                let hi1 = hi0 + hi_idx[hi0..].partition_point(|&j| j < j1);
                for k in hi0..hi1 {
                    rx_ch[hi_idx[k] - j0] += (-p.zu[k]).mul_add(self.ru[k], self.cu[k]) / p.su[k];
                }
                finite(rx_ch)
            })
        } else {
            rx.copy_from_slice(&self.rc);
            for (k, &j) in bounds.lower.iter().enumerate() {
                rx[j] -= p.zl[k].mul_add(self.rl[k], self.cl[k]) / p.sl[k];
            }
            for (k, &j) in bounds.upper.iter().enumerate() {
                rx[j] += (-p.zu[k]).mul_add(self.ru[k], self.cu[k]) / p.su[k];
            }
            finite(rx)
        };
        if !rx_ok {
            return Err(KktError::InaccurateSolve {
                residual: f64::INFINITY,
            });
        }
        let start = Instant::now();
        kkt.solve_direct(rx, &self.rb, &mut d.x, &mut d.y, ctl)?;
        let elapsed = start.elapsed();
        if let Some(w) = par_workers(bounds.lower.len(), threads) {
            let chunk = vec_chunk(bounds.lower.len(), w);
            d.sl.par_chunks_mut(chunk)
                .zip(d.zl.par_chunks_mut(chunk))
                .enumerate()
                .for_each(|(ci, (sl_ch, zl_ch))| {
                    let base = ci * chunk;
                    for (off, (ds, dz)) in sl_ch.iter_mut().zip(zl_ch.iter_mut()).enumerate() {
                        let k = base + off;
                        let s_step = d.x[bounds.lower[k]] - self.rl[k];
                        *ds = s_step;
                        *dz = (-p.zl[k]).mul_add(s_step, self.cl[k]) / p.sl[k];
                    }
                });
        } else {
            for (k, &j) in bounds.lower.iter().enumerate() {
                d.sl[k] = d.x[j] - self.rl[k];
                d.zl[k] = (-p.zl[k]).mul_add(d.sl[k], self.cl[k]) / p.sl[k];
            }
        }
        if let Some(w) = par_workers(bounds.upper.len(), threads) {
            let chunk = vec_chunk(bounds.upper.len(), w);
            d.su.par_chunks_mut(chunk)
                .zip(d.zu.par_chunks_mut(chunk))
                .enumerate()
                .for_each(|(ci, (su_ch, zu_ch))| {
                    let base = ci * chunk;
                    for (off, (ds, dz)) in su_ch.iter_mut().zip(zu_ch.iter_mut()).enumerate() {
                        let k = base + off;
                        let s_step = self.ru[k] - d.x[bounds.upper[k]];
                        *ds = s_step;
                        *dz = (-p.zu[k]).mul_add(s_step, self.cu[k]) / p.su[k];
                    }
                });
        } else {
            for (k, &j) in bounds.upper.iter().enumerate() {
                d.su[k] = self.ru[k] - d.x[j];
                d.zu[k] = (-p.zu[k]).mul_add(d.su[k], self.cu[k]) / p.su[k];
            }
        }
        Ok(elapsed)
    }
}

#[derive(Clone, Copy, Default)]
struct CoefficientNorms {
    sum: f64,
    max: f64,
}

impl CoefficientNorms {
    fn include(&mut self, value: f64) {
        self.sum += value.abs();
        self.max = self.max.max(value.abs());
    }
}

/// HiPO's componentwise backward error. For nearly zero equations use the
/// row norm and the direction norm instead of dividing by a tiny local scale.
#[derive(Clone, Copy, Default)]
struct BackwardError {
    local: f64,
    small: f64,
}

impl BackwardError {
    #[inline]
    fn merge(self, other: Self) -> Self {
        Self {
            local: self.local.max(other.local),
            small: self.small.max(other.small),
        }
    }

    #[inline]
    fn update(
        &mut self,
        defect: f64,
        rhs: f64,
        product: f64,
        norms: CoefficientNorms,
        direction_norm: f64,
        tau_factor: f64,
    ) {
        if !defect.is_finite() || !product.is_finite() || !rhs.is_finite() {
            self.local = f64::INFINITY;
            return;
        }
        if defect == 0.0 {
            return;
        }
        let denom = product + rhs.abs();
        if denom > tau_factor * (norms.max * direction_norm + rhs.abs()) {
            self.local = self.local.max(defect.abs() / denom);
        } else {
            self.small = self
                .small
                .max(defect.abs() / (product + norms.sum * direction_norm));
        }
    }
}

struct Refinement {
    defect: NewtonRhs,
    candidate: Interior,
    rx: Vec<f64>,
    abs_rows: Vec<f64>,
    row_norms: Vec<CoefficientNorms>,
    col_norms: Vec<CoefficientNorms>,
    csr: Option<CsrMatrix>,
    /// Reusable per-task row accumulators for parallel `NewtonRhs::residual`
    /// fallback when CSR is not materialized.
    par_rb: Vec<Vec<f64>>,
    par_ar: Vec<Vec<f64>>,
}

impl Refinement {
    fn new(f: Form<'_>, bounds: &Bounds, p: &Interior, ctl: &Control<'_>) -> Self {
        let threads = ctl.threads;
        let a = f.structural;
        let (mut row_norms, mut col_norms) = (
            vec![CoefficientNorms::default(); f.num_rows()],
            vec![CoefficientNorms::default(); f.num_vars()],
        );
        let row_tasks = spmv_row_tasks(f.num_rows(), a.cols, a.row.len(), threads);
        if row_tasks > 1 {
            let chunk_cols = a.cols.div_ceil(row_tasks);
            let m = f.num_rows();
            let partials: Vec<Vec<CoefficientNorms>> = col_norms[..a.cols]
                .par_chunks_mut(chunk_cols)
                .enumerate()
                .map(|(ci, col_ch)| {
                    let base = ci * chunk_cols;
                    let mut loc_rows = vec![CoefficientNorms::default(); m];
                    for (off, col) in col_ch.iter_mut().enumerate() {
                        let j = base + off;
                        for k in a.start[j]..a.start[j + 1] {
                            let v = a.value[k];
                            col.include(v);
                            loc_rows[a.row[k] as usize].include(v);
                        }
                    }
                    loc_rows
                })
                .collect();
            for loc in &partials {
                for (dst, src) in row_norms.iter_mut().zip(loc) {
                    dst.sum += src.sum;
                    dst.max = dst.max.max(src.max);
                }
            }
        } else {
            for (j, col) in col_norms.iter_mut().take(a.cols).enumerate() {
                for k in a.start[j]..a.start[j + 1] {
                    let v = a.value[k];
                    col.include(v);
                    row_norms[a.row[k] as usize].include(v);
                }
            }
        }
        for (k, &i) in f.logical_row.iter().enumerate() {
            col_norms[a.cols + k].include(1.0);
            row_norms[i as usize].include(1.0);
        }
        let csr = if CsrMatrix::should_build(a, threads) {
            CsrMatrix::from_csc_checked(a, ctl).ok()
        } else {
            None
        };
        Self {
            defect: NewtonRhs::new(f, bounds),
            candidate: p.clone(),
            rx: vec![0.0; f.num_vars()],
            abs_rows: vec![0.0; f.num_rows()],
            row_norms,
            col_norms,
            csr,
            par_rb: Vec::new(),
            par_ar: Vec::new(),
        }
    }
}

struct NewtonEquations<'a> {
    f: Form<'a>,
    bounds: &'a Bounds,
    p: &'a Interior,
    reg: Reg,
    options: &'a KktOptions,
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn eval_bound_residual<const UPPER: bool>(
    idx: &[usize],
    rhs_r: &[f64],
    rhs_c: &[f64],
    dx: &[f64],
    ps: &[f64],
    pz: &[f64],
    ds: &[f64],
    dz: &[f64],
    out_r: &mut [f64],
    out_c: &mut [f64],
    dir_norm: f64,
    tau: f64,
    par_workers: Option<usize>,
) -> BackwardError {
    let bound_norms = CoefficientNorms { sum: 2.0, max: 1.0 };
    let chunk_fn = |base: usize, r_ch: &mut [f64], c_ch: &mut [f64]| {
        let mut loc = BackwardError::default();
        for (off, (rv, cv)) in r_ch.iter_mut().zip(c_ch.iter_mut()).enumerate() {
            let k = base + off;
            let j = idx[k];
            let r = rhs_r[k] - if UPPER { dx[j] + ds[k] } else { dx[j] - ds[k] };
            let c = (-ps[k]).mul_add(dz[k], (-pz[k]).mul_add(ds[k], rhs_c[k]));
            (*rv, *cv) = (r, c);
            loc.update(
                r,
                rhs_r[k],
                dx[j].abs() + ds[k].abs(),
                bound_norms,
                dir_norm,
                tau,
            );
            loc.update(
                c,
                rhs_c[k],
                (pz[k] * ds[k]).abs() + (ps[k] * dz[k]).abs(),
                CoefficientNorms {
                    sum: ps[k] + pz[k],
                    max: ps[k].max(pz[k]),
                },
                dir_norm,
                tau,
            );
        }
        loc
    };
    match par_workers {
        Some(w) if !idx.is_empty() => {
            let chunk = (idx.len() / (w * 4)).clamp(256, 8192);
            out_r
                .par_chunks_mut(chunk)
                .zip(out_c.par_chunks_mut(chunk))
                .enumerate()
                .map(|(ci, (r_ch, c_ch))| chunk_fn(ci * chunk, r_ch, c_ch))
                .reduce(BackwardError::default, BackwardError::merge)
        }
        _ => chunk_fn(0, out_r, out_c),
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn eval_row_residual(
    out: &mut [f64],
    rhs: &[f64],
    delta: &[f64],
    abs_prod: &[f64],
    norms: &[CoefficientNorms],
    reg: f64,
    dir_norm: f64,
    tau: f64,
    par_workers: Option<usize>,
) -> BackwardError {
    let chunk_fn = |base: usize, ch: &mut [f64]| {
        let mut loc = BackwardError::default();
        for (off, val) in ch.iter_mut().enumerate() {
            let i = base + off;
            *val = (-reg).mul_add(delta[i], *val);
            let mut n = norms[i];
            n.include(reg);
            loc.update(
                *val,
                rhs[i],
                abs_prod[i] + (reg * delta[i]).abs(),
                n,
                dir_norm,
                tau,
            );
        }
        loc
    };
    match par_workers {
        Some(w) => {
            let chunk = (out.len() / (w * 4)).clamp(256, 8192);
            out.par_chunks_mut(chunk)
                .enumerate()
                .map(|(ci, ch)| chunk_fn(ci * chunk, ch))
                .reduce(BackwardError::default, BackwardError::merge)
        }
        None => chunk_fn(0, out),
    }
}

/// Fuse bound dual-step scatter (`-dzl` / `+dzu`) with stationarity defect
/// evaluation in one cache-local parallel pass over `rc` and `abs_cols`.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn eval_dual_col_residual(
    out: &mut [f64],
    abs_cols: &mut [f64],
    rhs: &[f64],
    dx: &[f64],
    bounds: &Bounds,
    dzl: &[f64],
    dzu: &[f64],
    norms: &[CoefficientNorms],
    reg: f64,
    dir_norm: f64,
    tau: f64,
    par_workers: Option<usize>,
) -> BackwardError {
    let (lo_idx, hi_idx) = (&bounds.lower, &bounds.upper);
    let chunk_fn = |j0: usize, rc_ch: &mut [f64], ac_ch: &mut [f64]| {
        let j1 = j0 + rc_ch.len();
        let lo0 = lo_idx.partition_point(|&j| j < j0);
        let lo1 = lo0 + lo_idx[lo0..].partition_point(|&j| j < j1);
        for k in lo0..lo1 {
            let off = lo_idx[k] - j0;
            rc_ch[off] -= dzl[k];
            ac_ch[off] += dzl[k].abs();
        }
        let hi0 = hi_idx.partition_point(|&j| j < j0);
        let hi1 = hi0 + hi_idx[hi0..].partition_point(|&j| j < j1);
        for k in hi0..hi1 {
            let off = hi_idx[k] - j0;
            rc_ch[off] += dzu[k];
            ac_ch[off] += dzu[k].abs();
        }
        let mut loc = BackwardError::default();
        for (off, (val, &ap)) in rc_ch.iter_mut().zip(ac_ch.iter()).enumerate() {
            let i = j0 + off;
            *val = reg.mul_add(dx[i], *val);
            let mut n = norms[i];
            n.include(reg);
            n.sum += 2.0;
            n.max = n.max.max(1.0);
            loc.update(*val, rhs[i], ap + (reg * dx[i]).abs(), n, dir_norm, tau);
        }
        loc
    };
    match par_workers {
        Some(w) => {
            let chunk = (out.len() / (w * 4)).clamp(256, 8192);
            out.par_chunks_mut(chunk)
                .zip(abs_cols.par_chunks_mut(chunk))
                .enumerate()
                .map(|(ci, (rc_ch, ac_ch))| chunk_fn(ci * chunk, rc_ch, ac_ch))
                .reduce(BackwardError::default, BackwardError::merge)
        }
        None => chunk_fn(0, out, abs_cols),
    }
}

impl NewtonRhs {
    /// Evaluate rhs - K*d and its backward error in the original six equations.
    /// Accumulate both sparse products and both absolute products in one CSC pass
    /// (or lock-free CSR+CSC passes when a CSR copy is materialized).
    #[allow(clippy::too_many_arguments)]
    fn residual(
        &mut self,
        equations: &NewtonEquations<'_>,
        d: &Interior,
        rhs: &Self,
        abs_rows: &mut [f64],
        abs_cols: &mut [f64],
        row_norms: &[CoefficientNorms],
        col_norms: &[CoefficientNorms],
        csr: Option<&CsrMatrix>,
        par_rb: &mut Vec<Vec<f64>>,
        par_ar: &mut Vec<Vec<f64>>,
        threads: usize,
    ) -> f64 {
        let NewtonEquations {
            f, bounds, p, reg, ..
        } = equations;
        let dir_norm = [&d.x, &d.y, &d.sl, &d.su, &d.zl, &d.zu]
            .into_iter()
            .map(|v| norm_par(v, threads))
            .fold(0.0, f64::max);
        let tau = 1e-13 * (5.0 * f.num_vars() as f64 + f.num_rows() as f64);
        let (a, m) = (f.structural, f.num_rows());
        if threads > 1
            && let Some(csr) = csr
        {
            let w = threads.min(rayon::current_num_threads()).max(1);
            let col_chunk = (a.cols / (w * 4)).clamp(64, 4096);
            let row_chunks = split_row_chunks_mut2(&mut self.rb, abs_rows, &csr.row_chunks);
            let rc_slice = &mut self.rc[..a.cols];
            rayon::join(
                || {
                    row_chunks.into_par_iter().for_each(|(r0, rb_ch, ar_ch)| {
                        for (off, (rb_i, ar_i)) in
                            rb_ch.iter_mut().zip(ar_ch.iter_mut()).enumerate()
                        {
                            let i = r0 + off;
                            let (mut r, mut ar) = (rhs.rb[i], 0.0);
                            let (s, e) = (csr.row_ptr[i], csr.row_ptr[i + 1]);
                            for (&j, &val) in csr.col_idx[s..e].iter().zip(&csr.value[s..e]) {
                                let dxj = d.x[j as usize];
                                r = (-val).mul_add(dxj, r);
                                ar += (val * dxj).abs();
                            }
                            (*rb_i, *ar_i) = (r, ar);
                        }
                    });
                },
                || {
                    rc_slice
                        .par_chunks_mut(col_chunk)
                        .zip(abs_cols[..a.cols].par_chunks_mut(col_chunk))
                        .enumerate()
                        .for_each(|(ci, (rc_ch, ac_ch))| {
                            let base = ci * col_chunk;
                            for (off, (rc_j, ac_j)) in
                                rc_ch.iter_mut().zip(ac_ch.iter_mut()).enumerate()
                            {
                                let j = base + off;
                                let (mut rc_v, mut ac_v) = (rhs.rc[j], 0.0);
                                for k in a.start[j]..a.start[j + 1] {
                                    let (i, val) = (a.row[k] as usize, a.value[k]);
                                    rc_v = (-val).mul_add(d.y[i], rc_v);
                                    ac_v += (val * d.y[i]).abs();
                                }
                                (*rc_j, *ac_j) = (rc_v, ac_v);
                            }
                        });
                },
            );
        } else {
            copy_slice_par(&mut self.rb, &rhs.rb, threads);
            copy_slice_par(&mut self.rc[..a.cols], &rhs.rc[..a.cols], threads);
            fill_par(abs_rows, 0.0, threads);
            fill_par(&mut abs_cols[..a.cols], 0.0, threads);
            let row_tasks = spmv_row_tasks(m, a.cols, a.row.len(), threads);
            if row_tasks > 1 {
                let chunk_cols = a.cols.div_ceil(row_tasks);
                let n_chunks = a.cols.div_ceil(chunk_cols);
                if par_rb.len() < n_chunks {
                    par_rb.resize_with(n_chunks, || vec![0.0; m]);
                }
                if par_ar.len() < n_chunks {
                    par_ar.resize_with(n_chunks, || vec![0.0; m]);
                }
                self.rc[..a.cols]
                    .par_chunks_mut(chunk_cols)
                    .zip(abs_cols[..a.cols].par_chunks_mut(chunk_cols))
                    .zip(par_rb[..n_chunks].par_iter_mut())
                    .zip(par_ar[..n_chunks].par_iter_mut())
                    .enumerate()
                    .for_each(|(ci, (((rc_ch, ac_ch), rb_loc), ar_loc))| {
                        let base = ci * chunk_cols;
                        rb_loc.fill(0.0);
                        ar_loc.fill(0.0);
                        for (off, (rc_j, ac_j)) in
                            rc_ch.iter_mut().zip(ac_ch.iter_mut()).enumerate()
                        {
                            let j = base + off;
                            let (dxj, mut rc_v, mut ac_v) = (d.x[j], *rc_j, *ac_j);
                            for k in a.start[j]..a.start[j + 1] {
                                let (i, val) = (a.row[k] as usize, a.value[k]);
                                rb_loc[i] = (-val).mul_add(dxj, rb_loc[i]);
                                rc_v = (-val).mul_add(d.y[i], rc_v);
                                ar_loc[i] += (val * dxj).abs();
                                ac_v += (val * d.y[i]).abs();
                            }
                            (*rc_j, *ac_j) = (rc_v, ac_v);
                        }
                    });
                for (rb_loc, ar_loc) in par_rb[..n_chunks].iter().zip(&par_ar[..n_chunks]) {
                    add(&mut self.rb, rb_loc, 1.0);
                    add(abs_rows, ar_loc, 1.0);
                }
            } else {
                for j in 0..a.cols {
                    let dxj = d.x[j];
                    for k in a.start[j]..a.start[j + 1] {
                        let (i, val) = (a.row[k] as usize, a.value[k]);
                        self.rb[i] = (-val).mul_add(dxj, self.rb[i]);
                        self.rc[j] = (-val).mul_add(d.y[i], self.rc[j]);
                        abs_rows[i] += (val * dxj).abs();
                        abs_cols[j] += (val * d.y[i]).abs();
                    }
                }
            }
        }
        for (k, &i) in f.logical_row.iter().enumerate() {
            let (j, i) = (a.cols + k, i as usize);
            self.rb[i] -= d.x[j];
            self.rc[j] = rhs.rc[j] - d.y[i];
            abs_rows[i] += d.x[j].abs();
            abs_cols[j] = d.y[i].abs();
        }
        let par_w = par_workers(m + f.num_vars(), threads);
        let e_rb = eval_row_residual(
            &mut self.rb,
            &rhs.rb,
            &d.y,
            abs_rows,
            row_norms,
            reg.dual,
            dir_norm,
            tau,
            par_workers(m, threads),
        );
        let e_lo = eval_bound_residual::<false>(
            &bounds.lower,
            &rhs.rl,
            &rhs.cl,
            &d.x,
            &p.sl,
            &p.zl,
            &d.sl,
            &d.zl,
            &mut self.rl,
            &mut self.cl,
            dir_norm,
            tau,
            par_w,
        );
        let e_hi = eval_bound_residual::<true>(
            &bounds.upper,
            &rhs.ru,
            &rhs.cu,
            &d.x,
            &p.su,
            &p.zu,
            &d.su,
            &d.zu,
            &mut self.ru,
            &mut self.cu,
            dir_norm,
            tau,
            par_w,
        );
        let e_rc = eval_dual_col_residual(
            &mut self.rc,
            abs_cols,
            &rhs.rc,
            &d.x,
            bounds,
            &d.zl,
            &d.zu,
            col_norms,
            reg.primal,
            dir_norm,
            tau,
            par_w,
        );
        let err = e_rb.merge(e_lo).merge(e_hi).merge(e_rc);
        err.local + err.small
    }
}

impl Refinement {
    fn direction(
        &mut self,
        equations: &NewtonEquations<'_>,
        rhs: &NewtonRhs,
        d: &mut Interior,
        kkt: &mut dyn NewtonSystem,
        ctl: &Control<'_>,
        ref_tol: f64,
        inaccurate_tol: f64,
    ) -> Result<Duration, KktError> {
        self.direction_with_steps(
            equations,
            rhs,
            d,
            kkt,
            ctl,
            equations.options.max_refinement_steps,
            ref_tol,
            inaccurate_tol,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn direction_with_steps(
        &mut self,
        equations: &NewtonEquations<'_>,
        rhs: &NewtonRhs,
        d: &mut Interior,
        kkt: &mut dyn NewtonSystem,
        ctl: &Control<'_>,
        max_steps: usize,
        ref_tol: f64,
        inaccurate_tol: f64,
    ) -> Result<Duration, KktError> {
        let NewtonEquations { bounds, p, .. } = equations;
        let elapsed = rhs.solve(bounds, p, &mut self.rx, d, kkt, ctl)?;
        let (mut previous, mut best_omega) = (f64::INFINITY, f64::INFINITY);
        for pass in 0..=max_steps {
            if ctl.is_stopped() {
                return Err(KktError::Interrupted);
            }
            let trial = if pass == 0 { &*d } else { &self.candidate };
            let omega = self.defect.residual(
                equations,
                trial,
                rhs,
                &mut self.abs_rows,
                &mut self.rx,
                &self.row_norms,
                &self.col_norms,
                self.csr.as_ref(),
                &mut self.par_rb,
                &mut self.par_ar,
                ctl.threads,
            );
            if pass == 0 && !omega.is_finite() {
                return Err(KktError::InaccurateSolve { residual: omega });
            }
            if omega >= previous || !omega.is_finite() {
                break;
            }
            best_omega = omega;
            if pass > 0 {
                std::mem::swap(d, &mut self.candidate);
            }
            if omega <= ref_tol || pass == max_steps {
                break;
            }
            // If refinement has already reached an acceptable backward error and
            // is making less than 2x progress, stop rather than spending extra
            // triangular solves and 6-block SpMVs at the conditioning floor.
            // Preserve full refinement passes when the caller requests strict
            // `ref_tol < 1e-10` (e.g. tight-tolerance or nearly-dependent LPs).
            if pass > 0 && ref_tol >= 1e-10 && omega > 0.5 * previous && omega <= inaccurate_tol {
                break;
            }
            previous = omega;
            self.defect
                .solve(bounds, p, &mut self.rx, &mut self.candidate, kkt, ctl)?;
            add_interior_par(&mut self.candidate, d, 1.0, 1.0, ctl.threads);
        }
        // Trigger barrier regularization retry when 6-block backward error
        // remains > inaccurate_tol after outer refinement (1e-8 for crossover,
        // scaled up to 1e-6 for pure-interior fast profiles).
        if max_steps > 0 && best_omega > inaccurate_tol {
            return Err(KktError::InaccurateSolve {
                residual: best_omega,
            });
        }
        // Proximal iterative refinement (Friedlander-Orban): on main direction
        // solves (`max_steps > 1`) when escalated regularization is active
        // (`reg >= 1e-8`), refine against the unregularized 6-block system
        // using the existing regularized factor. Accept updates strictly while
        // the unregularized backward error drops by at least 2x (safe and fast
        // on singular / rank-deficient LPs where unregularized error stalls).
        if max_steps > 1 && (equations.reg.primal >= 1e-8 || equations.reg.dual >= 1e-8) {
            let unreg_tol = equations.options.refinement_tol.min(ref_tol);
            let unreg_eq = NewtonEquations {
                reg: Reg {
                    primal: 0.0,
                    dual: 0.0,
                },
                ..*equations
            };
            let mut best_u = self.defect.residual(
                &unreg_eq,
                d,
                rhs,
                &mut self.abs_rows,
                &mut self.rx,
                &self.row_norms,
                &self.col_norms,
                self.csr.as_ref(),
                &mut self.par_rb,
                &mut self.par_ar,
                ctl.threads,
            );
            let prox_passes = max_steps.min(3);
            let mut prev_u = best_u;
            for _ in 0..prox_passes {
                if !best_u.is_finite() || best_u <= unreg_tol || ctl.is_stopped() {
                    break;
                }
                if self
                    .defect
                    .solve(bounds, p, &mut self.rx, &mut self.candidate, kkt, ctl)
                    .is_err()
                {
                    break;
                }
                add_interior_par(&mut self.candidate, d, 1.0, 1.0, ctl.threads);
                let omega_u = self.defect.residual(
                    &unreg_eq,
                    &self.candidate,
                    rhs,
                    &mut self.abs_rows,
                    &mut self.rx,
                    &self.row_norms,
                    &self.col_norms,
                    self.csr.as_ref(),
                    &mut self.par_rb,
                    &mut self.par_ar,
                    ctl.threads,
                );
                if !omega_u.is_finite() || omega_u >= best_u {
                    break;
                }
                std::mem::swap(d, &mut self.candidate);
                best_u = omega_u;
                if best_u > 0.75 * prev_u {
                    break;
                }
                prev_u = best_u;
            }
        }
        Ok(elapsed)
    }
}

/// Keep the paired variable of the first bound hit so damping can depend on
/// the complementarity left at that bound after the opposite step.
#[derive(Clone, Copy)]
struct Blocker {
    alpha: f64,
    value: f64,
    partner: f64,
    partner_delta: f64,
}

impl Blocker {
    #[inline]
    fn merge(a: Self, b: Self) -> Self {
        // Keep the tighter step; on ties preserve the later element to match
        // the sequential `>=` tie-break.
        if b.value > 0.0 && (a.value == 0.0 || b.alpha <= a.alpha) {
            b
        } else {
            a
        }
    }

    fn find_side(v: &[f64], dv: &[f64], partner: &[f64], dp: &[f64], mut hit: Self) -> Self {
        for (i, (&v, &dv)) in v.iter().zip(dv).enumerate() {
            if dv < 0.0 && -hit.alpha * dv >= v {
                hit = Self {
                    alpha: -v / dv,
                    value: v,
                    partner: partner[i],
                    partner_delta: dp[i],
                };
            }
        }
        hit
    }

    fn find_par(sides: [(&[f64], &[f64], &[f64], &[f64]); 2], threads: usize) -> Self {
        let init = Self {
            alpha: 1.0,
            value: 0.0,
            partner: 0.0,
            partner_delta: 0.0,
        };
        let mut hit = init;
        for (v, dv, partner, dp) in sides {
            if let Some(w) = par_workers(v.len(), threads) {
                let chunk = vec_chunk(v.len(), w);
                let side_hit = v
                    .par_chunks(chunk)
                    .zip(dv.par_chunks(chunk))
                    .zip(partner.par_chunks(chunk))
                    .zip(dp.par_chunks(chunk))
                    .map(|(((vc, dvc), pc), dpc)| Self::find_side(vc, dvc, pc, dpc, init))
                    .reduce(|| init, Self::merge);
                hit = Self::merge(hit, side_hit);
            } else {
                hit = Self::find_side(v, dv, partner, dp, hit);
            }
        }
        hit
    }

    fn damped(self, other_alpha: f64, target: f64) -> f64 {
        if self.value == 0.0 {
            return 1.0;
        }
        let partner = other_alpha
            .mul_add(self.partner_delta, self.partner)
            .max(0.0);
        // Leave a small share of the predicted mean product at the blocker.
        // Limit the backoff to 5%, even if both sides hit the same bound.
        let backoff = if target == 0.0 {
            1e-8
        } else if partner == 0.0 {
            0.05
        } else {
            (target / self.value / partner).clamp(1e-8, 0.05)
        };
        self.alpha * (1.0 - backoff)
    }
}

fn blockers_par(p: &Interior, d: &Interior, threads: usize) -> (Blocker, Blocker) {
    (
        Blocker::find_par(
            [(&p.sl, &d.sl, &p.zl, &d.zl), (&p.su, &d.su, &p.zu, &d.zu)],
            threads,
        ),
        Blocker::find_par(
            [(&p.zl, &d.zl, &p.sl, &d.sl), (&p.zu, &d.zu, &p.su, &d.su)],
            threads,
        ),
    )
}

fn trial_mu_par(p: &Interior, d: &Interior, ap: f64, ad: f64, threads: usize) -> f64 {
    let count = p.sl.len() + p.su.len();
    if count == 0 {
        return 0.0;
    }
    let side_sum = |s: &[f64], z: &[f64], ds: &[f64], dz: &[f64]| -> f64 {
        if let Some(w) = par_workers(s.len(), threads) {
            let chunk = vec_chunk(s.len(), w);
            s.par_chunks(chunk)
                .zip(z.par_chunks(chunk))
                .zip(ds.par_chunks(chunk))
                .zip(dz.par_chunks(chunk))
                .map(|(((sc, zc), dsc), dzc)| {
                    sc.iter()
                        .zip(zc)
                        .zip(dsc.iter().zip(dzc))
                        .map(|((s, z), (ds, dz))| {
                            ap.mul_add(*ds, *s).max(0.0) * ad.mul_add(*dz, *z).max(0.0)
                        })
                        .sum::<f64>()
                })
                .sum()
        } else {
            s.iter()
                .zip(z)
                .zip(ds.iter().zip(dz))
                .map(|((s, z), (ds, dz))| {
                    ap.mul_add(*ds, *s).max(0.0) * ad.mul_add(*dz, *z).max(0.0)
                })
                .sum()
        }
    };
    (side_sum(&p.sl, &p.zl, &d.sl, &d.zl) + side_sum(&p.su, &p.zu, &d.su, &d.zu)) / count as f64
}

/// Update `a[i] += weight * b[i]` using runtime-dispatched bit-exact SIMD.
fn add(a: &mut [f64], b: &[f64], weight: f64) {
    SIMD_ARCH.dispatch(SimdAdd(a, b, weight));
}

fn add_par(a: &mut [f64], b: &[f64], weight: f64, threads: usize) {
    if let Some(w) = par_workers(a.len(), threads) {
        let chunk = vec_chunk(a.len(), w);
        a.par_chunks_mut(chunk)
            .zip(b.par_chunks(chunk))
            .for_each(|(ac, bc)| add(ac, bc, weight));
    } else {
        add(a, b, weight);
    }
}

fn add_interior_par(dst: &mut Interior, src: &Interior, wp: f64, wd: f64, threads: usize) {
    add_par(&mut dst.x, &src.x, wp, threads);
    add_par(&mut dst.sl, &src.sl, wp, threads);
    add_par(&mut dst.su, &src.su, wp, threads);
    add_par(&mut dst.y, &src.y, wd, threads);
    add_par(&mut dst.zl, &src.zl, wd, threads);
    add_par(&mut dst.zu, &src.zu, wd, threads);
}

#[allow(clippy::too_many_arguments)]
fn centrality_rhs_par(
    s: &[f64],
    z: &[f64],
    ds: &[f64],
    dz: &[f64],
    ap: f64,
    ad: f64,
    target: f64,
    out: &mut [f64],
    threads: usize,
) {
    let chunk_fn = |sc: &[f64], zc: &[f64], dsc: &[f64], dzc: &[f64], oc: &mut [f64]| {
        for (i, v) in oc.iter_mut().enumerate() {
            let slack = ap.mul_add(dsc[i], sc[i]);
            let dual = ad.mul_add(dzc[i], zc[i]);
            // The lookahead can cross both boundaries. A positive product of
            // two negative components must not trigger a downward correction.
            let product = if slack < 0.0 && dual < 0.0 {
                0.0
            } else {
                slack * dual
            };
            // Limit removal of large products, following HiPO's MCC safeguard.
            *v = (product.clamp(0.1 * target, 10.0 * target) - product).max(-10.0 * target);
        }
    };
    if let Some(w) = par_workers(out.len(), threads) {
        let chunk = vec_chunk(out.len(), w);
        out.par_chunks_mut(chunk)
            .zip(s.par_chunks(chunk))
            .zip(z.par_chunks(chunk))
            .zip(ds.par_chunks(chunk))
            .zip(dz.par_chunks(chunk))
            .for_each(|((((oc, sc), zc), dsc), dzc)| chunk_fn(sc, zc, dsc, dzc, oc));
    } else {
        chunk_fn(s, z, ds, dz, out);
    }
}

/// Legacy wall-clock helper retained for unit-test coverage.
#[cfg(test)]
fn corrector_budget(factor: Duration, solve: Duration, refinements: usize, limit: usize) -> usize {
    if limit == 0 {
        return 0;
    }
    if solve.is_zero() {
        return 1;
    }
    let ratio = factor.as_secs_f64() / solve.as_secs_f64();
    ((ratio / (1.0 + refinements as f64 / 2.0) - 1.0).floor() as usize).clamp(1, limit)
}

/// Deterministic Gondzio MCC budget derived from a HiPO-style factorization-to-solve
/// work ratio (`Solver.cpp:1500-1536`, `Parameters.h:17`) without wall-clock timings.
///
/// By Cauchy-Schwarz, sparse Cholesky/LDL^T factorization performs at least
/// `2 * nnz_l * (nnz_l / dim)` scalar FLOPs (`sum_j c_j^2 >= nnz_l^2 / dim`), while
/// a forward+backward triangular solve scales as `2 * nnz_l`. Under supernodal
/// BLAS-3 factorization vs BLAS-2 triangular solves and fast unrefined MCC passes,
/// scaling linearly with `est_factor_flops / (2 * nnz_l)` keeps cheap factors at
/// `2..=4` correctors (protecting light M240 problems) while allowing up to
/// `HIPO_MAX_CORRECTORS` (`10`) correctors on heavy-factor KKT systems.
fn deterministic_corrector_budget(stats: FactorStats, dim: usize, limit: usize) -> usize {
    if limit == 0 {
        return 0;
    }
    if stats.nnz_l == 0 || dim == 0 {
        return limit;
    }
    let nnz_l = stats.nnz_l as f64;
    let factor_flops = if stats.factor_flops > 0.0 && stats.factor_flops.is_finite() {
        stats.factor_flops
    } else {
        // Fallback Cauchy-Schwarz lower bound `2 * nnz(L)^2 / dim` when exact
        // symbolic FLOPs are not provided (e.g. unit-test mock systems).
        2.0 * nnz_l * (nnz_l / dim as f64)
    };
    // HiPO `Solver::chooseNumberOfCorrectors()` (`Solver.cpp:1505-1531`):
    //   alpha = 1 / 112 (empirical BLAS-3 factor throughput vs BLAS-2 solve),
    //   ratio = alpha * factor_flops / (2 * nnz_l),
    //   k = floor(ratio / (1 + kRefineMaxIter / 2))  (kRefineMaxIter = 3 => 2.5).
    // Combined denominator = 2 * 112 * 2.5 = 560 * nnz_l so cheap/medium factors
    // keep 1-2 correctors (never bloating triangular-solve-heavy LPs) while truly
    // factor-dominated dense-front KKT systems scale smoothly up to 10.
    const HIPO_SOLVE_WEIGHT: f64 = 2.0 * 112.0 * 2.5;
    let effective_limit = if limit >= 4 {
        limit.max(HIPO_MAX_CORRECTORS)
    } else {
        limit
    };
    let k = (factor_flops / (HIPO_SOLVE_WEIGHT * nnz_l)).floor() as usize;
    k.clamp(1.min(effective_limit), effective_limit)
}

#[allow(clippy::too_many_arguments)]
fn correctors(
    equations: &NewtonEquations<'_>,
    refinement: &mut Refinement,
    d: &mut Interior,
    correction: &mut Interior,
    rhs: &mut NewtonRhs,
    target: f64,
    budget: usize,
    res_scale: f64,
    tol_min: f64,
    ref_tol: f64,
    inaccurate_tol: f64,
    kkt: &mut dyn NewtonSystem,
    ctl: &Control<'_>,
) -> Result<(), KktError> {
    let p = equations.p;
    let threads = ctl.threads;
    rhs.clear_linear(threads);
    let (bp, bd) = blockers_par(p, d, threads);
    let (mut ap, mut ad) = (bp.alpha, bd.alpha);
    for _ in 0..budget {
        if ap >= 0.95 && ad >= 0.95 {
            break;
        }
        // A short blocked step can leave much larger products than sigma*mu.
        // Measure the neighborhood at the feasible step before looking ahead.
        let target = target.max(0.1 * trial_mu_par(p, d, ap, ad, threads));
        // Adaptive lookahead beyond the current blocker: avoid huge overshoots
        // when `ap` or `ad` is tiny, while probing smoothly up to +0.25 when
        // taking moderate steps.
        let lookahead = |a: f64| (a + (0.25 * a + 0.08).clamp(0.08, 0.25)).min(1.0);
        let (tp, td) = (lookahead(ap), lookahead(ad));
        centrality_rhs_par(
            &p.sl,
            &p.zl,
            &d.sl,
            &d.zl,
            tp,
            td,
            target,
            &mut rhs.cl,
            threads,
        );
        centrality_rhs_par(
            &p.su,
            &p.zu,
            &d.su,
            &d.zu,
            tp,
            td,
            target,
            &mut rhs.cu,
            threads,
        );
        // Optional Gondzio centrality correctors only perturb complementarity
        // (`rb = rc = rl = ru = 0`) and are line-searched on step-size gain.
        // On standard-tolerance LPs (`tol_min >= 1e-8`) with normal
        // regularization (`< 1e-6`), skip the expensive 6-block residual SpMV
        // and iterative refinement on MCC—a single triangular solve plus
        // finiteness and magnitude-ratio guards is 2-3x faster per corrector.
        // Keep the backward-error check for tight-tolerance solves or under
        // emergency regularization (`>= 1e-6`).
        let fast_mcc = tol_min >= 1e-8
            && equations.reg.primal < 1e-6
            && equations.reg.dual < 1e-7
            && !(res_scale < 1e-6 && equations.reg.primal >= 1e-8);
        if fast_mcc {
            match rhs.solve(
                equations.bounds,
                p,
                &mut refinement.rx,
                correction,
                kkt,
                ctl,
            ) {
                Err(KktError::InaccurateSolve { .. }) => break,
                result => {
                    result?;
                }
            }
            if !(finite_par(&correction.x, threads)
                && finite_par(&correction.y, threads)
                && finite_par(&correction.sl, threads)
                && finite_par(&correction.su, threads)
                && finite_par(&correction.zl, threads)
                && finite_par(&correction.zu, threads))
            {
                break;
            }
            let cx = norm_par(&correction.x, threads);
            let cy = norm_par(&correction.y, threads);
            let dx_lim = 1e4 * (1.0 + norm_par(&d.x, threads));
            let dy_lim = 1e4 * (1.0 + norm_par(&d.y, threads));
            if cx > dx_lim || cy > dy_lim {
                break;
            }
        } else {
            let corr_steps = equations.options.max_refinement_steps.min(1);
            let tol_cap = if tol_min < 1e-8 {
                (tol_min * 1e3).max(inaccurate_tol)
            } else {
                1e-3
            };
            let corr_inacc_tol = inaccurate_tol
                .max((res_scale * 0.1).clamp(1e-4, 1e-3))
                .min(tol_cap);
            let corr_ref_tol = ref_tol
                .max(if tol_min < 1e-8 {
                    (res_scale * 0.01).clamp(1e-7, 1e-5)
                } else {
                    1e-4
                })
                .min(corr_inacc_tol);
            match refinement.direction_with_steps(
                equations,
                rhs,
                correction,
                kkt,
                ctl,
                corr_steps,
                corr_ref_tol,
                corr_inacc_tol,
            ) {
                // This solve is optional. The accepted predictor-corrector direction
                // still uses the current factors and satisfies the linear equations.
                Err(KktError::InaccurateSolve { .. }) => break,
                result => {
                    result?;
                }
            }
        }
        // Evaluate all 6 candidate weights in a single fused scan over each vector.
        let weights = [1.0, 0.75, 0.5, 0.25, 0.1, ap * ad];
        let (mut cp_all, mut cd_all) = ([1.0_f64; 6], [1.0_f64; 6]);
        let scan_slice = |v: &[f64], dv: &[f64], dc: &[f64], alphas: &mut [f64; 6]| {
            for ((&v, &dv), &dc) in v.iter().zip(dv).zip(dc) {
                for idx in 0..6 {
                    let step = weights[idx].mul_add(dc, dv);
                    if -alphas[idx] * step > v {
                        alphas[idx] = -v / step;
                    }
                }
            }
        };
        let fused_scan = |v: &[f64], dv: &[f64], dc: &[f64], alphas: &mut [f64; 6]| {
            if let Some(w) = par_workers(v.len(), threads) {
                let chunk = vec_chunk(v.len(), w);
                let loc = v
                    .par_chunks(chunk)
                    .zip(dv.par_chunks(chunk))
                    .zip(dc.par_chunks(chunk))
                    .map(|((vc, dvc), dcc)| {
                        let mut a = [1.0_f64; 6];
                        scan_slice(vc, dvc, dcc, &mut a);
                        a
                    })
                    .reduce(
                        || [1.0_f64; 6],
                        |a, b| std::array::from_fn(|i| a[i].min(b[i])),
                    );
                for i in 0..6 {
                    alphas[i] = alphas[i].min(loc[i]);
                }
            } else {
                scan_slice(v, dv, dc, alphas);
            }
        };
        fused_scan(&p.sl, &d.sl, &correction.sl, &mut cp_all);
        fused_scan(&p.su, &d.su, &correction.su, &mut cp_all);
        fused_scan(&p.zl, &d.zl, &correction.zl, &mut cd_all);
        fused_scan(&p.zu, &d.zu, &correction.zu, &mut cd_all);
        let (mut wp, mut wd, mut best_ap, mut best_ad) = (0.0, 0.0, ap, ad);
        for (idx, &w) in weights.iter().enumerate() {
            if cp_all[idx] > best_ap && cp_all[idx] >= 1.01 * ap {
                (best_ap, wp) = (cp_all[idx], w);
            }
            if cd_all[idx] > best_ad && cd_all[idx] >= 1.01 * ad {
                (best_ad, wd) = (cd_all[idx], w);
            }
            if best_ap == 1.0 && best_ad == 1.0 {
                break;
            }
        }
        if wp == 0.0 && wd == 0.0 {
            break;
        }
        add_interior_par(d, correction, wp, wd, threads);
        let good_gain = best_ap >= ap + 0.01
            || best_ad >= ad + 0.01
            || best_ap >= 1.05 * ap
            || best_ad >= 1.05 * ad;
        (ap, ad) = (best_ap, best_ad);
        if !good_gain {
            break;
        }
    }
    Ok(())
}

/// Backtrack each component before changing the accepted iterate. This also
/// checks x/y for overflow, which positivity checks on bound pairs cannot catch.
fn update(p: &mut Interior, d: &Interior, trial: &mut Interior, threads: usize) -> bool {
    let (bp, bd) = blockers_par(p, d, threads);
    let target = if bp.value > 0.0 || bd.value > 0.0 {
        0.1 * trial_mu_par(p, d, bp.alpha, bd.alpha, threads)
    } else {
        0.0
    };
    let (mut ap, mut ad) = (bp.damped(bd.alpha, target), bd.damped(bp.alpha, target));
    let stage = |out: &mut [f64], v: &[f64], d: &[f64], alpha: f64, strict: bool| {
        if let Some(w) = par_workers(out.len(), threads) {
            let chunk = vec_chunk(out.len(), w);
            out.par_chunks_mut(chunk)
                .zip(v.par_chunks(chunk))
                .zip(d.par_chunks(chunk))
                .all(|((oc, vc), dc)| {
                    oc.iter_mut().zip(vc).zip(dc).all(|((out, v), d)| {
                        *out = alpha.mul_add(*d, *v);
                        out.is_finite() && (!strict || *out > 0.0)
                    })
                })
        } else {
            out.iter_mut().zip(v).zip(d).all(|((out, v), d)| {
                *out = alpha.mul_add(*d, *v);
                out.is_finite() && (!strict || *out > 0.0)
            })
        }
    };
    for _ in 0..32 {
        let p_ok = stage(&mut trial.x, &p.x, &d.x, ap, false)
            && stage(&mut trial.sl, &p.sl, &d.sl, ap, true)
            && stage(&mut trial.su, &p.su, &d.su, ap, true);
        let d_ok = stage(&mut trial.y, &p.y, &d.y, ad, false)
            && stage(&mut trial.zl, &p.zl, &d.zl, ad, true)
            && stage(&mut trial.zu, &p.zu, &d.zu, ad, true);
        if p_ok && d_ok && ap > 0.0 && ad > 0.0 {
            std::mem::swap(p, trial);
            return true;
        }
        if !p_ok {
            ap *= 0.5;
        }
        if !d_ok {
            ad *= 0.5;
        }
    }
    false
}

/// Certificate checks borrow the spare direction's x/y buffers. Absolute
/// product scales are needed only after the objective or Farkas margin passes.
struct CertificateWork<'a> {
    x: &'a mut [f64],
    y: &'a mut [f64],
    scales: &'a mut [f64],
}

fn normalize_vec_par(candidate: &[f64], out: &mut [f64], threads: usize) -> Option<f64> {
    let scale = norm_par(candidate, threads);
    if !scale.is_finite() || scale == 0.0 {
        return None;
    }
    if let Some(w) = par_workers(out.len(), threads) {
        let chunk = vec_chunk(out.len(), w);
        out.par_chunks_mut(chunk)
            .zip(candidate.par_chunks(chunk))
            .for_each(|(oc, cc)| {
                for (o, &v) in oc.iter_mut().zip(cc) {
                    *o = v / scale;
                }
            });
    } else {
        for (o, &v) in out.iter_mut().zip(candidate) {
            *o = v / scale;
        }
    }
    Some(scale)
}

/// Validate a Farkas multiplier in the supplied (unregularized) LP. Choosing
/// bound multipliers from -E^T y removes cancellation between large z_l/z_u.
#[cfg_attr(not(test), allow(dead_code))]
fn primal_certificate(
    f: Form<'_>,
    bounds: &Bounds,
    candidate: &[f64],
    tol: f64,
    work: &mut CertificateWork<'_>,
    threads: usize,
) -> bool {
    primal_certificate_with_aty(f, bounds, candidate, tol, work, false, threads)
}

fn primal_certificate_with_aty(
    f: Form<'_>,
    bounds: &Bounds,
    candidate: &[f64],
    tol: f64,
    work: &mut CertificateWork<'_>,
    precomputed_aty_in_work_x: bool,
    threads: usize,
) -> bool {
    let Some(scale) = normalize_vec_par(candidate, work.y, threads) else {
        return false;
    };
    let (y, st) = (&*work.y, &mut *work.x);
    let reused_aty = if precomputed_aty_in_work_x && scale <= 1e100 {
        if let Some(w) = par_workers(st.len(), threads) {
            let chunk = vec_chunk(st.len(), w);
            st.par_chunks_mut(chunk).all(|ch| {
                let mut ok = true;
                for v in ch {
                    *v /= scale;
                    ok &= v.is_finite();
                }
                ok
            })
        } else {
            let mut ok = true;
            for v in st.iter_mut() {
                *v /= scale;
                ok &= v.is_finite();
            }
            ok
        }
    } else {
        false
    };
    if !reused_aty {
        transpose_par(f, y, st, threads);
    }
    let mut margin = dot_par(f.b, y, threads);
    let mut mag: f64 = if let Some(w) = par_workers(f.b.len(), threads) {
        let chunk = vec_chunk(f.b.len(), w);
        f.b.par_chunks(chunk)
            .zip(y.par_chunks(chunk))
            .map(|(bc, yc)| SIMD_ARCH.dispatch(SimdAbsDot(bc, yc)))
            .sum()
    } else {
        SIMD_ARCH.dispatch(SimdAbsDot(f.b, y))
    };
    if let Some(w) = par_workers(st.len(), threads) {
        let chunk = vec_chunk(st.len(), w);
        let (lo_idx, hi_idx) = (&bounds.lower, &bounds.upper);
        let (b_margin, b_mag) = st
            .par_chunks_mut(chunk)
            .enumerate()
            .map(|(ci, st_ch)| {
                let j0 = ci * chunk;
                let j1 = j0 + st_ch.len();
                let (mut loc_margin, mut loc_mag) = (0.0_f64, 0.0_f64);
                let lo0 = lo_idx.partition_point(|&j| j < j0);
                let lo1 = lo0 + lo_idx[lo0..].partition_point(|&j| j < j1);
                for &j in &lo_idx[lo0..lo1] {
                    let s = &mut st_ch[j - j0];
                    let z = (-*s).max(0.0);
                    loc_margin += f.lower[j] * z;
                    loc_mag += (f.lower[j] * z).abs();
                    *s += z;
                }
                let hi0 = hi_idx.partition_point(|&j| j < j0);
                let hi1 = hi0 + hi_idx[hi0..].partition_point(|&j| j < j1);
                for &j in &hi_idx[hi0..hi1] {
                    let s = &mut st_ch[j - j0];
                    let z = (*s).max(0.0);
                    loc_margin -= f.upper[j] * z;
                    loc_mag += (f.upper[j] * z).abs();
                    *s -= z;
                }
                (loc_margin, loc_mag)
            })
            .reduce(|| (0.0_f64, 0.0_f64), |a, b| (a.0 + b.0, a.1 + b.1));
        margin += b_margin;
        mag += b_mag;
    } else {
        for (sign, idx, bnd) in [
            (1.0_f64, &bounds.lower, f.lower),
            (-1.0_f64, &bounds.upper, f.upper),
        ] {
            for &j in idx {
                let z = (-sign * st[j]).max(0.0);
                margin += sign * bnd[j] * z;
                mag += (bnd[j] * z).abs();
                st[j] += sign * z;
            }
        }
    }
    if !margin.is_finite() || !mag.is_finite() || margin <= tol * (1.0 + mag) {
        return false;
    }
    let scales = &mut work.scales[..st.len()];
    column_product_scales(f, y, scales, threads);
    componentwise_zero(st, scales, tol, threads)
}

#[cfg_attr(not(test), allow(dead_code))]
fn primal_feasible(f: Form<'_>, bounds: &Bounds, x: &[f64], rb: &[f64], tol: f64) -> bool {
    primal_feasible_par(f, bounds, x, rb, tol, 1)
}

fn primal_feasible_par(
    f: Form<'_>,
    bounds: &Bounds,
    x: &[f64],
    rb: &[f64],
    tol: f64,
    threads: usize,
) -> bool {
    let rb_ok = if let Some(w) = par_workers(rb.len(), threads) {
        let chunk = vec_chunk(rb.len(), w);
        rb.par_chunks(chunk)
            .zip(f.b.par_chunks(chunk))
            .all(|(rc, bc)| {
                rc.iter()
                    .zip(bc)
                    .all(|(r, b)| r.abs() <= tol * (1.0 + b.abs()))
            })
    } else {
        rb.iter()
            .zip(f.b)
            .all(|(r, b)| r.abs() <= tol * (1.0 + b.abs()))
    };
    if !rb_ok {
        return false;
    }
    let lo_ok = if let Some(w) = par_workers(bounds.lower.len(), threads) {
        let chunk = vec_chunk(bounds.lower.len(), w);
        bounds.lower.par_chunks(chunk).all(|ic| {
            ic.iter()
                .all(|&j| x[j] >= f.lower[j] - tol * (1.0 + f.lower[j].abs()))
        })
    } else {
        bounds
            .lower
            .iter()
            .all(|&j| x[j] >= f.lower[j] - tol * (1.0 + f.lower[j].abs()))
    };
    if !lo_ok {
        return false;
    }
    if let Some(w) = par_workers(bounds.upper.len(), threads) {
        let chunk = vec_chunk(bounds.upper.len(), w);
        bounds.upper.par_chunks(chunk).all(|ic| {
            ic.iter()
                .all(|&j| x[j] <= f.upper[j] + tol * (1.0 + f.upper[j].abs()))
        })
    } else {
        bounds
            .upper
            .iter()
            .all(|&j| x[j] <= f.upper[j] + tol * (1.0 + f.upper[j].abs()))
    }
}

/// Count accepted steps within a 1% band, starting only once all three
/// residuals and the mean complementarity are small enough for crossover.
#[derive(Default)]
struct CrossoverWindow {
    anchor: Option<f64>,
    steps: usize,
}

impl CrossoverWindow {
    fn stalled(&mut self, r: &Residuals, opts: &IpmOptions, score: f64) -> bool {
        if !opts.run_crossover
            || r.mu >= 1e-8
            || r.primal > crossover_tolerance(opts.tol.primal_tol)
            || r.dual > crossover_tolerance(opts.tol.dual_tol)
            || r.gap > crossover_tolerance(opts.tol.gap_tol)
        {
            (self.anchor, self.steps) = (None, 0);
            return false;
        }
        if self.anchor.is_some_and(|a| (score - a).abs() <= 0.01 * a) {
            self.steps += 1;
        } else {
            (self.anchor, self.steps) = (Some(score), 0);
        }
        self.steps >= 3
    }
}

fn crossover_tolerance(tol: f64) -> f64 {
    (10.0 * tol).min(1e-6)
}

/// Check the estimated primal and dual infeasibility after dropping to
/// complementarity. Many small bound changes can accumulate in one row.
fn ready_after_dropping(
    f: Form<'_>,
    bounds: &Bounds,
    p: &Interior,
    opts: &IpmOptions,
    trial: &mut Interior,
    csr: Option<&CsrMatrix>,
    par_rb: &mut Vec<Vec<f64>>,
    threads: usize,
) -> bool {
    let primal_tol = crossover_tolerance(opts.tol.primal_tol);
    let dual_limit = crossover_tolerance(opts.tol.dual_tol) * (1.0 + norm_par(f.c, threads));
    let dropped = &mut trial.x;
    transpose_par(f, &p.y, dropped, threads);
    let drop_ok = if let Some(w) = par_workers(dropped.len(), threads) {
        let chunk = vec_chunk(dropped.len(), w);
        dropped.par_chunks_mut(chunk).enumerate().all(|(ci, ch)| {
            let base = ci * chunk;
            for (off, value) in ch.iter_mut().enumerate() {
                let j = base + off;
                let reduced = f.c[j] - *value;
                if !reduced.is_finite() {
                    return false;
                }
                let bound = if reduced >= 0.0 {
                    f.lower[j]
                } else {
                    f.upper[j]
                };
                if bound.is_finite() && (p.x[j] - bound).abs() <= reduced.abs() {
                    *value = bound;
                } else if reduced.abs() <= dual_limit {
                    *value = p.x[j];
                } else {
                    return false;
                }
            }
            true
        })
    } else {
        let mut ok = true;
        for (j, value) in dropped.iter_mut().enumerate() {
            let reduced = f.c[j] - *value;
            if !reduced.is_finite() {
                ok = false;
                break;
            }
            let bound = if reduced >= 0.0 {
                f.lower[j]
            } else {
                f.upper[j]
            };
            if bound.is_finite() && (p.x[j] - bound).abs() <= reduced.abs() {
                *value = bound;
            } else if reduced.abs() <= dual_limit {
                *value = p.x[j];
            } else {
                ok = false;
                break;
            }
        }
        ok
    };
    if !drop_ok {
        return false;
    }
    multiply_par_buf(f, dropped, &mut trial.y, csr, par_rb, threads);
    for (act, b) in trial.y.iter_mut().zip(f.b) {
        *act -= b;
    }
    primal_feasible_par(f, bounds, dropped, &trial.y, primal_tol, threads)
}

fn dual_certificate(
    f: Form<'_>,
    bounds: &Bounds,
    candidate: &[f64],
    tol: f64,
    work: &mut CertificateWork<'_>,
    threads: usize,
) -> bool {
    if normalize_vec_par(candidate, work.x, threads).is_none() {
        return false;
    }
    let ray = &mut *work.x;
    // Project out forbidden signs before checking E*d = 0. In particular a
    // boxed variable has exactly zero recession direction, however small its
    // computed direction was compared with an unbounded variable.
    if let Some(w) = par_workers(ray.len(), threads) {
        let chunk = vec_chunk(ray.len(), w);
        let (lo_idx, hi_idx) = (&bounds.lower, &bounds.upper);
        ray.par_chunks_mut(chunk).enumerate().for_each(|(ci, ch)| {
            let j0 = ci * chunk;
            let j1 = j0 + ch.len();
            let lo0 = lo_idx.partition_point(|&j| j < j0);
            let lo1 = lo0 + lo_idx[lo0..].partition_point(|&j| j < j1);
            for &j in &lo_idx[lo0..lo1] {
                ch[j - j0] = ch[j - j0].max(0.0);
            }
            let hi0 = hi_idx.partition_point(|&j| j < j0);
            let hi1 = hi0 + hi_idx[hi0..].partition_point(|&j| j < j1);
            for &j in &hi_idx[hi0..hi1] {
                ch[j - j0] = ch[j - j0].min(0.0);
            }
        });
    } else {
        for &j in &bounds.lower {
            ray[j] = ray[j].max(0.0);
        }
        for &j in &bounds.upper {
            ray[j] = ray[j].min(0.0);
        }
    }
    if !(dot_par(f.c, ray, threads) < -tol * (1.0 + norm_par(f.c, threads))) {
        return false;
    }
    multiply_par(f, ray, work.y, threads);
    let scales = &mut work.scales[..work.y.len()];
    row_product_scales(f, ray, scales, threads);
    componentwise_zero(work.y, scales, tol, threads)
}

fn copy_iterate(out: &mut Interior, src: &Interior, threads: usize) {
    copy_slice_par(&mut out.x, &src.x, threads);
    copy_slice_par(&mut out.y, &src.y, threads);
    copy_slice_par(&mut out.sl, &src.sl, threads);
    copy_slice_par(&mut out.su, &src.su, threads);
    copy_slice_par(&mut out.zl, &src.zl, threads);
    copy_slice_par(&mut out.zu, &src.zu, threads);
}

struct StepWork {
    d: Interior,
    trial: Interior,
    rhs: NewtonRhs,
    refinement: Refinement,
    scales: Vec<f64>,
}

impl StepWork {
    fn new(f: Form<'_>, bounds: &Bounds, p: &Interior, ctl: &Control<'_>) -> Self {
        Self {
            d: p.clone(),
            trial: p.clone(),
            rhs: NewtonRhs::new(f, bounds),
            refinement: Refinement::new(f, bounds, p, ctl),
            scales: vec![0.0; f.num_rows().max(f.num_vars())],
        }
    }

    fn certificates(&mut self) -> CertificateWork<'_> {
        CertificateWork {
            x: &mut self.trial.x,
            y: &mut self.trial.y,
            scales: &mut self.scales,
        }
    }

    /// Compute the Mehrotra predictor-corrector step with optional Gondzio correctors.
    /// Returns `Ok(true)` if the affine direction is a verified recession ray.
    #[allow(clippy::too_many_arguments)]
    fn compute(
        &mut self,
        equations: &NewtonEquations<'_>,
        r: &Residuals,
        factor_stats: FactorStats,
        feasible: bool,
        tol_min: f64,
        cert_tol: f64,
        ref_tol: f64,
        inaccurate_tol: f64,
        stalled_steps: usize,
        max_correctors: usize,
        kkt: &mut dyn NewtonSystem,
        ctl: &Control<'_>,
    ) -> Result<bool, KktError> {
        let Self {
            d,
            trial,
            rhs,
            refinement,
            scales,
        } = self;
        let NewtonEquations { f, bounds, p, .. } = *equations;
        let threads = ctl.threads;
        // Scale outer refinement target with current iterate accuracy and
        // caller tolerance: early iterations do not need 1e-12 backward error
        // when residuals are 1e-2, while late iterations refine to 1e-9 (10x
        // tighter than 1e-8) and tight-tolerance solves keep full `ref_tol`.
        let res_max = r.primal.max(r.dual).max(r.gap);
        let eff_ref_tol = if tol_min < 1e-8 {
            ref_tol
        } else if res_max > 1e-3 {
            ref_tol.max(1e-8)
        } else {
            ref_tol.max(1e-9)
        };
        rhs.set_linear(r, threads);
        let recenter = stalled_steps == RECENTER_AFTER;
        let center = if recenter { 0.5 * r.mu } else { 0.0 };
        for (out, s, z) in [(&mut rhs.cl, &p.sl, &p.zl), (&mut rhs.cu, &p.su, &p.zu)] {
            if let Some(w) = par_workers(out.len(), threads) {
                let chunk = vec_chunk(out.len(), w);
                out.par_chunks_mut(chunk)
                    .zip(s.par_chunks(chunk))
                    .zip(z.par_chunks(chunk))
                    .for_each(|((oc, sc), zc)| {
                        for ((v, &sv), &zv) in oc.iter_mut().zip(sc).zip(zc) {
                            *v = center - sv * zv;
                        }
                    });
            } else {
                for (i, v) in out.iter_mut().enumerate() {
                    *v = center - s[i] * z[i];
                }
            }
        }
        refinement.direction(equations, rhs, d, kkt, ctl, eff_ref_tol, inaccurate_tol)?;
        if feasible
            && dual_certificate(
                f,
                bounds,
                &d.x,
                cert_tol,
                &mut CertificateWork {
                    x: &mut trial.x,
                    y: &mut trial.y,
                    scales,
                },
                threads,
            )
        {
            return Ok(true);
        }
        if recenter || (rhs.cl.is_empty() && rhs.cu.is_empty()) {
            return Ok(false);
        }
        let (bp, bd) = blockers_par(p, d, threads);
        // Zero mu is possible when every product underflows in a degenerate tail.
        let sigma = if r.mu > 0.0 {
            (trial_mu_par(p, d, bp.alpha, bd.alpha, threads) / r.mu)
                .powi(3)
                .clamp(1e-4, 0.5)
        } else {
            0.0
        };
        let target = sigma * r.mu;
        for (out, ds, dz) in [(&mut rhs.cl, &d.sl, &d.zl), (&mut rhs.cu, &d.su, &d.zu)] {
            if let Some(w) = par_workers(out.len(), threads) {
                let chunk = vec_chunk(out.len(), w);
                out.par_chunks_mut(chunk)
                    .zip(ds.par_chunks(chunk))
                    .zip(dz.par_chunks(chunk))
                    .for_each(|((oc, dsc), dzc)| {
                        for ((v, &dsv), &dzv) in oc.iter_mut().zip(dsc).zip(dzc) {
                            *v += target - dsv * dzv;
                        }
                    });
            } else {
                for (i, v) in out.iter_mut().enumerate() {
                    *v += target - ds[i] * dz[i];
                }
            }
        }
        // Keep the affine predictor in the spare direction. On a stall (or if
        // the quadratic Mehrotra term catastrophically collapses both steps),
        // take the undominated predictor into the MCC search.
        std::mem::swap(d, trial);
        refinement.direction(equations, rhs, d, kkt, ctl, eff_ref_tol, inaccurate_tol)?;
        {
            let (cp, cd) = blockers_par(p, d, threads);
            let catastrophic = cp.alpha < 0.15 * bp.alpha && cd.alpha < 0.15 * bd.alpha;
            if (stalled_steps >= 2 || catastrophic)
                && bp.alpha >= cp.alpha
                && bd.alpha >= cd.alpha
                && trial_mu_par(p, trial, bp.alpha, bd.alpha, threads)
                    < trial_mu_par(p, d, cp.alpha, cd.alpha, threads)
            {
                std::mem::swap(d, trial);
            }
        }
        let dim = if factor_stats.used_augmented {
            f.num_rows() + f.num_vars()
        } else {
            f.num_rows()
        };
        let mut budget = deterministic_corrector_budget(factor_stats, dim, max_correctors);
        // A second cheap RHS can recover a blocked step before paying for
        // another factorization. Respect the caller's correction limit.
        if stalled_steps >= 2 {
            budget = budget.max(2.min(max_correctors));
        }
        if budget > 0 {
            correctors(
                equations,
                refinement,
                d,
                trial,
                rhs,
                target,
                budget,
                r.primal.max(r.dual),
                tol_min,
                eff_ref_tol,
                inaccurate_tol,
                kkt,
                ctl,
            )?;
        }
        Ok(false)
    }
}

fn finish(
    f: Form<'_>,
    bounds: &Bounds,
    p: Interior,
    status: BarrierStatus,
    iterations: usize,
    r: &mut Residuals,
    mut h: Vec<f64>,
    threads: usize,
) -> BarrierExit {
    r.evaluate_par(f, bounds, &p, threads);
    bounds.diagonal_par(&p, &mut h, threads);
    BarrierExit {
        status,
        iterations,
        primal_obj: r.primal_obj,
        dual_obj: r.dual_obj,
        primal_residual: r.primal,
        dual_residual: r.dual,
        rel_gap: r.gap,
        mu: r.mu,
        barrier_diag: h,
        iterate: p,
    }
}

/// Solve a prepared bounded equality-form LP with a caller-owned Newton backend.
/// A failed or stalled solve returns its best finite, strictly positive iterate.
/// Infeasibility statuses require a checked Farkas multiplier or recession ray;
/// slow progress or a small complementarity alone never establishes either.
pub fn run_barrier(
    f: Form<'_>,
    kkt: &mut dyn NewtonSystem,
    opts: &IpmOptions,
    ctl: &Control<'_>,
) -> BarrierExit {
    let bounds = Bounds::new(f);
    let mut p = Interior {
        x: vec![0.0; f.num_vars()],
        y: vec![0.0; f.num_rows()],
        sl: vec![1.0; bounds.lower.len()],
        zl: vec![1.0; bounds.lower.len()],
        su: vec![1.0; bounds.upper.len()],
        zu: vec![1.0; bounds.upper.len()],
    };
    for &j in &bounds.lower {
        p.x[j] = p.x[j].max(f.lower[j]);
    }
    for &j in &bounds.upper {
        p.x[j] = p.x[j].min(f.upper[j]);
    }
    let mut r = Residuals::new(f, &bounds);
    let mut h = vec![1.0; f.num_vars()];
    if ctl.is_stopped() {
        return finish(f, &bounds, p, stop_status(ctl), 0, &mut r, h, ctl.threads);
    }
    // The bound-projected seed is also valid if initialization is interrupted.
    let mut best = p.clone();
    let mut work = StepWork::new(f, &bounds, &p, ctl);
    let (prof, t_all, t_sp) = (barrier_profile_enabled(), Instant::now(), Instant::now());
    if let Err(err) = starting_point(f, &bounds, &mut p, &mut work, &mut r.rb, &h, kkt, ctl) {
        return finish(
            f,
            &bounds,
            best,
            error_status(err, ctl),
            0,
            &mut r,
            h,
            ctl.threads,
        );
    }
    let dt_start = t_sp.elapsed().as_secs_f64();
    let (mut dt_eval, mut dt_cert, mut dt_step, mut dt_upd) = (0.0, 0.0, 0.0, 0.0);
    let (mut best_score, mut progress_score, mut last_progress) = (f64::INFINITY, f64::INFINITY, 0);
    let (mut progress_infeas, mut progress_mu) = (f64::INFINITY, f64::INFINITY);
    let mut crossover_window = CrossoverWindow::default();
    let (mut previous_reg, mut reg_hold, mut reg_cooldown, mut initial_mu) = (
        Reg {
            primal: 0.0,
            dual: 0.0,
        },
        0usize,
        1usize,
        0.0,
    );
    // The original-unit crossover check needs 8 digits; pure interior solves
    // (`run_crossover == false`) honor the caller's requested tolerances.
    let tol = if opts.run_crossover {
        Tolerances {
            primal_tol: opts.tol.primal_tol.min(1e-8),
            dual_tol: opts.tol.dual_tol.min(1e-8),
            gap_tol: opts.tol.gap_tol.min(1e-8),
        }
    } else {
        opts.tol
    };
    let tol_min = tol.primal_tol.min(tol.dual_tol).min(tol.gap_tol);
    let cert_tol = tol.primal_tol.min(tol.dual_tol) * 0.1;
    let ref_tol = if opts.run_crossover {
        opts.kkt.refinement_tol
    } else {
        let t = opts
            .tol
            .primal_tol
            .min(opts.tol.dual_tol)
            .min(opts.tol.gap_tol);
        opts.kkt.refinement_tol.max((t * 1e-4).min(1e-9))
    };
    let inaccurate_tol = if opts.run_crossover {
        1e-8
    } else {
        (ref_tol * 100.0).clamp(1e-8, 1e-6)
    };
    let mut iteration = 0usize;
    let status = loop {
        let t0 = Instant::now();
        // Save A^T y into `work.trial.x` so `primal_certificate_with_aty` reuses
        // it without paying for a second full A^T y SpMV every iteration.
        r.evaluate_par_with_aty(
            f,
            &bounds,
            &p,
            work.refinement.csr.as_ref(),
            &mut work.refinement.par_rb,
            Some(&mut work.trial.x),
            ctl.threads,
        );
        bounds.diagonal_par(&p, &mut h, ctl.threads);
        dt_eval += t0.elapsed().as_secs_f64();
        if !r.is_finite_par(ctl.threads) || !finite_par(&h, ctl.threads) {
            break BarrierStatus::NumericalError;
        }
        if iteration == 0 {
            initial_mu = r.mu;
        }
        let score = r.score(&tol);
        if score < best_score {
            copy_iterate(&mut best, &p, ctl.threads);
            best_score = score;
        }
        if ctl.is_stopped() {
            break stop_status(ctl);
        }
        // In the infeasible phase, `pobj` can momentarily cross `dobj` and make
        // `gap` dip artificially before rebounding while `primal + dual` and `mu`
        // are still decreasing steadily; count >=5% drops in infeasibility or `mu`
        // as real progress so `RECENTER_AFTER` does not roll back forward motion.
        let infeas = r.primal + r.dual;
        if score < 0.99 * progress_score
            || (infeas > 1e-4 && (infeas < 0.95 * progress_infeas || r.mu < 0.95 * progress_mu))
        {
            progress_score = progress_score.min(score);
            progress_infeas = progress_infeas.min(infeas);
            progress_mu = progress_mu.min(r.mu);
            last_progress = iteration;
        }
        if r.primal <= tol.primal_tol && r.dual <= tol.dual_tol && r.gap <= tol.gap_tol {
            break BarrierStatus::OptimalInterior;
        }
        let t_c = Instant::now();
        if primal_certificate_with_aty(
            f,
            &bounds,
            &p.y,
            cert_tol,
            &mut work.certificates(),
            true,
            ctl.threads,
        ) {
            break BarrierStatus::PrimalInfeasible;
        }
        let mut feasible =
            primal_feasible_par(f, &bounds, &p.x, &r.rb, opts.tol.primal_tol, ctl.threads);
        if feasible
            && dual_certificate(
                f,
                &bounds,
                &p.x,
                cert_tol,
                &mut work.certificates(),
                ctl.threads,
            )
        {
            break BarrierStatus::DualInfeasible;
        }
        dt_cert += t_c.elapsed().as_secs_f64();
        if iteration == opts.max_iter {
            break BarrierStatus::MaxIterations;
        }
        let stalled = iteration - last_progress;
        let reg_limited_ready = opts.run_crossover
            && r.mu < 1e-8
            && r.primal <= opts.tol.primal_tol
            && r.dual <= opts.tol.dual_tol
            && r.gap <= opts.tol.gap_tol
            && (previous_reg.primal >= 1e-7 || previous_reg.dual >= 1e-7 || stalled >= 1);
        if (crossover_window.stalled(&r, opts, score) || reg_limited_ready)
            && ready_after_dropping(
                f,
                &bounds,
                &p,
                opts,
                &mut work.trial,
                work.refinement.csr.as_ref(),
                &mut work.refinement.par_rb,
                ctl.threads,
            )
        {
            // Pass the checked iterate to the driver's verified crossover.
            // OptimalInterior remains reserved for the requested tolerances.
            return finish(
                f,
                &bounds,
                p,
                BarrierStatus::Stalled,
                iteration,
                &mut r,
                h,
                ctl.threads,
            );
        }
        if stalled >= 25 {
            break BarrierStatus::Stalled;
        }
        // Recenter from the best accepted point once per stagnant spell.
        // Dropping the second-order product avoids repeating the blocked step.
        if stalled == RECENTER_AFTER {
            crossover_window = CrossoverWindow::default();
            copy_iterate(&mut p, &best, ctl.threads);
            r.evaluate_par_with_aty(
                f,
                &bounds,
                &p,
                work.refinement.csr.as_ref(),
                &mut work.refinement.par_rb,
                None,
                ctl.threads,
            );
            bounds.diagonal_par(&p, &mut h, ctl.threads);
            feasible =
                primal_feasible_par(f, &bounds, &p.x, &r.rb, opts.tol.primal_tol, ctl.threads);
        }
        // Hold escalated regularization during the cooldown window (unless the
        // shift is huge > 1e-6, which must still decay promptly so residuals
        // can reach 1e-8). This eliminates the every-other-iteration retry
        // sawtooth on ill-conditioned late-barrier systems.
        let keep_floor =
            reg_hold > 0 && previous_reg.primal <= 1.01e-6 && previous_reg.dual <= 1.01e-6;
        let mut reg = regularization(&r, initial_mu, previous_reg, keep_floor, &p.y);
        let decayed_after_hold =
            !keep_floor && (reg.primal < previous_reg.primal || reg.dual < previous_reg.dual);
        let t_st = Instant::now();
        let step = solve_regularized(kkt, &h, &mut reg, ctl, |kkt, reg, factor_stats| {
            work.compute(
                &NewtonEquations {
                    f,
                    bounds: &bounds,
                    p: &p,
                    reg,
                    options: &opts.kkt,
                },
                &r,
                factor_stats,
                feasible,
                tol_min,
                cert_tol,
                ref_tol,
                inaccurate_tol,
                stalled,
                opts.max_correctors,
                kkt,
                ctl,
            )
        });
        dt_step += t_st.elapsed().as_secs_f64();
        match step {
            Ok((true, _)) => break BarrierStatus::DualInfeasible,
            Ok((false, attempts)) => {
                if attempts > 0 {
                    if decayed_after_hold {
                        reg_cooldown = (reg_cooldown * 2).clamp(2, 8);
                    }
                    reg_hold = reg_cooldown;
                } else {
                    if decayed_after_hold {
                        reg_cooldown = 1;
                    }
                    reg_hold = reg_hold.saturating_sub(1);
                }
                previous_reg = reg;
            }
            Err(e) => break error_status(e, ctl),
        }
        let t_u = Instant::now();
        if !update(&mut p, &work.d, &mut work.trial, ctl.threads) {
            break BarrierStatus::NumericalError;
        }
        dt_upd += t_u.elapsed().as_secs_f64();
        iteration += 1;
    };
    let accepted = match status {
        BarrierStatus::OptimalInterior
        | BarrierStatus::PrimalInfeasible
        | BarrierStatus::DualInfeasible => p,
        _ => best,
    };
    if prof {
        eprintln!(
            "  [BAR prof] it={} tot={:.3}s start={:.3}s eval={:.3}s cert={:.3}s step={:.3}s upd={:.3}s (p={:.1e} d={:.1e} g={:.1e})",
            iteration,
            t_all.elapsed().as_secs_f64(),
            dt_start,
            dt_eval,
            dt_cert,
            dt_step,
            dt_upd,
            r.primal,
            r.dual,
            r.gap,
        );
    }
    finish(
        f,
        &bounds,
        accepted,
        status,
        iteration,
        &mut r,
        h,
        ctl.threads,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{Csc, FactorStats, SolveStats, Tolerances};
    use crate::test_oracle::DenseOracleNewton;
    use std::sync::atomic::AtomicBool;
    use std::time::Instant;
    use zlp_core::LpModel;
    use zlp_simplex::dual_row::INF;
    use zlp_simplex::simplex::{self, DualSimplexOptions, LpStatus};

    fn check_certificate(f: Form<'_>, candidate: &[f64], tol: f64, primal: bool) -> bool {
        let bounds = Bounds::new(f);
        let mut work = CertificateWork {
            x: &mut vec![0.0; f.num_vars()],
            y: &mut vec![0.0; f.num_rows()],
            scales: &mut vec![0.0; f.num_vars().max(f.num_rows())],
        };
        if primal {
            primal_certificate(f, &bounds, candidate, tol, &mut work, 1)
        } else {
            dual_certificate(f, &bounds, candidate, tol, &mut work, 1)
        }
    }

    struct Problem {
        model: LpModel,
        row: Vec<u32>,
        logical: Vec<u32>,
        b: Vec<f64>,
        c: Vec<f64>,
        lower: Vec<f64>,
        upper: Vec<f64>,
    }

    impl Problem {
        fn new(a: &[&[f64]], c: &[f64], lower: &[f64], upper: &[f64], rows: &[(f64, f64)]) -> Self {
            let mut start = vec![0];
            let mut index = Vec::new();
            let mut value = Vec::new();
            for j in 0..c.len() {
                for (i, row) in a.iter().enumerate() {
                    if row[j] != 0.0 {
                        index.push(i);
                        value.push(row[j]);
                    }
                }
                start.push(index.len());
            }
            let model = LpModel {
                name: "barrier-test".into(),
                num_row: a.len(),
                num_col: c.len(),
                obj_offset: 0.0,
                col_cost: c.to_vec(),
                col_lb: lower.to_vec(),
                col_ub: upper.to_vec(),
                col_is_int: vec![false; c.len()],
                row_lb: rows.iter().map(|r| r.0).collect(),
                row_ub: rows.iter().map(|r| r.1).collect(),
                a_start: start,
                a_index: index,
                a_value: value,
            };
            let mut p = Self {
                row: model.a_index.iter().map(|&i| i as u32).collect(),
                logical: Vec::new(),
                b: Vec::new(),
                c: c.to_vec(),
                lower: lower.to_vec(),
                upper: upper.to_vec(),
                model,
            };
            for (i, &(lo, hi)) in rows.iter().enumerate() {
                if lo == hi {
                    p.b.push(lo);
                } else {
                    p.b.push(0.0);
                    p.logical.push(i as u32);
                    p.c.push(0.0);
                    p.lower.push(-hi);
                    p.upper.push(-lo);
                }
            }
            // Mirror preparation at the model boundary. The barrier receives
            // IEEE infinities even though the simplex model uses a sentinel.
            for l in &mut p.lower {
                if *l == -INF {
                    *l = f64::NEG_INFINITY;
                }
            }
            for u in &mut p.upper {
                if *u == INF {
                    *u = f64::INFINITY;
                }
            }
            p
        }

        fn form(&self) -> Form<'_> {
            Form {
                structural: Csc {
                    rows: self.model.num_row,
                    cols: self.model.num_col,
                    start: &self.model.a_start,
                    row: &self.row,
                    value: &self.model.a_value,
                },
                logical_row: &self.logical,
                b: &self.b,
                c: &self.c,
                lower: &self.lower,
                upper: &self.upper,
                offset: self.model.obj_offset,
            }
        }

        /// Eliminate the two bound and two complementarity equations, then recover
        /// their directions using the same RHS. Time only the backend solve.
        fn solve(&self) -> BarrierExit {
            let f = self.form();
            run_barrier(
                f,
                &mut DenseOracleNewton::from_form(f),
                &tight_options(),
                &Control::default(),
            )
        }

        fn compare(&self) -> BarrierExit {
            let result = self.solve();
            let reference = simplex::solve_lp(&self.model, &DualSimplexOptions::default());
            assert_eq!(reference.status, LpStatus::Optimal, "{reference:?}");
            assert_eq!(result.status, BarrierStatus::OptimalInterior, "{result:?}");
            assert!(
                (result.primal_obj - reference.objective).abs() < 1e-7,
                "{result:?}; {reference:?}"
            );
            assert!(
                result.primal_residual < 1e-7
                    && result.dual_residual < 1e-7
                    && result.rel_gap < 1e-7,
                "{result:?}"
            );
            assert!(usable(&result.iterate));
            let f = self.form();
            let bounds = Bounds::new(f);
            let mut r = Residuals::new(f, &bounds);
            r.evaluate(f, &bounds, &result.iterate);
            assert!(primal_feasible(f, &bounds, &result.iterate.x, &r.rb, 1e-7));
            let mut h = vec![0.0; f.num_vars()];
            bounds.diagonal(&result.iterate, &mut h);
            assert_eq!(result.barrier_diag, h);
            assert!(finite(&result.barrier_diag));
            // Independently check the unscaled original row activities.
            for i in 0..self.model.num_row {
                let activity: f64 = (0..self.model.num_col)
                    .map(|j| {
                        (self.model.a_start[j]..self.model.a_start[j + 1])
                            .filter(|&k| self.model.a_index[k] == i)
                            .map(|k| self.model.a_value[k] * result.iterate.x[j])
                            .sum::<f64>()
                    })
                    .sum();
                assert!(
                    activity >= self.model.row_lb[i] - 1e-7
                        && activity <= self.model.row_ub[i] + 1e-7
                );
            }
            result
        }
    }

    fn tight_options() -> IpmOptions {
        IpmOptions {
            tol: Tolerances {
                primal_tol: 1e-10,
                dual_tol: 1e-10,
                gap_tol: 1e-10,
            },
            ..Default::default()
        }
    }

    #[test]
    fn coupled_box_lp_reaches_eight_digit_accuracy() {
        use crate::kkt::analyze_kkt;
        let m = 192;
        let n = 2 * m + 3;
        let mut rows = vec![vec![0.0; n]; m];
        let mut cost = vec![0.0; n];
        let mut b = Vec::new();
        for (i, row) in rows.iter_mut().enumerate() {
            row[i] = 1.0;
            row[m + i] = 1.0;
            row[m + (i + 1) % m] = -0.75;
            row[m + (i + 13) % m] = 0.25;
            for j in 0..3 {
                row[2 * m + j] = (((i + 3) * (j + 7)) % 17) as f64 / 64.0;
            }
            // Choose a feasible interior point before assigning nonuniform costs.
            let rhs = row
                .iter()
                .enumerate()
                .map(|(j, a)| a * (0.1 + (j % 11) as f64 / 16.0))
                .sum();
            b.push((rhs, rhs));
        }
        for (j, c) in cost.iter_mut().enumerate() {
            *c = ((j * 31 % 67) as f64 - 33.0) / 16.0;
        }
        let rows: Vec<&[f64]> = rows.iter().map(Vec::as_slice).collect();
        let p = Problem::new(&rows, &cost, &vec![0.0; n], &vec![1.0; n], &b);
        let f = p.form();
        let ctl = Control::default();
        let opts = IpmOptions {
            // Fix the MCC count so the iteration bound is independent of timing.
            max_correctors: 1,
            ..Default::default()
        };
        let mut kkt = analyze_kkt(f, &opts.kkt, &ctl).unwrap();
        let result = run_barrier(f, &mut *kkt, &opts, &ctl);
        eprintln!(
            "coupled box: {:?} in {} iterations, residuals {:e} {:e} {:e}",
            result.status,
            result.iterations,
            result.primal_residual,
            result.dual_residual,
            result.rel_gap
        );
        assert_eq!(result.status, BarrierStatus::OptimalInterior);
        assert!(result.iterations <= 9);
        // Recompute stationarity, row activity and the primal-dual gap directly.
        let x = &result.iterate.x;
        let y = &result.iterate.y;
        let mut activity = vec![0.0; m];
        for j in 0..n {
            let mut reduced = cost[j] - result.iterate.zl[j] + result.iterate.zu[j];
            for k in f.structural.start[j]..f.structural.start[j + 1] {
                let i = f.structural.row[k] as usize;
                let v = f.structural.value[k];
                activity[i] += v * x[j];
                reduced -= v * y[i];
            }
            assert!(reduced.abs() <= 1e-8 && (-1e-8..=1.0 + 1e-8).contains(&x[j]));
        }
        assert!(activity.iter().zip(f.b).all(|(a, b)| (a - b).abs() <= 1e-8));
        let primal = dot(&cost, x);
        let dual = dot(f.b, y) - result.iterate.zu.iter().sum::<f64>();
        assert!((primal - dual).abs() <= 1e-8 * (1.0 + primal.abs() + dual.abs()));
        assert!(
            result.primal_residual <= 1e-8
                && result.dual_residual <= 1e-8
                && result.rel_gap <= 1e-8
        );
    }

    fn bounded_problem() -> Problem {
        Problem::new(
            &[&[1.0, 1.0], &[1.0, 0.0], &[0.0, 1.0]],
            &[-3.0, -2.0],
            &[0.0, 0.0],
            &[10.0, 10.0],
            &[(-INF, 4.0), (-INF, 2.0), (-INF, 3.0)],
        )
    }

    #[test]
    fn bounded_lp_matches_simplex() {
        let p = bounded_problem();
        let result = p.compare();
        assert!((result.iterate.x[0] - 2.0).abs() < 1e-7);
        assert!((result.iterate.x[1] - 2.0).abs() < 1e-7);
    }

    #[test]
    fn free_fixed_and_ranged_rows_match_simplex() {
        let p = Problem::new(
            &[&[1.0, 1.0, 1.0], &[1.0, -1.0, 0.0]],
            &[1.0, 0.0, 2.0],
            &[-INF, 2.0, 0.0],
            &[INF, 2.0, INF],
            &[(3.0, 5.0), (-1.0, 4.0)],
        );
        let result = p.compare();
        assert!((result.iterate.x[0] - 1.0).abs() < 1e-7);
        assert!((result.iterate.x[1] - 2.0).abs() < 1e-7);
        assert!(result.iterate.x[2].abs() < 1e-7);
        assert_eq!(result.iterate.sl.len(), 4);
        assert_eq!(result.iterate.su.len(), 3);
    }

    #[test]
    fn degenerate_lp_and_redundant_rows_match_simplex() {
        let p = Problem::new(
            &[&[1.0, 1.0], &[2.0, 2.0], &[1.0, 0.0], &[0.0, 1.0]],
            &[1.0, 1.0],
            &[0.0, 0.0],
            &[1.0, 1.0],
            &[(1.0, 1.0), (2.0, 2.0), (-INF, 1.0), (-INF, 1.0)],
        );
        p.compare();
        // A fixed optimum with no strictly feasible primal point.
        Problem::new(
            &[&[1.0, 1.0]],
            &[1.0, 2.0],
            &[0.0, 0.0],
            &[INF, INF],
            &[(0.0, 0.0)],
        )
        .compare();
    }

    #[test]
    fn nearly_parallel_rows_and_forced_active_bound_converge_quickly() {
        use crate::{api::KktFormulation, kkt::analyze_kkt};
        // The row difference fixes y = 1, and the last row pins z to its
        // lower bound. Thus x = 1 even though the rows differ by only 1e-4.
        let delta = 1e-4;
        let model = Problem::new(
            &[&[1.0, 1.0, 1.0], &[1.0, 1.0 + delta, 1.0], &[0.0, 0.0, 1.0]],
            &[1.0, 0.0, 1.0],
            &[0.0; 3],
            &[2.0; 3],
            &[(2.0, 2.0), (2.0 + delta, 2.0 + delta), (0.0, 0.0)],
        );
        let f = model.form();
        let ctl = Control::default();
        for formulation in [KktFormulation::NormalEquations, KktFormulation::Augmented] {
            let mut opts = tight_options();
            opts.kkt.formulation = formulation;
            let mut kkt = analyze_kkt(f, &opts.kkt, &ctl).unwrap();
            let result = run_barrier(f, kkt.as_mut(), &opts, &ctl);
            assert_eq!(
                result.status,
                BarrierStatus::OptimalInterior,
                "{formulation:?}: {result:?}"
            );
            assert!(result.iterations <= 15, "{formulation:?}: {result:?}");
            assert!((result.primal_obj - 1.0).abs() < 1e-6);
            assert!((result.iterate.x[1] - 1.0).abs() < 1e-6);
            assert!(result.primal_residual <= opts.tol.primal_tol);
            assert!(result.dual_residual <= opts.tol.dual_tol);
            assert!(result.rel_gap <= opts.tol.gap_tol);
            assert!(usable(&result.iterate));
        }
    }

    #[test]
    fn large_boxed_cost_does_not_delay_convergence_on_the_optimal_face() {
        // Only the first column has a large reduced cost. At the optimum
        // it sits at zero and the other two columns share one unit.
        for (cost, max_iter) in [(1e3, 5), (1e6, 6), (1e9, 7)] {
            let model = Problem::new(
                &[&[0.0, 1.0, 1.0]],
                &[cost, 1.0, 1.0],
                &[0.0; 3],
                &[2.0; 3],
                &[(1.0, 1.0)],
            );
            let result = model.solve();
            assert_eq!(
                result.status,
                BarrierStatus::OptimalInterior,
                "{cost}: {result:?}"
            );
            assert!(result.iterations <= max_iter, "{cost}: {result:?}");
            assert!((result.primal_obj - 1.0).abs() < 1e-9);
        }
    }

    #[test]
    fn zero_objective_skips_dual_projection_and_handles_dependent_rows() {
        let p = Problem::new(
            &[&[1.0, 1.0], &[2.0, 2.0]],
            &[0.0, 0.0],
            &[0.0, 0.0],
            &[1.0, 1.0],
            &[(0.0, 0.0), (0.0, 0.0)],
        );
        let mut kkt = TrackingNewton::new(p.form());
        let result = run_barrier(p.form(), &mut kkt, &tight_options(), &Control::default());
        assert_eq!(result.status, BarrierStatus::OptimalInterior, "{result:?}");
        assert!(result.iterations <= 10, "{result:?}");
        assert_eq!(kkt.factor_solves[1], 1);
        assert!(result.iterate.x.iter().all(|v| v.abs() < 1e-9));
    }

    #[test]
    fn primal_infeasible_certificate_matches_simplex() {
        let p = Problem::new(&[&[1.0]], &[1.0], &[0.0], &[1.0], &[(2.0, 2.0)]);
        let result = p.solve();
        assert_eq!(
            simplex::solve_lp(&p.model, &DualSimplexOptions::default()).status,
            LpStatus::Infeasible
        );
        assert_eq!(result.status, BarrierStatus::PrimalInfeasible, "{result:?}");
        assert!(check_certificate(p.form(), &result.iterate.y, 1e-10, true));
        assert!(usable(&result.iterate));
    }

    #[test]
    fn dual_infeasible_unbounded_ray_matches_simplex() {
        let p = Problem::new(
            &[&[1.0, -1.0]],
            &[-1.0, 0.0],
            &[0.0, 0.0],
            &[INF, INF],
            &[(0.0, 0.0)],
        );
        let result = p.solve();
        assert_eq!(
            simplex::solve_lp(&p.model, &DualSimplexOptions::default()).status,
            LpStatus::Unbounded
        );
        assert_eq!(result.status, BarrierStatus::DualInfeasible, "{result:?}");
        assert!(usable(&result.iterate));
    }

    #[test]
    fn all_free_optimal_unbounded_and_inconsistent_equalities() {
        Problem::new(
            &[&[1.0, 1.0]],
            &[2.0, 2.0],
            &[-INF, -INF],
            &[INF, INF],
            &[(3.0, 3.0)],
        )
        .compare();
        let p = Problem::new(
            &[&[1.0, -1.0]],
            &[-1.0, 0.0],
            &[-INF, -INF],
            &[INF, INF],
            &[(1.0, 1.0)],
        );
        assert_eq!(p.solve().status, BarrierStatus::DualInfeasible);
        let p = Problem::new(
            &[&[1.0], &[1.0]],
            &[0.0],
            &[-INF],
            &[INF],
            &[(1.0, 1.0), (2.0, 2.0)],
        );
        assert_eq!(p.solve().status, BarrierStatus::PrimalInfeasible);
    }

    #[test]
    fn upper_only_zero_cost_and_empty_models() {
        Problem::new(
            &[&[1.0, 1.0]],
            &[-1.0, 0.0],
            &[-INF, -INF],
            &[2.0, INF],
            &[(1.0, 1.0)],
        )
        .compare();
        Problem::new(
            &[&[1.0, 1.0]],
            &[0.0, 0.0],
            &[0.0, 0.0],
            &[INF, INF],
            &[(2.0, 2.0)],
        )
        .compare();
        assert_eq!(
            Problem::new(&[], &[], &[], &[], &[]).solve().status,
            BarrierStatus::OptimalInterior
        );
        Problem::new(&[], &[-1.0, 2.0], &[0.0, -3.0], &[2.0, 4.0], &[]).compare();
    }

    #[test]
    fn cancelled_deadline_and_iteration_limit_preserve_positive_iterates() {
        let p = bounded_problem();
        let f = p.form();
        let mut kkt = DenseOracleNewton::from_form(f);
        let cancel = AtomicBool::new(true);
        let ctl = Control {
            cancel: crate::api::Cancel::new(&cancel),
            ..Default::default()
        };
        let result = run_barrier(f, &mut kkt, &tight_options(), &ctl);
        assert_eq!(result.status, BarrierStatus::Cancelled);
        assert!(usable(&result.iterate));
        let ctl = Control {
            deadline: Some(Instant::now()),
            ..Default::default()
        };
        assert_eq!(
            run_barrier(f, &mut kkt, &tight_options(), &ctl).status,
            BarrierStatus::TimeLimit
        );
        let opts = IpmOptions {
            max_iter: 0,
            ..tight_options()
        };
        let result = run_barrier(f, &mut kkt, &opts, &Control::default());
        assert_eq!(result.status, BarrierStatus::MaxIterations);
        assert_eq!(result.iterations, 0);
        assert!(usable(&result.iterate));
    }

    struct TrackingNewton {
        inner: DenseOracleNewton,
        factors: usize,
        solves: usize,
        retry_failures: usize,
        regs: Vec<Reg>,
        factor_solves: Vec<usize>,
        singular_forever: bool,
        fail_solve: Option<usize>,
        inaccurate_once: Option<usize>,
        primal_solve_bias: f64,
        last_solve: usize,
    }

    impl TrackingNewton {
        fn new(f: Form<'_>) -> Self {
            Self {
                inner: DenseOracleNewton::from_form(f),
                factors: 0,
                solves: 0,
                retry_failures: 0,
                regs: Vec::new(),
                factor_solves: Vec::new(),
                singular_forever: false,
                fail_solve: None,
                inaccurate_once: None,
                primal_solve_bias: 0.0,
                last_solve: 0,
            }
        }
    }

    impl NewtonSystem for TrackingNewton {
        fn refactor(
            &mut self,
            h: &[f64],
            reg: Reg,
            ctl: &Control<'_>,
        ) -> Result<FactorStats, KktError> {
            self.factors += 1;
            self.regs.push(reg);
            self.factor_solves.push(self.solves - self.last_solve);
            self.last_solve = self.solves;
            if self.singular_forever || self.retry_failures > 0 {
                self.retry_failures = self.retry_failures.saturating_sub(1);
                return Err(KktError::FactorFailed("injected failed factor".into()));
            }
            self.inner.refactor(h, reg, ctl)
        }
        /// Eliminate the two bound and two complementarity equations, then recover
        /// their directions using the same RHS. Time only the backend solve.
        fn solve(
            &mut self,
            rx: &[f64],
            ry: &[f64],
            dx: &mut [f64],
            dy: &mut [f64],
            ctl: &Control<'_>,
        ) -> Result<SolveStats, KktError> {
            self.solves += 1;
            if self.inaccurate_once == Some(self.solves)
                || self.fail_solve.is_some_and(|first| self.solves >= first)
            {
                return Err(KktError::InaccurateSolve { residual: 1.0 });
            }
            let stats = self.inner.solve(rx, ry, dx, dy, ctl)?;
            if self.primal_solve_bias != 0.0 {
                dx[0] += self.primal_solve_bias;
            }
            Ok(stats)
        }
    }

    #[test]
    fn stalled_ready_iterate_crosses_to_a_verified_basis() {
        use crate::{crossover::run_crossover, form::PreparedForm};

        // The first column is free and basic. Inject a reproducible solve
        // error there while the second column converges to its lower bound.
        let model = Problem::new(
            &[&[1.0, 0.0]],
            &[0.0, 1.0],
            &[-INF, 0.0],
            &[INF, INF],
            &[(1.0, 1.0)],
        );
        let ctl = Control::default();
        let prepared = PreparedForm::prepare(&model.model, false, &ctl).unwrap();
        let f = prepared.form();
        let mut opts = IpmOptions {
            max_correctors: 0,
            ..Default::default()
        };
        opts.kkt.max_refinement_steps = 0;
        let solve = |opts: &IpmOptions| {
            let mut kkt = TrackingNewton::new(f);
            kkt.primal_solve_bias = 4e-7;
            run_barrier(f, &mut kkt, opts, &ctl)
        };
        let early = solve(&opts);
        assert_eq!(early.status, BarrierStatus::Stalled, "{early:?}");
        assert!(early.primal_residual > opts.tol.primal_tol && early.mu < 1e-8);
        let basic = run_crossover(
            &model.model,
            &prepared.crossover_seed(&early),
            &opts.tol,
            &ctl,
        )
        .unwrap();
        assert_eq!(basic.col_value, [1.0, 0.0]);
        assert_eq!(basic.objective, 0.0);
        opts.run_crossover = false;
        let late = solve(&opts);
        assert!(
            early.iterations + 10 < late.iterations,
            "{early:?} {late:?}"
        );
    }

    #[test]
    fn crossover_window_restarts_after_progress_or_loss_of_readiness() {
        let model = bounded_problem();
        let f = model.form();
        let opts = IpmOptions::default();
        let mut r = Residuals::new(f, &Bounds::new(f));
        r.primal = 2e-7;
        r.mu = 1e-9;
        let mut window = CrossoverWindow::default();
        let mut observe = |r: &Residuals| window.stalled(r, &opts, r.score(&opts.tol));
        for _ in 0..3 {
            assert!(!observe(&r));
        }
        r.primal *= 0.9;
        assert!(!observe(&r));
        r.gap = 2e-6;
        assert!(!observe(&r));
        r.gap = 0.0;
        for _ in 0..3 {
            assert!(!observe(&r));
        }
        assert!(observe(&r));
    }

    #[test]
    fn small_products_can_hide_a_large_row_residual_after_dropping() {
        let model = Problem::new(
            &[&[3.0, 3.0]],
            &[1e-6; 2],
            &[0.0; 2],
            &[INF; 2],
            &[(1.5e-6, 1.5e-6)],
        );
        let p = Interior {
            x: vec![2.5e-7; 2],
            y: vec![0.0],
            sl: vec![2.5e-7; 2],
            zl: vec![1e-6; 2],
            su: vec![],
            zu: vec![],
        };
        let f = model.form();
        let bounds = Bounds::new(f);
        let mut r = Residuals::new(f, &bounds);
        r.evaluate(f, &bounds, &p);
        assert!(r.primal < 1e-15 && r.dual < 1e-15 && r.mu < 1e-12);
        assert!(!ready_after_dropping(
            f,
            &bounds,
            &p,
            &IpmOptions::default(),
            &mut p.clone(),
            None,
            &mut Vec::new(),
            1
        ));
    }

    #[test]
    fn double_boundary_crossing_requests_positive_centrality_correction() {
        let mut correction = [0.0];
        centrality_rhs_par(
            &[1e-5],
            &[1e-5],
            &[-3e-5],
            &[-3e-5],
            1.0,
            1.0,
            1e-12,
            &mut correction,
            1,
        );
        assert!(correction[0] > 0.0);
    }

    #[test]
    fn nearly_dependent_equalities_with_two_forced_zero_columns() {
        use crate::{api::KktFormulation, kkt::analyze_kkt};
        // Subtracting the first two rows fixes x[1] near one. The last
        // equality forces both nonnegative columns to zero.
        // At delta=1e-7 the dual objective subtracts terms of order 1e7.
        for (delta, gap_tol, budget) in [(1e-5, 1e-10, 10), (1e-6, 1e-10, 12), (1e-7, 1e-9, 40)] {
            let model = Problem::new(
                &[
                    &[1.0, 1.0, 1.0, 0.0],
                    &[1.0, 1.0 + delta, 1.0, 0.0],
                    &[0.0, 0.0, 1.0, 1.0],
                ],
                &[1.0, 0.0, 1.0, 1.0],
                &[0.0; 4],
                &[2.0; 4],
                &[(2.0, 2.0), (2.0 + delta, 2.0 + delta), (0.0, 0.0)],
            );
            for form in [KktFormulation::NormalEquations, KktFormulation::Augmented] {
                let mut opts = tight_options();
                opts.kkt.formulation = form;
                opts.max_iter = budget;
                opts.tol.gap_tol = gap_tol;
                opts.max_correctors = 1;
                opts.run_crossover = false;
                let ctl = Control::default();
                let f = model.form();
                let mut kkt = analyze_kkt(f, &opts.kkt, &ctl).unwrap();
                let result = run_barrier(f, kkt.as_mut(), &opts, &ctl);
                assert_eq!(
                    result.status,
                    BarrierStatus::OptimalInterior,
                    "{delta} {form:?}: {result:?}"
                );
                assert!(result.primal_residual <= opts.tol.primal_tol);
                assert!(result.dual_residual <= opts.tol.dual_tol);
                assert!(result.rel_gap <= opts.tol.gap_tol);
                assert!((result.primal_obj - 1.0).abs() < 1e-8);
                assert!(result.iterate.x[2..].iter().all(|x| x.abs() < 1e-9));
            }
        }
    }

    #[test]
    fn factor_failures_retry_with_bounded_regularization() {
        let p = bounded_problem();
        let f = p.form();
        let mut kkt = TrackingNewton::new(f);
        kkt.retry_failures = 2;
        let result = run_barrier(f, &mut kkt, &tight_options(), &Control::default());
        assert_eq!(result.status, BarrierStatus::OptimalInterior, "{result:?}");
        assert_eq!(kkt.regs[0], Reg::default());
        assert_eq!(kkt.regs[1].primal, kkt.regs[0].primal * 10.0);
        assert_eq!(kkt.regs[2].dual, kkt.regs[1].dual * 10.0);
        let mut kkt = TrackingNewton::new(f);
        kkt.singular_forever = true;
        let result = run_barrier(f, &mut kkt, &tight_options(), &Control::default());
        assert_eq!(result.status, BarrierStatus::NumericalError);
        assert_eq!(kkt.factors, MAX_FACTOR_RETRIES + 1);
        assert!(usable(&result.iterate));
    }

    #[test]
    fn predictor_corrector_and_mcc_reuse_one_factorization() {
        let p = bounded_problem();
        let f = p.form();
        let mut kkt = TrackingNewton::new(f);
        let result = run_barrier(f, &mut kkt, &tight_options(), &Control::default());
        assert_eq!(result.status, BarrierStatus::OptimalInterior);
        assert_eq!(kkt.factors, result.iterations + 1);
        assert!(kkt.solves >= 2 + 2 * result.iterations);
        assert!(
            kkt.factor_solves.iter().any(|&solves| solves > 2),
            "MCC path was not exercised"
        );
    }

    #[test]
    fn late_barrier_retry_reaches_stronger_shifts_within_the_factor_budget() {
        let mut reg = Reg {
            primal: 1e-14,
            dual: 1e-14,
        };
        let error = KktError::InaccurateSolve { residual: 1e-7 };
        for attempt in 0..MAX_FACTOR_RETRIES {
            assert!(retry_regularization(&mut reg, &error, attempt, false));
            assert!(reg.primal <= 1e-4 && reg.dual <= 1e-4);
        }
        assert!(reg.primal >= 0.999 * 1e-4 && reg.dual >= 0.999 * 1e-4);
    }

    #[test]
    fn normal_equations_retry_escalates_primal_before_dual() {
        let mut ne_reg = Reg {
            primal: 1e-8,
            dual: 4.8e-9,
        };
        let err = KktError::InaccurateSolve { residual: 1e-6 };
        assert!(retry_regularization(&mut ne_reg, &err, 0, false));
        assert!((ne_reg.primal - 1e-7).abs() < 1e-18);
        assert!((ne_reg.dual - 4.8e-9).abs() < 1e-18);

        let mut aug_reg = Reg {
            primal: 1e-8,
            dual: 4.8e-9,
        };
        assert!(retry_regularization(&mut aug_reg, &err, 0, true));
        assert!((aug_reg.primal - 1e-7).abs() < 1e-18);
        assert!((aug_reg.dual - 4.8e-8).abs() < 1e-18);
    }

    #[test]
    fn inaccurate_predictor_retries_then_releases_both_shifts() {
        let p = bounded_problem();
        let mut kkt = TrackingNewton::new(p.form());
        kkt.inaccurate_once = Some(3);
        let result = run_barrier(p.form(), &mut kkt, &tight_options(), &Control::default());
        assert_eq!(result.status, BarrierStatus::OptimalInterior, "{result:?}");
        assert_eq!(kkt.factors, result.iterations + 2);
        assert_eq!(kkt.regs[2].primal, kkt.regs[1].primal * 10.0);
        assert_eq!(kkt.regs[2].dual, kkt.regs[1].dual * 10.0);
        let last = kkt.regs.last().unwrap();
        assert!(last.primal < kkt.regs[1].primal && last.dual < kkt.regs[1].dual);
        assert!(result.iterations <= 10, "{result:?}");
    }

    #[test]
    fn gondzio_budget_uses_factor_solve_ratio_and_refinement_allowance() {
        let solve = Duration::from_millis(2);
        let budget = |millis, refinement, cap| {
            corrector_budget(Duration::from_millis(millis), solve, refinement, cap)
        };
        assert_eq!(budget(100, 3, 0), 0);
        assert_eq!(budget(1, 3, 5), 1);
        assert_eq!(budget(20, 3, 5), 3);
        assert_eq!(budget(20, 0, 5), 5);
        assert_eq!(budget(100, 3, 5), 5);
    }

    #[test]
    fn numerical_failure_returns_best_accepted_seed() {
        let p = bounded_problem();
        let f = p.form();
        // Both runs must take the same first step even if timing samples differ.
        let opts = IpmOptions {
            max_correctors: 1,
            ..tight_options()
        };
        let short_opts = IpmOptions {
            max_iter: 1,
            ..opts.clone()
        };
        let short = run_barrier(
            f,
            &mut DenseOracleNewton::from_form(f),
            &short_opts,
            &Control::default(),
        );
        let mut kkt = TrackingNewton::new(f);
        // Two initialization solves, predictor/corrector/MCC in the first
        // iteration, then inject a failure at the next factor's first solve.
        let _ = run_barrier(f, &mut kkt, &short_opts, &Control::default());
        kkt = TrackingNewton {
            fail_solve: Some(kkt.solves + 1),
            ..TrackingNewton::new(f)
        };
        let result = run_barrier(f, &mut kkt, &opts, &Control::default());
        assert_eq!(result.status, BarrierStatus::NumericalError);
        assert_eq!(result.iterate.x, short.iterate.x);
        assert_eq!(result.barrier_diag, short.barrier_diag);
        assert!(usable(&result.iterate));
    }

    #[test]
    fn six_block_newton_direction_has_the_correct_signs() {
        let p = bounded_problem();
        let f = p.form();
        let bounds = Bounds::new(f);
        let initial = run_barrier(
            f,
            &mut DenseOracleNewton::from_form(f),
            &IpmOptions {
                max_iter: 0,
                ..tight_options()
            },
            &Control::default(),
        )
        .iterate;
        let mut r = Residuals::new(f, &bounds);
        r.evaluate(f, &bounds, &initial);
        let mut h = vec![0.0; f.num_vars()];
        bounds.diagonal(&initial, &mut h);
        let ctl = Control::default();
        let mut kkt = DenseOracleNewton::from_form(f);
        kkt.refactor(
            &h,
            Reg {
                primal: 0.0,
                dual: 0.0,
            },
            &ctl,
        )
        .unwrap();
        let cl: Vec<_> = initial
            .sl
            .iter()
            .zip(&initial.zl)
            .map(|(s, z)| 0.3 - s * z)
            .collect();
        let cu: Vec<_> = initial
            .su
            .iter()
            .zip(&initial.zu)
            .map(|(s, z)| 0.3 - s * z)
            .collect();
        let mut d = initial.clone();
        let mut rhs = NewtonRhs::new(f, &bounds);
        rhs.cl.copy_from_slice(&cl);
        rhs.cu.copy_from_slice(&cu);
        rhs.set_linear(&r, 1);
        Refinement::new(f, &bounds, &initial, &ctl)
            .direction(
                &NewtonEquations {
                    f,
                    bounds: &bounds,
                    p: &initial,
                    reg: Reg {
                        primal: 0.0,
                        dual: 0.0,
                    },
                    options: &KktOptions::default(),
                },
                &rhs,
                &mut d,
                &mut kkt,
                &ctl,
                KktOptions::default().refinement_tol,
                1e-8,
            )
            .unwrap();
        let mut edx = vec![0.0; f.num_rows()];
        multiply(f, &d.x, &mut edx);
        for (a, b) in edx.iter().zip(&r.rb) {
            assert!((a - b).abs() < 1e-12);
        }
        let mut dual = vec![0.0; f.num_vars()];
        transpose(f, &d.y, &mut dual);
        for (k, &j) in bounds.lower.iter().enumerate() {
            dual[j] += d.zl[k];
            assert!((d.x[j] - d.sl[k] - r.rl[k]).abs() < 1e-12);
            assert!((initial.zl[k] * d.sl[k] + initial.sl[k] * d.zl[k] - cl[k]).abs() < 1e-12);
        }
        for (k, &j) in bounds.upper.iter().enumerate() {
            dual[j] -= d.zu[k];
            assert!((d.x[j] + d.su[k] - r.ru[k]).abs() < 1e-12);
            assert!((initial.zu[k] * d.su[k] + initial.su[k] * d.zu[k] - cu[k]).abs() < 1e-12);
        }
        for (a, b) in dual.iter().zip(&r.rc) {
            assert!((a - b).abs() < 1e-12);
        }
    }

    #[test]
    fn six_block_refinement_recovers_multiplier_lost_in_elimination() {
        // Mirror the example across a lower and an upper bound in the same solve.
        let problem = Problem::new(&[], &[0.0; 2], &[0.0, -INF], &[INF, 0.0], &[]);
        let f = problem.form();
        let bounds = Bounds::new(f);
        let p = Interior {
            x: vec![0.0; 2],
            y: vec![],
            sl: vec![1e-16],
            su: vec![1e-16],
            zl: vec![1.0],
            zu: vec![1.0],
        };
        let mut rhs = NewtonRhs::new(f, &bounds);
        rhs.rc.copy_from_slice(&[1.0, -1.0]);
        rhs.cl[0] = 1.0;
        rhs.cu[0] = 1.0;
        let reg = Reg {
            primal: 0.0,
            dual: 0.0,
        };
        let ctl = Control::default();
        let mut kkt = TrackingNewton::new(f);
        let mut h = vec![0.0; 2];
        bounds.diagonal(&p, &mut h);
        kkt.refactor(&h, reg, &ctl).unwrap();

        let mut d = p.clone();
        let mut rx = [0.0; 2];
        rhs.solve(&bounds, &p, &mut rx, &mut d, &mut kkt, &ctl)
            .unwrap();
        assert_eq!(rx, [-1e16, 1e16]);
        assert_eq!(d.x, [1.0, -1.0]);
        assert_eq!((d.zl[0], d.zu[0]), (0.0, 0.0));

        Refinement::new(f, &bounds, &p, &ctl)
            .direction(
                &NewtonEquations {
                    f,
                    bounds: &bounds,
                    p: &p,
                    reg,
                    options: &KktOptions::default(),
                },
                &rhs,
                &mut d,
                &mut kkt,
                &ctl,
                KktOptions::default().refinement_tol,
                1e-8,
            )
            .unwrap();
        assert_eq!(kkt.factors, 1);
        assert_eq!(kkt.solves, 3); // raw demonstration, initial solve, one correction
        assert_eq!(d.sl[0], d.x[0]);
        assert_eq!(d.su[0], -d.x[1]);
        assert_eq!(d.zl[0], rhs.rc[0]);
        assert_eq!(-d.zu[0], rhs.rc[1]);
        assert_eq!(p.zl[0] * d.sl[0] + p.sl[0] * d.zl[0], rhs.cl[0]);
        assert_eq!(p.zu[0] * d.su[0] + p.su[0] * d.zu[0], rhs.cu[0]);
    }

    #[test]
    fn objective_offset_preserves_the_relative_gap() {
        let problem = Problem::new(&[], &[1.0], &[1.0], &[INF], &[]);
        let f = Form {
            offset: 1e20,
            ..problem.form()
        };
        let bounds = Bounds::new(f);
        let p = Interior {
            x: vec![2.0],
            y: vec![],
            sl: vec![1.0],
            su: vec![],
            zl: vec![1.0],
            zu: vec![],
        };
        let mut r = Residuals::new(f, &bounds);
        r.evaluate(f, &bounds, &p);
        assert_eq!(r.primal, 0.0);
        assert_eq!(r.dual, 0.0);
        assert_eq!(r.primal_obj, r.dual_obj); // both reported objectives round to the offset
        assert_eq!(r.gap, 0.25);
    }

    #[test]
    fn scaled_large_finite_bounds_survive_barrier_initialization() {
        let problem = Problem::new(&[], &[-8.0, 8.0], &[-1.0; 2], &[1.0; 2], &[]);
        // Supply the prepared form directly. A finite input side of INF/4
        // divided by a column scale of 1/4 equals the old input sentinel.
        let scaled = (INF * 0.25) / 0.25;
        let f = Form {
            lower: &[-scaled; 2],
            upper: &[scaled; 2],
            ..problem.form()
        };
        let result = run_barrier(
            f,
            &mut DenseOracleNewton::from_form(f),
            &IpmOptions {
                max_iter: 0,
                ..tight_options()
            },
            &Control::default(),
        );
        assert_eq!(result.status, BarrierStatus::MaxIterations);
        let p = result.iterate;
        assert_eq!(p.sl.len(), 2);
        assert_eq!(p.su.len(), 2);
        assert!(
            p.sl.iter()
                .chain(&p.su)
                .all(|&s| s >= scaled && s.is_finite())
        );
        // Boxed initialization clips the wrong-sign reduced cost before the
        // common positivity shifts. The resulting spread is exactly |c_j|.
        assert!((p.zu[0] - p.zl[0] - 8.0).abs() < 1e-12);
        assert!((p.zl[1] - p.zu[1] - 8.0).abs() < 1e-12);
        assert!(
            result
                .barrier_diag
                .iter()
                .all(|&h| h > 0.0 && h.is_finite())
        );
    }

    #[test]
    fn tiny_nonzero_coefficients_cannot_be_dropped_from_certificates() {
        let p = Problem::new(&[&[1e-12]], &[0.0], &[-INF], &[INF], &[(1.0, 1.0)]);
        let f = p.form();
        assert!(!check_certificate(f, &[1.0], 1e-9, true));
        let p = Problem::new(&[&[1e-12]], &[-1.0], &[0.0], &[INF], &[(1.0, 1.0)]);
        let f = p.form();
        assert!(!check_certificate(f, &[1.0], 1e-9, false));
        // A large free component cannot conceal motion in a boxed variable.
        let p = Problem::new(
            &[&[1.0, -1e-12]],
            &[-1.0, 0.0],
            &[0.0, -INF],
            &[1.0, INF],
            &[(0.0, 0.0)],
        );
        let f = p.form();
        assert!(!check_certificate(f, &[1e-12, 1.0], 1e-9, false));
    }

    #[test]
    fn step_selection_uses_independent_primal_dual_blockers_and_stays_positive() {
        let mut p = Interior {
            x: vec![0.0],
            y: vec![0.0],
            sl: vec![2.0],
            su: vec![4.0],
            zl: vec![3.0],
            zu: vec![5.0],
        };
        let d = Interior {
            x: vec![1.0],
            y: vec![-1.0],
            sl: vec![-8.0],
            su: vec![1.0],
            zl: vec![1.0],
            zu: vec![-10.0],
        };
        let (bp, bd) = blockers_par(&p, &d, 1);
        assert_eq!((bp.alpha, bd.alpha), (0.25, 0.5));
        let mut trial = p.clone();
        assert!(update(&mut p, &d, &mut trial, 1));
        assert_eq!(p.x[0], 0.25 * (1.0 - 1e-8));
        assert_eq!(p.y[0], -0.5 * (1.0 - 1e-8));
        assert!(usable(&p));
        let before = p.clone();
        let mut bad = d;
        bad.x[0] = f64::NAN;
        assert!(!update(&mut p, &bad, &mut trial, 1));
        assert_eq!(p.x, before.x);
        assert_eq!(p.sl, before.sl);
        assert_eq!(p.zl, before.zl);
    }

    #[test]
    fn parallel_spmv_and_residual_match_serial_on_large_matrix() {
        let m = 300usize;
        let cols = 6_000usize;
        let mut start = Vec::with_capacity(cols + 1);
        let mut row = Vec::with_capacity(cols * 20);
        let mut value = Vec::with_capacity(cols * 20);
        start.push(0);
        for j in 0..cols {
            let mut rlist: Vec<u32> = (0..20).map(|k| ((j * 13 + k * 17) % m) as u32).collect();
            rlist.sort_unstable();
            rlist.dedup();
            for (idx, r) in rlist.into_iter().enumerate() {
                row.push(r);
                value.push(if (j + idx) % 2 == 0 { 1.25 } else { -0.75 });
            }
            start.push(row.len());
        }
        assert!(row.len() >= PARALLEL_SPMV_NNZ);
        let logical = vec![0u32, 1, (m - 1) as u32];
        let n = cols + logical.len();
        let b = vec![1.0; m];
        let c = vec![0.5; n];
        let lower = vec![0.0; n];
        let upper = vec![10.0; n];
        let f = Form {
            structural: Csc {
                rows: m,
                cols,
                start: &start,
                row: &row,
                value: &value,
            },
            logical_row: &logical,
            b: &b,
            c: &c,
            lower: &lower,
            upper: &upper,
            offset: 0.0,
        };
        let x: Vec<f64> = (0..n).map(|j| ((j * 7) % 19) as f64 * 0.1 - 0.5).collect();
        let y: Vec<f64> = (0..m).map(|i| ((i * 5) % 17) as f64 * 0.2 - 1.0).collect();

        let mut ax_seq = vec![0.0; m];
        let mut ax_par = vec![0.0; m];
        let mut aty_seq = vec![0.0; n];
        let mut aty_par = vec![0.0; n];

        let workers = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        multiply_par(f, &x, &mut ax_seq, 1);
        transpose_par(f, &y, &mut aty_seq, 1);
        workers.install(|| {
            multiply_par(f, &x, &mut ax_par, 4);
            transpose_par(f, &y, &mut aty_par, 4);
        });
        for (a, b) in ax_seq.iter().zip(&ax_par) {
            assert!(
                (a - b).abs() <= 1e-11 * (1.0 + a.abs()),
                "Ax mismatch: {a} vs {b}"
            );
        }
        for (a, b) in aty_seq.iter().zip(&aty_par) {
            assert_eq!(a.to_bits(), b.to_bits(), "A^T y not bitwise equal");
        }

        let bounds = Bounds::new(f);
        let p = Interior {
            x: vec![1.0; n],
            y: vec![0.5; m],
            sl: vec![1.0; bounds.lower.len()],
            zl: vec![1.0; bounds.lower.len()],
            su: vec![1.0; bounds.upper.len()],
            zu: vec![1.0; bounds.upper.len()],
        };
        let d = Interior {
            x: x.clone(),
            y: y.clone(),
            sl: vec![0.1; bounds.lower.len()],
            zl: vec![-0.2; bounds.lower.len()],
            su: vec![0.15; bounds.upper.len()],
            zu: vec![-0.05; bounds.upper.len()],
        };
        let rhs = NewtonRhs::new(f, &bounds);
        let par_ctl = Control {
            threads: 4,
            ..Control::default()
        };
        let rf = Refinement::new(f, &bounds, &p, &par_ctl);
        let eq = NewtonEquations {
            f,
            bounds: &bounds,
            p: &p,
            reg: Reg::default(),
            options: &KktOptions::default(),
        };
        let mut def_seq = NewtonRhs::new(f, &bounds);
        let mut def_par = NewtonRhs::new(f, &bounds);
        let mut ar_seq = vec![0.0; m];
        let mut ac_seq = vec![0.0; n];
        let mut ar_par = vec![0.0; m];
        let mut ac_par = vec![0.0; n];
        let mut par_rb = Vec::new();
        let mut par_ar = Vec::new();
        let w_seq = def_seq.residual(
            &eq,
            &d,
            &rhs,
            &mut ar_seq,
            &mut ac_seq,
            &rf.row_norms,
            &rf.col_norms,
            None,
            &mut par_rb,
            &mut par_ar,
            1,
        );
        let w_par = workers.install(|| {
            def_par.residual(
                &eq,
                &d,
                &rhs,
                &mut ar_par,
                &mut ac_par,
                &rf.row_norms,
                &rf.col_norms,
                rf.csr.as_ref(),
                &mut par_rb,
                &mut par_ar,
                4,
            )
        });
        assert!(
            (w_seq - w_par).abs() <= 1e-11 * (1.0 + w_seq.abs()),
            "omega mismatch: {w_seq} vs {w_par}"
        );
        for (a, b) in def_seq.rb.iter().zip(&def_par.rb) {
            assert!((a - b).abs() <= 1e-11 * (1.0 + a.abs()));
        }
        for (a, b) in def_seq.rc.iter().zip(&def_par.rc) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    #[test]
    fn wide_parallel_barrier_kernels_match_serial() {
        // n = 70_000 >= PAR_VEC_LEN exercises every parallel O(n) vector kernel
        // in barrier.rs (diagonal, residuals, A^T y certificate reuse, blockers,
        // trial_mu, centrality_rhs, update, and 4T end-to-end barrier solve).
        use crate::kkt::analyze_kkt;
        let m = 64usize;
        let cols = 70_000usize;
        let mut start = Vec::with_capacity(cols + 1);
        let mut row = Vec::with_capacity(cols * 3);
        let mut value = Vec::with_capacity(cols * 3);
        start.push(0);
        for j in 0..cols {
            let r0 = (j % m) as u32;
            let r1 = ((j * 7 + 3) % m) as u32;
            if r0 == r1 {
                row.push(r0);
                value.push(1.0);
            } else {
                let (lo, hi) = if r0 < r1 { (r0, r1) } else { (r1, r0) };
                row.push(lo);
                value.push(1.0);
                row.push(hi);
                value.push(0.25);
            }
            start.push(row.len());
        }
        let logical = Vec::new();
        let n = cols;
        let lower: Vec<f64> = (0..n)
            .map(|j| if j % 11 == 0 { f64::NEG_INFINITY } else { 0.0 })
            .collect();
        let upper: Vec<f64> = (0..n)
            .map(|j| if j % 7 == 0 { f64::INFINITY } else { 2.0 })
            .collect();
        let c: Vec<f64> = (0..n)
            .map(|j| ((j * 13 % 29) as f64 - 14.0) * 0.1)
            .collect();
        let mut b = vec![0.0; m];
        for j in 0..cols {
            for k in start[j]..start[j + 1] {
                b[row[k] as usize] += value[k] * 0.5;
            }
        }
        let f = Form {
            structural: Csc {
                rows: m,
                cols,
                start: &start,
                row: &row,
                value: &value,
            },
            logical_row: &logical,
            b: &b,
            c: &c,
            lower: &lower,
            upper: &upper,
            offset: 0.0,
        };
        let bounds = Bounds::new(f);
        assert!(bounds.lower.len() >= PAR_VEC_LEN - 10_000);
        let p = Interior {
            x: (0..n).map(|j| 0.4 + (j % 5) as f64 * 0.1).collect(),
            y: (0..m).map(|i| (i % 7) as f64 * 0.2 - 0.5).collect(),
            sl: vec![0.6; bounds.lower.len()],
            zl: vec![1.2; bounds.lower.len()],
            su: vec![1.4; bounds.upper.len()],
            zu: vec![0.8; bounds.upper.len()],
        };
        let d = Interior {
            x: (0..n).map(|j| ((j % 9) as f64 - 4.0) * 0.05).collect(),
            y: (0..m).map(|i| ((i % 5) as f64 - 2.0) * 0.1).collect(),
            sl: (0..bounds.lower.len())
                .map(|k| if k % 3 == 0 { -0.3 } else { 0.1 })
                .collect(),
            zl: (0..bounds.lower.len())
                .map(|k| if k % 5 == 0 { -0.4 } else { 0.2 })
                .collect(),
            su: (0..bounds.upper.len())
                .map(|k| if k % 4 == 0 { -0.5 } else { 0.15 })
                .collect(),
            zu: (0..bounds.upper.len())
                .map(|k| if k % 6 == 0 { -0.25 } else { 0.05 })
                .collect(),
        };
        let workers = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();

        let (mut h_seq, mut h_par) = (vec![0.0; n], vec![0.0; n]);
        bounds.diagonal_par(&p, &mut h_seq, 1);
        workers.install(|| bounds.diagonal_par(&p, &mut h_par, 4));
        assert_eq!(h_seq, h_par);

        let mut r_seq = Residuals::new(f, &bounds);
        let mut r_par = Residuals::new(f, &bounds);
        let mut aty_buf = vec![0.0; n];
        let mut par_rb = Vec::new();
        r_seq.evaluate_par(f, &bounds, &p, 1);
        workers.install(|| {
            r_par.evaluate_par_with_aty(f, &bounds, &p, None, &mut par_rb, Some(&mut aty_buf), 4)
        });
        assert!((r_seq.primal - r_par.primal).abs() <= 1e-12 * (1.0 + r_seq.primal));
        assert!((r_seq.dual - r_par.dual).abs() <= 1e-12 * (1.0 + r_seq.dual));
        assert!((r_seq.gap - r_par.gap).abs() <= 1e-12 * (1.0 + r_seq.gap));
        assert!((r_seq.mu - r_par.mu).abs() <= 1e-12 * (1.0 + r_seq.mu));

        // Verify reused A^T y certificate matches fresh computation.
        let mut cw_seq = CertificateWork {
            x: &mut vec![0.0; n],
            y: &mut vec![0.0; m],
            scales: &mut vec![0.0; n],
        };
        let mut cw_par = CertificateWork {
            x: &mut aty_buf,
            y: &mut vec![0.0; m],
            scales: &mut vec![0.0; n],
        };
        let c_seq = primal_certificate_with_aty(f, &bounds, &p.y, 1e-9, &mut cw_seq, false, 1);
        let c_par = workers
            .install(|| primal_certificate_with_aty(f, &bounds, &p.y, 1e-9, &mut cw_par, true, 4));
        assert_eq!(c_seq, c_par);

        // Blockers, trial_mu, centrality_rhs, update parity.
        let (bp_s, bd_s) = blockers_par(&p, &d, 1);
        let (bp_p, bd_p) = workers.install(|| blockers_par(&p, &d, 4));
        assert_eq!(bp_s.alpha.to_bits(), bp_p.alpha.to_bits());
        assert_eq!(bd_s.alpha.to_bits(), bd_p.alpha.to_bits());
        let mu_s = trial_mu_par(&p, &d, bp_s.alpha, bd_s.alpha, 1);
        let mu_p = workers.install(|| trial_mu_par(&p, &d, bp_p.alpha, bd_p.alpha, 4));
        assert!((mu_s - mu_p).abs() <= 1e-12 * (1.0 + mu_s));

        let mut p_s = p.clone();
        let mut p_p = p.clone();
        let mut tr_s = p.clone();
        let mut tr_p = p.clone();
        assert!(update(&mut p_s, &d, &mut tr_s, 1));
        assert!(workers.install(|| update(&mut p_p, &d, &mut tr_p, 4)));
        assert_eq!(p_s.x, p_p.x);
        assert_eq!(p_s.sl, p_p.sl);
        assert_eq!(p_s.zl, p_p.zl);

        // End-to-end 4T barrier solve on a boxed wide LP matches 1T objective.
        let lb_box = vec![0.0; n];
        let ub_box = vec![2.0; n];
        let f_box = Form {
            lower: &lb_box,
            upper: &ub_box,
            ..f
        };
        let opts = IpmOptions {
            max_iter: 4,
            max_correctors: 1,
            run_crossover: false,
            ..Default::default()
        };
        let seq_ctl = Control {
            threads: 1,
            ..Default::default()
        };
        let par_ctl = Control {
            threads: 4,
            ..Default::default()
        };
        let mut kkt_seq = analyze_kkt(f_box, &opts.kkt, &seq_ctl).unwrap();
        let res_seq = run_barrier(f_box, &mut *kkt_seq, &opts, &seq_ctl);
        let res_par = workers.install(|| {
            let mut kkt_par = analyze_kkt(f_box, &opts.kkt, &par_ctl).unwrap();
            run_barrier(f_box, &mut *kkt_par, &opts, &par_ctl)
        });
        assert!(
            (res_seq.primal_obj - res_par.primal_obj).abs()
                <= 1e-8 * (1.0 + res_seq.primal_obj.abs()),
            "wide barrier 4T vs 1T objective mismatch: seq={} par={}",
            res_seq.primal_obj,
            res_par.primal_obj
        );
    }

    /// Verify runtime-dispatched SIMD kernels match scalar IEEE-754 results across
    /// empty, sub-vector, aligned, and odd-tail slice lengths.
    #[test]
    fn simd_kernels_match_scalar_across_lengths() {
        for len in [0usize, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 63, 64, 65, 131] {
            let a: Vec<f64> = (0..len)
                .map(|i| ((i as f64) * 1.37 - 41.5) * if i % 3 == 0 { -1.0 } else { 1.0 })
                .collect();
            let b: Vec<f64> = (0..len).map(|i| ((i as f64) * 0.73 + 3.25) * 0.5).collect();

            let scalar_norm = a.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
            assert_eq!(norm(&a).to_bits(), scalar_norm.to_bits());

            let scalar_min_zero = a.iter().copied().fold(0.0_f64, f64::min);
            assert_eq!(
                SIMD_ARCH.dispatch(SimdMinZero(&a)).to_bits(),
                scalar_min_zero.to_bits()
            );

            let scalar_abs_dot: f64 = a.iter().zip(&b).map(|(x, y)| (x * y).abs()).sum();
            let simd_abs_dot = SIMD_ARCH.dispatch(SimdAbsDot(&a, &b));
            assert!(
                (simd_abs_dot - scalar_abs_dot).abs() <= 1e-12 * (1.0 + scalar_abs_dot),
                "abs_dot len={len}: simd={simd_abs_dot} scalar={scalar_abs_dot}"
            );

            let weight = -0.375;
            let mut got = a.clone();
            let mut expected = a.clone();
            add(&mut got, &b, weight);
            for (e, &bv) in expected.iter_mut().zip(&b) {
                *e += weight * bv;
            }
            assert_eq!(got, expected);
        }
    }

    /// Regression test for large-cost one-sided (dualized-style) and large-bound
    /// boxed LPs: `starting_point` must lift individually violated slacks by
    /// Mehrotra's `1 + 0.5 * |raw|` floor without clamping to 4.0, keep `dual_scale_for`
    /// gentle (`>= 1e-3`) on large boxes, and converge cleanly in few iterations.
    #[test]
    fn starting_point_handles_large_dualized_costs_and_large_boxes() {
        // Part A: Dualized-like one-sided LP (`x >= 0`, `u = +inf`) with large
        // negative costs `c = [-5000, -3000, 10, 20]` and equality constraints
        // `x0 + x2 = 100`, `x1 + x3 = 200`.
        let start = [0usize, 1, 2, 3, 4];
        let row = [0u32, 1, 0, 1];
        let value = [1.0, 1.0, 1.0, 1.0];
        let b = [100.0, 200.0];
        let c = [-5000.0, -3000.0, 10.0, 20.0];
        let lower = [0.0; 4];
        let upper = [f64::INFINITY; 4];
        let f = Form {
            structural: Csc {
                rows: 2,
                cols: 4,
                start: &start,
                row: &row,
                value: &value,
            },
            logical_row: &[],
            b: &b,
            c: &c,
            lower: &lower,
            upper: &upper,
            offset: 0.0,
        };
        let opts = IpmOptions {
            run_crossover: false,
            ..tight_options()
        };
        let ctl = Control::default();
        let mut kkt = crate::kkt::analyze_kkt(f, &opts.kkt, &ctl).unwrap();
        let bounds = Bounds::new(f);
        let mut p = Interior {
            x: vec![0.0; 4],
            y: vec![0.0; 2],
            sl: vec![1.0; 4],
            zl: vec![1.0; 4],
            su: Vec::new(),
            zu: Vec::new(),
        };
        let mut work = StepWork::new(f, &bounds, &p, &ctl);
        let mut rb = vec![0.0; 2];
        let id = vec![1.0; 4];
        starting_point(f, &bounds, &mut p, &mut work, &mut rb, &id, &mut *kkt, &ctl).unwrap();
        // Violated dual slack (~ -2505) must be lifted far above the old 4.0 clamp.
        assert!(
            p.zl[0] > 500.0 && p.zl[1] > 500.0,
            "violated dual slacks must not be clamped to 4.0: zl={:?}",
            p.zl
        );
        let exit = run_barrier(f, &mut *kkt, &opts, &ctl);
        assert_eq!(exit.status, BarrierStatus::OptimalInterior);
        assert!(
            exit.iterations <= 16,
            "expected fast convergence on large-cost one-sided LP, got {} iters",
            exit.iterations
        );
        // Optimum: x0 = 100, x1 = 200, obj = -1_100_000.
        assert!(
            (exit.primal_obj - (-1_100_000.0)).abs() <= 1e-3,
            "unexpected obj on large-cost one-sided LP: {exit:?}"
        );

        // Part B: Boxed LP with large upper bound `5e5` (`Linf`/`L1`-style):
        // `dual_scale_for` must keep `z_min >= 1e-3` so `H = z/s` is not
        // crushed to `1e-12` on iteration 0.
        let ub_big = [5e5, 5e5, 10.0, 10.0];
        let c_box = [1.0, 0.5, 2.0, 3.0];
        let b_box = [10.0, 5.0];
        let f_box = Form {
            c: &c_box,
            b: &b_box,
            upper: &ub_big,
            ..f
        };
        let mut kkt_b = crate::kkt::analyze_kkt(f_box, &opts.kkt, &ctl).unwrap();
        let bounds_b = Bounds::new(f_box);
        let mut pb = Interior {
            x: vec![0.0; 4],
            y: vec![0.0; 2],
            sl: vec![1.0; 4],
            zl: vec![1.0; 4],
            su: vec![1.0; 4],
            zu: vec![1.0; 4],
        };
        let mut work_b = StepWork::new(f_box, &bounds_b, &pb, &ctl);
        starting_point(
            f_box,
            &bounds_b,
            &mut pb,
            &mut work_b,
            &mut rb,
            &id,
            &mut *kkt_b,
            &ctl,
        )
        .unwrap();
        let z_min = pb
            .zl
            .iter()
            .chain(&pb.zu)
            .copied()
            .fold(f64::INFINITY, f64::min);
        assert!(
            z_min >= 1e-3,
            "sqrt dual scaling must keep z_min >= 1e-3 on 5e5 box, got {z_min:e}"
        );
        let exit_b = run_barrier(f_box, &mut *kkt_b, &opts, &ctl);
        assert_eq!(exit_b.status, BarrierStatus::OptimalInterior);
        assert!(exit_b.iterations <= 16);
    }

    /// HiPO `theta` small-diagonal damping (`Iterate.cpp:95`):
    /// - Free variables (`h == 0.0`) remain `0.0`.
    /// - Entries `h >= 1e-12` are 100% bit-identical to raw `z_l/s_l + z_u/s_u`.
    /// - Tiny positive entries `0 < h < 1e-12` are smoothly damped via
    ///   `sqrt(1e-12 * h)` identically across 1T and 4T, improving `(h + r_p)^{-1}`
    ///   conditioning without hurting tight `< 1e-10` barrier convergence.
    #[test]
    fn theta_small_diagonal_damping_preserves_large_and_damps_tiny_and_converges() {
        // Test exact scalar and wide parallel `Bounds::diagonal_par` bit-identity.
        let n = PAR_VEC_LEN + 8;
        let lower: Vec<f64> = (0..n)
            .map(|j| if j == 0 { f64::NEG_INFINITY } else { 0.0 })
            .collect();
        let upper = vec![f64::INFINITY; n];
        let start = vec![0usize; n + 1];
        let b: [f64; 0] = [];
        let c = vec![0.0; n];
        let f = Form {
            structural: Csc {
                rows: 0,
                cols: n,
                start: &start,
                row: &[],
                value: &[],
            },
            logical_row: &[],
            b: &b,
            c: &c,
            lower: &lower,
            upper: &upper,
            offset: 0.0,
        };
        let bounds = Bounds::new(f);
        let mut sl = vec![1.0; bounds.lower.len()];
        let mut zl = vec![1.0; bounds.lower.len()];
        // Assign representative raw `h = zl / sl` across tiny, boundary, and large scales.
        let samples = [1e-24, 1e-20, 1e-16, 1e-14, 1e-12, 1e-11, 1e-6, 1.0, 1e8];
        for (k, &raw) in samples.iter().enumerate() {
            sl[k] = 1.0;
            zl[k] = raw;
        }
        let p = Interior {
            x: vec![1.0; n],
            y: Vec::new(),
            sl,
            zl,
            su: Vec::new(),
            zu: Vec::new(),
        };
        let (mut h_seq, mut h_par) = (vec![0.0; n], vec![0.0; n]);
        bounds.diagonal(&p, &mut h_seq);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        pool.install(|| bounds.diagonal_par(&p, &mut h_par, 4));
        assert_eq!(h_seq, h_par, "1T and 4T damped diagonals must be bit-exact");
        // Variable 0 is free (`lower = -inf, upper = +inf`), so `h[0]` must stay `0.0`.
        assert_eq!(h_seq[0].to_bits(), 0.0_f64.to_bits());
        // Check each sample (`j = k + 1`).
        for (k, &raw) in samples.iter().enumerate() {
            let got = h_seq[k + 1];
            if raw >= THETA_DAMP_THRESHOLD {
                assert_eq!(
                    got.to_bits(),
                    raw.to_bits(),
                    "h >= 1e-12 must stay bit-identical for raw={raw:e}"
                );
            } else {
                let expected = (THETA_DAMP_THRESHOLD * raw).sqrt();
                assert_eq!(
                    got.to_bits(),
                    expected.to_bits(),
                    "0 < h < 1e-12 must match sqrt(1e-12 * h) for raw={raw:e}"
                );
                assert!(got > raw && got < THETA_DAMP_THRESHOLD);
            }
        }
        // Strictly monotone on tiny positive entries and sharply reduces theta blowup.
        assert!(h_seq[1] < h_seq[2] && h_seq[2] < h_seq[3] && h_seq[3] < h_seq[4]);
        let r_p = 1e-14;
        let theta_raw = 1.0 / (1e-14 + r_p);
        let theta_damped = 1.0 / (h_seq[4] + r_p);
        assert!(
            theta_damped < 0.2 * theta_raw,
            "damping should cut theta growth at h=1e-14: raw={theta_raw:e} damped={theta_damped:e}"
        );

        // End-to-end tight-tolerance (`1e-10`) barrier solve where active basic variables
        // drive `z/s` well below `1e-12` late in the solve.
        let lp = Problem::new(
            &[&[1.0, 1.0, 0.5, 0.25], &[0.5, 0.0, 1.0, 1.0]],
            &[1.0, 4.0, 2.0, 5.0],
            &[0.0; 4],
            &[INF; 4],
            &[(10.0, 10.0), (8.0, 8.0)],
        );
        let form = lp.form();
        let opts = IpmOptions {
            run_crossover: false,
            ..tight_options()
        };
        let ctl = Control::default();
        let mut kkt = crate::kkt::analyze_kkt(form, &opts.kkt, &ctl).unwrap();
        let exit = run_barrier(form, &mut *kkt, &opts, &ctl);
        assert_eq!(exit.status, BarrierStatus::OptimalInterior);
        assert!(exit.primal_residual <= 1e-10);
        assert!(exit.dual_residual <= 1e-10);
        assert!(exit.rel_gap <= 1e-10);
        assert!(
            exit.barrier_diag.iter().any(|&v| v < 1e-10),
            "expected small late-barrier diagonals on basic variables: {:?}",
            exit.barrier_diag
        );
    }

    /// HiPO flop/NNZ-driven Gondzio MCC budget keeps cheap/medium factors lean
    /// (`1..=2` correctors) while scaling smoothly up to `10` on genuinely
    /// factor-dominated dense-front KKT systems and honoring explicit caller caps.
    #[test]
    fn flop_nnz_corrector_budget_scales_deterministically_up_to_ten() {
        let mk = |nnz_l, factor_flops| FactorStats {
            nnz_l,
            factor_flops,
            pivot_perturbations: 0,
            used_woodbury: false,
            used_augmented: false,
        };
        // Explicit `limit == 0` disables correctors; small explicit limits are honored.
        assert_eq!(
            deterministic_corrector_budget(mk(500_000, 1e12), 1_000, 0),
            0
        );
        assert_eq!(
            deterministic_corrector_budget(mk(500_000, 1e12), 1_000, 1),
            1
        );
        assert_eq!(
            deterministic_corrector_budget(mk(500_000, 1e12), 1_000, 3),
            3
        );
        // Zero nnz or dim falls back cleanly to caller limit.
        assert_eq!(deterministic_corrector_budget(mk(0, 0.0), 1_000, 4), 4);
        assert_eq!(deterministic_corrector_budget(mk(10_000, 1e8), 0, 4), 4);

        // Exact symbolic `factor_flops` scaling (matching HiPO `560 * nnz_l` ratio):
        let dim = 10_000;
        let nnz = 1_000_000;
        let light = deterministic_corrector_budget(mk(nnz, 50.0 * nnz as f64), dim, 4);
        let medium = deterministic_corrector_budget(mk(nnz, 400.0 * nnz as f64), dim, 4);
        let pde = deterministic_corrector_budget(mk(nnz, 1700.0 * nnz as f64), dim, 4);
        let dense_root = deterministic_corrector_budget(mk(nnz, 4500.0 * nnz as f64), dim, 4);
        let extreme = deterministic_corrector_budget(mk(nnz, 6500.0 * nnz as f64), dim, 4);

        assert_eq!(light, 1);
        assert_eq!(medium, 1);
        assert_eq!(pde, 3);
        assert_eq!(dense_root, 8);
        assert_eq!(extreme, 10);

        // Monotonicity and strict determinism across repeated calls.
        let curve = [light, medium, pde, dense_root, extreme];
        for pair in curve.windows(2) {
            assert!(pair[0] <= pair[1], "budget must be monotone: {curve:?}");
        }
        for mult in [50.0, 400.0, 1700.0, 4500.0, 6500.0] {
            let b1 = deterministic_corrector_budget(mk(nnz, mult * nnz as f64), dim, 4);
            let b2 = deterministic_corrector_budget(mk(nnz, mult * nnz as f64), dim, 4);
            assert_eq!(b1, b2);
        }
    }

    /// Near-zero objective (`||c||_2 < 1e-6`, feasibility-only LP) and near-zero RHS
    /// (`||b||_2 < 1e-6`, homogeneous LP) starting points stay well-centered and
    /// converge cleanly to `< 1e-10` accuracy.
    #[test]
    fn zero_objective_and_zero_rhs_starting_point_well_centered_and_converges() {
        // Part A: Feasibility-only boxed LP (`c = 0`, `x0 + x1 = 1.0`, `x1 + x2 = 1.2`, `0 <= x <= 1`).
        let start = [0usize, 1, 3, 4];
        let row = [0u32, 0, 1, 1];
        let value = [1.0, 1.0, 1.0, 1.0];
        let b = [1.0, 1.2];
        let c_zero = [0.0; 3];
        let lower = [0.0; 3];
        let upper = [1.0; 3];
        let f_feas = Form {
            structural: Csc {
                rows: 2,
                cols: 3,
                start: &start,
                row: &row,
                value: &value,
            },
            logical_row: &[],
            b: &b,
            c: &c_zero,
            lower: &lower,
            upper: &upper,
            offset: 0.0,
        };
        let opts = IpmOptions {
            run_crossover: false,
            ..tight_options()
        };
        let ctl = Control::default();
        let mut kkt = crate::kkt::analyze_kkt(f_feas, &opts.kkt, &ctl).unwrap();
        let bounds = Bounds::new(f_feas);
        let mut p = Interior {
            x: vec![0.0; 3],
            y: vec![0.0; 2],
            sl: vec![1.0; 3],
            zl: vec![1.0; 3],
            su: vec![1.0; 3],
            zu: vec![1.0; 3],
        };
        let mut work = StepWork::new(f_feas, &bounds, &p, &ctl);
        let mut rb = vec![0.0; 2];
        let id = vec![1.0; 3];
        starting_point(
            f_feas, &bounds, &mut p, &mut work, &mut rb, &id, &mut *kkt, &ctl,
        )
        .unwrap();
        assert!(usable(&p));
        // Exact `c = 0` keeps well-centered strictly positive dual slacks without an extra solve.
        assert!(p.zl.iter().chain(&p.zu).all(|&z| z >= 1.0));
        let exit = run_barrier(f_feas, &mut *kkt, &opts, &ctl);
        assert_eq!(exit.status, BarrierStatus::OptimalInterior);
        assert!(exit.primal_residual <= 1e-10);
        assert!(exit.dual_residual <= 1e-10);
        assert!(exit.rel_gap <= 1e-10);
        assert!(exit.iterations <= 16);

        // Part A2: Near-zero nonzero objective (`0 < ||c||_2 < 1e-6`) gets HiPO's
        // `+1e-3` projection perturbation so `y` is non-degenerate (`norm(y) > 1e-6`).
        let c_tiny = [1e-9, -1e-9, 1e-9];
        let f_tiny = Form {
            c: &c_tiny,
            ..f_feas
        };
        let mut kkt_t = crate::kkt::analyze_kkt(f_tiny, &opts.kkt, &ctl).unwrap();
        let mut pt = Interior {
            x: vec![0.0; 3],
            y: vec![0.0; 2],
            sl: vec![1.0; 3],
            zl: vec![1.0; 3],
            su: vec![1.0; 3],
            zu: vec![1.0; 3],
        };
        let mut work_t = StepWork::new(f_tiny, &bounds, &pt, &ctl);
        starting_point(
            f_tiny,
            &bounds,
            &mut pt,
            &mut work_t,
            &mut rb,
            &id,
            &mut *kkt_t,
            &ctl,
        )
        .unwrap();
        assert!(usable(&pt));
        assert!(
            norm(&pt.y) > 1e-6,
            "near-zero objective LP starting point should break tiny-y degeneracy: y={:?}",
            pt.y
        );
        let exit_t = run_barrier(f_tiny, &mut *kkt_t, &opts, &ctl);
        assert_eq!(exit_t.status, BarrierStatus::OptimalInterior);
        assert!(exit_t.primal_residual <= 1e-10);
        assert!(exit_t.dual_residual <= 1e-10);
        assert!(exit_t.rel_gap <= 1e-10);
        assert!(exit_t.iterations <= 16);

        // Part B: Homogeneous RHS LP (`b = 0`, nontrivial cost `c`, `0 <= x <= 1`).
        let b_zero = [0.0, 0.0];
        let c_nz = [1.0, -2.0, 0.5];
        let val_hom = [1.0, -1.0, 1.0, -1.0];
        let f_hom = Form {
            structural: Csc {
                rows: 2,
                cols: 3,
                start: &start,
                row: &row,
                value: &val_hom,
            },
            logical_row: &[],
            b: &b_zero,
            c: &c_nz,
            lower: &lower,
            upper: &upper,
            offset: 0.0,
        };
        let mut kkt_h = crate::kkt::analyze_kkt(f_hom, &opts.kkt, &ctl).unwrap();
        let mut ph = Interior {
            x: vec![0.0; 3],
            y: vec![0.0; 2],
            sl: vec![1.0; 3],
            zl: vec![1.0; 3],
            su: vec![1.0; 3],
            zu: vec![1.0; 3],
        };
        let mut work_h = StepWork::new(f_hom, &bounds, &ph, &ctl);
        starting_point(
            f_hom,
            &bounds,
            &mut ph,
            &mut work_h,
            &mut rb,
            &id,
            &mut *kkt_h,
            &ctl,
        )
        .unwrap();
        assert!(usable(&ph));
        assert!(
            norm(&ph.x) > 1e-6,
            "zero-RHS LP starting point should break x=0 degeneracy: x={:?}",
            ph.x
        );
        let exit_h = run_barrier(f_hom, &mut *kkt_h, &opts, &ctl);
        assert_eq!(exit_h.status, BarrierStatus::OptimalInterior);
        assert!(exit_h.primal_residual <= 1e-10);
        assert!(exit_h.dual_residual <= 1e-10);
        assert!(exit_h.rel_gap <= 1e-10);
        // Optimum: x0 = x1 = x2 = 1.0, obj = -0.5.
        assert!((exit_h.primal_obj - (-0.5)).abs() <= 1e-8);
    }

    /// Regression test for heavy-tailed dualized LPs (sparse `b`, wide one-sided `c`
    /// where 98% of variables have `c = 1` and a small tail has `|c| ~ 5000`):
    /// - Violated outlier dual slacks must still be lifted individually (`> 1000`)
    ///   so step 0 is never blocked.
    /// - Global complementarity balancing (`bal_s`, `bal_z`) must stay capped at
    ///   `MAX_GLOBAL_SHIFT` so the outlier tail does not inflate every unit-scale
    ///   one-sided dual variable and initial `mu`.
    #[test]
    fn starting_point_outlier_dual_costs_do_not_pollute_unit_scale_one_sided_vars() {
        let m = 20usize;
        let n = 40usize;
        let mut start = Vec::with_capacity(n + 1);
        let mut row = Vec::with_capacity(n);
        let mut value = Vec::with_capacity(n);
        for j in 0..n {
            start.push(row.len());
            row.push((j % m) as u32);
            value.push(1.0);
        }
        start.push(row.len());
        // Sparse RHS (only 1 nonzero, mirroring dualized scheduling LPs).
        let mut b = vec![0.0; m];
        b[0] = 1.0;
        // Heavy-tailed objective: most columns are unit cost `1.0`, one row pair has `-5000 / 10`.
        let mut c = vec![1.0; n];
        c[0] = -5000.0;
        c[m] = 10.0;
        c[1] = 5000.0;
        let lower = vec![0.0; n];
        let upper = vec![f64::INFINITY; n];
        let f = Form {
            structural: Csc {
                rows: m,
                cols: n,
                start: &start,
                row: &row,
                value: &value,
            },
            logical_row: &[],
            b: &b,
            c: &c,
            lower: &lower,
            upper: &upper,
            offset: 0.0,
        };
        let opts = IpmOptions {
            run_crossover: false,
            ..tight_options()
        };
        let ctl = Control::default();
        let mut kkt = crate::kkt::analyze_kkt(f, &opts.kkt, &ctl).unwrap();
        let bounds = Bounds::new(f);
        let mut p = Interior {
            x: vec![0.0; n],
            y: vec![0.0; m],
            sl: vec![1.0; n],
            zl: vec![1.0; n],
            su: Vec::new(),
            zu: Vec::new(),
        };
        let mut work = StepWork::new(f, &bounds, &p, &ctl);
        let mut rb = vec![0.0; m];
        let id = vec![1.0; n];
        starting_point(f, &bounds, &mut p, &mut work, &mut rb, &id, &mut *kkt, &ctl).unwrap();
        // Outlier violated column `0` (`raw_z ~ -2505`) is individually lifted.
        assert!(
            p.zl[0] > 1000.0,
            "violated outlier dual slack must be lifted: zl[0]={}",
            p.zl[0]
        );
        // Unit-scale one-sided columns on unaffected rows (`j % m >= 2`) must NOT
        // be polluted by `bal_z` (rows 0 and 1 carry the ±5000 outlier costs).
        let max_unit_zl =
            p.zl.iter()
                .enumerate()
                .filter(|&(j, _)| j % m >= 2)
                .map(|(_, &v)| v)
                .fold(0.0_f64, f64::max);
        assert!(
            max_unit_zl <= 12.0,
            "outlier dual costs must not pollute unit-scale one-sided dual slacks: max_unit_zl={max_unit_zl}"
        );
        let exit = run_barrier(f, &mut *kkt, &opts, &ctl);
        assert_eq!(exit.status, BarrierStatus::OptimalInterior);
        assert!(
            exit.iterations <= 16,
            "expected fast convergence on heavy-tailed dualized LP, got {} iters",
            exit.iterations
        );
        // Optimum: x0 = 1, all other x_j = 0 -> obj = -5000.
        assert!((exit.primal_obj - (-5000.0)).abs() <= 1e-4);
    }
}
