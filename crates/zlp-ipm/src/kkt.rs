// Copyright (c) 2026 Liyan Zhao <i@zly2006.me>
//
// Selected KKT factorization and ordering algorithms in this file are Rust
// ports adapted from HiGHS (HiPO / factorhighs, MIT License, Copyright (c) ERGO-Code).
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

//! Sparse, symbolically reusable Newton factorizations of the signed IPM system.
//!
//! The factors may use stronger regularization after a failed factorization, but
//! refinement always checks the *requested* saddle-point equations. In particular,
//! a successful factorization alone never certifies a Newton direction.

use super::api::*;
use crossbeam_queue::SegQueue;
use faer::dyn_stack::{MemBuffer, MemStack, StackReq};
use faer::linalg::cholesky::llt::factor as dense_llt;
use faer::linalg::matmul::matmul as dense_matmul;
use faer::linalg::matmul::triangular as tri_matmul;
use faer::linalg::triangular_solve;
use faer::sparse::linalg::cholesky::{SymbolicCholeskyRaw, simplicial, supernodal};
use faer::sparse::linalg::{amd, qr};
use faer::sparse::{SparseColMatRef, SymbolicSparseColMat, SymbolicSparseColMatRef};
use faer::{Accum, Conj, Mat, MatMut, MatRef, Par};
use rayon::prelude::*;
use std::sync::LazyLock;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering as AtomicOrdering};
use std::time::Instant;

fn ipm_profile_enabled() -> bool {
    static ENABLED: LazyLock<bool> =
        LazyLock::new(|| std::env::var_os("ZLP_IPM_PROFILE").is_some());
    *ENABLED
}

#[derive(Default)]
struct KktProf {
    kind: &'static str,
    n_refactor: usize,
    n_factor_retries: usize,
    n_direct: usize,
    t_assemble: f64,
    t_factor: f64,
    t_border: f64,
    t_direct: f64,
    t_direct_tri: f64,
}

impl Drop for KktProf {
    fn drop(&mut self) {
        if ipm_profile_enabled() && (self.n_refactor > 0 || self.n_direct > 0) {
            eprintln!(
                "  [KKT prof {}] refactors={} (retries={}) direct={} | asm={:.3}s fac={:.3}s brd={:.3}s dir={:.3}s (tri={:.3}s)",
                self.kind,
                self.n_refactor,
                self.n_factor_retries,
                self.n_direct,
                self.t_assemble,
                self.t_factor,
                self.t_border,
                self.t_direct,
                self.t_direct_tri,
            );
        }
    }
}

const PAR_VEC_LEN: usize = 65_536;

#[inline]
fn faer_par(threads: usize) -> Par {
    if threads <= 1 {
        Par::Seq
    } else {
        Par::rayon(threads)
    }
}

fn failed(message: impl Into<String>) -> KktError {
    KktError::FactorFailed(message.into())
}

#[inline]
fn check_stop(ctl: &Control<'_>) -> Result<(), KktError> {
    if ctl.is_stopped() {
        Err(KktError::Interrupted)
    } else {
        Ok(())
    }
}

fn budget(bytes: usize, ctl: &Control<'_>) -> Result<(), KktError> {
    check_stop(ctl)?;
    if bytes == usize::MAX || bytes > ctl.max_bytes {
        Err(KktError::MemoryBudget {
            required_bytes: bytes,
            limit_bytes: ctl.max_bytes,
        })
    } else {
        Ok(())
    }
}

/// Saturation makes arithmetic overflow a budget rejection, never an allocation.
fn bytes(count: usize, width: usize) -> usize {
    count.saturating_mul(width)
}

/// Saturating byte addition for memory-budget accounting.
fn sum(a: usize, b: usize) -> usize {
    a.saturating_add(b)
}

fn prefix_sum(counts: &[usize]) -> Vec<usize> {
    let mut ptr = vec![0usize; counts.len() + 1];
    for (i, &c) in counts.iter().enumerate() {
        ptr[i + 1] = ptr[i] + c;
    }
    ptr
}

/// Diagonal block size for intra-block Bunch–Kaufman `LDL^T` pivoting
/// (matches HiPO `kBlockSize = 128`). Swaps stay strictly inside each
/// `BK_BLOCK_SIZE × BK_BLOCK_SIZE` diagonal block so the static supernodal
/// sparsity pattern is 100% preserved.
const BK_BLOCK_SIZE: usize = 256;

/// Schenk–Gärtner / HiPO Bunch–Kaufman pivot threshold (`kAlphaBK = 0.01`).
const ALPHA_BK: f64 = 0.01;

/// Dynamic pivot regularization coefficient relative to `||M||_1` (matches HiPO
/// `kDynamicDiagCoeff = 1e-24`).
const DYNAMIC_DIAG_COEFF: f64 = 1e-24;

/// Safe floor for inline dynamic pivot regularization on low-norm or singular
/// augmented systems.
const DYNAMIC_DIAG_FLOOR: f64 = 1e-15;

/// Per-supernode bitmask flags stored in `NumericFactor::sn_pivot_flags`.
const SN_FLAG_HAS_SWAP: u8 = 1;
const SN_FLAG_HAS_2X2: u8 = 2;

#[inline]
fn expected_pivot_sign(orig_idx: usize, primal: usize) -> f64 {
    if orig_idx < primal { -1.0 } else { 1.0 }
}

#[inline]
fn bad_inertia(d: f64, orig_idx: usize, primal: usize) -> bool {
    !d.is_finite() || d * expected_pivot_sign(orig_idx, primal) <= 0.0
}

/// Compute `(hard_thresh, singular_thresh)` for inline dynamic pivot regularization:
/// - `hard_thresh = (scale_norm * 1e-24).clamp(1e-24, 1e-18)`: unconditional zero/underflow floor
///   (matches HiPO `kDynamicDiagCoeff = 1e-24` without clamping legitimate `1e-21` IPM pivots).
/// - `singular_thresh = (scale_norm * 1e-15).max(1e-15)`: clamp value and threshold for
///   rank-deficient columns whose diagonal and all remaining off-diagonals are `< singular_thresh`.
#[inline]
fn dynamic_reg_thresholds(scale_norm: f64) -> (f64, f64) {
    let hard = (scale_norm * DYNAMIC_DIAG_COEFF).clamp(1e-24, 1e-18);
    let singular = (scale_norm * DYNAMIC_DIAG_FLOOR).max(DYNAMIC_DIAG_FLOOR);
    (hard, singular)
}

/// Scale norm for dynamic pivot regularization: 1-norm of strictly off-diagonal
/// entries (the constraint coupling `A` / `A^T`), immune to `1e22+` active-bound
/// barrier diagonals. Falls back to the capped diagonal max on diagonal matrices.
fn sym_lower_scale_norm(input: SparseColMatRef<'_, usize, f64>, col_l1: &mut [f64]) -> f64 {
    let n = input.nrows();
    col_l1[..n].fill(0.0);
    let mut diag_max = 0.0_f64;
    for j in 0..n {
        for (&i, &v) in input.symbolic().row_idx_of_col_raw(j).iter().zip(input.val_of_col(j)) {
            let av = v.abs();
            if i == j {
                diag_max = diag_max.max(av);
            } else {
                col_l1[j] += av;
                col_l1[i] += av;
            }
        }
    }
    let off_norm1 = col_l1[..n].iter().copied().fold(0.0_f64, f64::max);
    col_l1[..n].fill(0.0);
    if off_norm1 > 0.0 {
        off_norm1
    } else {
        diag_max.min(1e12)
    }
}

/// Overflow-safe symmetric 2×2 inverse `[[d1, e], [e, d2]]^{-1} = [[id1, ie], [ie, id2]]`.
#[inline]
fn invert_2x2(d1: f64, d2: f64, e: f64) -> (f64, f64, f64) {
    let scale = d1.abs().max(d2.abs()).max(e.abs());
    let (d1s, d2s, es) = (d1 / scale, d2 / scale, e / scale);
    let inv_det_scale = 1.0 / ((d1s * d2s - es * es) * scale);
    (d2s * inv_det_scale, d1s * inv_det_scale, -es * inv_det_scale)
}

/// Immutable view of supernodal Bunch–Kaufman intra-block pivot metadata.
#[derive(Clone, Copy)]
struct BkPivotRef<'a> {
    /// Per-column intra-block permutation (`len == n` for supernodal `LDLT`, else empty).
    perm: &'a [u32],
    /// Off-diagonal `D_{k+1, k}` for 2×2 pivots (`len == n` for supernodal `LDLT`, else empty).
    pivot_2x2: &'a [f64],
    /// Per-supernode bitmask (`SN_FLAG_HAS_SWAP | SN_FLAG_HAS_2X2`; empty when not `LDLT`).
    flags: &'a [u8],
}

impl<'a> BkPivotRef<'a> {
    #[inline]
    fn sn_flags(&self, b: usize) -> u8 {
        self.flags.get(b).copied().unwrap_or(0)
    }
}

/// Apply forward intra-block permutation `y[i] = x[perm[i]]` in place (`jb <= BK_BLOCK_SIZE`).
#[inline]
fn permute_vec_fwd(x: &mut [f64], perm: &[u32]) {
    let jb = perm.len();
    let mut tmp = [0.0_f64; BK_BLOCK_SIZE];
    for i in 0..jb {
        tmp[i] = x[perm[i] as usize];
    }
    x[..jb].copy_from_slice(&tmp[..jb]);
}

/// Apply inverse intra-block permutation `x[perm[i]] = y[i]` in place (`jb <= BK_BLOCK_SIZE`).
#[inline]
fn permute_vec_inv(x: &mut [f64], perm: &[u32]) {
    let jb = perm.len();
    let mut tmp = [0.0_f64; BK_BLOCK_SIZE];
    tmp[..jb].copy_from_slice(&x[..jb]);
    for i in 0..jb {
        x[perm[i] as usize] = tmp[i];
    }
}

/// Symmetrically swap rows and columns `p < q` in a lower-triangular column-major
/// `jb × jb` diagonal block `d` (leading dimension `ld`), including already-factored
/// columns `0..p` of the same block, and update `perm_blk` and `signs_blk`.
#[inline]
fn swap_sym_lower(
    d: &mut [f64],
    ld: usize,
    jb: usize,
    p: usize,
    q: usize,
    perm_blk: &mut [u32],
    signs_blk: &mut [f64],
) {
    if p == q {
        return;
    }
    let (p, q) = if p < q { (p, q) } else { (q, p) };
    // 1. Diagonal entries (p, p) <-> (q, q).
    d.swap(p * ld + p, q * ld + q);
    // 2. Already-factored columns 0..p inside this block: row p <-> row q.
    for c in 0..p {
        d.swap(c * ld + p, c * ld + q);
    }
    // 3. Unfactored rows below q: (r, p) <-> (r, q).
    for r in (q + 1)..jb {
        d.swap(p * ld + r, q * ld + r);
    }
    // 4. Unfactored entries strictly between p and q: (k, p) <-> (q, k).
    for k in (p + 1)..q {
        d.swap(p * ld + k, k * ld + q);
    }
    perm_blk.swap(p, q);
    signs_blk.swap(p, q);
}

/// Find `(row_idx, max_abs)` of the largest off-diagonal entry in column/row `col`
/// within the unfactored lower-triangular submatrix `j..jb` (`j <= col < jb`).
#[inline]
fn max_offdiag_in_col_lower(j: usize, jb: usize, col: usize, d: &[f64], ld: usize) -> (usize, f64) {
    let mut best_r = col;
    let mut best_v = 0.0_f64;
    for c in j..col {
        let v = d[c * ld + col].abs();
        if v > best_v {
            best_v = v;
            best_r = c;
        }
    }
    let col_off = col * ld;
    for r in (col + 1)..jb {
        let v = d[col_off + r].abs();
        if v > best_v {
            best_v = v;
            best_r = r;
        }
    }
    (best_r, best_v)
}

/// Factor a `jb × jb` (`jb <= BK_BLOCK_SIZE`) lower-triangular diagonal block in place
/// via Schenk–Gärtner / Bunch–Kaufman 1×1 and 2×2 pivoting (`ALPHA_BK = 0.01`) with
/// inline dynamic pivot regularization on singular pivots (`max(|A_jj|, gamma_j) < thresh`).
///
/// On success, returns `(flags, reg_count)` where `flags` is a bitmask of
/// `SN_FLAG_HAS_SWAP | SN_FLAG_HAS_2X2` and `reg_count` is the number of inline-clamped
/// singular pivots in this block.
#[allow(clippy::too_many_arguments)]
fn factor_diag_block_bk(
    d: &mut [f64],
    ld: usize,
    jb: usize,
    m_below: usize,
    perm_global: &[usize],
    s_start_blk: usize,
    primal: usize,
    hard_thresh: f64,
    singular_thresh: f64,
    perm_blk: &mut [u32],
    piv2_blk: &mut [f64],
) -> Result<(u8, usize), &'static str> {
    debug_assert!(jb <= BK_BLOCK_SIZE);
    let mut signs_blk = [1.0_f64; BK_BLOCK_SIZE];
    for i in 0..jb {
        perm_blk[i] = i as u32;
        piv2_blk[i] = 0.0;
        signs_blk[i] = expected_pivot_sign(perm_global[s_start_blk + i], primal);
    }
    let mut t1 = [0.0_f64; BK_BLOCK_SIZE];
    let mut t2 = [0.0_f64; BK_BLOCK_SIZE];
    let mut has_2x2 = false;
    let mut reg_count = 0usize;
    let mut j = 0usize;
    while j < jb {
        let ajj = d[j * ld + j];
        if !ajj.is_finite() {
            return Err("supernodal LDLT nonfinite pivot");
        }
        let (r, gamma_j) = if j + 1 < jb {
            max_offdiag_in_col_lower(j, jb, j, d, ld)
        } else {
            (j, 0.0)
        };
        if !gamma_j.is_finite() {
            return Err("supernodal LDLT nonfinite off-diagonal");
        }
        let max_blk = ajj.abs().max(gamma_j);
        let col_below_tiny = |col_idx: usize, d_ref: &[f64]| -> bool {
            if m_below == 0 {
                return true;
            }
            let off = col_idx * ld + jb;
            !d_ref[off..off + m_below].iter().any(|v| v.abs() >= singular_thresh)
        };
        let is_singular = max_blk < hard_thresh
            || (max_blk < singular_thresh && col_below_tiny(perm_blk[j] as usize, d));
        let mut flag_2x2 = false;
        if is_singular || j == jb - 1 {
            if is_singular
                || ajj.abs() < hard_thresh
                || (ajj.abs() < singular_thresh && col_below_tiny(perm_blk[j] as usize, d))
            {
                d[j * ld + j] = signs_blk[j] * singular_thresh;
                reg_count += 1;
            }
        } else if ajj.abs() >= ALPHA_BK * gamma_j {
            // Accept 1x1 pivot at j without swapping.
        } else {
            let (_, gamma_r) = max_offdiag_in_col_lower(j, jb, r, d, ld);
            let arr = d[r * ld + r];
            if !arr.is_finite() || !gamma_r.is_finite() {
                return Err("supernodal LDLT nonfinite pivot candidate");
            }
            if ajj.abs() * gamma_r >= ALPHA_BK * gamma_j * gamma_j
                && ajj.abs() >= ALPHA_BK * hard_thresh
            {
                // Accept 1x1 pivot at j without swapping.
            } else if arr.abs() >= ALPHA_BK * gamma_r
                || ajj.abs() * arr.abs() >= 0.5 * gamma_j * gamma_j
            {
                // Accept 1x1 pivot at r.
                swap_sym_lower(d, ld, jb, j, r, perm_blk, &mut signs_blk);
            } else {
                // Accept 2x2 pivot (j, r) -> swap r into j + 1.
                swap_sym_lower(d, ld, jb, j + 1, r, perm_blk, &mut signs_blk);
                flag_2x2 = true;
            }
        }

        if !flag_2x2 {
            let djj = d[j * ld + j];
            if !djj.is_finite() || djj == 0.0 {
                return Err("supernodal LDLT zero or nonfinite 1x1 pivot");
            }
            let inv_d = djj.recip();
            let m = jb - j - 1;
            if m > 0 {
                let col_j = j * ld + j + 1;
                t1[..m].copy_from_slice(&d[col_j..col_j + m]);
                for v in &mut d[col_j..col_j + m] {
                    *v *= inv_d;
                }
                for c in 0..m {
                    let w = -t1[c];
                    if w == 0.0 {
                        continue;
                    }
                    let dst_base = (j + 1 + c) * ld + j + 1;
                    for row in c..m {
                        let lj = d[col_j + row];
                        d[dst_base + row] = w.mul_add(lj, d[dst_base + row]);
                    }
                }
            }
            piv2_blk[j] = 0.0;
            j += 1;
        } else {
            has_2x2 = true;
            let d1 = d[j * ld + j];
            let d2 = d[(j + 1) * ld + (j + 1)];
            let e = d[j * ld + j + 1];
            if !d1.is_finite() || !d2.is_finite() || !e.is_finite() || e == 0.0 {
                return Err("supernodal LDLT invalid 2x2 pivot");
            }
            // Entry (j + 1, j) belongs to block diagonal D, not unit lower L.
            d[j * ld + j + 1] = 0.0;
            piv2_blk[j] = e;
            piv2_blk[j + 1] = 0.0;
            let (inv_d1, inv_d2, inv_e) = invert_2x2(d1, d2, e);
            if !inv_d1.is_finite() || !inv_d2.is_finite() || !inv_e.is_finite() {
                return Err("supernodal LDLT singular 2x2 pivot");
            }
            let m = jb - j - 2;
            if m > 0 {
                let col1 = j * ld + j + 2;
                let col2 = (j + 1) * ld + j + 2;
                t1[..m].copy_from_slice(&d[col1..col1 + m]);
                t2[..m].copy_from_slice(&d[col2..col2 + m]);
                for row in 0..m {
                    let a1 = t1[row];
                    let a2 = t2[row];
                    d[col1 + row] = inv_d1 * a1 + inv_e * a2;
                    d[col2 + row] = inv_e * a1 + inv_d2 * a2;
                }
                for c in 0..m {
                    let w1 = -t1[c];
                    let w2 = -t2[c];
                    let dst_base = (j + 2 + c) * ld + j + 2;
                    for row in c..m {
                        let l1 = d[col1 + row];
                        let l2 = d[col2 + row];
                        d[dst_base + row] = w2.mul_add(l2, w1.mul_add(l1, d[dst_base + row]));
                    }
                }
            }
            j += 2;
        }
    }
    let has_swap = perm_blk.iter().enumerate().any(|(i, &p)| p as usize != i);
    let mut flags = 0u8;
    if has_swap {
        flags |= SN_FLAG_HAS_SWAP;
    }
    if has_2x2 {
        flags |= SN_FLAG_HAS_2X2;
    }
    Ok((flags, reg_count))
}

/// Permute the `jb` columns of the trailing panel `ls_slice[row0..row0+m_below, j0..j0+jb]`
/// in place so that new column `i` receives old column `perm_blk[i]`.
fn permute_panel_cols_in_place(
    ls_slice: &mut [f64],
    ld: usize,
    j0: usize,
    row0: usize,
    m_below: usize,
    perm_blk: &[u32],
    tmp_col: &mut Vec<f64>,
) {
    let jb = perm_blk.len();
    if m_below == 0 || jb <= 1 {
        return;
    }
    if tmp_col.len() < m_below {
        tmp_col.resize(m_below, 0.0);
    }
    let mut visited = [false; BK_BLOCK_SIZE];
    for start in 0..jb {
        if visited[start] || perm_blk[start] as usize == start {
            visited[start] = true;
            continue;
        }
        let s_off = (j0 + start) * ld + row0;
        tmp_col[..m_below].copy_from_slice(&ls_slice[s_off..s_off + m_below]);
        let mut cur = start;
        loop {
            visited[cur] = true;
            let next = perm_blk[cur] as usize;
            let cur_off = (j0 + cur) * ld + row0;
            if next == start {
                ls_slice[cur_off..cur_off + m_below].copy_from_slice(&tmp_col[..m_below]);
                break;
            }
            let next_off = (j0 + next) * ld + row0;
            // Disjoint column slices inside `ls_slice` (`cur != next`).
            ls_slice.copy_within(next_off..next_off + m_below, cur_off);
            cur = next;
        }
    }
}

fn validate(f: Form<'_>, opt: &KktOptions, ctl: &Control<'_>) -> Result<(), KktError> {
    check_stop(ctl)?;
    let a = f.structural;
    if a.cols.checked_add(f.logical_row.len()).is_none()
        || a.start.len() != a.cols.saturating_add(1)
        || a.start.first() != Some(&0)
        || a.start.last() != Some(&a.row.len())
        || a.row.len() != a.value.len()
        || !a.start.is_sorted()
        || f.logical_row.iter().any(|&r| r as usize >= a.rows)
        || !opt.refinement_tol.is_finite()
        || opt.refinement_tol <= 0.0
    {
        return Err(failed("invalid CSC dimensions or refinement tolerance"));
    }
    for j in 0..a.cols {
        if (j & 1023) == 0 {
            check_stop(ctl)?;
        }
        let rows = &a.row[a.start[j]..a.start[j + 1]];
        if rows.iter().any(|&r| r as usize >= a.rows) || !rows.is_sorted_by(|a, b| a < b) {
            return Err(failed("CSC columns must have sorted, unique, in-range rows"));
        }
    }
    check_stop(ctl)?;
    if a.value.iter().any(|v| !v.is_finite()) {
        return Err(failed("nonfinite matrix coefficient"));
    }
    Ok(())
}

fn diagonal_par(h: &[f64], out: &mut [f64], reg: Reg, threads: usize) -> Result<(), KktError> {
    if h.len() != out.len()
        || !reg.primal.is_finite()
        || !reg.dual.is_finite()
        || reg.primal < 0.0
        || reg.dual < 0.0
    {
        return Err(failed("invalid barrier diagonal or regularization"));
    }
    if threads > 1 && out.len() >= PAR_VEC_LEN {
        let w = threads.min(rayon::current_num_threads()).max(1);
        let chunk = (out.len() / (w * 4)).clamp(1024, 16_384);
        let ok = out.par_chunks_mut(chunk).zip(h.par_chunks(chunk)).all(|(d_ch, h_ch)| {
            for (d, &v) in d_ch.iter_mut().zip(h_ch) {
                *d = v + reg.primal;
                if v < 0.0 || !d.is_finite() {
                    return false;
                }
            }
            true
        });
        if !ok {
            return Err(failed("invalid barrier diagonal or regularization"));
        }
    } else {
        for (d, &v) in out.iter_mut().zip(h) {
            *d = v + reg.primal;
            if v < 0.0 || !d.is_finite() {
                return Err(failed("invalid barrier diagonal or regularization"));
            }
        }
    }
    Ok(())
}

/// Triangular CSC pattern. In the original lower triangle each column starts
/// with its explicit diagonal.
struct Pattern {
    dim: usize,
    ptr: Vec<usize>,
    row: Vec<usize>,
}
impl Pattern {
    fn view(&self) -> SymbolicSparseColMatRef<'_, usize> {
        SymbolicSparseColMatRef::new_checked(self.dim, self.dim, &self.ptr, None, &self.row)
    }
    fn into_csc(self) -> SymbolicSparseColMat<usize> {
        SymbolicSparseColMat::new_checked(self.dim, self.dim, self.ptr, None, self.row)
    }
}

/// AMD changes both the column and the triangle of an entry. Build the inverse
/// scatter once so numeric assembly writes directly into the factor's input.
fn permuted_upper(
    lower: &Pattern,
    inverse: &[usize],
    ctl: &Control<'_>,
) -> Result<(Pattern, Vec<usize>), KktError> {
    let n = lower.dim;
    let mut ptr = vec![0; n + 1];
    for (j, &c) in inverse.iter().enumerate() {
        if (j & 4095) == 0 {
            check_stop(ctl)?;
        }
        for &r in &lower.row[lower.ptr[j]..lower.ptr[j + 1]] {
            ptr[c.max(inverse[r]) + 1] += 1;
        }
    }
    for i in 0..n {
        ptr[i + 1] += ptr[i];
    }
    check_stop(ctl)?;
    let mut cursor = ptr[..n].to_vec();
    let mut entries = vec![(0, 0); lower.row.len()];
    for (j, &c) in inverse.iter().enumerate() {
        if (j & 4095) == 0 {
            check_stop(ctl)?;
        }
        for p in lower.ptr[j]..lower.ptr[j + 1] {
            let r = inverse[lower.row[p]];
            let next = &mut cursor[r.max(c)];
            entries[*next] = (r.min(c), p);
            *next += 1;
        }
    }
    let (mut dest, mut row) = (vec![0; entries.len()], Vec::with_capacity(entries.len()));
    for (col_idx, col) in ptr.windows(2).enumerate() {
        if (col_idx & 4095) == 0 {
            check_stop(ctl)?;
        }
        let slice = &mut entries[col[0]..col[1]];
        slice.sort_unstable_by_key(|e| e.0);
        for &(r, p) in slice.iter() {
            dest[p] = row.len();
            row.push(r);
        }
    }
    Ok((Pattern { dim: n, ptr, row }, dest))
}

/// Numeric kernels read the lower triangle. Transpose in linear
/// time and compose the scatter so refactors never transpose or permute.
fn transpose_upper(
    upper: Pattern,
    dest: &mut [usize],
    ctl: &Control<'_>,
) -> Result<Pattern, KktError> {
    let n = upper.dim;
    let mut ptr = vec![0; n + 1];
    for (idx, &r) in upper.row.iter().enumerate() {
        if (idx & 65_535) == 0 {
            check_stop(ctl)?;
        }
        ptr[r + 1] += 1;
    }
    for i in 0..n {
        ptr[i + 1] += ptr[i];
    }
    check_stop(ctl)?;
    let mut cursor = ptr[..n].to_vec();
    let (mut remap, mut row) = (vec![0; upper.row.len()], vec![0; upper.row.len()]);
    for j in 0..n {
        if (j & 4095) == 0 {
            check_stop(ctl)?;
        }
        for p in upper.ptr[j]..upper.ptr[j + 1] {
            let next = &mut cursor[upper.row[p]];
            row[*next] = j;
            remap[p] = *next;
            *next += 1;
        }
    }
    for (idx, p) in dest.iter_mut().enumerate() {
        if (idx & 65_535) == 0 {
            check_stop(ctl)?;
        }
        *p = remap[*p];
    }
    Ok(Pattern { dim: n, ptr, row })
}

/// Left-looking Cholesky. Bucket each previous column by its next nonzero row.
/// Thus refactorization follows L's existing pattern without an etree search.
/// Each active column streams a suffix of L into the current scatter vector.
/// For indefinite `LDLT`, singular pivots (`|pivot| < thresh`) are clamped inline
/// with the expected inertia sign rather than aborting the factorization; returns
/// the number of inline-regularized pivots.
#[allow(clippy::too_many_arguments)]
fn factor_simplicial(
    s: &simplicial::SymbolicSimplicialCholesky<usize>,
    input: SparseColMatRef<'_, usize, f64>,
    values: &mut [f64],
    perm: &[usize],
    primal: usize,
    ldlt: bool,
    cancel: Cancel<'_>,
    stack: &mut MemStack,
) -> Result<usize, &'static str> {
    let n = perm.len();
    assert_eq!(s.nrows(), n);
    let (mut head, stack) = stack.make_with(n, |_| n);
    let (mut link, stack) = stack.make_with(n, |_| n);
    let (mut cursor, stack) = stack.make_with(n, |_| 0usize);
    let (mut scatter, _) = stack.make_with(n, |_| 0.0);
    let (hard_thresh, singular_thresh) = if ldlt {
        dynamic_reg_thresholds(sym_lower_scale_norm(input, &mut scatter))
    } else {
        (0.0, 0.0)
    };
    let mut reg_pivots = 0usize;
    let (ptr, rows) = (s.col_ptr(), s.row_idx());
    for k in 0..n {
        if (k & 255) == 0 && cancel.is_cancelled() {
            return Err("aborted");
        }
        for (&i, &v) in input.symbolic().row_idx_of_col_raw(k).iter().zip(input.val_of_col(k)) {
            scatter[i] = v;
        }
        let mut pivot = std::mem::take(&mut scatter[k]);
        let mut j = head[k];
        while j < n {
            let (next, entry, end) = (link[j], cursor[j], ptr[j + 1]);
            let lkj = values[entry];
            let weight = if ldlt { lkj * values[ptr[j]] } else { lkj };
            pivot -= lkj * weight;
            if entry + 1 < end {
                let tail = entry + 1..end;
                for (&i, &v) in rows[tail.clone()].iter().zip(&values[tail]) {
                    // SAFETY: Symbolic Cholesky supplies row indices below s.nrows(),
                    // which is the scatter length checked at entry.
                    unsafe { *scatter.get_unchecked_mut(i) -= v * weight };
                }
                cursor[j] = entry + 1;
                link[j] = std::mem::replace(&mut head[rows[entry + 1]], j);
            }
            j = next;
        }
        let (start, end) = (ptr[k], ptr[k + 1]);
        if ldlt {
            if !pivot.is_finite() {
                return Err("simplicial LDLT nonfinite pivot");
            }
            let clamp = pivot.abs() < hard_thresh
                || (pivot.abs() < singular_thresh
                    && !rows[start + 1..end].iter().any(|&i| scatter[i].abs() >= singular_thresh));
            if clamp {
                pivot = expected_pivot_sign(perm[k], primal) * singular_thresh;
                reg_pivots += 1;
            }
        } else if bad_inertia(pivot, perm[k], primal) {
            return Err("simplicial Cholesky pivot failure");
        }
        let diag = if ldlt { pivot } else { pivot.sqrt() };
        values[start] = diag;
        if start + 1 < end {
            cursor[k] = start + 1;
            link[k] = std::mem::replace(&mut head[rows[start + 1]], k);
            let inv = diag.recip();
            for (&i, v) in rows[start + 1..end].iter().zip(&mut values[start + 1..end]) {
                *v = std::mem::take(&mut scatter[i]) * inv;
            }
        }
    }
    Ok(reg_pivots)
}

/// Solve a diagonal tile and update its trailing panel. With one RHS these
/// are matrix-vector products: streaming multiple columns together reuses each
/// RHS entry, and avoids a general GEMM dispatch on every small supernode.
#[inline(always)]
fn solve_panel<const WIDTH: usize, const TRANSPOSE: bool>(
    panel: &[f64],
    stride: usize,
    start: usize,
    x: &mut [f64],
    unit: bool,
) {
    let x_len = x.len();
    let cols: [&[f64]; WIDTH] = std::array::from_fn(|j| {
        let begin = (start + j) * stride + start;
        &panel[begin..begin + x_len - start]
    });
    let (tile, tail) = x[start..].split_at_mut(WIDTH);
    if TRANSPOSE {
        // Stream `tail` once across all `WIDTH` columns with four independent
        // lanes per column to break FMA latency chains and expose SIMD loads.
        let (b_chunks, b_rem) = tail.as_chunks::<4>();
        let (nc, nr) = (b_chunks.len(), b_rem.len());
        let col_chunks = cols.map(|col| col[WIDTH..][..tail.len()].as_chunks::<4>());
        let mut sums = [[0.0_f64; 4]; WIDTH];
        for (idx, b) in b_chunks.iter().enumerate() {
            for j in 0..WIDTH {
                let a = &col_chunks[j].0[..nc][idx];
                for lane in 0..4 {
                    sums[j][lane] = a[lane].mul_add(b[lane], sums[j][lane]);
                }
            }
        }
        for j in 0..WIDTH {
            let mut v = tile[j] - ((sums[j][0] + sums[j][1]) + (sums[j][2] + sums[j][3]));
            for (&a, &b) in col_chunks[j].1[..nr].iter().zip(b_rem) {
                v -= a * b;
            }
            tile[j] = v;
        }
        for j in (0..WIDTH).rev() {
            let mut v = tile[j];
            for k in j + 1..WIDTH {
                v -= cols[j][k] * tile[k];
            }
            tile[j] = if unit { v } else { v / cols[j][j] };
        }
    } else {
        for j in 0..WIDTH {
            if !unit {
                tile[j] /= cols[j][j];
            }
            for k in j + 1..WIDTH {
                tile[k] -= cols[j][k] * tile[j];
            }
        }
        let weights: [f64; WIDTH] = std::array::from_fn(|j| tile[j]);
        let (tail_chunks, tail_rem) = tail.as_chunks_mut::<8>();
        let (nc, nr) = (tail_chunks.len(), tail_rem.len());
        let col_chunks = cols.map(|col| col[WIDTH..][..nc * 8 + nr].as_chunks::<8>());
        for (idx, dst) in tail_chunks.iter_mut().enumerate() {
            let mut acc = *dst;
            for j in 0..WIDTH {
                let c = &col_chunks[j].0[..nc][idx];
                let neg_w = -weights[j];
                for lane in 0..8 {
                    acc[lane] = neg_w.mul_add(c[lane], acc[lane]);
                }
            }
            *dst = acc;
        }
        for (i, dst) in tail_rem.iter_mut().enumerate() {
            let mut v = *dst;
            for j in 0..WIDTH {
                v -= col_chunks[j].1[..nr][i] * weights[j];
            }
            *dst = v;
        }
    }
}

#[inline]
fn solve_supernode_local<const TRANSPOSE: bool>(
    panel: &[f64],
    width: usize,
    stride: usize,
    ldlt: bool,
    local: &mut [f64],
) {
    if TRANSPOSE && ldlt {
        for (j, v) in local[..width].iter_mut().enumerate() {
            *v /= panel[j * stride + j];
        }
    }
    let mut done = 0;
    macro_rules! tile {
        ($w:literal) => {{
            let start = if TRANSPOSE { width - done - $w } else { done };
            solve_panel::<$w, TRANSPOSE>(panel, stride, start, local, ldlt);
            done += $w;
        }};
    }
    while width - done >= 8 {
        tile!(8);
    }
    if width - done >= 4 {
        tile!(4);
    }
    if width - done >= 2 {
        tile!(2);
    }
    if done < width {
        solve_panel::<1, TRANSPOSE>(panel, stride, if TRANSPOSE { 0 } else { done }, local, ldlt);
    }
}

/// Solve a `jb × jb` triangular diagonal block in place using register-blocked
/// 8/4/2/1-column SIMD panels (`panel` starts at column `0`, row `0` of the supernode).
#[inline]
fn solve_diag_block<const TRANSPOSE: bool>(
    panel: &[f64],
    stride: usize,
    j0: usize,
    jb: usize,
    unit: bool,
    head: &mut [f64],
) {
    debug_assert_eq!(head.len(), jb);
    let sub = &panel[j0 * stride + j0..];
    let mut done = 0;
    macro_rules! tile {
        ($w:literal) => {{
            let start = if TRANSPOSE { jb - done - $w } else { done };
            solve_panel::<$w, TRANSPOSE>(sub, stride, start, head, unit);
            done += $w;
        }};
    }
    while jb - done >= 8 {
        tile!(8);
    }
    if jb - done >= 4 {
        tile!(4);
    }
    if jb - done >= 2 {
        tile!(2);
    }
    if done < jb {
        solve_panel::<1, TRANSPOSE>(sub, stride, if TRANSPOSE { 0 } else { done }, head, unit);
    }
}

/// Apply `y_strip -= A[:, col_start..col_start+WIDTH] * x` using 8-lane SIMD
/// updates so `y_strip` stays hot in L1d across all `WIDTH` columns.
#[inline]
fn gemv_colmajor_tile<const WIDTH: usize>(
    panel: &[f64],
    stride: usize,
    base_row: usize,
    col_start: usize,
    neg_weights: [f64; WIDTH],
    y_strip: &mut [f64],
) {
    let m = y_strip.len();
    let cols: [&[f64]; WIDTH] = std::array::from_fn(|j| {
        let begin = (col_start + j) * stride + base_row;
        &panel[begin..begin + m]
    });
    let (dst_chunks, dst_rem) = y_strip.as_chunks_mut::<8>();
    let (nc, nr) = (dst_chunks.len(), dst_rem.len());
    let col_chunks = cols.map(|col| col[..nc * 8 + nr].as_chunks::<8>());
    for (idx, dst) in dst_chunks.iter_mut().enumerate() {
        let mut acc = *dst;
        for j in 0..WIDTH {
            let c = &col_chunks[j].0[..nc][idx];
            let nw = neg_weights[j];
            for lane in 0..8 {
                acc[lane] = nw.mul_add(c[lane], acc[lane]);
            }
        }
        *dst = acc;
    }
    for (i, dst) in dst_rem.iter_mut().enumerate() {
        let mut v = *dst;
        for j in 0..WIDTH {
            v = neg_weights[j].mul_add(col_chunks[j].1[..nr][i], v);
        }
        *dst = v;
    }
}

/// Update one L1-resident row strip `y_strip -= panel[base_row.., col0..col0+k] * x`.
#[inline]
fn gemv_colmajor_strip(
    panel: &[f64],
    stride: usize,
    base_row: usize,
    col0: usize,
    k: usize,
    x: &[f64],
    y_strip: &mut [f64],
) {
    let mut j = 0;
    while k - j >= 8 {
        let nw = std::array::from_fn(|t| -x[j + t]);
        gemv_colmajor_tile::<8>(panel, stride, base_row, col0 + j, nw, y_strip);
        j += 8;
    }
    if k - j >= 4 {
        let nw = std::array::from_fn(|t| -x[j + t]);
        gemv_colmajor_tile::<4>(panel, stride, base_row, col0 + j, nw, y_strip);
        j += 4;
    }
    if k - j >= 2 {
        gemv_colmajor_tile::<2>(panel, stride, base_row, col0 + j, [-x[j], -x[j + 1]], y_strip);
        j += 2;
    }
    if j < k {
        gemv_colmajor_tile::<1>(panel, stride, base_row, col0 + j, [-x[j]], y_strip);
    }
}

/// Zero-allocation, bit-deterministic column-major GEMV `y -= A * x`.
///
/// Partitions output rows across Rayon workers (never columns), avoiding
/// per-call scratch allocations and post-reductions while guaranteeing
/// bit-identical floating-point results across all thread counts.
fn gemv_colmajor_sub(
    panel: &[f64],
    stride: usize,
    row0: usize,
    col0: usize,
    x: &[f64],
    y: &mut [f64],
    avail_threads: usize,
) {
    let (m, k) = (y.len(), x.len());
    if m == 0 || k == 0 {
        return;
    }
    const STRIP: usize = 512;
    if avail_threads > 1 && m >= 128 && m * k >= 131_072 {
        let chunk_rows = (m.div_ceil(avail_threads * 2).clamp(64, STRIP) + 7) & !7;
        y.par_chunks_mut(chunk_rows).enumerate().for_each(|(ci, y_chunk)| {
            gemv_colmajor_strip(panel, stride, row0 + ci * chunk_rows, col0, k, x, y_chunk);
        });
    } else if m <= STRIP {
        gemv_colmajor_strip(panel, stride, row0, col0, k, x, y);
    } else {
        for (ci, y_chunk) in y.chunks_mut(STRIP).enumerate() {
            gemv_colmajor_strip(panel, stride, row0 + ci * STRIP, col0, k, x, y_chunk);
        }
    }
}

/// Apply `y_tile -= A[:, col_start..col_start+WIDTH]^T * x` streaming `x` once
/// across `WIDTH` columns with four independent FMA lanes per column.
#[inline]
fn gemv_colmajor_t_tile<const WIDTH: usize>(
    panel: &[f64],
    stride: usize,
    row0: usize,
    col_start: usize,
    x: &[f64],
    y_tile: &mut [f64],
) {
    let m = x.len();
    let cols: [&[f64]; WIDTH] = std::array::from_fn(|j| {
        let begin = (col_start + j) * stride + row0;
        &panel[begin..begin + m]
    });
    let (b_chunks, b_rem) = x.as_chunks::<4>();
    let (nc, nr) = (b_chunks.len(), b_rem.len());
    let col_chunks = cols.map(|col| col[..nc * 4 + nr].as_chunks::<4>());
    let mut sums = [[0.0_f64; 4]; WIDTH];
    for (idx, b) in b_chunks.iter().enumerate() {
        for j in 0..WIDTH {
            let a = &col_chunks[j].0[..nc][idx];
            for lane in 0..4 {
                sums[j][lane] = a[lane].mul_add(b[lane], sums[j][lane]);
            }
        }
    }
    for j in 0..WIDTH {
        let mut v = y_tile[j] - ((sums[j][0] + sums[j][1]) + (sums[j][2] + sums[j][3]));
        for (&a, &b) in col_chunks[j].1[..nr].iter().zip(b_rem) {
            v -= a * b;
        }
        y_tile[j] = v;
    }
}

/// Update a contiguous column chunk `y_chunk -= panel[row0.., col_base..]^T * x`.
#[inline]
fn gemv_colmajor_t_cols(
    panel: &[f64],
    stride: usize,
    row0: usize,
    col_base: usize,
    x: &[f64],
    y_chunk: &mut [f64],
) {
    let kc = y_chunk.len();
    let mut j = 0;
    while kc - j >= 8 {
        gemv_colmajor_t_tile::<8>(panel, stride, row0, col_base + j, x, &mut y_chunk[j..j + 8]);
        j += 8;
    }
    if kc - j >= 4 {
        gemv_colmajor_t_tile::<4>(panel, stride, row0, col_base + j, x, &mut y_chunk[j..j + 4]);
        j += 4;
    }
    if kc - j >= 2 {
        gemv_colmajor_t_tile::<2>(panel, stride, row0, col_base + j, x, &mut y_chunk[j..j + 2]);
        j += 2;
    }
    if j < kc {
        gemv_colmajor_t_tile::<1>(panel, stride, row0, col_base + j, x, &mut y_chunk[j..j + 1]);
    }
}

/// Zero-allocation, bit-deterministic transposed column-major GEMV `y -= A^T * x`.
///
/// Partitions output entries across Rayon workers in 8-column register tiles so
/// each column computes the exact same 4-lane SIMD dot product on 1T..NT.
fn gemv_colmajor_t_sub(
    panel: &[f64],
    stride: usize,
    row0: usize,
    col0: usize,
    x: &[f64],
    y: &mut [f64],
    avail_threads: usize,
) {
    let (m, k) = (x.len(), y.len());
    if m == 0 || k == 0 {
        return;
    }
    if avail_threads > 1 && k >= 16 && m * k >= 131_072 {
        let chunk_cols = (k.div_ceil(avail_threads * 2).max(8) + 7) & !7;
        y.par_chunks_mut(chunk_cols).enumerate().for_each(|(ci, y_chunk)| {
            gemv_colmajor_t_cols(panel, stride, row0, col0 + ci * chunk_cols, x, y_chunk);
        });
    } else {
        gemv_colmajor_t_cols(panel, stride, row0, col0, x, y);
    }
}

/// Four-way unrolled indirect dot product `sum_k panel_tail[k] * x[rows[k]]`
/// breaking FMA latency chains on width-1 backward solves.
///
/// # Safety
/// Every index `r` in `rows` must be strictly less than the length of the
/// allocation backing `x_ptr`, and `panel_tail.len() == rows.len()`.
#[inline]
unsafe fn dot_gather_4way(panel_tail: &[f64], rows: &[usize], x_ptr: *const f64) -> f64 {
    debug_assert_eq!(panel_tail.len(), rows.len());
    let (l_chunks, l_rem) = panel_tail.as_chunks::<4>();
    let (r_chunks, r_rem) = rows.as_chunks::<4>();
    let (mut s0, mut s1, mut s2, mut s3) = (0.0, 0.0, 0.0, 0.0);
    for (l, r) in l_chunks.iter().zip(r_chunks) {
        // SAFETY: Caller guarantees every `r[lane]` is in bounds of `x_ptr`.
        unsafe {
            s0 = l[0].mul_add(*x_ptr.add(r[0]), s0);
            s1 = l[1].mul_add(*x_ptr.add(r[1]), s1);
            s2 = l[2].mul_add(*x_ptr.add(r[2]), s2);
            s3 = l[3].mul_add(*x_ptr.add(r[3]), s3);
        }
    }
    let mut acc = (s0 + s1) + (s2 + s3);
    for (&l, &r) in l_rem.iter().zip(r_rem) {
        // SAFETY: Caller guarantees `r` is in bounds of `x_ptr`.
        acc = l.mul_add(unsafe { *x_ptr.add(r) }, acc);
    }
    acc
}

/// Blocked parallel supernode triangular solve for large dense fronts where
/// single-threaded streaming GEMV leaves worker threads idle.
fn solve_supernode_local_par<const TRANSPOSE: bool>(
    panel: &[f64],
    width: usize,
    stride: usize,
    ldlt: bool,
    local: &mut [f64],
    avail_threads: usize,
) {
    if avail_threads <= 1 || width < 128 || stride < 512 || width * stride < 250_000 {
        solve_supernode_local::<TRANSPOSE>(panel, width, stride, ldlt, local);
        return;
    }
    const BLOCK: usize = 256;
    if !TRANSPOSE {
        let mut start = 0;
        while start < width {
            let bw = (width - start).min(BLOCK);
            let (head, tail) = local[start..].split_at_mut(bw);
            solve_diag_block::<false>(panel, stride, start, bw, ldlt, head);
            if !tail.is_empty() {
                gemv_colmajor_sub(panel, stride, start + bw, start, head, tail, avail_threads);
            }
            start += bw;
        }
    } else {
        if ldlt {
            for (j, v) in local[..width].iter_mut().enumerate() {
                *v /= panel[j * stride + j];
            }
        }
        let mut end = width;
        while end > 0 {
            let start = end.saturating_sub(BLOCK);
            let bw = end - start;
            let (head, tail) = local[start..].split_at_mut(bw);
            if !tail.is_empty() {
                gemv_colmajor_t_sub(panel, stride, start + bw, start, tail, head, avail_threads);
            }
            solve_diag_block::<true>(panel, stride, start, bw, ldlt, head);
            end = start;
        }
    }
}

/// Blocked `LDLT` supernode triangular solve supporting intra-block `BK_BLOCK_SIZE`
/// permutations and 1×1 / 2×2 Bunch–Kaufman pivots.
#[allow(clippy::too_many_arguments)]
fn solve_supernode_local_bk<const TRANSPOSE: bool>(
    panel: &[f64],
    width: usize,
    stride: usize,
    bk_perm: &[u32],
    bk_pivot_2x2: &[f64],
    sn_flags: u8,
    local: &mut [f64],
    avail_threads: usize,
) {
    let sn_has_swap = (sn_flags & SN_FLAG_HAS_SWAP) != 0;
    let sn_has_2x2 = (sn_flags & SN_FLAG_HAS_2X2) != 0;
    let n_blocks = width.div_ceil(BK_BLOCK_SIZE);
    if !TRANSPOSE {
        for blk in 0..n_blocks {
            let j0 = blk * BK_BLOCK_SIZE;
            let jb = (width - j0).min(BK_BLOCK_SIZE);
            let perm_blk = &bk_perm[j0..j0 + jb];
            let has_swap =
                sn_has_swap && perm_blk.iter().enumerate().any(|(i, &p)| p as usize != i);
            if has_swap {
                permute_vec_fwd(&mut local[j0..j0 + jb], perm_blk);
            }
            let (head, tail) = local[j0..].split_at_mut(jb);
            solve_diag_block::<false>(panel, stride, j0, jb, true, head);
            if !tail.is_empty() {
                gemv_colmajor_sub(panel, stride, j0 + jb, j0, head, tail, avail_threads);
            }
            if has_swap {
                permute_vec_inv(&mut local[j0..j0 + jb], perm_blk);
            }
        }
    } else {
        for blk in (0..n_blocks).rev() {
            let j0 = blk * BK_BLOCK_SIZE;
            let jb = (width - j0).min(BK_BLOCK_SIZE);
            let perm_blk = &bk_perm[j0..j0 + jb];
            let has_swap =
                sn_has_swap && perm_blk.iter().enumerate().any(|(i, &p)| p as usize != i);
            if has_swap {
                permute_vec_fwd(&mut local[j0..j0 + jb], perm_blk);
            }
            let (head, tail) = local[j0..].split_at_mut(jb);
            // Apply block-diagonal D_j^{-1} (1x1 and 2x2 symmetric pivots).
            if !sn_has_2x2 {
                for (c, v) in head.iter_mut().enumerate() {
                    *v /= panel[(j0 + c) * stride + (j0 + c)];
                }
            } else {
                let piv2_blk = &bk_pivot_2x2[j0..j0 + jb];
                let mut c = 0usize;
                while c < jb {
                    let e = piv2_blk[c];
                    if e == 0.0 {
                        head[c] /= panel[(j0 + c) * stride + (j0 + c)];
                        c += 1;
                    } else {
                        debug_assert!(c + 1 < jb);
                        let d1 = panel[(j0 + c) * stride + (j0 + c)];
                        let d2 = panel[(j0 + c + 1) * stride + (j0 + c + 1)];
                        let (id1, id2, ie) = invert_2x2(d1, d2, e);
                        let (y1, y2) = (head[c], head[c + 1]);
                        head[c] = id1 * y1 + ie * y2;
                        head[c + 1] = ie * y1 + id2 * y2;
                        c += 2;
                    }
                }
            }
            if !tail.is_empty() {
                gemv_colmajor_t_sub(panel, stride, j0 + jb, j0, tail, head, avail_threads);
            }
            solve_diag_block::<true>(panel, stride, j0, jb, true, head);
            if has_swap {
                permute_vec_inv(&mut local[j0..j0 + jb], perm_blk);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn supernodal_sweep<const TRANSPOSE: bool>(
    s: &supernodal::SymbolicSupernodalCholesky<usize>,
    values: &[f64],
    bk: BkPivotRef<'_>,
    x: &mut [f64],
    ldlt: bool,
    threads: usize,
    stack: &mut MemStack,
) {
    let n_sn = s.n_supernodes();
    let s_end = s.supernode_end();
    let val_ptr = s.col_ptr_for_val();
    for index in 0..n_sn {
        let b = if TRANSPOSE { n_sn - 1 - index } else { index };
        let node = s.supernode(b);
        let (first, end, rows) = (node.start(), s_end[b], node.pattern());
        let width = end - first;
        let stride = width + rows.len();
        let panel = &values[val_ptr[b]..val_ptr[b + 1]];
        let sn_flags = if ldlt { bk.sn_flags(b) } else { 0 };
        let has_bk = sn_flags != 0;
        // Zero-copy register fast paths for narrow supernodes (typically >90% of
        // supernodes on sparse LP KKT factors): avoids MemStack setup, slice copies,
        // and general tiled panel dispatch.
        if width == 1 {
            if !TRANSPOSE {
                let v = if ldlt {
                    x[first]
                } else {
                    let v = x[first] / panel[0];
                    x[first] = v;
                    v
                };
                if v != 0.0 {
                    for (&l, &r) in panel[1..stride].iter().zip(rows) {
                        // SAFETY: `r < x.len()` from symbolic Cholesky pattern.
                        unsafe { *x.get_unchecked_mut(r) -= l * v };
                    }
                }
            } else {
                let mut v = if ldlt { x[first] / panel[0] } else { x[first] };
                // SAFETY: Every `r` in `rows` is `< x.len()` from symbolic Cholesky pattern.
                v -= unsafe { dot_gather_4way(&panel[1..stride], rows, x.as_ptr()) };
                x[first] = if ldlt { v } else { v / panel[0] };
            }
            continue;
        }
        if width <= 4 && !has_bk {
            let mut head = [0.0_f64; 4];
            head[..width].copy_from_slice(&x[first..(first + width)]);
            if !TRANSPOSE {
                for j in 0..width {
                    let col_off = j * stride;
                    if !ldlt {
                        head[j] /= panel[col_off + j];
                    }
                    let wj = head[j];
                    for k in (j + 1)..width {
                        head[k] -= panel[col_off + k] * wj;
                    }
                }
                x[first..(first + width)].copy_from_slice(&head[..width]);
                for (k, &r) in rows.iter().enumerate() {
                    let mut delta = 0.0;
                    for j in 0..width {
                        delta = panel[j * stride + width + k].mul_add(head[j], delta);
                    }
                    // SAFETY: `r < x.len()` from symbolic Cholesky pattern.
                    unsafe { *x.get_unchecked_mut(r) -= delta };
                }
            } else {
                if ldlt {
                    for j in 0..width {
                        head[j] /= panel[j * stride + j];
                    }
                }
                for (k, &r) in rows.iter().enumerate() {
                    // SAFETY: `r < x.len()` from symbolic Cholesky pattern.
                    let xr = unsafe { *x.get_unchecked(r) };
                    for j in 0..width {
                        head[j] -= panel[j * stride + width + k] * xr;
                    }
                }
                for j in (0..width).rev() {
                    let col_off = j * stride;
                    let mut v = head[j];
                    for k in (j + 1)..width {
                        v -= panel[col_off + k] * head[k];
                    }
                    head[j] = if ldlt { v } else { v / panel[col_off + j] };
                }
                x[first..(first + width)].copy_from_slice(&head[..width]);
            }
            continue;
        }
        let (mut local, _) = stack.make_with(stride, |i| {
            if i < width {
                // SAFETY: `first + i < end <= x.len()`.
                unsafe { *x.get_unchecked(first + i) }
            } else if TRANSPOSE {
                // SAFETY: `rows[i - width] < x.len()` from symbolic Cholesky pattern.
                unsafe { *x.get_unchecked(*rows.get_unchecked(i - width)) }
            } else {
                0.0
            }
        });
        if has_bk {
            solve_supernode_local_bk::<TRANSPOSE>(
                panel,
                width,
                stride,
                &bk.perm[first..end],
                &bk.pivot_2x2[first..end],
                sn_flags,
                &mut local,
                threads,
            );
        } else if threads > 1 && width >= 128 && stride >= 512 && width * stride >= 250_000 {
            solve_supernode_local_par::<TRANSPOSE>(panel, width, stride, ldlt, &mut local, threads);
        } else {
            solve_supernode_local::<TRANSPOSE>(panel, width, stride, ldlt, &mut local);
        }
        x[first..end].copy_from_slice(&local[..width]);
        if !TRANSPOSE {
            for (&v, &i) in local[width..].iter().zip(rows) {
                // SAFETY: `i < x.len()` from symbolic Cholesky pattern.
                unsafe { *x.get_unchecked_mut(i) += v };
            }
        }
    }
}

#[derive(Clone, Copy)]
struct DescUpdate {
    d: u32,
    pat_start: u32,
    mid_len: u32,
    /// Relative column range `[first_col, last_col]` within the target supernode `b`.
    /// Stored inline so stripe workers can skip or early-break without chasing `d`'s pattern.
    first_col: u32,
    last_col: u32,
}

#[derive(Clone, Copy)]
struct SendMutFactor {
    ptr: *mut f64,
    len: usize,
}
// SAFETY: Every supernode `b` mutably accesses only its own disjoint slice
// `val_ptr[b]..val_ptr[b+1]` (or RHS slice `first..end`) and immutably reads
// completed descendant/ancestor slices synchronized by Rayon fork/join barriers
// along the elimination tree.
unsafe impl Send for SendMutFactor {}
unsafe impl Sync for SendMutFactor {}

impl SendMutFactor {
    #[inline]
    #[allow(clippy::mut_from_ref)]
    unsafe fn slice_mut(&self, start: usize, end: usize) -> &mut [f64] {
        debug_assert!(start <= end && end <= self.len);
        unsafe { std::slice::from_raw_parts_mut(self.ptr.add(start), end - start) }
    }
    #[inline]
    unsafe fn slice_ref(&self, start: usize, end: usize) -> &[f64] {
        debug_assert!(start <= end && end <= self.len);
        unsafe { std::slice::from_raw_parts(self.ptr.add(start), end - start) }
    }
}

#[derive(Clone, Copy)]
struct SendMutU32 {
    ptr: *mut u32,
    len: usize,
}
// SAFETY: Same disjoint supernode ownership invariant as `SendMutFactor`.
unsafe impl Send for SendMutU32 {}
unsafe impl Sync for SendMutU32 {}

impl SendMutU32 {
    #[inline]
    #[allow(clippy::mut_from_ref)]
    unsafe fn slice_mut(&self, start: usize, end: usize) -> &mut [u32] {
        debug_assert!(start <= end && end <= self.len);
        unsafe { std::slice::from_raw_parts_mut(self.ptr.add(start), end - start) }
    }
}

#[derive(Clone, Copy)]
struct SendMutU8 {
    ptr: *mut u8,
    len: usize,
}
// SAFETY: Same disjoint supernode ownership invariant as `SendMutFactor`.
unsafe impl Send for SendMutU8 {}
unsafe impl Sync for SendMutU8 {}

impl SendMutU8 {
    #[inline]
    unsafe fn write(&self, idx: usize, val: u8) {
        debug_assert!(idx < self.len);
        unsafe { *self.ptr.add(idx) = val };
    }
    #[inline]
    unsafe fn read(&self, idx: usize) -> u8 {
        debug_assert!(idx < self.len);
        unsafe { *self.ptr.add(idx) }
    }
}

struct EtreeScratch {
    g2l: Vec<u32>,
    row_map: Vec<usize>,
    tmp_mat: Vec<f64>,
    ld_scaled: Vec<f64>,
    bk_col_buf: Vec<f64>,
    bk_t_buf: Vec<f64>,
    chol_buf: MemBuffer,
}

impl EtreeScratch {
    fn new(n: usize, chol_req: StackReq) -> Self {
        Self {
            g2l: vec![u32::MAX; n],
            row_map: Vec::new(),
            tmp_mat: Vec::new(),
            ld_scaled: Vec::new(),
            bk_col_buf: Vec::new(),
            bk_t_buf: Vec::new(),
            chol_buf: MemBuffer::new(chol_req),
        }
    }
}

struct SolveScratch {
    solve_local: Vec<f64>,
    solve_acc: Vec<f64>,
    solve_touched: Vec<usize>,
    solve_marked: Vec<u8>,
}

impl SolveScratch {
    fn new(n: usize, front: usize) -> Self {
        Self {
            solve_local: vec![0.0; front],
            solve_acc: vec![0.0; n],
            solve_touched: Vec::new(),
            solve_marked: vec![0; n],
        }
    }
}

fn for_each_pat_run(pat: &[usize], col_to_sn: &[u32], mut visit: impl FnMut(usize, usize, usize)) {
    let mut idx = 0;
    while idx < pat.len() {
        let b = col_to_sn[pat[idx]] as usize;
        let mut end = idx + 1;
        while end < pat.len() && col_to_sn[pat[end]] as usize == b {
            end += 1;
        }
        visit(b, idx, end);
        idx = end;
    }
}

#[derive(Default)]
struct StripeScratch {
    row_map: Vec<usize>,
    tmp_mat: Vec<f64>,
    ld_scaled: Vec<f64>,
}

struct PooledStripeScratch<'a> {
    pool: &'a SegQueue<StripeScratch>,
    buf: Option<StripeScratch>,
}

impl<'a> PooledStripeScratch<'a> {
    fn take(pool: &'a SegQueue<StripeScratch>) -> Self {
        let buf = pool.pop().unwrap_or_default();
        Self {
            pool,
            buf: Some(buf),
        }
    }
}

impl Drop for PooledStripeScratch<'_> {
    fn drop(&mut self) {
        if let Some(buf) = self.buf.take() {
            self.pool.push(buf);
        }
    }
}

/// Minimum total sibling `subtree_nnz` to dispatch parallel sibling solve tasks.
const PAR_SIBLING_MIN_NNZ: usize = 65_536;
/// Minimum non-heaviest sibling `subtree_nnz` (`sum - max`) required to fork siblings.
const PAR_SIBLING_EXTRA_NNZ: usize = 16_384;
/// Minimum target `subtree_nnz` per worker bucket of lightweight/medium siblings.
const PAR_BUCKET_MIN_NNZ: usize = 16_384;

#[inline]
fn has_par_siblings(sibs: &[u32], subtree_nnz: &[usize]) -> bool {
    if sibs.len() < 2 {
        return false;
    }
    let (mut sum, mut max_c) = (0usize, 0usize);
    for &c in sibs {
        let nz = subtree_nnz[c as usize];
        sum += nz;
        if nz > max_c {
            max_c = nz;
        }
    }
    sum >= PAR_SIBLING_MIN_NNZ && sum - max_c >= PAR_SIBLING_EXTRA_NNZ
}

/// Partition `sibs` into contiguous work-balanced `(start, end)` ranges of at least
/// `target_nnz` each (never splitting an individual sibling).
fn pack_sibling_buckets(
    sibs: &[u32],
    subtree_nnz: &[usize],
    target_nnz: usize,
) -> Vec<(usize, usize)> {
    let mut ranges = Vec::new();
    let mut start = 0usize;
    let mut acc = 0usize;
    for (i, &c) in sibs.iter().enumerate() {
        acc += subtree_nnz[c as usize];
        if acc >= target_nnz || i + 1 == sibs.len() {
            ranges.push((start, i + 1));
            start = i + 1;
            acc = 0;
        }
    }
    ranges
}

struct SupernodalEtree {
    children_ptr: Vec<usize>,
    children_idx: Vec<u32>,
    roots: Vec<u32>,
    desc_ptr: Vec<usize>,
    desc_entries: Vec<DescUpdate>,
    subtree_flops: Vec<f64>,
    subtree_nnz: Vec<usize>,
    node_update_flops: Vec<f64>,
    max_front: usize,
    has_parallel_solve: bool,
    chol_req: StackReq,
    scratch_pool: SegQueue<EtreeScratch>,
    solve_pool: SegQueue<SolveScratch>,
    stripe_pool: SegQueue<StripeScratch>,
}

impl SupernodalEtree {
    fn build(
        s: &supernodal::SymbolicSupernodalCholesky<usize>,
        ldlt: bool,
        threads: usize,
        ctl: &Control<'_>,
    ) -> Result<Self, KktError> {
        check_stop(ctl)?;
        let (n_sn, n) = (s.n_supernodes(), s.nrows());
        let (s_begin, s_end) = (s.supernode_begin(), s.supernode_end());
        let mut col_to_sn = vec![0u32; n];
        for b in 0..n_sn {
            if (b & 4095) == 0 {
                check_stop(ctl)?;
            }
            col_to_sn[s_begin[b]..s_end[b]].fill(b as u32);
        }
        let (mut parent, mut child_counts, mut roots, mut max_ncols) =
            (vec![u32::MAX; n_sn], vec![0usize; n_sn], Vec::new(), 0usize);
        for b in 0..n_sn {
            if (b & 4095) == 0 {
                check_stop(ctl)?;
            }
            max_ncols = max_ncols.max(s_end[b] - s_begin[b]);
            if let Some(&r0) = s.supernode(b).pattern().first() {
                let p = col_to_sn[r0] as usize;
                parent[b] = p as u32;
                child_counts[p] += 1;
            } else {
                roots.push(b as u32);
            }
        }
        let children_ptr = prefix_sum(&child_counts);
        let (mut child_cur, mut children_idx) =
            (children_ptr[..n_sn].to_vec(), vec![0u32; children_ptr[n_sn]]);
        for (b, &p) in parent.iter().enumerate() {
            if p != u32::MAX {
                let slot = &mut child_cur[p as usize];
                children_idx[*slot] = b as u32;
                *slot += 1;
            }
        }
        let mut desc_counts = vec![0usize; n_sn];
        for d in 0..n_sn {
            if (d & 1023) == 0 {
                check_stop(ctl)?;
            }
            for_each_pat_run(s.supernode(d).pattern(), &col_to_sn, |b, _, _| desc_counts[b] += 1);
        }
        let desc_ptr = prefix_sum(&desc_counts);
        let mut desc_cur = desc_ptr[..n_sn].to_vec();
        let mut desc_entries = vec![
            DescUpdate {
                d: 0,
                pat_start: 0,
                mid_len: 0,
                first_col: 0,
                last_col: 0,
            };
            desc_ptr[n_sn]
        ];
        let mut node_update_flops = vec![0.0_f64; n_sn];
        for d in 0..n_sn {
            if (d & 1023) == 0 {
                check_stop(ctl)?;
            }
            let (d_ncols, pat) = (s_end[d] - s_begin[d], s.supernode(d).pattern());
            for_each_pat_run(pat, &col_to_sn, |b, idx, end| {
                let slot = &mut desc_cur[b];
                let b_start = s_begin[b];
                desc_entries[*slot] = DescUpdate {
                    d: d as u32,
                    pat_start: idx as u32,
                    mid_len: (end - idx) as u32,
                    first_col: (pat[idx] - b_start) as u32,
                    last_col: (pat[end - 1] - b_start) as u32,
                };
                *slot += 1;
                node_update_flops[b] += ((pat.len() - idx) * (end - idx) * d_ncols) as f64;
            });
        }
        // Sort each supernode's descendant list by `first_col` so stripe workers
        // can early-break once `first_col >= c1` without scanning trailing updates.
        for b in 0..n_sn {
            if (b & 4095) == 0 {
                check_stop(ctl)?;
            }
            let range = desc_ptr[b]..desc_ptr[b + 1];
            if range.len() > 1 {
                desc_entries[range].sort_unstable_by_key(|u| (u.first_col, u.d));
            }
        }
        let (mut subtree_flops, mut subtree_nnz, mut max_front) =
            (vec![0.0_f64; n_sn], vec![0usize; n_sn], 0);
        for b in 0..n_sn {
            if (b & 4095) == 0 {
                check_stop(ctl)?;
            }
            let (width, pat_len) = (s_end[b] - s_begin[b], s.supernode(b).pattern().len());
            max_front = max_front.max(width + pat_len);
            let (w, p) = (width as f64, pat_len as f64);
            let mut fl = w * w * w / 3.0 + w * w * p + node_update_flops[b];
            let mut nz = width * (width + pat_len);
            for &c in &children_idx[children_ptr[b]..children_ptr[b + 1]] {
                fl += subtree_flops[c as usize];
                nz += subtree_nnz[c as usize];
            }
            (subtree_flops[b], subtree_nnz[b]) = (fl, nz);
        }
        // Detect tree-level parallel solve opportunity across both binary/multi-way
        // heavy forks and wide-fanout sibling groups (e.g. multi-unit UC graphs whose
        // hundreds of independent unit subtrees each sit below a fixed per-child cap
        // yet sum to tens of millions of factor entries).
        let has_parallel_solve = has_par_siblings(&roots, &subtree_nnz)
            || (0..n_sn).any(|b| {
                has_par_siblings(&children_idx[children_ptr[b]..children_ptr[b + 1]], &subtree_nnz)
            });
        let panel_par = faer_par(threads.max(1));
        let chol_req = if ldlt {
            StackReq::EMPTY
        } else {
            dense_llt::cholesky_in_place_scratch::<f64>(max_ncols, panel_par, Default::default())
        };
        if ipm_profile_enabled() {
            let mut sn_w1 = 0usize;
            let mut sn_le4 = 0usize;
            let mut sn_ge32 = 0usize;
            let mut nnz_le4 = 0usize;
            let mut nnz_5_31 = 0usize;
            let mut nnz_ge32 = 0usize;
            let mut crit_nnz = vec![0usize; n_sn];
            for b in 0..n_sn {
                let w = s_end[b] - s_begin[b];
                let nz = w * (w + s.supernode(b).pattern().len());
                if w == 1 {
                    sn_w1 += 1;
                }
                if w <= 4 {
                    sn_le4 += 1;
                    nnz_le4 += nz;
                } else if w >= 32 {
                    sn_ge32 += 1;
                    nnz_ge32 += nz;
                } else {
                    nnz_5_31 += nz;
                }
                let max_c = children_idx[children_ptr[b]..children_ptr[b + 1]]
                    .iter()
                    .map(|&c| crit_nnz[c as usize])
                    .max()
                    .unwrap_or(0);
                crit_nnz[b] = nz + max_c;
            }
            let max_crit = roots.iter().map(|&r| crit_nnz[r as usize]).max().unwrap_or(1).max(1);
            let total_nz = s.len_val().max(1);
            let max_deg =
                (0..n_sn).map(|b| children_ptr[b + 1] - children_ptr[b]).max().unwrap_or(0);
            let par_nodes = (0..n_sn)
                .filter(|&b| {
                    has_par_siblings(
                        &children_idx[children_ptr[b]..children_ptr[b + 1]],
                        &subtree_nnz,
                    )
                })
                .count();
            eprintln!(
                "    [Etree] n_sn={n_sn} (w=1:{sn_w1}, w<=4:{sn_le4}, w>=32:{sn_ge32}) max_w={max_ncols} max_front={max_front} desc={} roots={} par_solve={has_parallel_solve} len_val={} | tree_par={:.2}x max_deg={max_deg} par_nodes={par_nodes} nnz[<=4:{:.0}% 5..31:{:.0}% >=32:{:.0}%]",
                desc_entries.len(),
                roots.len(),
                s.len_val(),
                total_nz as f64 / max_crit as f64,
                100.0 * nnz_le4 as f64 / total_nz as f64,
                100.0 * nnz_5_31 as f64 / total_nz as f64,
                100.0 * nnz_ge32 as f64 / total_nz as f64,
            );
        }
        Ok(Self {
            children_ptr,
            children_idx,
            roots,
            desc_ptr,
            desc_entries,
            subtree_flops,
            subtree_nnz,
            node_update_flops,
            max_front,
            has_parallel_solve,
            chol_req,
            scratch_pool: SegQueue::new(),
            solve_pool: SegQueue::new(),
            stripe_pool: SegQueue::new(),
        })
    }

    fn take_scratch(&self, n: usize) -> EtreeScratch {
        self.scratch_pool.pop().unwrap_or_else(|| EtreeScratch::new(n, self.chol_req))
    }

    fn put_scratch(&self, buf: EtreeScratch) {
        self.scratch_pool.push(buf);
    }

    fn take_solve_scratch(&self, n: usize) -> SolveScratch {
        self.solve_pool.pop().unwrap_or_else(|| SolveScratch::new(n, self.max_front))
    }

    fn put_solve_scratch(&self, buf: SolveScratch) {
        self.solve_pool.push(buf);
    }

    #[inline]
    fn children(&self, b: usize) -> &[u32] {
        &self.children_idx[self.children_ptr[b]..self.children_ptr[b + 1]]
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn apply_desc_updates_to_stripe<const LDLT: bool>(
    s: &supernodal::SymbolicSupernodalCholesky<usize>,
    descs: &[DescUpdate],
    l_vals: SendMutFactor,
    bk_pivot_2x2: SendMutFactor,
    sn_pivot_flags: SendMutU8,
    s_start: usize,
    s_end: usize,
    s_nrows: usize,
    c0: usize,
    c1: usize,
    stripe_buf: &mut [f64],
    g2l: &[u32],
    row_map: &mut Vec<usize>,
    tmp_mat: &mut Vec<f64>,
    ld_scaled: &mut Vec<f64>,
    gemm_par: Par,
    abort: &AtomicBool,
    cancel: Cancel<'_>,
) -> Result<(), &'static str> {
    let (s_begin, s_end_arr, val_ptr) =
        (s.supernode_begin(), s.supernode_end(), s.col_ptr_for_val());
    let (col_lo, col_hi) = (s_start + c0, s_start + c1);
    let stripe_cols = c1 - c0;
    let pat_empty = s_nrows == s_end - s_start;
    for (
        desc_idx,
        &DescUpdate {
            d,
            pat_start,
            mid_len,
            first_col,
            last_col,
        },
    ) in descs.iter().enumerate()
    {
        if (desc_idx & 63) == 0 && (abort.load(AtomicOrdering::Relaxed) || cancel.is_cancelled()) {
            return Err("aborted");
        }
        // `descs` is sorted by `first_col`; once `first_col >= c1` no remaining
        // descendant can overlap `[c0, c1)`.
        if first_col as usize >= c1 {
            break;
        }
        if (last_col as usize) < c0 {
            continue;
        }
        let (d, ps, ml) = (d as usize, pat_start as usize, mid_len as usize);
        let d_pat = s.supernode(d).pattern();
        let mid_pat = &d_pat[ps..ps + ml];
        let lo = if first_col as usize >= c0 {
            0
        } else {
            mid_pat.partition_point(|&r| r < col_lo)
        };
        let hi = if (last_col as usize) < c1 {
            ml
        } else {
            lo + mid_pat[lo..].partition_point(|&r| r < col_hi)
        };
        if lo >= hi {
            continue;
        }
        let d_ncols = s_end_arr[d] - s_begin[d];
        let d_nrows = d_ncols + d_pat.len();
        // SAFETY: `d` is a completed descendant of `b`.
        let ld = unsafe { l_vals.slice_ref(val_ptr[d], val_ptr[d + 1]) };
        let (sub_rows, sub_cols, d_row_base) = (d_pat.len() - ps - lo, hi - lo, d_ncols + ps + lo);
        // Fast path for width-1 descendants (majority of updates on sparse LP graphs):
        // avoids inner k-loop and, when `pat_empty`, avoids building `row_map` / touching `g2l`.
        if d_ncols == 1 {
            let d0 = if LDLT { -ld[0] } else { -1.0 };
            if d0 == 0.0 {
                continue;
            }
            let src = &ld[d_row_base..d_row_base + sub_rows];
            let tail_pat = &d_pat[ps + lo..];
            if sub_rows == 1 {
                let dst_off = (mid_pat[lo] - col_lo) * s_nrows;
                let ri = tail_pat[0] - s_start;
                let v0 = src[0];
                // SAFETY: `ri < s_nrows` and `dst_off + ri < stripe_buf.len()`.
                unsafe { *stripe_buf.get_unchecked_mut(dst_off + ri) += d0 * v0 * v0 };
                continue;
            }
            if pat_empty {
                for c_rel in 0..sub_cols {
                    let w = d0 * src[c_rel];
                    if w == 0.0 {
                        continue;
                    }
                    let dst_off = (mid_pat[lo + c_rel] - col_lo) * s_nrows;
                    let dst_col = &mut stripe_buf[dst_off..dst_off + s_nrows];
                    for (&r, &v) in tail_pat[c_rel..].iter().zip(&src[c_rel..]) {
                        // SAFETY: `pat_empty` implies `r < s_end`, so `r - s_start < s_nrows`.
                        unsafe { *dst_col.get_unchecked_mut(r - s_start) += w * v };
                    }
                }
            } else {
                row_map.clear();
                row_map.extend(tail_pat.iter().map(|&r| {
                    if r >= s_end {
                        g2l[r] as usize
                    } else {
                        r - s_start
                    }
                }));
                for c_rel in 0..sub_cols {
                    let w = d0 * src[c_rel];
                    if w == 0.0 {
                        continue;
                    }
                    let dst_off = (mid_pat[lo + c_rel] - col_lo) * s_nrows;
                    let dst_col = &mut stripe_buf[dst_off..dst_off + s_nrows];
                    for (&ri, &v) in row_map[c_rel..sub_rows].iter().zip(&src[c_rel..sub_rows]) {
                        // SAFETY: `ri < s_nrows` from symbolic pattern.
                        unsafe { *dst_col.get_unchecked_mut(ri) += w * v };
                    }
                }
            }
            continue;
        }
        let update_ops = sub_rows * sub_cols * d_ncols;
        let d_start = s_begin[d];
        // SAFETY: `d` is a completed descendant of `b`.
        let d_has_2x2 = LDLT && (unsafe { sn_pivot_flags.read(d) } & SN_FLAG_HAS_2X2) != 0;
        let d_piv2: &[f64] = if d_has_2x2 {
            // SAFETY: `d` is a completed descendant of `b`.
            unsafe { bk_pivot_2x2.slice_ref(d_start, d_start + d_ncols) }
        } else {
            &[]
        };
        if d_ncols <= 4 || sub_cols <= 4 || update_ops < 8192 {
            let tail_pat = &d_pat[ps + lo..];
            if pat_empty {
                for c_rel in 0..sub_cols {
                    let dst_off = (mid_pat[lo + c_rel] - col_lo) * s_nrows;
                    let dst_col = &mut stripe_buf[dst_off..dst_off + s_nrows];
                    let r_slice = &tail_pat[c_rel..];
                    if !d_has_2x2 {
                        for k in 0..d_ncols {
                            let col_off = k * d_nrows + d_row_base;
                            let w =
                                -ld[col_off + c_rel] * if LDLT { ld[k * d_nrows + k] } else { 1.0 };
                            if w == 0.0 {
                                continue;
                            }
                            for (&r, &v) in
                                r_slice.iter().zip(&ld[col_off + c_rel..col_off + sub_rows])
                            {
                                // SAFETY: `pat_empty` implies `r - s_start < s_nrows`.
                                unsafe { *dst_col.get_unchecked_mut(r - s_start) += w * v };
                            }
                        }
                    } else {
                        let mut k = 0usize;
                        while k < d_ncols {
                            let e = d_piv2[k];
                            if e == 0.0 {
                                let col_off = k * d_nrows + d_row_base;
                                let w = -ld[col_off + c_rel] * ld[k * d_nrows + k];
                                if w != 0.0 {
                                    for (&r, &v) in
                                        r_slice.iter().zip(&ld[col_off + c_rel..col_off + sub_rows])
                                    {
                                        // SAFETY: `pat_empty` implies `r - s_start < s_nrows`.
                                        unsafe { *dst_col.get_unchecked_mut(r - s_start) += w * v };
                                    }
                                }
                                k += 1;
                            } else {
                                let col1 = k * d_nrows + d_row_base;
                                let col2 = (k + 1) * d_nrows + d_row_base;
                                let (d1, d2) = (ld[k * d_nrows + k], ld[(k + 1) * d_nrows + k + 1]);
                                let (a1, a2) = (ld[col1 + c_rel], ld[col2 + c_rel]);
                                let w1 = -(d1 * a1 + e * a2);
                                let w2 = -(e * a1 + d2 * a2);
                                for (idx, &r) in r_slice.iter().enumerate() {
                                    let v =
                                        w1 * ld[col1 + c_rel + idx] + w2 * ld[col2 + c_rel + idx];
                                    // SAFETY: `pat_empty` implies `r - s_start < s_nrows`.
                                    unsafe { *dst_col.get_unchecked_mut(r - s_start) += v };
                                }
                                k += 2;
                            }
                        }
                    }
                }
            } else {
                row_map.clear();
                row_map.extend(tail_pat.iter().map(|&r| {
                    if r >= s_end {
                        g2l[r] as usize
                    } else {
                        r - s_start
                    }
                }));
                for c_rel in 0..sub_cols {
                    let dst_off = (mid_pat[lo + c_rel] - col_lo) * s_nrows;
                    let dst_col = &mut stripe_buf[dst_off..dst_off + s_nrows];
                    let r_slice = &row_map[c_rel..sub_rows];
                    if !d_has_2x2 {
                        for k in 0..d_ncols {
                            let col_off = k * d_nrows + d_row_base;
                            let w =
                                -ld[col_off + c_rel] * if LDLT { ld[k * d_nrows + k] } else { 1.0 };
                            if w == 0.0 {
                                continue;
                            }
                            for (&ri, &v) in
                                r_slice.iter().zip(&ld[col_off + c_rel..col_off + sub_rows])
                            {
                                // SAFETY: `ri < s_nrows` from symbolic pattern.
                                unsafe { *dst_col.get_unchecked_mut(ri) += w * v };
                            }
                        }
                    } else {
                        let mut k = 0usize;
                        while k < d_ncols {
                            let e = d_piv2[k];
                            if e == 0.0 {
                                let col_off = k * d_nrows + d_row_base;
                                let w = -ld[col_off + c_rel] * ld[k * d_nrows + k];
                                if w != 0.0 {
                                    for (&ri, &v) in
                                        r_slice.iter().zip(&ld[col_off + c_rel..col_off + sub_rows])
                                    {
                                        // SAFETY: `ri < s_nrows` from symbolic pattern.
                                        unsafe { *dst_col.get_unchecked_mut(ri) += w * v };
                                    }
                                }
                                k += 1;
                            } else {
                                let col1 = k * d_nrows + d_row_base;
                                let col2 = (k + 1) * d_nrows + d_row_base;
                                let (d1, d2) = (ld[k * d_nrows + k], ld[(k + 1) * d_nrows + k + 1]);
                                let (a1, a2) = (ld[col1 + c_rel], ld[col2 + c_rel]);
                                let w1 = -(d1 * a1 + e * a2);
                                let w2 = -(e * a1 + d2 * a2);
                                for (idx, &ri) in r_slice.iter().enumerate() {
                                    let v =
                                        w1 * ld[col1 + c_rel + idx] + w2 * ld[col2 + c_rel + idx];
                                    // SAFETY: `ri < s_nrows` from symbolic pattern.
                                    unsafe { *dst_col.get_unchecked_mut(ri) += v };
                                }
                                k += 2;
                            }
                        }
                    }
                }
            }
        } else {
            row_map.clear();
            if pat_empty {
                row_map.extend(d_pat[ps + lo..].iter().map(|&r| r - s_start));
            } else {
                row_map.extend(d_pat[ps + lo..].iter().map(|&r| {
                    if r >= s_end {
                        g2l[r] as usize
                    } else {
                        r - s_start
                    }
                }));
            }
            let par = if !matches!(gemm_par, Par::Seq) && update_ops >= 500_000 {
                gemm_par
            } else {
                Par::Seq
            };
            let ld_mat = MatRef::from_column_major_slice(ld, d_nrows, d_ncols);
            let ld_top = ld_mat.submatrix(d_row_base, 0, sub_cols, d_ncols);
            let ld_mid_rhs = if LDLT {
                let need_s = sub_cols * d_ncols;
                if ld_scaled.len() < need_s {
                    ld_scaled.resize(need_s, 0.0);
                }
                if !d_has_2x2 {
                    if !matches!(par, Par::Seq) && need_s >= 65_536 {
                        ld_scaled[..need_s].par_chunks_mut(sub_cols).enumerate().for_each(
                            |(k, dst)| {
                                let (dk, src_off) = (ld[k * d_nrows + k], k * d_nrows + d_row_base);
                                for (o, &v) in dst.iter_mut().zip(&ld[src_off..src_off + sub_cols])
                                {
                                    *o = v * dk;
                                }
                            },
                        );
                    } else {
                        for k in 0..d_ncols {
                            let (dk, src_off, dst_off) =
                                (ld[k * d_nrows + k], k * d_nrows + d_row_base, k * sub_cols);
                            for i in 0..sub_cols {
                                ld_scaled[dst_off + i] = ld[src_off + i] * dk;
                            }
                        }
                    }
                } else {
                    // 2x2 pivots never cross `BK_BLOCK_SIZE` boundaries, so chunks of
                    // `BK_BLOCK_SIZE` columns can be scaled independently in parallel.
                    let scale_blk = |blk_idx: usize, dst_blk: &mut [f64]| {
                        let k0 = blk_idx * BK_BLOCK_SIZE;
                        let kb = dst_blk.len() / sub_cols;
                        let mut loc = 0usize;
                        while loc < kb {
                            let k = k0 + loc;
                            let e = d_piv2[k];
                            if e == 0.0 {
                                let dk = ld[k * d_nrows + k];
                                let src_off = k * d_nrows + d_row_base;
                                let dst_off = loc * sub_cols;
                                for i in 0..sub_cols {
                                    dst_blk[dst_off + i] = ld[src_off + i] * dk;
                                }
                                loc += 1;
                            } else {
                                let d1 = ld[k * d_nrows + k];
                                let d2 = ld[(k + 1) * d_nrows + k + 1];
                                let src1 = k * d_nrows + d_row_base;
                                let src2 = (k + 1) * d_nrows + d_row_base;
                                let dst1 = loc * sub_cols;
                                let dst2 = (loc + 1) * sub_cols;
                                for i in 0..sub_cols {
                                    let v1 = ld[src1 + i];
                                    let v2 = ld[src2 + i];
                                    dst_blk[dst1 + i] = d1 * v1 + e * v2;
                                    dst_blk[dst2 + i] = e * v1 + d2 * v2;
                                }
                                loc += 2;
                            }
                        }
                    };
                    if !matches!(par, Par::Seq) && need_s >= 65_536 && d_ncols > BK_BLOCK_SIZE {
                        ld_scaled[..need_s]
                            .par_chunks_mut(BK_BLOCK_SIZE * sub_cols)
                            .enumerate()
                            .for_each(|(blk_idx, dst_blk)| scale_blk(blk_idx, dst_blk));
                    } else {
                        for (blk_idx, dst_blk) in
                            ld_scaled[..need_s].chunks_mut(BK_BLOCK_SIZE * sub_cols).enumerate()
                        {
                            scale_blk(blk_idx, dst_blk);
                        }
                    }
                }
                MatRef::from_column_major_slice(&ld_scaled[..need_s], sub_cols, d_ncols)
            } else {
                ld_top
            };
            // `row_map` and `mid_pat[lo..hi]` are strictly increasing; when both
            // are contiguous, accumulate directly in place without `tmp_mat`.
            let contiguous = mid_pat[hi - 1] - mid_pat[lo] == sub_cols - 1
                && row_map[sub_rows - 1] - row_map[0] == sub_rows - 1;
            if contiguous {
                let col0 = mid_pat[lo] - col_lo;
                let row0 = row_map[0];
                let mut stripe_mat =
                    MatMut::from_column_major_slice_mut(stripe_buf, s_nrows, stripe_cols);
                let (dst_top, dst_bot) = stripe_mat
                    .as_mut()
                    .submatrix_mut(row0, col0, sub_rows, sub_cols)
                    .split_at_row_mut(sub_cols);
                tri_matmul::matmul(
                    dst_top,
                    tri_matmul::BlockStructure::TriangularLower,
                    Accum::Add,
                    ld_top,
                    tri_matmul::BlockStructure::Rectangular,
                    ld_mid_rhs.transpose(),
                    tri_matmul::BlockStructure::Rectangular,
                    -1.0_f64,
                    par,
                );
                if sub_rows > sub_cols {
                    let ld_below =
                        ld_mat.submatrix(d_row_base + sub_cols, 0, sub_rows - sub_cols, d_ncols);
                    dense_matmul(
                        dst_bot,
                        Accum::Add,
                        ld_below,
                        ld_mid_rhs.transpose(),
                        -1.0_f64,
                        par,
                    );
                }
            } else {
                let need = sub_rows * sub_cols;
                if tmp_mat.len() < need {
                    tmp_mat.resize(need, 0.0);
                }
                let (dst_top, dst_bot) =
                    MatMut::from_column_major_slice_mut(&mut tmp_mat[..need], sub_rows, sub_cols)
                        .split_at_row_mut(sub_cols);
                // Compute only the lower triangle of the symmetric diagonal block.
                tri_matmul::matmul(
                    dst_top,
                    tri_matmul::BlockStructure::TriangularLower,
                    Accum::Replace,
                    ld_top,
                    tri_matmul::BlockStructure::Rectangular,
                    ld_mid_rhs.transpose(),
                    tri_matmul::BlockStructure::Rectangular,
                    1.0_f64,
                    par,
                );
                if sub_rows > sub_cols {
                    let ld_below =
                        ld_mat.submatrix(d_row_base + sub_cols, 0, sub_rows - sub_cols, d_ncols);
                    dense_matmul(
                        dst_bot,
                        Accum::Replace,
                        ld_below,
                        ld_mid_rhs.transpose(),
                        1.0_f64,
                        par,
                    );
                }
                if !matches!(par, Par::Seq) && sub_cols >= 32 && need >= 131_072 {
                    let dst_send = SendMutFactor {
                        ptr: stripe_buf.as_mut_ptr(),
                        len: stripe_buf.len(),
                    };
                    let tmp_ref = &tmp_mat[..need];
                    let rmap = &row_map[..sub_rows];
                    (0..sub_cols).into_par_iter().for_each(|c_rel| {
                        let dst_off = (mid_pat[lo + c_rel] - col_lo) * s_nrows;
                        // SAFETY: `mid_pat[lo..hi]` is strictly increasing so every `c_rel`
                        // maps to a disjoint column of `stripe_buf`.
                        let dst_col = unsafe { dst_send.slice_mut(dst_off, dst_off + s_nrows) };
                        let src_col = &tmp_ref[c_rel * sub_rows..(c_rel + 1) * sub_rows];
                        for (&ri, &v) in rmap[c_rel..sub_rows].iter().zip(&src_col[c_rel..sub_rows])
                        {
                            // SAFETY: `ri < s_nrows` from symbolic pattern.
                            unsafe { *dst_col.get_unchecked_mut(ri) -= v };
                        }
                    });
                } else {
                    for c_rel in 0..sub_cols {
                        let dst_off = (mid_pat[lo + c_rel] - col_lo) * s_nrows;
                        let dst_col = &mut stripe_buf[dst_off..dst_off + s_nrows];
                        let src_col = &tmp_mat[c_rel * sub_rows..(c_rel + 1) * sub_rows];
                        for (&ri, &v) in
                            row_map[c_rel..sub_rows].iter().zip(&src_col[c_rel..sub_rows])
                        {
                            // SAFETY: `ri < s_nrows` from symbolic pattern.
                            unsafe { *dst_col.get_unchecked_mut(ri) -= v };
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct EtreeFactorCtx<'a> {
    s: &'a supernodal::SymbolicSupernodalCholesky<usize>,
    etree: &'a SupernodalEtree,
    input: SparseColMatRef<'a, usize, f64>,
    l_vals: SendMutFactor,
    bk_perm: SendMutU32,
    bk_pivot_2x2: SendMutFactor,
    sn_pivot_flags: SendMutU8,
    perm: &'a [usize],
    primal: usize,
    hard_thresh: f64,
    singular_thresh: f64,
    reg_pivots: &'a AtomicUsize,
    abort: &'a AtomicBool,
    cancel: Cancel<'a>,
}

impl<'a> EtreeFactorCtx<'a> {
    #[inline]
    fn is_aborted(&self) -> bool {
        self.abort.load(AtomicOrdering::Relaxed) || self.cancel.is_cancelled()
    }

    fn factor_node<const LDLT: bool>(
        &self,
        b: usize,
        avail_threads: usize,
        tls: &mut EtreeScratch,
    ) -> Result<(), &'static str> {
        let (s_start, s_end) = (self.s.supernode_begin()[b], self.s.supernode_end()[b]);
        let (s_ncols, s_pat) = (s_end - s_start, self.s.supernode(b).pattern());
        let (s_pat_len, s_nrows) = (s_pat.len(), s_ncols + s_pat.len());
        let val_ptr = self.s.col_ptr_for_val();
        // SAFETY: `b` owns `val_ptr[b]..val_ptr[b+1]` exclusively.
        let ls_slice = unsafe { self.l_vals.slice_mut(val_ptr[b], val_ptr[b + 1]) };
        if avail_threads > 1 && ls_slice.len() >= 262_144 {
            ls_slice.par_chunks_mut(65_536).for_each(|c| c.fill(0.0));
        } else {
            ls_slice.fill(0.0);
        }
        let descs = &self.etree.desc_entries[self.etree.desc_ptr[b]..self.etree.desc_ptr[b + 1]];
        // Leaf supernodes (`descs.is_empty()`) need no `g2l` map: both input
        // columns and `s_pat` are strictly increasing, so a linear merge avoids
        // random L2/L3 cache misses into the full-length `tls.g2l` array.
        let used_g2l = !descs.is_empty() && s_pat_len > 0;
        if used_g2l {
            for (i, &r) in s_pat.iter().enumerate() {
                tls.g2l[r] = (i + s_ncols) as u32;
            }
            for j in s_start..s_end {
                let col_base = (j - s_start) * s_nrows;
                for (&i, &v) in
                    self.input.symbolic().row_idx_of_col_raw(j).iter().zip(self.input.val_of_col(j))
                {
                    if i >= j {
                        let ix = if i >= s_end {
                            tls.g2l[i] as usize
                        } else {
                            i - s_start
                        };
                        ls_slice[col_base + ix] += v;
                    }
                }
            }
        } else {
            for j in s_start..s_end {
                let col_base = (j - s_start) * s_nrows;
                let mut pat_pos = 0usize;
                for (&i, &v) in
                    self.input.symbolic().row_idx_of_col_raw(j).iter().zip(self.input.val_of_col(j))
                {
                    if i >= j {
                        let ix = if i >= s_end {
                            while s_pat[pat_pos] < i {
                                pat_pos += 1;
                            }
                            s_ncols + pat_pos
                        } else {
                            i - s_start
                        };
                        ls_slice[col_base + ix] += v;
                    }
                }
            }
        }
        let desc_res = if !descs.is_empty() {
            let use_stripe_par = avail_threads > 1
                && s_ncols >= 32
                && self.etree.node_update_flops[b] >= 500_000.0
                && (descs.len() >= 4 || s_ncols >= avail_threads * 16);
            if use_stripe_par {
                // Over-decompose by 2x stripes (keeping stripes >= 16 cols wide) so
                // Rayon work-stealing balances uneven descendant coverage.
                let n_stripes = (avail_threads * 2).min(s_ncols / 16).max(1);
                let stripe_w = s_ncols.div_ceil(n_stripes);
                let g2l_ref: &[u32] = &tls.g2l;
                ls_slice.par_chunks_mut(stripe_w * s_nrows).enumerate().try_for_each_init(
                    || PooledStripeScratch::take(&self.etree.stripe_pool),
                    |scratch, (idx, buf)| {
                        let s_buf = scratch.buf.as_mut().unwrap();
                        let c0 = idx * stripe_w;
                        apply_desc_updates_to_stripe::<LDLT>(
                            self.s,
                            descs,
                            self.l_vals,
                            self.bk_pivot_2x2,
                            self.sn_pivot_flags,
                            s_start,
                            s_end,
                            s_nrows,
                            c0,
                            (c0 + stripe_w).min(s_ncols),
                            buf,
                            g2l_ref,
                            &mut s_buf.row_map,
                            &mut s_buf.tmp_mat,
                            &mut s_buf.ld_scaled,
                            Par::Seq,
                            self.abort,
                            self.cancel,
                        )
                    },
                )
            } else {
                // When a top supernode has only 1..3 huge children or is narrow
                // and tall, saturate threads inside faer's parallel SYRK/GEMM.
                let gemm_par = if avail_threads > 1 && self.etree.node_update_flops[b] >= 500_000.0
                {
                    faer_par(avail_threads)
                } else {
                    Par::Seq
                };
                apply_desc_updates_to_stripe::<LDLT>(
                    self.s,
                    descs,
                    self.l_vals,
                    self.bk_pivot_2x2,
                    self.sn_pivot_flags,
                    s_start,
                    s_end,
                    s_nrows,
                    0,
                    s_ncols,
                    ls_slice,
                    &tls.g2l,
                    &mut tls.row_map,
                    &mut tls.tmp_mat,
                    &mut tls.ld_scaled,
                    gemm_par,
                    self.abort,
                    self.cancel,
                )
            }
        } else {
            Ok(())
        };
        let res = if let Err(e) = desc_res {
            Err(e)
        } else if s_ncols == 1 {
            let mut diag = ls_slice[0];
            if LDLT {
                if !diag.is_finite() {
                    Err("supernodal LDLT nonfinite pivot")
                } else {
                    let clamp = diag.abs() < self.hard_thresh
                        || (diag.abs() < self.singular_thresh
                            && !ls_slice[1..].iter().any(|v| v.abs() >= self.singular_thresh));
                    if clamp {
                        diag = expected_pivot_sign(self.perm[s_start], self.primal)
                            * self.singular_thresh;
                        ls_slice[0] = diag;
                        self.reg_pivots.fetch_add(1, AtomicOrdering::Relaxed);
                    }
                    let inv = diag.recip();
                    for v in &mut ls_slice[1..] {
                        *v *= inv;
                    }
                    // SAFETY: supernode `b` owns `s_start..s_end` and index `b`.
                    unsafe {
                        self.bk_perm.slice_mut(s_start, s_end)[0] = 0;
                        self.bk_pivot_2x2.slice_mut(s_start, s_end)[0] = 0.0;
                        self.sn_pivot_flags.write(b, 0);
                    }
                    Ok(())
                }
            } else if bad_inertia(diag, self.perm[s_start], 0) {
                Err("supernodal LLT pivot failure")
            } else {
                let r = diag.sqrt();
                ls_slice[0] = r;
                let inv = r.recip();
                for v in &mut ls_slice[1..] {
                    *v *= inv;
                }
                Ok(())
            }
        } else {
            let panel_par =
                if avail_threads > 1 && (s_ncols >= 32 || (s_ncols >= 16 && s_nrows >= 256)) {
                    faer_par(avail_threads)
                } else {
                    Par::Seq
                };
            if !LDLT {
                let (mut ls_top, mut ls_bot) =
                    MatMut::from_column_major_slice_mut(ls_slice, s_nrows, s_ncols)
                        .split_at_row_mut(s_ncols);
                let stack = MemStack::new(&mut tls.chol_buf);
                dense_llt::cholesky_in_place(
                    ls_top.as_mut(),
                    Default::default(),
                    panel_par,
                    stack,
                    Default::default(),
                )
                .map_err(|_| "supernodal LLT pivot failure")
                .map(|_| {
                    if s_pat_len > 0 {
                        triangular_solve::solve_lower_triangular_in_place(
                            ls_top.as_ref(),
                            ls_bot.as_mut().transpose_mut(),
                            panel_par,
                        );
                    }
                })
            } else {
                // Blocked right-looking 1x1 / 2x2 Bunch–Kaufman LDL^T with
                // intra-block pivoting (nb = BK_BLOCK_SIZE = 128) and inline
                // dynamic regularization for singular pivots.
                // SAFETY: supernode `b` owns `s_start..s_end` and index `b` exclusively.
                let perm_sn = unsafe { self.bk_perm.slice_mut(s_start, s_end) };
                let piv2_sn = unsafe { self.bk_pivot_2x2.slice_mut(s_start, s_end) };
                let mut sn_flags = 0u8;
                let mut sn_reg = 0usize;
                let mut j0 = 0usize;
                let mut err: Option<&'static str> = None;
                while j0 < s_ncols {
                    let jb = (s_ncols - j0).min(BK_BLOCK_SIZE);
                    let rem_top = s_ncols - j0 - jb;
                    let m_below = s_nrows - j0 - jb;
                    let perm_blk = &mut perm_sn[j0..j0 + jb];
                    let piv2_blk = &mut piv2_sn[j0..j0 + jb];

                    // 1. Factor jb x jb diagonal block in place with 1x1/2x2 BK.
                    // Slice extends through the `m_below` rows below block `j0` so
                    // `factor_diag_block_bk` can verify true rank-deficiency before
                    // clamping tiny IPM pivots.
                    let d_offset = j0 * s_nrows + j0;
                    let d_end = (j0 + jb - 1) * s_nrows + j0 + jb + m_below;
                    let (blk_flags, blk_reg) = match factor_diag_block_bk(
                        &mut ls_slice[d_offset..d_end],
                        s_nrows,
                        jb,
                        m_below,
                        self.perm,
                        s_start + j0,
                        self.primal,
                        self.hard_thresh,
                        self.singular_thresh,
                        perm_blk,
                        piv2_blk,
                    ) {
                        Ok(v) => v,
                        Err(e) => {
                            err = Some(e);
                            break;
                        }
                    };
                    sn_flags |= blk_flags;
                    sn_reg += blk_reg;

                    if m_below > 0 {
                        // 2. Apply intra-block column permutation to trailing panel R.
                        if (blk_flags & SN_FLAG_HAS_SWAP) != 0 {
                            permute_panel_cols_in_place(
                                ls_slice,
                                s_nrows,
                                j0,
                                j0 + jb,
                                m_below,
                                perm_blk,
                                &mut tls.bk_col_buf,
                            );
                        }

                        // 3. Solve R <- R * L_{jj}^{-T} (unit lower triangular).
                        {
                            let mut panel_mat =
                                MatMut::from_column_major_slice_mut(ls_slice, s_nrows, s_ncols);
                            let blk_cols = panel_mat.as_mut().subcols_mut(j0, jb);
                            let (_, below_j0) = blk_cols.split_at_row_mut(j0);
                            let (d_mat, mut r_mat) = below_j0.split_at_row_mut(jb);
                            triangular_solve::solve_unit_lower_triangular_in_place(
                                d_mat.as_ref(),
                                r_mat.as_mut().transpose_mut(),
                                panel_par,
                            );
                        }

                        // 4. Save T_right = R[0..rem_top, :] (= L_right * D_j) before
                        //    scaling R by D_j^{-1}.
                        if rem_top > 0 {
                            let need_t = rem_top * jb;
                            if tls.bk_t_buf.len() < need_t {
                                tls.bk_t_buf.resize(need_t, 0.0);
                            }
                            for c in 0..jb {
                                let src_off = (j0 + c) * s_nrows + j0 + jb;
                                let dst_off = c * rem_top;
                                tls.bk_t_buf[dst_off..dst_off + rem_top]
                                    .copy_from_slice(&ls_slice[src_off..src_off + rem_top]);
                            }
                        }

                        // 5. Scale R <- R * D_j^{-1} (handling 1x1 and 2x2 pivots).
                        let mut c = 0usize;
                        while c < jb {
                            let e = piv2_blk[c];
                            if e == 0.0 {
                                let inv_d = ls_slice[(j0 + c) * s_nrows + j0 + c].recip();
                                let col_off = (j0 + c) * s_nrows + j0 + jb;
                                for v in &mut ls_slice[col_off..col_off + m_below] {
                                    *v *= inv_d;
                                }
                                c += 1;
                            } else {
                                let d1 = ls_slice[(j0 + c) * s_nrows + j0 + c];
                                let d2 = ls_slice[(j0 + c + 1) * s_nrows + j0 + c + 1];
                                let (inv_d1, inv_d2, inv_e) = invert_2x2(d1, d2, e);
                                let off1 = (j0 + c) * s_nrows + j0 + jb;
                                let off2 = (j0 + c + 1) * s_nrows + j0 + jb;
                                let (left, right) = ls_slice.split_at_mut(off2);
                                let col1 = &mut left[off1..off1 + m_below];
                                let col2 = &mut right[..m_below];
                                for (v1, v2) in col1.iter_mut().zip(col2.iter_mut()) {
                                    let r1 = *v1;
                                    let r2 = *v2;
                                    *v1 = inv_d1 * r1 + inv_e * r2;
                                    *v2 = inv_e * r1 + inv_d2 * r2;
                                }
                                c += 2;
                            }
                        }

                        // 6. Update trailing columns j0+jb..s_ncols via BLAS-3 SYRK + GEMM:
                        //    Trail <- Trail - L_below * T_right^T.
                        if rem_top > 0 {
                            let t_right = MatRef::from_column_major_slice(
                                &tls.bk_t_buf[..rem_top * jb],
                                rem_top,
                                jb,
                            );
                            let mut panel_mat =
                                MatMut::from_column_major_slice_mut(ls_slice, s_nrows, s_ncols);
                            let (_, sub_below) = panel_mat.as_mut().split_at_row_mut(j0 + jb);
                            let (left_cols, mut right_cols) = sub_below.split_at_col_mut(j0 + jb);
                            let l_below = left_cols.as_ref().subcols(j0, jb);
                            let (l_right, l_bot) = l_below.split_at_row(rem_top);
                            let (trail_top, trail_bot) =
                                right_cols.as_mut().split_at_row_mut(rem_top);
                            tri_matmul::matmul(
                                trail_top,
                                tri_matmul::BlockStructure::TriangularLower,
                                Accum::Add,
                                l_right,
                                tri_matmul::BlockStructure::Rectangular,
                                t_right.transpose(),
                                tri_matmul::BlockStructure::Rectangular,
                                -1.0_f64,
                                panel_par,
                            );
                            if s_pat_len > 0 {
                                dense_matmul(
                                    trail_bot,
                                    Accum::Add,
                                    l_bot,
                                    t_right.transpose(),
                                    -1.0_f64,
                                    panel_par,
                                );
                            }
                        }
                    }
                    j0 += jb;
                }
                if let Some(e) = err {
                    Err(e)
                } else {
                    if sn_reg > 0 {
                        self.reg_pivots.fetch_add(sn_reg, AtomicOrdering::Relaxed);
                    }
                    // SAFETY: supernode `b` owns index `b` exclusively.
                    unsafe { self.sn_pivot_flags.write(b, sn_flags) };
                    Ok(())
                }
            }
        };
        if used_g2l {
            for &r in s_pat {
                tls.g2l[r] = u32::MAX;
            }
        }
        res
    }

    fn factor_subtree<const LDLT: bool>(
        &self,
        b: usize,
        avail_threads: usize,
        tls: &mut EtreeScratch,
    ) -> Result<(), &'static str> {
        if self.is_aborted() {
            return Err("aborted");
        }
        let children = self.etree.children(b);
        let par_here = avail_threads > 1 && self.etree.subtree_flops[b] >= 1_000_000.0;
        if !par_here {
            for &c in children {
                self.factor_subtree::<LDLT>(c as usize, 1, tls)?;
            }
        } else if children.len() == 1 {
            self.factor_subtree::<LDLT>(children[0] as usize, avail_threads, tls)?;
        } else if children.len() > 1 {
            const MIN_PAR_CHILD_FLOPS: f64 = 50_000.0;
            let mut par_total = 0.0_f64;
            let mut par_count = 0usize;
            for &c in children {
                let fl = self.etree.subtree_flops[c as usize];
                if fl >= MIN_PAR_CHILD_FLOPS {
                    par_total += fl;
                    par_count += 1;
                }
            }
            if par_total < 500_000.0 || par_count < 2 {
                for &c in children {
                    let c_idx = c as usize;
                    let ct = if self.etree.subtree_flops[c_idx] >= 1_000_000.0 {
                        avail_threads
                    } else {
                        1
                    };
                    self.factor_subtree::<LDLT>(c_idx, ct, tls)?;
                }
            } else {
                // Execute tiny leaf subtrees inline on `tls` to avoid pool/Rayon
                // overhead, and dispatch only non-trivial subtrees in parallel.
                let mut heavy_children = Vec::with_capacity(par_count);
                for &c in children {
                    let c_idx = c as usize;
                    if self.etree.subtree_flops[c_idx] < MIN_PAR_CHILD_FLOPS {
                        self.factor_subtree::<LDLT>(c_idx, 1, tls)?;
                    } else {
                        heavy_children.push(c);
                    }
                }
                heavy_children.par_iter().try_for_each(|&c| {
                    let c_idx = c as usize;
                    let fl = self.etree.subtree_flops[c_idx];
                    let share = ((fl / par_total.max(1.0)) * avail_threads as f64).round() as usize;
                    self.factor_subtree_root::<LDLT>(c_idx, share.clamp(1, avail_threads))
                })?;
            }
        }
        if self.is_aborted() {
            return Err("aborted");
        }
        let r = self.factor_node::<LDLT>(b, if par_here { avail_threads } else { 1 }, tls);
        if r.is_err() {
            self.abort.store(true, AtomicOrdering::Relaxed);
        }
        r
    }

    fn factor_subtree_root<const LDLT: bool>(
        &self,
        b: usize,
        threads: usize,
    ) -> Result<(), &'static str> {
        let mut tls = self.etree.take_scratch(self.s.nrows());
        let res = self.factor_subtree::<LDLT>(b, threads, &mut tls);
        self.etree.put_scratch(tls);
        res
    }
}

#[allow(clippy::too_many_arguments)]
fn factor_supernodal_etree(
    s: &supernodal::SymbolicSupernodalCholesky<usize>,
    etree: &SupernodalEtree,
    input: SparseColMatRef<'_, usize, f64>,
    factor: &mut [f64],
    bk_perm: &mut [u32],
    bk_pivot_2x2: &mut [f64],
    sn_pivot_flags: &mut [u8],
    perm: &[usize],
    primal: usize,
    ldlt: bool,
    threads: usize,
    cancel: Cancel<'_>,
) -> Result<usize, &'static str> {
    let (hard_thresh, singular_thresh) = if ldlt {
        dynamic_reg_thresholds(sym_lower_scale_norm(input, bk_pivot_2x2))
    } else {
        (0.0, 0.0)
    };
    let abort = AtomicBool::new(false);
    let reg_pivots = AtomicUsize::new(0);
    let ctx = EtreeFactorCtx {
        s,
        etree,
        input,
        l_vals: SendMutFactor {
            ptr: factor.as_mut_ptr(),
            len: factor.len(),
        },
        bk_perm: SendMutU32 {
            ptr: bk_perm.as_mut_ptr(),
            len: bk_perm.len(),
        },
        bk_pivot_2x2: SendMutFactor {
            ptr: bk_pivot_2x2.as_mut_ptr(),
            len: bk_pivot_2x2.len(),
        },
        sn_pivot_flags: SendMutU8 {
            ptr: sn_pivot_flags.as_mut_ptr(),
            len: sn_pivot_flags.len(),
        },
        perm,
        primal,
        hard_thresh,
        singular_thresh,
        reg_pivots: &reg_pivots,
        abort: &abort,
        cancel,
    };
    fn run<const LDLT: bool>(ctx: EtreeFactorCtx<'_>, threads: usize) -> Result<(), &'static str> {
        let roots = &ctx.etree.roots;
        if threads <= 1 || roots.is_empty() {
            let mut tls = ctx.etree.take_scratch(ctx.s.nrows());
            let mut res = Ok(());
            for &r in roots {
                res = ctx.factor_subtree::<LDLT>(r as usize, 1, &mut tls);
                if res.is_err() {
                    break;
                }
            }
            ctx.etree.put_scratch(tls);
            res
        } else if roots.len() == 1 {
            ctx.factor_subtree_root::<LDLT>(roots[0] as usize, threads)
        } else {
            let total: f64 = roots.iter().map(|&r| ctx.etree.subtree_flops[r as usize]).sum();
            roots.par_iter().try_for_each(|&r| {
                let r_idx = r as usize;
                let share = ((ctx.etree.subtree_flops[r_idx] / total.max(1.0)) * threads as f64)
                    .round() as usize;
                ctx.factor_subtree_root::<LDLT>(r_idx, share.clamp(1, threads))
            })
        }
    }
    let res = if ldlt {
        run::<true>(ctx, threads)
    } else {
        run::<false>(ctx, threads)
    };
    res.map(|()| reg_pivots.load(AtomicOrdering::Relaxed))
}

#[derive(Clone, Copy)]
struct EtreeSolveCtx<'a> {
    s: &'a supernodal::SymbolicSupernodalCholesky<usize>,
    etree: &'a SupernodalEtree,
    values: &'a [f64],
    bk: BkPivotRef<'a>,
    x: SendMutFactor,
    ldlt: bool,
}

impl<'a> EtreeSolveCtx<'a> {
    #[inline]
    fn scatter_acc(tls: &mut SolveScratch, i: usize, v: f64) {
        if tls.solve_marked[i] == 0 {
            tls.solve_marked[i] = 1;
            tls.solve_touched.push(i);
        }
        tls.solve_acc[i] += v;
    }

    #[inline]
    fn scatter(&self, limit_end: usize, tls: &mut SolveScratch, i: usize, v: f64) {
        if i < limit_end {
            // SAFETY: post-order subtree `limit_end` owns `[sub_min..limit_end)`.
            unsafe { *self.x.ptr.add(i) += v };
        } else {
            Self::scatter_acc(tls, i, v);
        }
    }

    #[inline]
    fn solve_node<const TRANSPOSE: bool>(
        &self,
        b: usize,
        limit_end: usize,
        avail_threads: usize,
        tls: &mut SolveScratch,
    ) {
        let node = self.s.supernode(b);
        let (first, end, rows) = (node.start(), self.s.supernode_end()[b], node.pattern());
        let (width, stride) = (end - first, end - first + rows.len());
        let panel = &self.values[self.s.col_ptr_for_val()[b]..self.s.col_ptr_for_val()[b + 1]];
        let sn_flags = if self.ldlt { self.bk.sn_flags(b) } else { 0 };
        let has_bk = sn_flags != 0;
        let split = if TRANSPOSE
            || limit_end >= self.s.nrows()
            || rows.last().is_none_or(|&r| r < limit_end)
        {
            rows.len()
        } else {
            rows.partition_point(|&r| r < limit_end)
        };
        if width == 1 {
            // SAFETY: `first` is exclusively owned by supernode `b`; in backward
            // sweep `rows` are strictly in already-completed ancestors (`>= end`).
            if !TRANSPOSE {
                let v = unsafe {
                    let x0 = *self.x.ptr.add(first);
                    if self.ldlt {
                        x0
                    } else {
                        let v = x0 / panel[0];
                        *self.x.ptr.add(first) = v;
                        v
                    }
                };
                if v != 0.0 {
                    let neg_v = -v;
                    let p_tail = &panel[1..stride];
                    for (&l, &r) in p_tail[..split].iter().zip(&rows[..split]) {
                        // SAFETY: `r < limit_end` is exclusively owned by this subtree.
                        unsafe { *self.x.ptr.add(r) += l * neg_v };
                    }
                    for (&l, &r) in p_tail[split..].iter().zip(&rows[split..]) {
                        Self::scatter_acc(tls, r, l * neg_v);
                    }
                }
            } else {
                unsafe {
                    let mut v = if self.ldlt {
                        *self.x.ptr.add(first) / panel[0]
                    } else {
                        *self.x.ptr.add(first)
                    };
                    v -= dot_gather_4way(&panel[1..stride], rows, self.x.ptr);
                    *self.x.ptr.add(first) = if self.ldlt { v } else { v / panel[0] };
                }
            }
            return;
        }
        if width <= 4 && !has_bk {
            let mut head = [0.0_f64; 4];
            // SAFETY: `first..end` is exclusively owned by supernode `b`.
            unsafe { head[..width].copy_from_slice(self.x.slice_ref(first, end)) };
            if !TRANSPOSE {
                for j in 0..width {
                    let col_off = j * stride;
                    if !self.ldlt {
                        head[j] /= panel[col_off + j];
                    }
                    let wj = head[j];
                    for k in (j + 1)..width {
                        head[k] -= panel[col_off + k] * wj;
                    }
                }
                // SAFETY: `first..end` is exclusively owned by supernode `b`.
                unsafe { self.x.slice_mut(first, end).copy_from_slice(&head[..width]) };
                for (k, &r) in rows[..split].iter().enumerate() {
                    let mut delta = 0.0;
                    for j in 0..width {
                        delta = panel[j * stride + width + k].mul_add(head[j], delta);
                    }
                    // SAFETY: `r < limit_end` is exclusively owned by this subtree.
                    unsafe { *self.x.ptr.add(r) -= delta };
                }
                for (off, &r) in rows[split..].iter().enumerate() {
                    let k = split + off;
                    let mut delta = 0.0;
                    for j in 0..width {
                        delta = panel[j * stride + width + k].mul_add(head[j], delta);
                    }
                    Self::scatter_acc(tls, r, -delta);
                }
            } else {
                if self.ldlt {
                    for j in 0..width {
                        head[j] /= panel[j * stride + j];
                    }
                }
                for (k, &r) in rows.iter().enumerate() {
                    // SAFETY: `rows` are strictly in already-completed ancestors (`>= end`).
                    let xr = unsafe { *self.x.ptr.add(r) };
                    for j in 0..width {
                        head[j] -= panel[j * stride + width + k] * xr;
                    }
                }
                for j in (0..width).rev() {
                    let col_off = j * stride;
                    let mut v = head[j];
                    for k in (j + 1)..width {
                        v -= panel[col_off + k] * head[k];
                    }
                    head[j] = if self.ldlt { v } else { v / panel[col_off + j] };
                }
                // SAFETY: `first..end` is exclusively owned by supernode `b`.
                unsafe { self.x.slice_mut(first, end).copy_from_slice(&head[..width]) };
            }
            return;
        }
        let local = &mut tls.solve_local[..stride];
        // SAFETY: `first..end` is exclusively owned by supernode `b`; in backward
        // sweep `rows` are strictly in already-completed ancestors (`>= end`).
        unsafe {
            local[..width].copy_from_slice(self.x.slice_ref(first, end));
            if TRANSPOSE {
                for (dst, &r) in local[width..stride].iter_mut().zip(rows) {
                    *dst = *self.x.ptr.add(r);
                }
            } else {
                local[width..stride].fill(0.0);
            }
        }
        if has_bk {
            solve_supernode_local_bk::<TRANSPOSE>(
                panel,
                width,
                stride,
                &self.bk.perm[first..end],
                &self.bk.pivot_2x2[first..end],
                sn_flags,
                local,
                avail_threads,
            );
        } else {
            solve_supernode_local_par::<TRANSPOSE>(
                panel,
                width,
                stride,
                self.ldlt,
                local,
                avail_threads,
            );
        }
        // SAFETY: `first..end` is exclusively owned by supernode `b`.
        unsafe {
            self.x.slice_mut(first, end).copy_from_slice(&local[..width]);
        }
        if !TRANSPOSE {
            let tail = &tls.solve_local[width..stride];
            for (&v, &r) in tail[..split].iter().zip(&rows[..split]) {
                // SAFETY: `r < limit_end` is exclusively owned by this subtree.
                unsafe { *self.x.ptr.add(r) += v };
            }
            for (&v, &r) in tail[split..].iter().zip(&rows[split..]) {
                if tls.solve_marked[r] == 0 {
                    tls.solve_marked[r] = 1;
                    tls.solve_touched.push(r);
                }
                tls.solve_acc[r] += v;
            }
        }
    }

    fn sweep_siblings<const TRANSPOSE: bool>(
        &self,
        children: &[u32],
        limit_end: usize,
        avail_threads: usize,
        tls: &mut SolveScratch,
    ) {
        let (mut sum_nnz, mut max_nnz, mut max_idx) = (0usize, 0usize, 0usize);
        for (idx, &c) in children.iter().enumerate() {
            let nz = self.etree.subtree_nnz[c as usize];
            sum_nnz += nz;
            if nz > max_nnz {
                max_nnz = nz;
                max_idx = idx;
            }
        }
        let extra_nnz = sum_nnz - max_nnz;
        if sum_nnz < PAR_SIBLING_MIN_NNZ || extra_nnz < PAR_SIBLING_EXTRA_NNZ {
            let run_c = |c: u32, tls: &mut SolveScratch| {
                let c_idx = c as usize;
                let ct = if self.etree.subtree_nnz[c_idx] >= PAR_SIBLING_MIN_NNZ {
                    avail_threads
                } else {
                    1
                };
                self.sweep_subtree::<TRANSPOSE>(c_idx, limit_end, ct, tls);
            };
            if TRANSPOSE {
                for &c in children.iter().rev() {
                    run_c(c, tls);
                }
            } else {
                for &c in children {
                    run_c(c, tls);
                }
            }
            return;
        }

        // Wide-fanout fast path: even the largest child is smaller than one
        // over-decomposed worker share (`sum / (2 * avail_threads)`), so pack
        // `children` directly into contiguous work-balanced buckets with zero
        // copying. Bucket 0 reuses caller's `tls` and `limit_end` (zero merge).
        if max_nnz.saturating_mul(avail_threads * 2) < sum_nnz {
            let target = sum_nnz.div_ceil(avail_threads * 2).max(PAR_BUCKET_MIN_NNZ);
            let buckets = pack_sibling_buckets(children, &self.etree.subtree_nnz, target);
            if buckets.len() >= 2 {
                let (b0_lo, b0_hi) = buckets[0];
                let rest = &buckets[1..];
                if TRANSPOSE {
                    rayon::join(
                        || {
                            for &c in children[b0_lo..b0_hi].iter().rev() {
                                self.sweep_subtree::<true>(c as usize, 0, 1, tls);
                            }
                        },
                        || {
                            rest.par_iter().for_each(|&(lo, hi)| {
                                self.sweep_bucket::<true>(&children[lo..hi]);
                            });
                        },
                    );
                } else {
                    let (_, upds): ((), Vec<Vec<(usize, f64)>>) = rayon::join(
                        || {
                            for &c in &children[b0_lo..b0_hi] {
                                self.sweep_subtree::<false>(c as usize, limit_end, 1, tls);
                            }
                        },
                        || {
                            rest.par_iter()
                                .map(|&(lo, hi)| self.sweep_bucket::<false>(&children[lo..hi]))
                                .collect()
                        },
                    );
                    for upd in upds {
                        for (i, v) in upd {
                            self.scatter(limit_end, tls, i, v);
                        }
                    }
                }
                return;
            }
        }

        // Spine-continuation path: the heaviest child `spine_c` runs on caller's
        // `tls` and `limit_end` (avoiding extra `SolveScratch` and ancestor merges
        // along deep chains), while heavy siblings recurse with proportional thread
        // shares and medium/light siblings pack into shared-scratch buckets.
        #[derive(Clone, Copy)]
        enum SideTask {
            Recursive(u32, usize),
            Bucket(usize, usize),
        }

        let spine_c = children[max_idx];
        let share = |nz: usize| {
            (((nz as f64 / sum_nnz.max(1) as f64) * avail_threads as f64).round() as usize)
                .clamp(1, avail_threads)
        };
        let spine_threads = share(max_nnz);
        let heavy_thresh = (sum_nnz / avail_threads).max(PAR_SIBLING_MIN_NNZ);

        let mut side_tasks: Vec<SideTask> = Vec::new();
        let mut small_buf: Vec<u32> = Vec::new();
        let mut small_nnz = 0usize;
        for (idx, &c) in children.iter().enumerate() {
            if idx == max_idx {
                continue;
            }
            let nz = self.etree.subtree_nnz[c as usize];
            if nz >= heavy_thresh {
                side_tasks.push(SideTask::Recursive(c, share(nz)));
            } else {
                small_buf.push(c);
                small_nnz += nz;
            }
        }
        let inline_small = small_nnz > 0 && small_nnz < PAR_BUCKET_MIN_NNZ;
        if small_nnz >= PAR_BUCKET_MIN_NNZ {
            let small_threads =
                (((small_nnz as f64 / sum_nnz.max(1) as f64) * avail_threads as f64).ceil()
                    as usize)
                    .clamp(1, avail_threads);
            let max_b = (small_threads * 2).min(small_buf.len()).max(1);
            let target = small_nnz.div_ceil(max_b).max(PAR_BUCKET_MIN_NNZ);
            for (lo, hi) in pack_sibling_buckets(&small_buf, &self.etree.subtree_nnz, target) {
                side_tasks.push(SideTask::Bucket(lo, hi));
            }
        }

        if TRANSPOSE {
            rayon::join(
                || self.sweep_subtree::<true>(spine_c as usize, limit_end, spine_threads, tls),
                || {
                    side_tasks.par_iter().for_each(|&task| match task {
                        SideTask::Recursive(c, thr) => {
                            self.sweep_root::<true>(c as usize, 0, thr);
                        }
                        SideTask::Bucket(lo, hi) => {
                            self.sweep_bucket::<true>(&small_buf[lo..hi]);
                        }
                    });
                },
            );
            if inline_small {
                for &c in small_buf.iter().rev() {
                    self.sweep_subtree::<true>(c as usize, limit_end, 1, tls);
                }
            }
        } else {
            if inline_small {
                for &c in &small_buf {
                    self.sweep_subtree::<false>(c as usize, limit_end, 1, tls);
                }
            }
            let (_, upds): ((), Vec<Vec<(usize, f64)>>) = rayon::join(
                || self.sweep_subtree::<false>(spine_c as usize, limit_end, spine_threads, tls),
                || {
                    side_tasks
                        .par_iter()
                        .map(|&task| match task {
                            SideTask::Recursive(c, thr) => {
                                let c_idx = c as usize;
                                self.sweep_root::<false>(c_idx, self.s.supernode_end()[c_idx], thr)
                            }
                            SideTask::Bucket(lo, hi) => {
                                self.sweep_bucket::<false>(&small_buf[lo..hi])
                            }
                        })
                        .collect()
                },
            );
            for upd in upds {
                for (i, v) in upd {
                    self.scatter(limit_end, tls, i, v);
                }
            }
        }
    }

    fn sweep_subtree<const TRANSPOSE: bool>(
        &self,
        b: usize,
        limit_end: usize,
        avail_threads: usize,
        tls: &mut SolveScratch,
    ) {
        if TRANSPOSE {
            self.solve_node::<true>(b, limit_end, avail_threads, tls);
        }
        let children = self.etree.children(b);
        if children.len() == 1 {
            let c_idx = children[0] as usize;
            let ct = if avail_threads > 1 && self.etree.subtree_nnz[c_idx] >= PAR_SIBLING_MIN_NNZ {
                avail_threads
            } else {
                1
            };
            self.sweep_subtree::<TRANSPOSE>(c_idx, limit_end, ct, tls);
        } else if children.len() > 1 {
            if avail_threads <= 1 || self.etree.subtree_nnz[b] < PAR_SIBLING_MIN_NNZ {
                if TRANSPOSE {
                    for &c in children.iter().rev() {
                        self.sweep_subtree::<true>(c as usize, limit_end, 1, tls);
                    }
                } else {
                    for &c in children {
                        self.sweep_subtree::<false>(c as usize, limit_end, 1, tls);
                    }
                }
            } else {
                self.sweep_siblings::<TRANSPOSE>(children, limit_end, avail_threads, tls);
            }
        }
        if !TRANSPOSE {
            self.solve_node::<false>(b, limit_end, avail_threads, tls);
        }
    }

    fn sweep_bucket<const TRANSPOSE: bool>(&self, bucket: &[u32]) -> Vec<(usize, f64)> {
        let mut tls = self.etree.take_solve_scratch(self.s.nrows());
        if TRANSPOSE {
            for &c in bucket.iter().rev() {
                self.sweep_subtree::<true>(c as usize, 0, 1, &mut tls);
            }
            self.etree.put_solve_scratch(tls);
            Vec::new()
        } else {
            for &c in bucket {
                let c_idx = c as usize;
                self.sweep_subtree::<false>(c_idx, self.s.supernode_end()[c_idx], 1, &mut tls);
            }
            let mut out = Vec::with_capacity(tls.solve_touched.len());
            for i in tls.solve_touched.drain(..) {
                out.push((i, std::mem::take(&mut tls.solve_acc[i])));
                tls.solve_marked[i] = 0;
            }
            self.etree.put_solve_scratch(tls);
            out
        }
    }

    fn sweep_root<const TRANSPOSE: bool>(
        &self,
        b: usize,
        limit_end: usize,
        threads: usize,
    ) -> Vec<(usize, f64)> {
        let mut tls = self.etree.take_solve_scratch(self.s.nrows());
        self.sweep_subtree::<TRANSPOSE>(b, limit_end, threads, &mut tls);
        let mut out = Vec::new();
        if !TRANSPOSE {
            out.reserve(tls.solve_touched.len());
            for i in tls.solve_touched.drain(..) {
                out.push((i, std::mem::take(&mut tls.solve_acc[i])));
                tls.solve_marked[i] = 0;
            }
        }
        self.etree.put_solve_scratch(tls);
        out
    }
}

#[allow(clippy::too_many_arguments)]
fn supernodal_sweep_par(
    s: &supernodal::SymbolicSupernodalCholesky<usize>,
    etree: &SupernodalEtree,
    values: &[f64],
    bk: BkPivotRef<'_>,
    x: &mut [f64],
    ldlt: bool,
    threads: usize,
) {
    let ctx = EtreeSolveCtx {
        s,
        etree,
        values,
        bk,
        x: SendMutFactor {
            ptr: x.as_mut_ptr(),
            len: x.len(),
        },
        ldlt,
    };
    if etree.roots.len() == 1 {
        let r = etree.roots[0] as usize;
        ctx.sweep_root::<false>(r, s.nrows(), threads);
        ctx.sweep_root::<true>(r, 0, threads);
    } else {
        let total: usize = etree.roots.iter().map(|&r| etree.subtree_nnz[r as usize]).sum();
        let heavy_thresh = (total / threads.max(1)).max(PAR_SIBLING_MIN_NNZ);
        let mut heavy_roots: Vec<(usize, usize)> = Vec::new();
        let mut small_roots: Vec<u32> = Vec::new();
        let mut small_nnz = 0usize;
        for &r in &etree.roots {
            let r_idx = r as usize;
            let nz = etree.subtree_nnz[r_idx];
            if nz >= heavy_thresh {
                let t = (((nz as f64 / total.max(1) as f64) * threads as f64).round() as usize)
                    .clamp(1, threads);
                heavy_roots.push((r_idx, t));
            } else {
                small_roots.push(r);
                small_nnz += nz;
            }
        }
        let target = small_nnz.div_ceil((threads * 2).max(1)).max(PAR_BUCKET_MIN_NNZ);
        let small_buckets = pack_sibling_buckets(&small_roots, &etree.subtree_nnz, target);
        rayon::join(
            || {
                heavy_roots.par_iter().for_each(|&(r_idx, t)| {
                    ctx.sweep_root::<false>(r_idx, s.supernode_end()[r_idx], t);
                    ctx.sweep_root::<true>(r_idx, 0, t);
                });
            },
            || {
                small_buckets.par_iter().for_each(|&(lo, hi)| {
                    let mut tls = etree.take_solve_scratch(s.nrows());
                    for &r in &small_roots[lo..hi] {
                        let r_idx = r as usize;
                        ctx.sweep_subtree::<false>(r_idx, s.supernode_end()[r_idx], 1, &mut tls);
                        ctx.sweep_subtree::<true>(r_idx, 0, 1, &mut tls);
                    }
                    etree.put_solve_scratch(tls);
                });
            },
        );
    }
}

struct NumericFactor {
    symbolic: SymbolicCholeskyRaw<usize>,
    etree: Option<SupernodalEtree>,
    factor: Vec<f64>,
    /// Per-column intra-block permutation for supernodal `LDLT` (`len == n`, else empty).
    bk_perm: Vec<u32>,
    /// Off-diagonal `D_{k+1, k}` for 2×2 pivots in supernodal `LDLT` (`len == n`, else empty).
    bk_pivot_2x2: Vec<f64>,
    /// Per-supernode bitmask (`SN_FLAG_HAS_SWAP | SN_FLAG_HAS_2X2`) for supernodal `LDLT`.
    sn_pivot_flags: Vec<u8>,
    scratch: MemBuffer,
    ldlt: bool,
    threads: usize,
}
impl NumericFactor {
    #[cfg(test)]
    #[inline]
    fn bk_ref(&self) -> BkPivotRef<'_> {
        BkPivotRef {
            perm: &self.bk_perm,
            pivot_2x2: &self.bk_pivot_2x2,
            flags: &self.sn_pivot_flags,
        }
    }

    fn factorize(
        &mut self,
        input: SparseColMatRef<'_, usize, f64>,
        perm: &[usize],
        primal: usize,
        cancel: Cancel<'_>,
    ) -> Result<usize, &'static str> {
        use SymbolicCholeskyRaw::*;
        let stack = MemStack::new(&mut self.scratch);
        let reg_pivots = match (&self.symbolic, &self.etree) {
            (Simplicial(s), _) => factor_simplicial(
                s,
                input,
                &mut self.factor,
                perm,
                primal,
                self.ldlt,
                cancel,
                stack,
            )?,
            (Supernodal(s), Some(etree)) => factor_supernodal_etree(
                s,
                etree,
                input,
                &mut self.factor,
                &mut self.bk_perm,
                &mut self.bk_pivot_2x2,
                &mut self.sn_pivot_flags,
                perm,
                primal,
                self.ldlt,
                self.threads,
                cancel,
            )?,
            (Supernodal(_), None) => unreachable!("supernodal factors always build etree"),
        };
        let nonfinite = if self.threads > 1 && self.factor.len() >= 262_144 {
            self.factor.par_chunks(65_536).any(|c| c.iter().any(|v| !v.is_finite()))
        } else {
            self.factor.iter().any(|v| !v.is_finite())
        };
        if nonfinite {
            return Err("nonfinite sparse factor");
        }
        Ok(reg_pivots)
    }

    fn solve(&mut self, rhs: &mut [f64], n: usize, cols: usize) {
        use SymbolicCholeskyRaw::*;
        if (self.ldlt || (1..=4).contains(&cols))
            && let Supernodal(s) = &self.symbolic
        {
            let bk = BkPivotRef {
                perm: &self.bk_perm,
                pivot_2x2: &self.bk_pivot_2x2,
                flags: &self.sn_pivot_flags,
            };
            if self.threads > 1
                && s.len_val() >= 250_000
                && let Some(etree) = &self.etree
                && etree.has_parallel_solve
            {
                for col in rhs.chunks_exact_mut(n).take(cols) {
                    supernodal_sweep_par(s, etree, &self.factor, bk, col, self.ldlt, self.threads);
                }
                return;
            }
            for col in rhs.chunks_exact_mut(n).take(cols) {
                let stack = MemStack::new(&mut self.scratch);
                supernodal_sweep::<false>(s, &self.factor, bk, col, self.ldlt, self.threads, stack);
                let stack = MemStack::new(&mut self.scratch);
                supernodal_sweep::<true>(s, &self.factor, bk, col, self.ldlt, self.threads, stack);
            }
            return;
        }
        let stack = MemStack::new(&mut self.scratch);
        let par = faer_par(self.threads);
        let rhs = faer::MatMut::from_column_major_slice_mut(rhs, n, cols);
        match (&self.symbolic, self.ldlt) {
            (Simplicial(s), false) => simplicial::SimplicialLltRef::new(s, &self.factor)
                .solve_in_place_with_conj(Conj::No, rhs, par, stack),
            (Simplicial(s), true) => simplicial::SimplicialLdltRef::new(s, &self.factor)
                .solve_in_place_with_conj(Conj::No, rhs, par, stack),
            (Supernodal(s), false) => supernodal::SupernodalLltRef::new(s, &self.factor)
                .solve_in_place_with_conj(Conj::No, rhs, par, stack),
            (Supernodal(_), true) => unreachable!("supernodal LDLT handled by BK-aware sweep"),
        }
    }
}

struct SparseFactor {
    input: SymbolicSparseColMat<usize>,
    values: Vec<f64>,
    diagonal_slots: Vec<usize>,
    permutation: Vec<usize>,
    numeric: NumericFactor,
    rhs: Vec<f64>,
    nnz_l: usize,
    factor_flops: f64,
    required: usize,
}
/// Symbolic candidates own no numeric factor, solve workspace or Woodbury panel.
enum PlannedCholesky {
    /// Counts suffice to score this factor. Expand the row indices only for a solver.
    Simplicial {
        counts: Vec<usize>,
    },
    Supernodal(supernodal::SymbolicSupernodalCholesky<usize>),
}

/// In row j of L the off-diagonals are the union of the etree paths from
/// the earlier neighbours to j (excluded). Count whole path segments, as in
/// HiPO's row-subtree column counts, without visiting every entry of L.
fn bounded_column_counts(
    upper: &Pattern,
    parents: &[isize],
    base_bytes: usize,
    ctl: &Control<'_>,
) -> Result<(Vec<usize>, usize), KktError> {
    let n = upper.dim;
    let mut fill = n;
    // Every factor entry needs at least an f64 value (8 bytes). Supernodal
    // factors compress row indices per supernode rather than per entry; exact
    // simplicial/supernodal index storage is charged once counts finish.
    budget(sum(base_bytes, bytes(n, 8)), ctl)?;
    let fill_limit = (ctl.max_bytes - base_bytes) / 8;
    // A path crosses at most log2(n) light edges if the largest child
    // subtree continues its parent's chain. Parent indices always increase.
    let (mut size, mut heavy) = (vec![1; n], vec![usize::MAX; n]);
    for (i, &parent) in parents.iter().enumerate() {
        if parent >= 0 {
            let p = parent as usize;
            size[p] += size[i];
            if heavy[p] == usize::MAX || size[i] > size[heavy[p]] {
                heavy[p] = i;
            }
        }
    }
    let (mut head, mut depth) = (size, vec![0; n]);
    for i in (0..n).rev() {
        head[i] = i;
        if parents[i] >= 0 {
            let p = parents[i] as usize;
            depth[i] = depth[p] + 1;
            if heavy[p] == i {
                head[i] = head[p];
            }
        }
    }
    let (mut seen, mut deepest, mut delta) = (vec![usize::MAX; n], heavy, vec![0isize; n]);
    for j in 0..n {
        if (j & 255) == 0 {
            check_stop(ctl)?;
        }
        for &start in &upper.row[upper.ptr[j]..upper.ptr[j + 1]] {
            let mut i = start;
            while i < j {
                let h = head[i];
                let joined = seen[h] == j;
                let stop = if joined {
                    // All paths in this row share the upper end of this chain.
                    // An earlier path already counted everything above it.
                    if depth[i] <= depth[deepest[h]] {
                        break;
                    }
                    deepest[h]
                } else if h == head[j] {
                    j
                } else {
                    parents[h] as usize
                };
                fill = sum(fill, depth[i] - depth[stop]);
                if fill > fill_limit {
                    return Err(KktError::MemoryBudget {
                        required_bytes: sum(base_bytes, bytes(fill, 8)),
                        limit_bytes: ctl.max_bytes,
                    });
                }
                delta[i] += 1;
                delta[stop] -= 1;
                (seen[h], deepest[h]) = (j, i);
                if joined {
                    break;
                }
                i = stop;
            }
        }
    }
    // Each segment contributed +1 at its bottom and -1 just above its top.
    let mut counts = head;
    for (i, &parent) in parents.iter().enumerate() {
        counts[i] = 1 + delta[i] as usize;
        if parent >= 0 {
            delta[parent as usize] += delta[i];
        }
    }
    Ok((counts, fill))
}

struct SparsePlan {
    input: Pattern,
    dest: Vec<usize>,
    diagonal_slots: Vec<usize>,
    permutation: Vec<usize>,
    symbolic: PlannedCholesky,
    numeric_req: StackReq,
    len: usize,
    ldlt: bool,
    fill: usize,
    factor_flops: f64,
    required: usize,
    work: f64,
    threads: usize,
}

/// Memory requirement for `amd_order_interruptible` when `n` and symmetric
/// adjacency fit in `i32`.
fn amd_interruptible_fits(n: usize, nz: usize) -> bool {
    let sym = bytes(nz.saturating_sub(n), 2);
    let iwlen = sum(sum(sym, sym / 5), n.saturating_add(16));
    n < (i32::MAX as usize / 2) && iwlen < (i32::MAX as usize / 2)
}

fn amd_interruptible_scratch(n: usize, nz: usize) -> StackReq {
    let sym = bytes(nz.saturating_sub(n), 2);
    let iwlen = sum(sum(sym, sym / 5), n.saturating_add(16));
    StackReq::new::<i32>(n).array(10).and(StackReq::new::<i32>(iwlen))
}

#[inline]
fn amd_flip(i: i32) -> i32 {
    -i - 2
}

/// Interruptible Approximate Minimum Degree ordering (Amestoy-Davis-Duff) for a
/// sorted lower-triangular CSC `Pattern` with explicit diagonals.
///
/// Mirrors SuiteSparse AMD (mass elimination, approximate external degree,
/// aggressive element absorption, supervariable hashing, and iterative assembly-tree
/// postordering) while checking `ctl.is_stopped()` periodically so concurrent
/// Auto-Parallel cancellation exits within milliseconds even on 200k-node graphs.
fn amd_order_interruptible(
    pattern: &Pattern,
    ordering: amd::Control,
    scratch: &mut MemStack,
    ctl: &Control<'_>,
) -> Result<(Vec<usize>, Vec<usize>), KktError> {
    const EMPTY: i32 = -1;
    let n = pattern.dim;
    if n == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    check_stop(ctl)?;
    let nz = pattern.row.len();
    let sym = nz.saturating_sub(n).saturating_mul(2);
    let iwlen = sym + sym / 5 + n + 16;

    let (mut pe, scratch) = scratch.make_with(n, |_| 0i32);
    let (mut len, scratch) = scratch.make_with(n, |_| 0i32);
    let (mut nv, scratch) = scratch.make_with(n, |_| 1i32);
    let (mut elen, scratch) = scratch.make_with(n, |_| 0i32);
    let (mut degree, scratch) = scratch.make_with(n, |_| 0i32);
    let (mut w, scratch) = scratch.make_with(n, |_| 1i32);
    let (mut head, scratch) = scratch.make_with(n, |_| EMPTY);
    let (mut next, scratch) = scratch.make_with(n, |_| EMPTY);
    let (mut last, scratch) = scratch.make_with(n, |_| EMPTY);
    let (mut hhead, scratch) = scratch.make_with(n, |_| EMPTY);
    let (mut iw, _) = scratch.make_with(iwlen, |_| 0i32);

    // 1. Build symmetric off-diagonal adjacency directly from lower-triangle CSC.
    for j in 0..n {
        if (j & 4095) == 0 {
            check_stop(ctl)?;
        }
        let start = pattern.ptr[j] + 1;
        let end = pattern.ptr[j + 1];
        len[j] += (end - start) as i32;
        for &r in &pattern.row[start..end] {
            len[r] += 1;
        }
    }
    let mut pfree: usize = 0;
    for i in 0..n {
        pe[i] = pfree as i32;
        w[i] = pfree as i32; // cursor
        pfree += len[i] as usize;
    }
    for j in 0..n {
        if (j & 4095) == 0 {
            check_stop(ctl)?;
        }
        let ji = j as i32;
        for &r in &pattern.row[pattern.ptr[j] + 1..pattern.ptr[j + 1]] {
            let ri = r as i32;
            let pj = w[j] as usize;
            iw[pj] = ri;
            w[j] += 1;
            let pr = w[r] as usize;
            iw[pr] = ji;
            w[r] += 1;
        }
    }

    // 2. Initialize degree buckets, empty nodes, and dense nodes.
    let dense: usize = if ordering.dense < 0.0 {
        n.saturating_sub(2)
    } else {
        ((ordering.dense * (n as f64).sqrt()).floor() as usize).max(16).min(n)
    };
    let aggressive = ordering.aggressive;
    let mut nel: usize = 0;
    let mut ndense: usize = 0;
    let mut mindeg: usize = 0;
    let mut wflg: i32 = 2;
    let wbig: i32 = i32::MAX - n as i32;
    for i in 0..n {
        w[i] = 1;
        let d = len[i] as usize;
        degree[i] = d as i32;
        if d == 0 {
            // Empty node: eliminate immediately (root with 0 children).
            elen[i] = amd_flip(1);
            nel += 1;
            pe[i] = EMPTY;
            w[i] = 0;
        } else if d > dense {
            // Dense node: defer to the end of the ordering.
            ndense += 1;
            nv[i] = 0;
            elen[i] = EMPTY;
            nel += 1;
            pe[i] = EMPTY;
        } else {
            let inext = head[d];
            if inext != EMPTY {
                last[inext as usize] = i as i32;
            }
            next[i] = inext;
            head[d] = i as i32;
        }
    }

    // Helper closure-style macros for flag clear and garbage collection.
    let clear_flag = |wflg: i32, w: &mut [i32]| -> i32 {
        if wflg < 2 || wflg >= wbig {
            for x in w.iter_mut() {
                if *x != 0 {
                    *x = 1;
                }
            }
            2
        } else {
            wflg
        }
    };

    let mut step = 0usize;
    let mut lemax: usize = 0;
    // 3. Main approximate minimum degree elimination loop.
    while nel < n {
        if (step & 255) == 0 {
            check_stop(ctl)?;
        }
        step += 1;
        while mindeg < n && head[mindeg] == EMPTY {
            mindeg += 1;
        }
        let me = head[mindeg] as usize;
        let me_i = me as i32;
        let inext = next[me];
        if inext != EMPTY {
            last[inext as usize] = EMPTY;
        }
        head[mindeg] = inext;

        let elenme = elen[me] as usize;
        let nvk = nv[me] as usize;
        nel += nvk;
        nv[me] = -(nvk as i32);

        let mut dk: usize = 0;
        let mut pme1: usize;
        let mut pme2: usize;

        if elenme == 0 {
            // Pivot has no adjacent elements: convert its variable adjacency directly.
            pme1 = pe[me] as usize;
            pme2 = pme1;
            let p1 = pme1;
            let p2 = p1 + len[me] as usize;
            for p in p1..p2 {
                let i = iw[p] as usize;
                let nvi = nv[i];
                if nvi > 0 {
                    dk += nvi as usize;
                    nv[i] = -nvi;
                    iw[pme2] = i as i32;
                    pme2 += 1;
                    // Remove `i` from its degree bucket.
                    let ilast = last[i];
                    let inext = next[i];
                    if inext != EMPTY {
                        last[inext as usize] = ilast;
                    }
                    if ilast != EMPTY {
                        next[ilast as usize] = inext;
                    } else {
                        head[degree[i] as usize] = inext;
                    }
                }
            }
        } else {
            // Merge variables from `me` and all its adjacent elements.
            let p_start = pe[me] as usize;
            let ln = len[me] as usize;
            let mut p = p_start;
            let pme = pfree;
            pme1 = pme;
            let slenme = ln - elenme;

            for knt1 in 1..=(elenme + 1) {
                let (e, mut pj, ln_e) = if knt1 > elenme {
                    (me, p, slenme)
                } else {
                    let e = iw[p] as usize;
                    p += 1;
                    (e, pe[e] as usize, len[e] as usize)
                };
                for knt2 in 1..=ln_e {
                    let i = iw[pj] as usize;
                    pj += 1;
                    let nvi = nv[i];
                    if nvi > 0 {
                        // Compress `iw` if free space is exhausted.
                        if pfree >= iwlen {
                            check_stop(ctl)?;
                            if e != me {
                                pe[me] = p as i32;
                                len[me] = (ln - knt1) as i32;
                                if len[me] == 0 {
                                    pe[me] = EMPTY;
                                }
                            }
                            pe[e] = pj as i32;
                            len[e] = (ln_e - knt2) as i32;
                            if len[e] == 0 {
                                pe[e] = EMPTY;
                            }
                            // Garbage collect active lists in `iw[0..pme1]`.
                            for j in 0..n {
                                let pj_j = pe[j];
                                if pj_j >= 0 {
                                    let pju = pj_j as usize;
                                    pe[j] = iw[pju];
                                    iw[pju] = amd_flip(j as i32);
                                }
                            }
                            let mut psrc: usize = 0;
                            let mut pdst: usize = 0;
                            let pend = pme1;
                            while psrc < pend {
                                let j_enc = iw[psrc];
                                psrc += 1;
                                if j_enc < 0 {
                                    let j = amd_flip(j_enc) as usize;
                                    iw[pdst] = pe[j];
                                    pe[j] = pdst as i32;
                                    pdst += 1;
                                    let copy_len = (len[j] as usize).saturating_sub(1);
                                    for _ in 0..copy_len {
                                        iw[pdst] = iw[psrc];
                                        pdst += 1;
                                        psrc += 1;
                                    }
                                }
                            }
                            let p1_new = pdst;
                            for ps in pme1..pfree {
                                iw[pdst] = iw[ps];
                                pdst += 1;
                            }
                            pme1 = p1_new;
                            pfree = pdst;
                            pj = if pe[e] >= 0 { pe[e] as usize } else { 0 };
                            p = if pe[me] >= 0 { pe[me] as usize } else { 0 };
                        }
                        iw[pfree] = i as i32;
                        pfree += 1;
                        dk += nvi as usize;
                        nv[i] = -nvi;
                        // Remove `i` from its degree bucket.
                        let ilast = last[i];
                        let inext = next[i];
                        if inext != EMPTY {
                            last[inext as usize] = ilast;
                        }
                        if ilast != EMPTY {
                            next[ilast as usize] = inext;
                        } else {
                            head[degree[i] as usize] = inext;
                        }
                    }
                }
                if e != me {
                    pe[e] = amd_flip(me_i);
                    w[e] = 0;
                }
            }
            pme2 = pfree;
            pe[me] = pme1 as i32;
        }

        let lme = pme2 - pme1;
        len[me] = lme as i32;
        if lme == 0 {
            pe[me] = EMPTY;
            w[me] = 0;
        }
        if elenme != 0 {
            pfree = pme2;
        }
        degree[me] = dk as i32;
        lemax = lemax.max(dk);

        // 3b. Compute external degree `w[e]` for each element `e` adjacent to `Le`.
        wflg = clear_flag(wflg + lemax as i32, &mut w);
        for pme in pme1..pme2 {
            let i = iw[pme] as usize;
            let eln = elen[i] as usize;
            if eln > 0 {
                let nvi = -nv[i];
                let wnvi = wflg - nvi;
                let p1 = pe[i] as usize;
                let p2 = p1 + eln;
                for p in p1..p2 {
                    let e = iw[p] as usize;
                    let mut we = w[e];
                    if we >= wflg {
                        we -= nvi;
                    } else if we != 0 {
                        we = degree[e] + wnvi;
                    }
                    w[e] = we;
                }
            }
        }

        // 3c. Update approximate degree of each variable `i` in `Le`, absorb dead
        // elements, and hash `i` for supervariable detection.
        for pme in pme1..pme2 {
            let i = iw[pme] as usize;
            let p1 = pe[i] as usize;
            let p2 = p1 + elen[i] as usize;
            let mut pn = p1;
            let mut hash: usize = 0;
            let mut d: usize = 0;
            // Scan elements adjacent to `i`.
            for p in p1..p2 {
                let e = iw[p] as usize;
                let d_ext = w[e] - wflg;
                if d_ext > 0 {
                    d += d_ext as usize;
                    iw[pn] = e as i32;
                    pn += 1;
                    hash = hash.wrapping_add(e);
                } else if aggressive && d_ext == 0 {
                    pe[e] = amd_flip(me_i);
                    w[e] = 0;
                } else if w[e] != 0 {
                    iw[pn] = e as i32;
                    pn += 1;
                    hash = hash.wrapping_add(e);
                }
            }
            elen[i] = (pn - p1 + 1) as i32;
            let p3 = pn;
            let p4 = p1 + len[i] as usize;
            // Scan supervariables adjacent to `i`.
            for p in p2..p4 {
                let j = iw[p] as usize;
                let nvj = nv[j];
                if nvj > 0 {
                    d += nvj as usize;
                    iw[pn] = j as i32;
                    pn += 1;
                    hash = hash.wrapping_add(j);
                }
            }
            if elen[i] == 1 && p3 == pn {
                // Mass elimination: `i` is indistinguishable from `me`.
                pe[i] = amd_flip(me_i);
                let nvi = (-nv[i]) as usize;
                dk -= nvi;
                nvk_inc(&mut nv[me], nvi as i32);
                nel += nvi;
                nv[i] = 0;
                elen[i] = EMPTY;
            } else {
                degree[i] = degree[i].min(d as i32);
                // Place `me` at the front of `i`'s element list.
                iw[pn] = iw[p3];
                iw[p3] = iw[p1];
                iw[p1] = me_i;
                len[i] = (pn - p1 + 1) as i32;
                let h = hash % n;
                next[i] = hhead[h];
                hhead[h] = i as i32;
                last[i] = h as i32;
            }
        }
        degree[me] = dk as i32;
        lemax = lemax.max(dk);
        wflg = clear_flag(wflg + lemax as i32, &mut w);

        // 3d. Supervariable detection via hash buckets.
        for pme in pme1..pme2 {
            let i = iw[pme] as usize;
            if nv[i] >= 0 {
                continue;
            }
            let h = last[i] as usize;
            let mut bucket_head = hhead[h];
            if bucket_head == EMPTY {
                continue;
            }
            hhead[h] = EMPTY;
            while bucket_head != EMPTY {
                let i0 = bucket_head as usize;
                let ln_i = len[i0] as usize;
                let eln_i = elen[i0] as usize;
                let p1 = pe[i0] as usize;
                for p in (p1 + 1)..(p1 + ln_i) {
                    w[iw[p] as usize] = wflg;
                }
                let mut jlast = i0;
                let mut j_cur = next[i0];
                while j_cur != EMPTY {
                    let j = j_cur as usize;
                    let mut ok = len[j] as usize == ln_i && elen[j] as usize == eln_i;
                    if ok {
                        let pj1 = pe[j] as usize;
                        for p in (pj1 + 1)..(pj1 + ln_i) {
                            if w[iw[p] as usize] != wflg {
                                ok = false;
                                break;
                            }
                        }
                    }
                    if ok {
                        // `j` is indistinguishable from `i0`: absorb `j` into `i0`.
                        pe[j] = amd_flip(i0 as i32);
                        nv[i0] += nv[j];
                        nv[j] = 0;
                        elen[j] = EMPTY;
                        j_cur = next[j];
                        next[jlast] = j_cur;
                    } else {
                        jlast = j;
                        j_cur = next[j];
                    }
                }
                wflg = clear_flag(wflg + 1, &mut w);
                bucket_head = next[i0];
            }
        }

        // 3e. Finalize `Le`: remove absorbed variables and re-insert survivors into degree buckets.
        let mut p_out = pme1;
        let nleft = n - nel;
        for pme in pme1..pme2 {
            let i = iw[pme] as usize;
            let nvi = -nv[i];
            if nvi <= 0 {
                continue;
            }
            nv[i] = nvi;
            let d = (degree[i] as usize + dk)
                .saturating_sub(nvi as usize)
                .min(nleft.saturating_sub(nvi as usize))
                .min(n - 1);
            let inext = head[d];
            if inext != EMPTY {
                last[inext as usize] = i as i32;
            }
            next[i] = inext;
            last[i] = EMPTY;
            head[d] = i as i32;
            mindeg = mindeg.min(d);
            degree[i] = d as i32;
            iw[p_out] = i as i32;
            p_out += 1;
        }
        len[me] = (p_out - pme1) as i32;
        if len[me] == 0 {
            pe[me] = EMPTY;
            w[me] = 0;
        }
        if elenme != 0 {
            pfree = p_out;
        }
        // Mark `me` as an eliminated element (negative `elen`).
        elen[me] = amd_flip(nel as i32);
    }

    // 4. Construct assembly tree and postorder it iteratively.
    check_stop(ctl)?;
    for i in 0..n {
        let p = pe[i];
        pe[i] = if p < EMPTY { amd_flip(p) } else { EMPTY };
        if nv[i] < 0 {
            nv[i] = -nv[i];
        }
    }
    // Compress parent pointers of non-principal variables.
    for i in 0..n {
        if nv[i] == 0 {
            let mut j = pe[i];
            if j == EMPTY {
                continue;
            }
            while nv[j as usize] == 0 {
                j = pe[j as usize];
            }
            let root = j;
            let mut k = i as i32;
            while nv[k as usize] == 0 {
                let nxt = pe[k as usize];
                pe[k as usize] = root;
                k = nxt;
            }
        }
    }

    // Reuse `head` as `child`, `next` as `sibling`, `last` as `order`, `w` as DFS stack,
    // `hhead` as `fsize` (subtree / supervariable size), `degree` as `fchild_stack`.
    head.fill(EMPTY);
    next.fill(EMPTY);
    last.fill(EMPTY);
    // Attach principal supervariables (with `nv[i] > 0` or empty roots with `nv[i]==1`) to parents.
    // Note: in SuiteSparse AMD, empty nodes kept `nv[i] = 1` and `pe[i] = EMPTY`.
    // Dense nodes have `nv[i] = 0`, `pe[i] = EMPTY`, `elen[i] = amd_flip(EMPTY) = -(-1)-2 = -1 = EMPTY`.
    for i in (0..n).rev() {
        if nv[i] > 0 {
            let p = pe[i];
            if p != EMPTY {
                next[i] = head[p as usize];
                head[p as usize] = i as i32;
            }
        }
    }
    // Iterative postorder DFS over all principal roots (`nv[i] > 0 && pe[i] == EMPTY`).
    let mut k_ord: i32 = 0;
    for root in 0..n {
        if (root & 4095) == 0 {
            check_stop(ctl)?;
        }
        if nv[root] > 0 && pe[root] == EMPTY {
            let mut top: usize = 0;
            w[0] = root as i32;
            degree[0] = head[root];
            loop {
                let u = w[top] as usize;
                let c = degree[top];
                if c != EMPTY {
                    degree[top] = next[c as usize];
                    top += 1;
                    w[top] = c;
                    degree[top] = head[c as usize];
                } else {
                    last[u] = k_ord;
                    k_ord += 1;
                    if top == 0 {
                        break;
                    }
                    top -= 1;
                }
            }
        }
    }

    // Convert supervariable postorder ranks into full vertex permutation.
    let mut perm = vec![0usize; n];
    let mut inv = vec![0usize; n];
    // Re-use `hhead` as next output slot per principal supervariable.
    // First compute `fsize` per principal supervariable (total vertices in supervariable).
    // Note: `nv[i]` already equals the exact supervariable size (principal + merged)!
    // Place principal supervariables in postorder order using `w` as inverse map of `last`.
    let n_principal = k_ord as usize;
    for i in 0..n {
        if nv[i] > 0 {
            w[last[i] as usize] = i as i32;
        }
    }
    let mut pos = 0usize;
    for rank in 0..n_principal {
        let p = w[rank] as usize;
        hhead[p] = pos as i32;
        pos += nv[p] as usize;
    }
    // Place non-principal variables immediately inside their principal supervariable's slot range,
    // and place dense variables at the very end (`pos..n`).
    let mut dense_pos = n - ndense;
    for i in 0..n {
        if nv[i] > 0 {
            let slot = hhead[i] as usize;
            hhead[i] += 1;
            inv[i] = slot;
            perm[slot] = i;
        } else if pe[i] != EMPTY {
            let p = pe[i] as usize;
            let slot = hhead[p] as usize;
            hhead[p] += 1;
            inv[i] = slot;
            perm[slot] = i;
        } else {
            // Dense node deferred to the end.
            let slot = dense_pos;
            dense_pos += 1;
            inv[i] = slot;
            perm[slot] = i;
        }
    }
    debug_assert_eq!(dense_pos, n);
    Ok((perm, inv))
}

#[inline]
fn nvk_inc(slot: &mut i32, delta: i32) {
    *slot -= delta;
}

/// Weighted undirected CSR graph used by deterministic Multilevel Nested Dissection.
struct NdGraph {
    /// Number of vertices in this graph level.
    nv: usize,
    /// Per-vertex weights (initially 1 at the finest level).
    vwgt: Vec<u32>,
    /// CSR row offsets of length `nv + 1`.
    xadj: Vec<usize>,
    /// Neighbor vertex indices of length `xadj[nv]`.
    adjncy: Vec<u32>,
    /// Symmetric edge weights parallel to `adjncy`.
    adjwgt: Vec<u32>,
}

/// Minimum subgraph size below which MLND switches directly to AMD.
const ND_LEAF_SIZE: usize = 128;
/// Coarse-graph target size at which HEM coarsening stops.
const ND_COARSE_TARGET: usize = 128;

impl NdGraph {
    /// Coarsen via deterministic Heavy-Edge Matching (HEM) in ascending degree order.
    /// Returns `None` when coarsening achieves less than 10% vertex reduction.
    fn coarsen_hem(&self, ctl: &Control<'_>) -> Result<Option<(Self, Vec<u32>)>, KktError> {
        let n = self.nv;
        if n <= ND_COARSE_TARGET {
            return Ok(None);
        }
        check_stop(ctl)?;
        let total_w: u64 = self.vwgt.iter().map(|&w| w as u64).sum();
        let max_vwgt = ((total_w / 32).max(2)).min(u32::MAX as u64) as u32;

        // Visit vertices in ascending degree order (O(n) counting sort with
        // deterministic ascending-index tie-break) so low-degree vertices pair
        // first instead of remaining isolated.
        let mut max_deg = 0usize;
        for u in 0..n {
            max_deg = max_deg.max(self.xadj[u + 1] - self.xadj[u]);
        }
        let mut deg_cnt = vec![0usize; max_deg + 1];
        for u in 0..n {
            deg_cnt[self.xadj[u + 1] - self.xadj[u]] += 1;
        }
        let mut deg_off = vec![0usize; max_deg + 1];
        let mut acc = 0usize;
        for d in 0..=max_deg {
            deg_off[d] = acc;
            acc += deg_cnt[d];
        }
        let mut order = vec![0u32; n];
        for u in 0..n {
            let d = self.xadj[u + 1] - self.xadj[u];
            order[deg_off[d]] = u as u32;
            deg_off[d] += 1;
        }

        let mut cmap = vec![u32::MAX; n];
        let mut c_vwgt = Vec::with_capacity(n / 2 + 1);
        let mut match_pair: Vec<(u32, u32)> = Vec::with_capacity(n / 2 + 1);
        let mut cnv = 0u32;

        for (step, &u) in order.iter().enumerate() {
            if (step & 4095) == 0 {
                check_stop(ctl)?;
            }
            let ui = u as usize;
            if cmap[ui] != u32::MAX {
                continue;
            }
            let wu = self.vwgt[ui];
            let mut best_v = u32::MAX;
            let mut best_ew = 0u32;
            let mut best_vw = u32::MAX;
            for p in self.xadj[ui]..self.xadj[ui + 1] {
                let v = self.adjncy[p];
                let vi = v as usize;
                if cmap[vi] != u32::MAX || v == u {
                    continue;
                }
                let wv = self.vwgt[vi];
                if wu.saturating_add(wv) > max_vwgt {
                    continue;
                }
                let ew = self.adjwgt[p];
                if ew > best_ew
                    || (ew == best_ew && (wv < best_vw || (wv == best_vw && v < best_v)))
                {
                    best_ew = ew;
                    best_vw = wv;
                    best_v = v;
                }
            }
            cmap[ui] = cnv;
            if best_v != u32::MAX {
                let vi = best_v as usize;
                cmap[vi] = cnv;
                c_vwgt.push(wu.saturating_add(self.vwgt[vi]));
                match_pair.push((u, best_v));
            } else {
                c_vwgt.push(wu);
                match_pair.push((u, u32::MAX));
            }
            cnv += 1;
        }

        let cnv_u = cnv as usize;
        if cnv_u * 10 > n * 9 {
            return Ok(None);
        }

        // Build coarse CSR graph, merging parallel edges deterministically.
        let mut c_xadj = Vec::with_capacity(cnv_u + 1);
        let mut c_adjncy = Vec::with_capacity(self.adjncy.len());
        let mut c_adjwgt = Vec::with_capacity(self.adjncy.len());
        let mut mark = vec![u32::MAX; cnv_u];
        let mut pos = vec![0usize; cnv_u];
        c_xadj.push(0);

        for (cu, &(u, v)) in match_pair.iter().enumerate() {
            if (cu & 4095) == 0 {
                check_stop(ctl)?;
            }
            let cu_u32 = cu as u32;
            mark[cu] = cu_u32;
            let start = c_adjncy.len();
            let mut add_nbrs = |orig: u32| {
                let oi = orig as usize;
                for p in self.xadj[oi]..self.xadj[oi + 1] {
                    let cv = cmap[self.adjncy[p] as usize];
                    let cvi = cv as usize;
                    let ew = self.adjwgt[p];
                    if mark[cvi] != cu_u32 {
                        mark[cvi] = cu_u32;
                        pos[cvi] = c_adjncy.len();
                        c_adjncy.push(cv);
                        c_adjwgt.push(ew);
                    } else if cv != cu_u32 {
                        let slot = pos[cvi];
                        c_adjwgt[slot] = c_adjwgt[slot].saturating_add(ew);
                    }
                }
            };
            add_nbrs(u);
            if v != u32::MAX {
                add_nbrs(v);
            }
            // Keep coarse adjacency sorted by neighbor id for strict determinism.
            let end = c_adjncy.len();
            if end - start > 1 {
                let mut pairs: Vec<(u32, u32)> =
                    (start..end).map(|idx| (c_adjncy[idx], c_adjwgt[idx])).collect();
                pairs.sort_unstable_by_key(|&(nb, _)| nb);
                for (k, (nb, w)) in pairs.into_iter().enumerate() {
                    c_adjncy[start + k] = nb;
                    c_adjwgt[start + k] = w;
                }
            }
            c_xadj.push(end);
        }

        Ok(Some((
            Self {
                nv: cnv_u,
                vwgt: c_vwgt,
                xadj: c_xadj,
                adjncy: c_adjncy,
                adjwgt: c_adjwgt,
            },
            cmap,
        )))
    }

    /// Find a pseudo-peripheral vertex via 2 BFS passes starting from `seed`.
    fn pseudo_peripheral(&self, mut seed: usize) -> usize {
        let mut dist = vec![u32::MAX; self.nv];
        let mut queue = std::collections::VecDeque::with_capacity(self.nv);
        for _ in 0..2 {
            dist.fill(u32::MAX);
            queue.clear();
            dist[seed] = 0;
            queue.push_back(seed as u32);
            let mut far = seed;
            let mut max_d = 0u32;
            while let Some(u) = queue.pop_front() {
                let ui = u as usize;
                let du = dist[ui];
                if du > max_d
                    || (du == max_d
                        && self.xadj[ui + 1] - self.xadj[ui] < self.xadj[far + 1] - self.xadj[far])
                {
                    max_d = du;
                    far = ui;
                }
                for &v in &self.adjncy[self.xadj[ui]..self.xadj[ui + 1]] {
                    let vi = v as usize;
                    if dist[vi] == u32::MAX {
                        dist[vi] = du + 1;
                        queue.push_back(v);
                    }
                }
            }
            seed = far;
        }
        seed
    }

    /// Compute a 2-way vertex separator (`part[u] in {0, 1, 2}` where `2` is the
    /// separator) on a coarse graph via multi-start Greedy Graph Growing + FM.
    fn bisect_coarse_vertex_sep(&self) -> Vec<u8> {
        let n = self.nv;
        let total_w: u64 = self.vwgt.iter().map(|&w| w as u64).sum();
        let half_w = total_w / 2;

        // Deterministic seed set: 2 pseudo-peripheral endpoints + up to 6 spread seeds.
        let p0 = self.pseudo_peripheral(0);
        let p1 = self.pseudo_peripheral(p0);
        let mut seeds = Vec::with_capacity(8);
        seeds.push(p0);
        if p1 != p0 {
            seeds.push(p1);
        }
        let step = (n / 6).max(1);
        let mut idx = 0usize;
        while seeds.len() < 8 && idx < n {
            if !seeds.contains(&idx) {
                seeds.push(idx);
            }
            idx += step;
        }

        let mut best_part = vec![0u8; n];
        let mut best_score = u64::MAX;

        for &seed in &seeds {
            let mut part = vec![1u8; n];
            let mut in_heap = vec![false; n];
            let mut gain = vec![0i64; n];
            for u in 0..n {
                let mut deg_w = 0i64;
                for p in self.xadj[u]..self.xadj[u + 1] {
                    deg_w += self.adjwgt[p] as i64;
                }
                gain[u] = -deg_w;
            }
            let mut heap: std::collections::BinaryHeap<(i64, i64, usize)> =
                std::collections::BinaryHeap::new();
            let mut w0 = 0u64;

            let push_nbrs =
                |u: usize,
                 part: &[u8],
                 gain: &mut [i64],
                 in_heap: &mut [bool],
                 heap: &mut std::collections::BinaryHeap<(i64, i64, usize)>| {
                    for p in self.xadj[u]..self.xadj[u + 1] {
                        let v = self.adjncy[p] as usize;
                        if part[v] == 1 {
                            gain[v] += 2 * self.adjwgt[p] as i64;
                            in_heap[v] = true;
                            heap.push((gain[v], -(self.vwgt[v] as i64), n - v));
                        }
                    }
                };

            part[seed] = 0;
            w0 += self.vwgt[seed] as u64;
            push_nbrs(seed, &part, &mut gain, &mut in_heap, &mut heap);

            let mut scan_next = 0usize;
            while w0 < half_w {
                let mut picked = None;
                while let Some((g, _, rev_v)) = heap.pop() {
                    let v = n - rev_v;
                    if part[v] == 1 && gain[v] == g {
                        picked = Some(v);
                        break;
                    }
                }
                let u = match picked {
                    Some(v) => v,
                    None => {
                        while scan_next < n && part[scan_next] != 1 {
                            scan_next += 1;
                        }
                        if scan_next >= n {
                            break;
                        }
                        scan_next
                    }
                };
                part[u] = 0;
                w0 += self.vwgt[u] as u64;
                push_nbrs(u, &part, &mut gain, &mut in_heap, &mut heap);
            }

            // Refine the 2-way edge cut with FM before scoring.
            self.fm_edge_cut_refine(&mut part, 4);
            let mut sep_part = self.edge_cut_to_vertex_sep(&part);
            self.prune_separator(&mut sep_part);
            self.fm_vertex_sep_refine(&mut sep_part, 6);

            let (mut sw0, mut sw1, mut sw2) = (0u64, 0u64, 0u64);
            for (u, &p) in sep_part.iter().enumerate() {
                match p {
                    0 => sw0 += self.vwgt[u] as u64,
                    1 => sw1 += self.vwgt[u] as u64,
                    _ => sw2 += self.vwgt[u] as u64,
                }
            }
            // Reject degenerate one-sided partitions unless nothing else exists.
            let penalty = if sw0 == 0 || sw1 == 0 {
                total_w * 4
            } else if sw0.max(sw1) * 10 > (sw0 + sw1) * 7 {
                sw2 / 2 + 1
            } else {
                0
            };
            let score = sw2.saturating_add(penalty);
            if score < best_score {
                best_score = score;
                best_part = part;
            }
        }
        best_part
    }

    /// 2-way boundary-only Fiduccia-Mattheyses edge-cut refinement (`part in {0, 1}`).
    fn fm_edge_cut_refine(&self, part: &mut [u8], passes: usize) {
        let n = self.nv;
        let total_w: u64 = self.vwgt.iter().map(|&w| w as u64).sum();
        let max_side = ((total_w as f64) * 0.56) as u64;
        let mut locked = vec![false; n];
        let mut gain = vec![0i64; n];
        let mut ed_arr = vec![0i64; n];
        let mut undo: Vec<(usize, u8)> = Vec::new();
        let mut heap: std::collections::BinaryHeap<(i64, usize)> =
            std::collections::BinaryHeap::new();

        for _ in 0..passes {
            let mut w = [0u64; 2];
            let mut cut = 0i64;
            let mut boundary_cnt = 0usize;
            locked.fill(false);
            undo.clear();
            heap.clear();
            for u in 0..n {
                let pu = part[u];
                w[pu as usize] += self.vwgt[u] as u64;
                let (mut ed, mut id) = (0i64, 0i64);
                for p in self.xadj[u]..self.xadj[u + 1] {
                    let v = self.adjncy[p] as usize;
                    let ew = self.adjwgt[p] as i64;
                    if part[v] != pu {
                        ed += ew;
                    } else {
                        id += ew;
                    }
                }
                ed_arr[u] = ed;
                gain[u] = ed - id;
                cut += ed;
                if ed > 0 {
                    boundary_cnt += 1;
                    heap.push((gain[u], n - u));
                }
            }
            cut /= 2;
            if boundary_cnt == 0 {
                break;
            }
            let mut best_cut = cut;
            let mut best_diff = w[0].abs_diff(w[1]);
            let mut best_undo_len = 0usize;
            let mut no_improve = 0usize;
            let max_no_improve = (boundary_cnt / 4).clamp(48, 384);

            while let Some((g, rev_u)) = heap.pop() {
                let u = n - rev_u;
                if locked[u] || gain[u] != g || ed_arr[u] <= 0 {
                    continue;
                }
                let from = part[u] as usize;
                let to = 1 - from;
                let wu = self.vwgt[u] as u64;
                if w[to] + wu > max_side && w[to] >= w[from] {
                    continue;
                }
                if g < 0 && no_improve >= max_no_improve {
                    break;
                }
                locked[u] = true;
                undo.push((u, part[u]));
                part[u] = to as u8;
                w[from] -= wu;
                w[to] += wu;
                cut -= g;
                for p in self.xadj[u]..self.xadj[u + 1] {
                    let v = self.adjncy[p] as usize;
                    let ew = self.adjwgt[p] as i64;
                    if part[v] == to as u8 {
                        ed_arr[v] -= ew;
                        gain[v] -= 2 * ew;
                    } else {
                        ed_arr[v] += ew;
                        gain[v] += 2 * ew;
                    }
                    if !locked[v] && ed_arr[v] > 0 {
                        heap.push((gain[v], n - v));
                    }
                }
                let cur_diff = w[0].abs_diff(w[1]);
                if w[0] > 0
                    && w[1] > 0
                    && (cut < best_cut || (cut == best_cut && cur_diff < best_diff))
                {
                    best_cut = cut;
                    best_diff = cur_diff;
                    best_undo_len = undo.len();
                    no_improve = 0;
                } else {
                    no_improve += 1;
                    if g < 0 && no_improve >= max_no_improve {
                        break;
                    }
                }
            }
            for &(u, old_p) in undo[best_undo_len..].iter().rev() {
                part[u] = old_p;
            }
            if best_undo_len == 0 {
                break;
            }
        }
    }

    /// Convert a 2-way edge partition (`part in {0, 1}`) into an exact minimum
    /// cardinality vertex separator (`{0, 1, 2}`) via Hopcroft-Karp maximum
    /// bipartite matching and Konig's theorem (also comparing pure `B0`/`B1`
    /// when vertex weights are non-uniform).
    fn edge_cut_to_vertex_sep(&self, part: &[u8]) -> Vec<u8> {
        let n = self.nv;
        let mut b0_id = vec![u32::MAX; n];
        let mut b1_id = vec![u32::MAX; n];
        let mut b0 = Vec::new();
        let mut b1 = Vec::new();
        let (mut bw0, mut bw1) = (0u64, 0u64);
        for u in 0..n {
            let pu = part[u];
            let mut crosses = false;
            for &v in &self.adjncy[self.xadj[u]..self.xadj[u + 1]] {
                if part[v as usize] != pu {
                    crosses = true;
                    break;
                }
            }
            if crosses {
                if pu == 0 {
                    b0_id[u] = b0.len() as u32;
                    b0.push(u);
                    bw0 += self.vwgt[u] as u64;
                } else {
                    b1_id[u] = b1.len() as u32;
                    b1.push(u);
                    bw1 += self.vwgt[u] as u64;
                }
            }
        }
        let (n0, n1) = (b0.len(), b1.len());
        if n0 == 0 || n1 == 0 {
            return part.to_vec();
        }
        // Build bipartite cut adjacency from `B0` to `B1`.
        let mut adj_ptr = Vec::with_capacity(n0 + 1);
        let mut adj_b1 = Vec::new();
        adj_ptr.push(0);
        for &u in &b0 {
            for &v in &self.adjncy[self.xadj[u]..self.xadj[u + 1]] {
                let id1 = b1_id[v as usize];
                if id1 != u32::MAX {
                    adj_b1.push(id1);
                }
            }
            adj_ptr.push(adj_b1.len());
        }

        // Hopcroft-Karp maximum bipartite matching.
        let mut pair_u = vec![u32::MAX; n0];
        let mut pair_v = vec![u32::MAX; n1];
        let mut dist = vec![u32::MAX; n0];
        let mut cur_edge = vec![0usize; n0];
        let mut queue = std::collections::VecDeque::with_capacity(n0);

        // Greedy initial matching for fast startup.
        for u in 0..n0 {
            for &v in &adj_b1[adj_ptr[u]..adj_ptr[u + 1]] {
                if pair_v[v as usize] == u32::MAX {
                    pair_u[u] = v;
                    pair_v[v as usize] = u as u32;
                    break;
                }
            }
        }

        // Iterative Hopcroft-Karp phases (no recursion stack overflow).
        let mut dfs_stack: Vec<(usize, u32)> = Vec::new();
        loop {
            queue.clear();
            let mut found_free = false;
            for u in 0..n0 {
                if pair_u[u] == u32::MAX {
                    dist[u] = 0;
                    queue.push_back(u as u32);
                } else {
                    dist[u] = u32::MAX;
                }
            }
            let mut max_layer = u32::MAX;
            while let Some(u) = queue.pop_front() {
                let ui = u as usize;
                let du = dist[ui];
                if du >= max_layer {
                    continue;
                }
                for &v in &adj_b1[adj_ptr[ui]..adj_ptr[ui + 1]] {
                    let pv = pair_v[v as usize];
                    if pv == u32::MAX {
                        found_free = true;
                        max_layer = du + 1;
                    } else if dist[pv as usize] == u32::MAX {
                        dist[pv as usize] = du + 1;
                        queue.push_back(pv);
                    }
                }
            }
            if !found_free {
                break;
            }
            cur_edge.copy_from_slice(&adj_ptr[..n0]);
            let mut augmented = 0usize;
            for start_u in 0..n0 {
                if pair_u[start_u] != u32::MAX {
                    continue;
                }
                dfs_stack.clear();
                dfs_stack.push((start_u, u32::MAX));
                'dfs: while let Some(&(u, _)) = dfs_stack.last() {
                    while cur_edge[u] < adj_ptr[u + 1] {
                        let v = adj_b1[cur_edge[u]];
                        cur_edge[u] += 1;
                        let pv = pair_v[v as usize];
                        if pv == u32::MAX {
                            // Augment along `dfs_stack` + `(u, v)`.
                            let mut cur_v = v;
                            while let Some((pu, next_v)) = dfs_stack.pop() {
                                pair_u[pu] = cur_v;
                                pair_v[cur_v as usize] = pu as u32;
                                cur_v = next_v;
                            }
                            augmented += 1;
                            break 'dfs;
                        } else if dist[pv as usize] == dist[u] + 1 {
                            dfs_stack.push((pv as usize, v));
                            continue 'dfs;
                        }
                    }
                    dist[u] = u32::MAX;
                    dfs_stack.pop();
                }
            }
            if augmented == 0 {
                break;
            }
        }

        // Konig's theorem: alternating reachability from unmatched `B0` vertices.
        let mut vis0 = vec![false; n0];
        let mut vis1 = vec![false; n1];
        queue.clear();
        for u in 0..n0 {
            if pair_u[u] == u32::MAX {
                vis0[u] = true;
                queue.push_back(u as u32);
            }
        }
        while let Some(u) = queue.pop_front() {
            let ui = u as usize;
            for &v in &adj_b1[adj_ptr[ui]..adj_ptr[ui + 1]] {
                let vi = v as usize;
                if !vis1[vi] {
                    vis1[vi] = true;
                    let pv = pair_v[vi];
                    if pv != u32::MAX && !vis0[pv as usize] {
                        vis0[pv as usize] = true;
                        queue.push_back(pv);
                    }
                }
            }
        }

        let mut konig = part.to_vec();
        let mut kw = 0u64;
        for (i, &u) in b0.iter().enumerate() {
            if !vis0[i] {
                konig[u] = 2;
                kw += self.vwgt[u] as u64;
            }
        }
        for (i, &v) in b1.iter().enumerate() {
            if vis1[i] {
                konig[v] = 2;
                kw += self.vwgt[v] as u64;
            }
        }

        if kw <= bw0 && kw <= bw1 {
            konig
        } else if bw0 <= bw1 {
            let mut out = part.to_vec();
            for u in b0 {
                out[u] = 2;
            }
            out
        } else {
            let mut out = part.to_vec();
            for u in b1 {
                out[u] = 2;
            }
            out
        }
    }

    /// Move any separator vertex that touches only one side directly into that side.
    fn prune_separator(&self, part: &mut [u8]) {
        for u in 0..self.nv {
            if part[u] != 2 {
                continue;
            }
            let (mut has0, mut has1) = (false, false);
            for &v in &self.adjncy[self.xadj[u]..self.xadj[u + 1]] {
                match part[v as usize] {
                    0 => has0 = true,
                    1 => has1 = true,
                    _ => {}
                }
                if has0 && has1 {
                    break;
                }
            }
            if !has1 {
                part[u] = 0;
            } else if !has0 {
                part[u] = 1;
            }
        }
    }

    /// Two-sided Fiduccia-Mattheyses vertex-separator refinement (METIS-style).
    /// Preserves the exact invariant that no edge directly connects `part == 0`
    /// and `part == 1`.
    fn fm_vertex_sep_refine(&self, part: &mut [u8], passes: usize) {
        let n = self.nv;
        let mut adj_w0 = vec![0u64; n];
        let mut adj_w1 = vec![0u64; n];
        let mut locked = vec![false; n];
        let mut undo: Vec<(u32, u8)> = Vec::new();
        let mut heap: std::collections::BinaryHeap<(i64, usize, u8)> =
            std::collections::BinaryHeap::new();

        for _ in 0..passes {
            let mut w = [0u64; 3];
            for (u, &p) in part.iter().enumerate() {
                w[p as usize] += self.vwgt[u] as u64;
            }
            if w[2] == 0 {
                break;
            }
            locked.fill(false);
            undo.clear();
            heap.clear();

            let mut sep_count = 0usize;
            for u in 0..n {
                if part[u] == 2 {
                    sep_count += 1;
                    let (mut a0, mut a1) = (0u64, 0u64);
                    for &v in &self.adjncy[self.xadj[u]..self.xadj[u + 1]] {
                        match part[v as usize] {
                            0 => a0 += self.vwgt[v as usize] as u64,
                            1 => a1 += self.vwgt[v as usize] as u64,
                            _ => {}
                        }
                    }
                    adj_w0[u] = a0;
                    adj_w1[u] = a1;
                    let wu = self.vwgt[u] as i64;
                    heap.push((wu - a1 as i64, n - u, 0u8));
                    heap.push((wu - a0 as i64, n - u, 1u8));
                }
            }

            let mut best_w2 = w[2];
            let mut best_diff = w[0].abs_diff(w[1]);
            let mut best_undo_len = 0usize;
            let mut no_improve = 0usize;
            let max_no_improve = (sep_count / 4).clamp(64, 256);

            while let Some((g, rev_u, to)) = heap.pop() {
                let u = n - rev_u;
                if locked[u] || part[u] != 2 {
                    continue;
                }
                let to_i = to as usize;
                let other_i = 1 - to_i;
                let other_w = if other_i == 0 { adj_w0[u] } else { adj_w1[u] };
                let cur_g = self.vwgt[u] as i64 - other_w as i64;
                if cur_g != g {
                    continue;
                }
                let wu = self.vwgt[u] as u64;
                let sides = w[0] + w[1];
                let max_side = ((sides as f64) * 0.62) as u64;
                // Enforce side balance unless moving toward the lighter side.
                if w[to_i] + wu > max_side && w[to_i] >= w[other_i] {
                    continue;
                }
                if cur_g < 0 && no_improve >= max_no_improve {
                    break;
                }

                // Execute move `u: 2 -> to`, pulling any `other`-side neighbors into `2`.
                locked[u] = true;
                undo.push((u as u32, 2));
                part[u] = to;
                w[2] -= wu;
                w[to_i] += wu;

                for &v in &self.adjncy[self.xadj[u]..self.xadj[u + 1]] {
                    let vi = v as usize;
                    let pv = part[vi];
                    if pv == 2 {
                        if to_i == 0 {
                            adj_w0[vi] += wu;
                        } else {
                            adj_w1[vi] += wu;
                        }
                        if !locked[vi] {
                            let wv = self.vwgt[vi] as i64;
                            heap.push((wv - adj_w1[vi] as i64, n - vi, 0u8));
                            heap.push((wv - adj_w0[vi] as i64, n - vi, 1u8));
                        }
                    } else if pv as usize == other_i {
                        let wv = self.vwgt[vi] as u64;
                        undo.push((v, pv));
                        part[vi] = 2;
                        w[other_i] -= wv;
                        w[2] += wv;
                        let (mut a0, mut a1) = (0u64, 0u64);
                        for &z in &self.adjncy[self.xadj[vi]..self.xadj[vi + 1]] {
                            let zi = z as usize;
                            match part[zi] {
                                0 => a0 += self.vwgt[zi] as u64,
                                1 => a1 += self.vwgt[zi] as u64,
                                _ => {
                                    if other_i == 0 {
                                        adj_w0[zi] = adj_w0[zi].saturating_sub(wv);
                                    } else {
                                        adj_w1[zi] = adj_w1[zi].saturating_sub(wv);
                                    }
                                    if !locked[zi] {
                                        let wz = self.vwgt[zi] as i64;
                                        heap.push((wz - adj_w1[zi] as i64, n - zi, 0u8));
                                        heap.push((wz - adj_w0[zi] as i64, n - zi, 1u8));
                                    }
                                }
                            }
                        }
                        adj_w0[vi] = a0;
                        adj_w1[vi] = a1;
                        if !locked[vi] {
                            let wvi = wv as i64;
                            heap.push((wvi - a1 as i64, n - vi, 0u8));
                            heap.push((wvi - a0 as i64, n - vi, 1u8));
                        }
                    }
                }

                let cur_diff = w[0].abs_diff(w[1]);
                let improved = (w[0] > 0 && w[1] > 0)
                    && (w[2] < best_w2 || (w[2] == best_w2 && cur_diff < best_diff));
                if improved {
                    best_w2 = w[2];
                    best_diff = cur_diff;
                    best_undo_len = undo.len();
                    no_improve = 0;
                } else {
                    no_improve += 1;
                    if cur_g < 0 && no_improve >= max_no_improve {
                        break;
                    }
                }
            }

            // Roll back any suffix moves after the best separator state in this pass.
            for &(v, old_p) in undo[best_undo_len..].iter().rev() {
                part[v as usize] = old_p;
            }
            if best_undo_len == 0 {
                break;
            }
        }
    }

    /// Compute a multilevel vertex separator (`part[u] in {0, 1, 2}`).
    fn ml_vertex_separator(&self, ctl: &Control<'_>) -> Result<Vec<u8>, KktError> {
        let mut levels: Vec<(Self, Vec<u32>)> = Vec::new();
        let mut cur_opt: Option<Self> = None;

        for _ in 0..20 {
            check_stop(ctl)?;
            let g_ref = cur_opt.as_ref().unwrap_or(self);
            if g_ref.nv <= ND_COARSE_TARGET {
                break;
            }
            match g_ref.coarsen_hem(ctl)? {
                Some((coarse, cmap)) => {
                    if let Some(prev) = cur_opt.replace(coarse) {
                        levels.push((prev, cmap));
                    } else {
                        // Sentinel level for `self`: push empty placeholder, handle below.
                        levels.push((
                            Self {
                                nv: 0,
                                vwgt: Vec::new(),
                                xadj: Vec::new(),
                                adjncy: Vec::new(),
                                adjwgt: Vec::new(),
                            },
                            cmap,
                        ));
                    }
                }
                None => break,
            }
        }

        let mut part = match cur_opt.as_ref() {
            Some(coarsest) => coarsest.bisect_coarse_vertex_sep(),
            None => self.bisect_coarse_vertex_sep(),
        };

        // Uncoarsen the 2-way edge partition with boundary FM all the way back
        // to the finest level (keeping the cut boundary razor-thin), then
        // extract an exact minimum-cardinality vertex separator via Hopcroft-Karp
        // + Konig's theorem and polish with 2-sided vertex-separator FM.
        while let Some((fine, cmap)) = levels.pop() {
            check_stop(ctl)?;
            let fine_ref = if fine.nv == 0 { self } else { &fine };
            let mut next_part = vec![0u8; fine_ref.nv];
            for (u, &cu) in cmap.iter().enumerate() {
                next_part[u] = part[cu as usize];
            }
            let edge_passes = if fine_ref.nv > 8_192 { 1 } else { 2 };
            fine_ref.fm_edge_cut_refine(&mut next_part, edge_passes);
            part = next_part;
        }
        let mut sep = self.edge_cut_to_vertex_sep(&part);
        self.prune_separator(&mut sep);
        let sep_passes = if self.nv > 8_192 { 2 } else { 4 };
        self.fm_vertex_sep_refine(&mut sep, sep_passes);
        Ok(sep)
    }

    /// Extract the induced unweighted subgraph on `subset`, preserving local
    /// vertex order `0..subset.len()`.
    fn induced_subgraph(&self, subset: &[u32], local_id: &mut [u32]) -> Self {
        let m = subset.len();
        for (i, &u) in subset.iter().enumerate() {
            local_id[u as usize] = i as u32;
        }
        let mut xadj = Vec::with_capacity(m + 1);
        let mut adjncy = Vec::new();
        xadj.push(0);
        for &u in subset {
            let ui = u as usize;
            for &v in &self.adjncy[self.xadj[ui]..self.xadj[ui + 1]] {
                let lv = local_id[v as usize];
                if lv != u32::MAX {
                    adjncy.push(lv);
                }
            }
            xadj.push(adjncy.len());
        }
        for &u in subset {
            local_id[u as usize] = u32::MAX;
        }
        let nnz = adjncy.len();
        Self {
            nv: m,
            vwgt: vec![1u32; m],
            xadj,
            adjncy,
            adjwgt: vec![1u32; nnz],
        }
    }

    /// Order a subgraph via interruptible AMD on its lower-triangular pattern.
    fn order_amd(&self, ctl: &Control<'_>) -> Result<Vec<usize>, KktError> {
        check_stop(ctl)?;
        let n = self.nv;
        if n <= 2 {
            return Ok((0..n).collect());
        }
        let mut ptr = Vec::with_capacity(n + 1);
        let mut row = Vec::with_capacity(n + self.adjncy.len() / 2);
        ptr.push(0);
        for j in 0..n {
            row.push(j);
            let start = row.len();
            for &r in &self.adjncy[self.xadj[j]..self.xadj[j + 1]] {
                let ru = r as usize;
                if ru > j {
                    row.push(ru);
                }
            }
            if row.len() - start > 1 {
                row[start..].sort_unstable();
            }
            ptr.push(row.len());
        }
        let pat = Pattern { dim: n, ptr, row };
        let req = amd_interruptible_scratch(n, pat.row.len());
        let mut buf =
            MemBuffer::try_new(req).map_err(|_| failed("ND leaf AMD scratch allocation failed"))?;
        let (perm, _) =
            amd_order_interruptible(&pat, amd::Control::default(), MemStack::new(&mut buf), ctl)?;
        Ok(perm)
    }

    /// Recursively order vertices via Multilevel Nested Dissection, switching
    /// to AMD on small leaves or when a graph has no small separator.
    fn nd_order_recursive(
        &self,
        depth: usize,
        threads: usize,
        ctl: &Control<'_>,
    ) -> Result<Vec<usize>, KktError> {
        check_stop(ctl)?;
        let n = self.nv;
        if n <= ND_LEAF_SIZE || depth >= 20 {
            return self.order_amd(ctl);
        }
        let part = self.ml_vertex_separator(ctl)?;
        let (mut side_a, mut side_b, mut sep) = (Vec::new(), Vec::new(), Vec::new());
        for (u, &p) in part.iter().enumerate() {
            match p {
                0 => side_a.push(u as u32),
                1 => side_b.push(u as u32),
                _ => sep.push(u as u32),
            }
        }
        if side_a.is_empty() || side_b.is_empty() || sep.len() * 5 >= n * 2 {
            return self.order_amd(ctl);
        }

        let mut local_id = vec![u32::MAX; n];
        let ga = self.induced_subgraph(&side_a, &mut local_id);
        let gb = self.induced_subgraph(&side_b, &mut local_id);
        let gs = if sep.len() >= 16 {
            Some(self.induced_subgraph(&sep, &mut local_id))
        } else {
            None
        };
        drop(local_id);

        let (ord_a, ord_b) = if threads > 1 && n >= 4_096 {
            let ta = (threads / 2).max(1);
            let tb = (threads - ta).max(1);
            let (ra, rb) = rayon::join(
                || ga.nd_order_recursive(depth + 1, ta, ctl),
                || gb.nd_order_recursive(depth + 1, tb, ctl),
            );
            (ra?, rb?)
        } else {
            (
                ga.nd_order_recursive(depth + 1, 1, ctl)?,
                gb.nd_order_recursive(depth + 1, 1, ctl)?,
            )
        };

        let mut out = Vec::with_capacity(n);
        for loc in ord_a {
            out.push(side_a[loc] as usize);
        }
        for loc in ord_b {
            out.push(side_b[loc] as usize);
        }
        if let Some(gs) = gs {
            for loc in gs.order_amd(ctl)? {
                out.push(sep[loc] as usize);
            }
        } else {
            for u in sep {
                out.push(u as usize);
            }
        }
        Ok(out)
    }
}

/// Deterministic, cooperatively interruptible Multilevel Nested Dissection
/// ordering for a sorted lower-triangular CSC `Pattern` with explicit diagonals.
fn mlnd_order_interruptible(
    pattern: &Pattern,
    ordering: amd::Control,
    ctl: &Control<'_>,
) -> Result<(Vec<usize>, Vec<usize>), KktError> {
    let n = pattern.dim;
    if n == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    check_stop(ctl)?;

    // Compute symmetric off-diagonal degree for every vertex.
    let mut deg = vec![0usize; n];
    for j in 0..n {
        if (j & 4095) == 0 {
            check_stop(ctl)?;
        }
        let s = pattern.ptr[j] + 1;
        let e = pattern.ptr[j + 1];
        deg[j] += e - s;
        for &r in &pattern.row[s..e] {
            deg[r] += 1;
        }
    }

    let dense_thresh = if ordering.dense < 0.0 {
        n
    } else {
        ((ordering.dense.min(6.0) * (n as f64).sqrt()).floor() as usize).max(64).min(n)
    };

    let mut isolated = Vec::new();
    let mut dense_nodes = Vec::new();
    let mut active_orig = Vec::with_capacity(n);
    let mut orig_to_active = vec![u32::MAX; n];
    for i in 0..n {
        if deg[i] == 0 {
            isolated.push(i);
        } else if deg[i] > dense_thresh {
            dense_nodes.push(i);
        } else {
            orig_to_active[i] = active_orig.len() as u32;
            active_orig.push(i);
        }
    }

    let na = active_orig.len();
    let mut active_deg = vec![0usize; na];
    for j in 0..n {
        let aj = orig_to_active[j];
        if aj == u32::MAX {
            continue;
        }
        for &r in &pattern.row[pattern.ptr[j] + 1..pattern.ptr[j + 1]] {
            let ar = orig_to_active[r];
            if ar != u32::MAX {
                active_deg[aj as usize] += 1;
                active_deg[ar as usize] += 1;
            }
        }
    }
    let xadj = prefix_sum(&active_deg);
    let mut cursor = xadj[..na].to_vec();
    let mut adjncy = vec![0u32; xadj[na]];
    for j in 0..n {
        if (j & 4095) == 0 {
            check_stop(ctl)?;
        }
        let aj = orig_to_active[j];
        if aj == u32::MAX {
            continue;
        }
        for &r in &pattern.row[pattern.ptr[j] + 1..pattern.ptr[j + 1]] {
            let ar = orig_to_active[r];
            if ar != u32::MAX {
                let pj = cursor[aj as usize];
                adjncy[pj] = ar;
                cursor[aj as usize] = pj + 1;
                let pr = cursor[ar as usize];
                adjncy[pr] = aj;
                cursor[ar as usize] = pr + 1;
            }
        }
    }
    let adj_len = xadj[na];
    let graph = NdGraph {
        nv: na,
        vwgt: vec![1u32; na],
        xadj,
        adjncy,
        adjwgt: vec![1u32; adj_len],
    };

    // Split active vertices into connected components via deterministic BFS.
    let mut visited = vec![false; na];
    let mut queue = std::collections::VecDeque::new();
    let mut perm = Vec::with_capacity(n);
    perm.extend_from_slice(&isolated);

    let mut local_id = vec![u32::MAX; na];
    for start in 0..na {
        if visited[start] {
            continue;
        }
        visited[start] = true;
        queue.push_back(start as u32);
        let mut comp = Vec::new();
        while let Some(u) = queue.pop_front() {
            comp.push(u);
            let ui = u as usize;
            for &v in &graph.adjncy[graph.xadj[ui]..graph.xadj[ui + 1]] {
                let vi = v as usize;
                if !visited[vi] {
                    visited[vi] = true;
                    queue.push_back(v);
                }
            }
        }
        if comp.len() == 1 {
            perm.push(active_orig[comp[0] as usize]);
        } else if comp.len() == na {
            let ord = graph.nd_order_recursive(0, ctl.threads.max(1), ctl)?;
            for loc in ord {
                perm.push(active_orig[loc]);
            }
        } else {
            let sub = graph.induced_subgraph(&comp, &mut local_id);
            let ord = sub.nd_order_recursive(0, ctl.threads.max(1), ctl)?;
            for loc in ord {
                perm.push(active_orig[comp[loc] as usize]);
            }
        }
    }
    perm.extend_from_slice(&dense_nodes);

    let mut inv = vec![0usize; n];
    for (pos, &orig) in perm.iter().enumerate() {
        inv[orig] = pos;
    }
    Ok((perm, inv))
}

/// Guard static-ordering quasi-definite `LDL^T` against premature elimination of
/// zero-slack dual rows (`dual_diag_base[r] == 0`, diagonal purely `+reg.dual`).
///
/// When AMD defers dense primal columns to the end of `perm`, a zero-slack dual
/// row whose sparse primal support is empty (or already structurally saturated by
/// earlier zero-slack dual rows, `k > p` by Hall's theorem) is eliminated with an
/// `O(reg.dual)` pivot (`1e-14..1e-10`), injecting `O(1/reg.dual)` pivot growth
/// into `L` and `D` and destroying solve accuracy on every barrier iteration.
///
/// Walks `perm` in elimination order maintaining a prefix bipartite matching
/// between seen primal columns (`0..n_kept`) and zero-slack dual rows
/// (`n_kept..dim`). Any zero-slack dual row that cannot be matched to earlier
/// primal columns is deferred immediately after its last incident primal column,
/// eliminating structural `O(reg.dual)` pivots while adding zero clique fill-in
/// among its primal neighbors.
fn repair_zero_slack_dual_order(
    pattern: &Pattern,
    n_kept: usize,
    row_has_slack: &[bool],
    perm: &mut [usize],
    inv: &mut [usize],
    ctl: &Control<'_>,
) -> Result<usize, KktError> {
    let dim = pattern.dim;
    let m = dim.saturating_sub(n_kept);
    debug_assert_eq!(row_has_slack.len(), m);
    debug_assert_eq!(perm.len(), dim);
    debug_assert_eq!(inv.len(), dim);
    if m == 0 || n_kept == 0 || row_has_slack.iter().all(|&has| has) {
        return Ok(0);
    }

    // Build CSR adjacency only for zero-slack dual rows -> kept primal columns.
    let mut row_ptr = vec![0usize; m + 1];
    for k in 0..n_kept {
        for &entry in &pattern.row[pattern.ptr[k] + 1..pattern.ptr[k + 1]] {
            let r = entry - n_kept;
            if !row_has_slack[r] {
                row_ptr[r + 1] += 1;
            }
        }
    }
    for r in 0..m {
        row_ptr[r + 1] += row_ptr[r];
    }
    let total_nnz = row_ptr[m];
    let mut row_cols = vec![0u32; total_nnz];
    let mut cursor = row_ptr[..m].to_vec();
    for k in 0..n_kept {
        let ku = k as u32;
        for &entry in &pattern.row[pattern.ptr[k] + 1..pattern.ptr[k + 1]] {
            let r = entry - n_kept;
            if !row_has_slack[r] {
                row_cols[cursor[r]] = ku;
                cursor[r] += 1;
            }
        }
    }

    const MAX_AUG_VISITS: usize = 512;
    let mut primal_seen = vec![false; n_kept];
    let mut match_primal = vec![u32::MAX; n_kept];
    let mut match_row = vec![u32::MAX; m];
    let mut visit_stamp = vec![0u32; n_kept];
    let mut parent_row = vec![u32::MAX; n_kept];
    let mut queue: Vec<u32> = Vec::new();
    let mut stamp = 0u32;

    let mut deferred = Vec::new();

    for (pos, &orig) in perm.iter().enumerate() {
        if (pos & 1023) == 0 {
            check_stop(ctl)?;
        }
        if orig < n_kept {
            primal_seen[orig] = true;
            continue;
        }
        let r = orig - n_kept;
        if row_has_slack[r] {
            continue;
        }
        let nbrs = &row_cols[row_ptr[r]..row_ptr[r + 1]];
        // Fast path: directly match any seen, unmatched primal neighbor.
        let mut matched = false;
        for &ku in nbrs {
            let k = ku as usize;
            if primal_seen[k] && match_primal[k] == u32::MAX {
                match_primal[k] = r as u32;
                match_row[r] = ku;
                matched = true;
                break;
            }
        }
        if !matched && !nbrs.is_empty() {
            // Bounded shortest-augmenting-path BFS over seen primal columns.
            stamp = stamp.wrapping_add(1);
            if stamp == 0 {
                visit_stamp.fill(0);
                stamp = 1;
            }
            queue.clear();
            queue.push(r as u32);
            let mut q_head = 0usize;
            let mut visited = 0usize;
            let mut found_k = None;
            while q_head < queue.len() && visited < MAX_AUG_VISITS {
                let cur_r = queue[q_head] as usize;
                q_head += 1;
                for &ku in &row_cols[row_ptr[cur_r]..row_ptr[cur_r + 1]] {
                    let k = ku as usize;
                    if !primal_seen[k] || visit_stamp[k] == stamp {
                        continue;
                    }
                    visit_stamp[k] = stamp;
                    parent_row[k] = cur_r as u32;
                    visited += 1;
                    let owner = match_primal[k];
                    if owner == u32::MAX {
                        found_k = Some(k);
                        break;
                    }
                    queue.push(owner);
                    if visited >= MAX_AUG_VISITS {
                        break;
                    }
                }
                if found_k.is_some() {
                    break;
                }
            }
            if let Some(mut k) = found_k {
                loop {
                    let pr = parent_row[k] as usize;
                    let prev_k = match_row[pr];
                    match_primal[k] = pr as u32;
                    match_row[pr] = k as u32;
                    if pr == r {
                        break;
                    }
                    k = prev_k as usize;
                }
                matched = true;
            }
        }
        if !matched {
            deferred.push(orig);
        }
    }

    if deferred.is_empty() {
        return Ok(0);
    }

    // Pass 2: only defer zero-slack rows that can actually claim a distinct
    // later primal column in the full bipartite graph. Pick the earliest
    // unmatched primal column (`min inv[k]`) so deferred rows move the shortest
    // possible distance in the elimination tree rather than being dragged into
    // a dense root clique. In structurally overdetermined systems (e.g. an
    // m >> n star with 100k rows and 1 column), rows without a matching primal
    // column stay in place so O(m) stars never blow up into O(m^2) cliques.
    let mut deferred_mask = vec![false; dim];
    // `(orig_dual_vertex, claimed_primal_col)`
    let mut really_deferred: Vec<(usize, usize)> = Vec::new();
    for (idx, &orig) in deferred.iter().enumerate() {
        if (idx & 1023) == 0 {
            check_stop(ctl)?;
        }
        let r = orig - n_kept;
        let nbrs = &row_cols[row_ptr[r]..row_ptr[r + 1]];
        let mut best_direct: Option<(usize, usize)> = None;
        for &ku in nbrs {
            let k = ku as usize;
            if match_primal[k] == u32::MAX {
                let pos_k = inv[k];
                if best_direct.is_none_or(|(best_pos, _)| pos_k < best_pos) {
                    best_direct = Some((pos_k, k));
                }
            }
        }
        let claimed = if let Some((_, k)) = best_direct {
            match_primal[k] = r as u32;
            match_row[r] = k as u32;
            Some(k)
        } else if !nbrs.is_empty() {
            stamp = stamp.wrapping_add(1);
            if stamp == 0 {
                visit_stamp.fill(0);
                stamp = 1;
            }
            queue.clear();
            queue.push(r as u32);
            let mut q_head = 0usize;
            let mut visited = 0usize;
            let mut found_k = None;
            while q_head < queue.len() && visited < MAX_AUG_VISITS {
                let cur_r = queue[q_head] as usize;
                q_head += 1;
                for &ku in &row_cols[row_ptr[cur_r]..row_ptr[cur_r + 1]] {
                    let k = ku as usize;
                    if visit_stamp[k] == stamp {
                        continue;
                    }
                    visit_stamp[k] = stamp;
                    parent_row[k] = cur_r as u32;
                    visited += 1;
                    let owner = match_primal[k];
                    if owner == u32::MAX {
                        found_k = Some(k);
                        break;
                    }
                    queue.push(owner);
                    if visited >= MAX_AUG_VISITS {
                        break;
                    }
                }
                if found_k.is_some() {
                    break;
                }
            }
            if let Some(k_free) = found_k {
                let mut k = k_free;
                loop {
                    let pr = parent_row[k] as usize;
                    let prev_k = match_row[pr];
                    match_primal[k] = pr as u32;
                    match_row[pr] = k as u32;
                    if pr == r {
                        break;
                    }
                    k = prev_k as usize;
                }
                Some(k_free)
            } else {
                None
            }
        } else {
            None
        };
        if let Some(k_claimed) = claimed {
            // Only move if the claimed primal column actually sits later than `orig`.
            if inv[k_claimed] > inv[orig] {
                deferred_mask[orig] = true;
                really_deferred.push((orig, k_claimed));
            }
        }
    }

    if really_deferred.is_empty() {
        return Ok(0);
    }

    // Rebuild kept_order preserving original AMD order for all non-deferred vertices.
    let mut kept_order = Vec::with_capacity(dim - really_deferred.len());
    let mut kept_pos = vec![0usize; n_kept];
    for &orig in perm.iter() {
        if !deferred_mask[orig] {
            let idx = kept_order.len();
            if orig < n_kept {
                kept_pos[orig] = idx;
            }
            kept_order.push(orig);
        }
    }
    let mut placements: Vec<(usize, usize, usize)> = Vec::with_capacity(really_deferred.len());
    for (ord, &(orig, k_claimed)) in really_deferred.iter().enumerate() {
        placements.push((kept_pos[k_claimed], ord, orig));
    }
    placements.sort_unstable();

    let mut out = 0usize;
    let mut p_idx = 0usize;
    for (idx, &orig) in kept_order.iter().enumerate() {
        perm[out] = orig;
        inv[orig] = out;
        out += 1;
        while p_idx < placements.len() && placements[p_idx].0 == idx {
            let def_orig = placements[p_idx].2;
            perm[out] = def_orig;
            inv[def_orig] = out;
            out += 1;
            p_idx += 1;
        }
    }
    debug_assert_eq!(out, dim);
    debug_assert_eq!(p_idx, placements.len());
    Ok(really_deferred.len())
}

impl SparsePlan {
    fn base_bytes(n: usize, nz: usize, extra: usize) -> usize {
        sum(extra, sum(bytes(n.saturating_add(1), 160), bytes(nz, 96)))
    }

    fn compact_amd(n: usize, nz: usize) -> bool {
        // AMD uses signed offsets into a workspace for the symmetric graph.
        let sym = bytes(nz, 2);
        n >= 65_536 && sum(n, sum(sym, sym / 5)) < i32::MAX as usize
    }

    fn analysis_scratch(n: usize, nz: usize) -> StackReq {
        let ordering = if amd_interruptible_fits(n, nz) {
            amd_interruptible_scratch(n, nz)
        } else if Self::compact_amd(n, nz) {
            amd::order_scratch::<u32>(n, nz).and(StackReq::new::<u32>(3 * n + 1 + nz))
        } else {
            amd::order_scratch::<usize>(n, nz)
        };
        StackReq::any_of(&[
            ordering,
            qr::col_etree_scratch::<usize>(n, n),
            simplicial::factorize_simplicial_symbolic_cholesky_scratch::<usize>(n),
            supernodal::factorize_supernodal_symbolic_cholesky_scratch::<usize>(n),
        ])
    }

    /// Every input entry survives in L, even under a fill-free ordering.
    /// Analysis scratch is dropped before numeric factor values are allocated.
    fn minimum_bytes(n: usize, nz: usize, extra: usize) -> usize {
        let base = Self::base_bytes(n, nz, extra);
        if base == usize::MAX {
            return base;
        }
        sum(base, Self::analysis_scratch(n, nz).unaligned_bytes_required().max(bytes(nz, 8)))
    }

    fn order(
        pattern: &Pattern,
        ordering: amd::Control,
        scratch: &mut MemStack,
        ctl: &Control<'_>,
    ) -> Result<(Vec<usize>, Vec<usize>), KktError> {
        check_stop(ctl)?;
        let (n, nz) = (pattern.dim, pattern.row.len());
        // When the lower triangle is already >= 35% dense (e.g. set-cover's 10k x 10k
        // near-clique normal equations with 50M edges), AMD cannot meaningfully reduce
        // fill-in and spends hundreds of seconds updating a dense quotient graph.
        let max_tri = n.saturating_mul(n.saturating_add(1)) / 2;
        if n >= 512 && max_tri > 0 && nz.saturating_mul(100) >= max_tri.saturating_mul(35) {
            let id: Vec<usize> = (0..n).collect();
            return Ok((id.clone(), id));
        }
        if amd_interruptible_fits(n, nz) {
            return amd_order_interruptible(pattern, ordering, scratch, ctl);
        }
        let err = |e| failed(format!("AMD ordering: {e:?}"));
        if Self::compact_amd(n, nz) {
            let (ptr, scratch) = scratch.make_with(n + 1, |j| pattern.ptr[j] as u32);
            let (row, scratch) = scratch.make_with(nz, |p| pattern.row[p] as u32);
            let graph = SymbolicSparseColMatRef::new_checked(n, n, &ptr, None, &row);
            let (mut perm, scratch) = scratch.make_with(n, |_| 0u32);
            let (mut inv, scratch) = scratch.make_with(n, |_| 0u32);
            amd::order(&mut perm, &mut inv, graph, ordering, scratch).map_err(err)?;
            Ok((
                perm.iter().map(|&i| i as usize).collect(),
                inv.iter().map(|&i| i as usize).collect(),
            ))
        } else {
            let (mut perm, mut inv) = (vec![0; n], vec![0; n]);
            amd::order(&mut perm, &mut inv, pattern.view(), ordering, scratch).map_err(err)?;
            Ok((perm, inv))
        }
    }

    #[cfg(test)]
    fn analyze(
        pattern: &Pattern,
        extra: usize,
        ldlt: bool,
        ordering: amd::Control,
        rhs_cols: usize,
        ctl: &Control<'_>,
    ) -> Result<Self, KktError> {
        Self::analyze_inner(pattern, extra, ldlt, ordering, rhs_cols, None, None, true, ctl)
    }

    fn analyze_augmented(
        pattern: &Pattern,
        extra: usize,
        ordering: amd::Control,
        n_kept: usize,
        row_has_slack: &[bool],
        enable_mlnd: bool,
        ctl: &Control<'_>,
    ) -> Result<Self, KktError> {
        Self::analyze_inner(
            pattern,
            extra,
            true,
            ordering,
            1,
            None,
            Some((n_kept, row_has_slack)),
            enable_mlnd,
            ctl,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn analyze_bounded(
        pattern: &Pattern,
        extra: usize,
        ldlt: bool,
        ordering: amd::Control,
        rhs_cols: usize,
        flops_cutoff: Option<f64>,
        enable_mlnd: bool,
        ctl: &Control<'_>,
    ) -> Result<Self, KktError> {
        Self::analyze_inner(
            pattern,
            extra,
            ldlt,
            ordering,
            rhs_cols,
            flops_cutoff,
            None,
            enable_mlnd,
            ctl,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn analyze_inner(
        pattern: &Pattern,
        extra: usize,
        ldlt: bool,
        ordering: amd::Control,
        rhs_cols: usize,
        flops_cutoff: Option<f64>,
        aug_guard: Option<(usize, &[bool])>,
        enable_mlnd: bool,
        ctl: &Control<'_>,
    ) -> Result<Self, KktError> {
        let (n, nz) = (pattern.dim, pattern.row.len());
        let base = Self::base_bytes(n, nz, extra);
        budget(base, ctl)?;
        let req = Self::analysis_scratch(n, nz);
        let analysis_bytes = sum(base, req.unaligned_bytes_required());
        budget(analysis_bytes, ctl)?;
        budget(sum(base, bytes(nz, 8)), ctl)?;
        let mut scratch =
            MemBuffer::try_new(req).map_err(|_| failed("analysis workspace allocation failed"))?;
        let t0 = Instant::now();
        // On geometric/PDE/multiscale LP graphs, greedy AMD can suffer severe
        // separator drift and create dense root cliques. Empirical profiling across
        // 87 general LP instances (Mittelmann LPopt + MIPLIB-240, 91 decisions)
        // shows 0/20 MLND wins below fill-weighted mean front width
        // `flops/fill < 400` (first winner at 439.6, 66% win rate above 400),
        // while below 350 MLND burns up to 7.5s per solve on banded/scheduling
        // graphs (`savsched1`, `neos5251015`, `cont1`, `cont11`, `shs1023`).
        const MLND_MIN_FLOPS: f64 = 2.0e8;
        const MLND_MIN_FLOPS_PER_FILL: f64 = 350.0;
        let wants_mlnd = |fill: usize, flops: f64| -> bool {
            flops >= MLND_MIN_FLOPS && flops >= MLND_MIN_FLOPS_PER_FILL * fill as f64
        };
        let mlnd_eligible = enable_mlnd
            && n >= 2_000
            && nz <= 10_000_000
            && sum(base, bytes(nz, 64)) <= ctl.max_bytes / 2
            && !ctl.is_stopped();
        let run_amd_and_counts = |scratch: &mut MemBuffer| -> Result<_, KktError> {
            let (mut permutation, mut inverse) =
                Self::order(pattern, ordering, MemStack::new(scratch), ctl)?;
            if let Some((n_kept, row_has_slack)) = aug_guard {
                let deferred = repair_zero_slack_dual_order(
                    pattern,
                    n_kept,
                    row_has_slack,
                    &mut permutation,
                    &mut inverse,
                    ctl,
                )?;
                if ipm_profile_enabled() && deferred > 0 {
                    eprintln!(
                        "    [AUG order] deferred {deferred} premature zero-slack dual rows after their primal support"
                    );
                }
            }
            let t_amd = t0.elapsed().as_secs_f64();
            check_stop(ctl)?;
            let (upper, dest) = permuted_upper(pattern, &inverse, ctl)?;
            check_stop(ctl)?;
            // For triangular U with a structural diagonal, U^T U adds only
            // edges among later neighbours of each pivot. Elimination already
            // makes those neighbours a clique, so both have the same etree.
            // faer's QR tree builder compresses paths and never expands L.
            let mut etree = vec![0usize; n];
            let (counts, fill) = {
                let tree = qr::col_etree(upper.view(), None, &mut etree, MemStack::new(scratch));
                bounded_column_counts(&upper, tree.into_inner(), base, ctl)?
            };
            let t_cnt = t0.elapsed().as_secs_f64() - t_amd;
            check_stop(ctl)?;
            let factor_flops: f64 = counts.iter().map(|&c| (c as f64).powi(2)).sum();
            Ok((permutation, upper, dest, etree, counts, fill, factor_flops, t_amd, t_cnt))
        };

        let (
            mut permutation,
            mut upper,
            mut dest,
            mut etree,
            mut counts,
            mut fill,
            mut factor_flops,
            t_amd,
            t_cnt,
            nd_order_opt,
        ) = if mlnd_eligible && ctl.threads > 1 {
            let mlnd_cancel = AtomicBool::new(false);
            let mlnd_ctl = Control {
                threads: ctl.threads.saturating_sub(1).max(1),
                ..ctl.with_cancel(&mlnd_cancel)
            };
            let (amd_res, mlnd_res) = rayon::join(
                || {
                    let res = run_amd_and_counts(&mut scratch);
                    let want_mlnd = match &res {
                        Ok((_, _, _, _, _, fill, flops, _, _)) => wants_mlnd(*fill, *flops),
                        Err(_) => false,
                    };
                    if !want_mlnd {
                        mlnd_cancel.store(true, AtomicOrdering::Relaxed);
                    }
                    res
                },
                || mlnd_order_interruptible(pattern, ordering, &mlnd_ctl),
            );
            let (permutation, upper, dest, etree, counts, fill, factor_flops, t_amd, t_cnt) =
                amd_res?;
            let want_mlnd = wants_mlnd(fill, factor_flops);
            let nd_opt = if want_mlnd { mlnd_res.ok() } else { None };
            (
                permutation,
                upper,
                dest,
                etree,
                counts,
                fill,
                factor_flops,
                t_amd,
                t_cnt,
                nd_opt,
            )
        } else {
            let (permutation, upper, dest, etree, counts, fill, factor_flops, t_amd, t_cnt) =
                run_amd_and_counts(&mut scratch)?;
            let nd_opt = if mlnd_eligible && wants_mlnd(fill, factor_flops) && !ctl.is_stopped() {
                mlnd_order_interruptible(pattern, ordering, ctl).ok()
            } else {
                None
            };
            (
                permutation,
                upper,
                dest,
                etree,
                counts,
                fill,
                factor_flops,
                t_amd,
                t_cnt,
                nd_opt,
            )
        };

        if let Some((mut nd_perm, mut nd_inv)) = nd_order_opt {
            let deferred_nd = if let Some((n_kept, row_has_slack)) = aug_guard {
                repair_zero_slack_dual_order(
                    pattern,
                    n_kept,
                    row_has_slack,
                    &mut nd_perm,
                    &mut nd_inv,
                    ctl,
                )
            } else {
                Ok(0)
            };
            if let Ok(n_def) = deferred_nd
                && let Ok((nd_upper, nd_dest)) = permuted_upper(pattern, &nd_inv, ctl)
            {
                let mut nd_etree = vec![0usize; n];
                let nd_cnt_res = {
                    let nd_tree = qr::col_etree(
                        nd_upper.view(),
                        None,
                        &mut nd_etree,
                        MemStack::new(&mut scratch),
                    );
                    bounded_column_counts(&nd_upper, nd_tree.into_inner(), base, ctl)
                };
                if let Ok((nd_counts, nd_fill)) = nd_cnt_res {
                    let nd_flops: f64 = nd_counts.iter().map(|&c| (c as f64).powi(2)).sum();
                    let adopt = nd_flops < 0.90 * factor_flops && nd_fill <= fill + fill / 4;
                    if ipm_profile_enabled() {
                        eprintln!(
                            "    [MLND] amd_flops={factor_flops:.2e} (fill={fill}) vs nd_flops={nd_flops:.2e} (fill={nd_fill}, def={n_def}) -> {}",
                            if adopt { "ADOPTED" } else { "KEPT_AMD" }
                        );
                    }
                    if adopt {
                        permutation = nd_perm;
                        upper = nd_upper;
                        dest = nd_dest;
                        etree = nd_etree;
                        counts = nd_counts;
                        fill = nd_fill;
                        factor_flops = nd_flops;
                    }
                }
            }
        }
        let tree = qr::col_etree(upper.view(), None, &mut etree, MemStack::new(&mut scratch));
        if let Some(limit) = flops_cutoff
            && factor_flops > limit
        {
            return Err(failed("symbolic factor exceeded work cutoff"));
        }
        let blocked = uses_blocked_factor(factor_flops, fill);
        // Scale supernodal factor/solve threads up to full `ctl.threads` once
        // `factor_flops >= 1e7` (HiPO `kParallelLargeFlopsThresh = 1e7`), while
        // keeping tiny factors (`< 2e6` serial, `2e6..1e7` ramped to `<= 4`)
        // free of Rayon dispatch overhead.
        let factor_threads = if ctl.threads <= 1 || factor_flops < 2_000_000.0 {
            1
        } else if factor_flops >= 10_000_000.0 {
            ctl.threads
        } else {
            let scaled = ((factor_flops / 2_000_000.0).ceil() as usize).clamp(2, 4);
            ctl.threads.min(scaled).max(1)
        };
        let (symbolic, len, numeric_req, input, factor_bytes) = if blocked {
            // Always-on supernode amalgamation (HiPO net-ops tradeoff): merge
            // narrow fronts aggressively to eliminate sparse-index overhead while
            // capping large-front explicit zero padding at 2% so fill-heavy
            // matrices get wide BLAS-3 panels without memory blowup.
            let panels = faer::sparse::linalg::SymbolicSupernodalParams {
                relax: Some(&[
                    (8, 1.0),
                    (16, 0.5),
                    (32, 0.25),
                    (64, 0.10),
                    (usize::MAX, 0.02),
                ]),
            };
            let s = supernodal::factorize_supernodal_symbolic_cholesky(
                upper.view(),
                tree,
                &counts,
                MemStack::new(&mut scratch),
                panels,
            )
            .map_err(|e| failed(format!("supernodal analysis: {e:?}")))?;
            let par = faer_par(factor_threads);
            let req = if ldlt {
                StackReq::EMPTY
            } else {
                supernodal::factorize_supernodal_numeric_llt_scratch::<usize, f64>(
                    &s,
                    par,
                    Default::default(),
                )
                .or(s.solve_in_place_scratch::<f64>(rhs_cols, par))
            };
            let front = (0..s.n_supernodes())
                .map(|b| {
                    s.supernode_end()[b] - s.supernode_begin()[b] + s.supernode(b).pattern().len()
                })
                .max()
                .unwrap_or(0);
            let len = s.len_val();
            // Supernodal Cholesky stores one row-index list per supernode, not
            // per nonzero value, so charging 16 bytes/val would double-count.
            let bk_meta_bytes = if ldlt {
                sum(
                    bytes(n, size_of::<u32>() + size_of::<f64>()),
                    bytes(s.n_supernodes(), size_of::<u8>()),
                )
            } else {
                0
            };
            let sym_bytes = sum(
                sum(
                    bytes(s.row_idx().len(), size_of::<usize>()),
                    bytes(s.n_supernodes().saturating_add(1), 32),
                ),
                bk_meta_bytes,
            );
            (
                PlannedCholesky::Supernodal(s),
                len,
                req.or(StackReq::new::<f64>(front)),
                transpose_upper(upper, &mut dest, ctl)?,
                sum(bytes(len, 8), sym_bytes),
            )
        } else {
            // Simplicial factors store one f64 value + one usize row index per entry.
            let factor_bytes = bytes(fill, 16);
            budget(sum(base, factor_bytes), ctl)?;
            // Simplicial triangular solves use no scratch. Reuse the numeric
            // workspace to expand the symbolic factor when this plan is selected.
            let req = StackReq::new::<usize>(n)
                .array(3)
                .and(StackReq::new::<f64>(n))
                .or(simplicial::factorize_simplicial_symbolic_cholesky_scratch::<usize>(n));
            (PlannedCholesky::Simplicial { counts }, fill, req, upper, factor_bytes)
        };
        if ipm_profile_enabled() {
            let t_sym = t0.elapsed().as_secs_f64() - t_amd - t_cnt;
            eprintln!(
                "    [SparsePlan ldlt={ldlt}] n={n} nz={nz} fill={fill} len_val={len} ({:.2}x) | amd={t_amd:.3}s cnt={t_cnt:.3}s sym={t_sym:.3}s",
                len as f64 / fill.max(1) as f64
            );
        }
        drop(scratch);
        let required = sum(analysis_bytes, bytes(n, 48))
            .max(sum(base, sum(factor_bytes, numeric_req.unaligned_bytes_required())));
        budget(required, ctl)?;
        // Sum of squared symbolic column lengths estimates dense factor FLOPs.
        // HiPO weights sparse indexing by 30. Approximate index visits from fill
        // and mean executed supernode width (one column for simplicial kernels).
        // Indefinite LDLT carries extra D-scaling and inertia checks over SPD LLT.
        let (width, n_sn) = match &symbolic {
            PlannedCholesky::Simplicial { .. } => (1.0, n),
            PlannedCholesky::Supernodal(s) => {
                (n as f64 / s.n_supernodes().max(1) as f64, s.n_supernodes())
            }
        };
        let ldlt_factor = if ldlt { 1.10 } else { 1.0 };
        let work =
            factor_flops * ldlt_factor + 30.0 * fill as f64 / width.max(1.0) + 8.0 * n_sn as f64;
        // Consecutive diagonals in factor order lie in consecutive CSC columns.
        let diagonal_slots = permutation.iter().map(|&j| dest[pattern.ptr[j]]).collect();
        Ok(Self {
            input,
            dest,
            diagonal_slots,
            permutation,
            symbolic,
            numeric_req,
            len,
            ldlt,
            fill,
            factor_flops,
            required,
            work,
            threads: factor_threads,
        })
    }

    /// One diagonal update per variable/row, then one forward/backward solve.
    fn augmented_work(&self) -> f64 {
        self.work + self.input.dim as f64 + 4.0 * self.fill as f64
    }

    fn allocate(mut self, ctl: &Control<'_>) -> Result<(SparseFactor, Vec<usize>), KktError> {
        check_stop(ctl)?;
        let mut scratch = MemBuffer::try_new(self.numeric_req)
            .map_err(|_| failed("numeric workspace allocation failed"))?;
        let symbolic = match self.symbolic {
            PlannedCholesky::Simplicial { counts } => {
                let mut etree = vec![0; self.input.dim];
                let tree =
                    qr::col_etree(self.input.view(), None, &mut etree, MemStack::new(&mut scratch));
                check_stop(ctl)?;
                let s = simplicial::factorize_simplicial_symbolic_cholesky(
                    self.input.view(),
                    tree,
                    &counts,
                    MemStack::new(&mut scratch),
                )
                .map_err(|e| failed(format!("simplicial analysis: {e:?}")))?;
                check_stop(ctl)?;
                self.input = transpose_upper(self.input, &mut self.dest, ctl)?;
                self.diagonal_slots.copy_from_slice(&self.input.ptr[..self.input.dim]);
                SymbolicCholeskyRaw::Simplicial(s)
            }
            PlannedCholesky::Supernodal(s) => SymbolicCholeskyRaw::Supernodal(s),
        };
        let (etree, bk_perm, bk_pivot_2x2, sn_pivot_flags) = match &symbolic {
            SymbolicCholeskyRaw::Supernodal(s) => {
                let et = SupernodalEtree::build(s, self.ldlt, self.threads, ctl)?;
                let (perm, piv2, flags) = if self.ldlt {
                    (vec![0u32; s.nrows()], vec![0.0; s.nrows()], vec![0u8; s.n_supernodes()])
                } else {
                    (Vec::new(), Vec::new(), Vec::new())
                };
                (Some(et), perm, piv2, flags)
            }
            SymbolicCholeskyRaw::Simplicial(_) => (None, Vec::new(), Vec::new(), Vec::new()),
        };
        check_stop(ctl)?;
        Ok((
            SparseFactor {
                values: vec![0.0; self.input.row.len()],
                rhs: vec![0.0; self.input.dim],
                input: self.input.into_csc(),
                diagonal_slots: self.diagonal_slots,
                permutation: self.permutation,
                numeric: NumericFactor {
                    symbolic,
                    etree,
                    factor: vec![0.0; self.len],
                    bk_perm,
                    bk_pivot_2x2,
                    sn_pivot_flags,
                    scratch,
                    ldlt: self.ldlt,
                    threads: self.threads,
                },
                nnz_l: self.fill,
                factor_flops: self.factor_flops,
                required: self.required,
            },
            self.dest,
        ))
    }
}

impl SparseFactor {
    #[cfg(test)]
    fn factorize(&mut self, primal: usize) -> Result<usize, &'static str> {
        self.factorize_with_cancel(primal, Cancel::NONE)
    }

    fn factorize_with_cancel(
        &mut self,
        primal: usize,
        cancel: Cancel<'_>,
    ) -> Result<usize, &'static str> {
        self.numeric.factorize(
            SparseColMatRef::new(self.input.as_ref(), &self.values),
            &self.permutation,
            primal,
            cancel,
        )
    }

    /// Always start with the requested system. If it fails, shift each pivot
    /// in the direction of its expected sign, by at least a local roundoff
    /// allowance. A large diagonal therefore changes on the first retry.
    /// Returns `(pivot_perturbations, retried)` where `pivot_perturbations`
    /// sums global retry shifts and inline dynamically regularized pivots.
    fn regularize(
        &mut self,
        primal: usize,
        diagonal: impl Fn(usize) -> f64,
        ctl: &Control<'_>,
    ) -> Result<(usize, bool), KktError> {
        let mut delta = 0.0_f64;
        for attempt in 0..6 {
            check_stop(ctl)?;
            let mut changed = 0;
            for (&p, &i) in self.diagonal_slots.iter().zip(&self.permutation) {
                let base = diagonal(i);
                if attempt == 0 {
                    self.values[p] = base;
                    continue;
                }
                let shift = delta * (1e-12_f64).max(8.0 * f64::EPSILON * base.abs());
                let value = if i < primal {
                    base - shift
                } else {
                    base + shift
                };
                self.values[p] = value;
                changed += usize::from(value != base);
            }
            match self.factorize_with_cancel(primal, ctl.cancel) {
                Ok(inline_reg) => {
                    check_stop(ctl)?;
                    return Ok((changed + inline_reg, attempt > 0));
                }
                Err(_) if ctl.is_stopped() => return Err(KktError::Interrupted),
                Err(e) if attempt == 5 => return Err(failed(e)),
                Err(_) => delta = (delta * 10.0).max(1.0),
            }
        }
        unreachable!()
    }
}

/// Iterate without materializing logical columns or copying the input matrix.
#[cfg(test)]
#[inline]
fn column(f: Form<'_>, j: usize, mut visit: impl FnMut(usize, f64)) {
    let a = f.structural;
    if j < a.cols {
        for p in a.start[j]..a.start[j + 1] {
            visit(a.row[p] as usize, a.value[p]);
        }
    } else {
        visit(f.logical_row[j - a.cols] as usize, 1.0);
    }
}

/// Borrowed input plus diagonal, RHS, correction, residual and denominator
/// vectors, including temporaries alive simultaneously during refinement.
fn common_bytes(f: Form<'_>) -> usize {
    sum(
        sum(bytes(f.structural.value.len(), 12), bytes(f.structural.start.len(), 8)),
        bytes(sum(f.num_rows(), f.num_vars()), 160),
    )
}

fn dense_columns(f: Form<'_>, opt: &KktOptions) -> Vec<usize> {
    if !opt.enable_woodbury {
        return Vec::new();
    }
    let a = f.structural;
    let mut degrees: Vec<_> = (0..a.cols).map(|j| (a.start[j + 1] - a.start[j], j)).collect();
    degrees.sort_unstable();
    let mut fallback = None;
    for j in 1..degrees.len() {
        let (degree, rank) = (degrees[j].0, degrees.len() - j);
        if rank > 1000 || degree <= 40 || degree == degrees[j - 1].0 {
            continue;
        }
        if degree > degrees[j - 1].0.saturating_mul(10) {
            return degrees[fallback.unwrap_or(j)..].iter().map(|&(_, col)| col).collect();
        }
        // A few long columns can dominate even without a sharp degree jump.
        // Compare the clique area to the row-length panel and bound its rank.
        if fallback.is_none()
            && degree > degrees[degrees.len() / 2].0.saturating_mul(4)
            && degree.saturating_mul(degree) > bytes(bytes(a.rows, rank), 4)
            && rank <= degree / 8
        {
            fallback = Some(j);
        }
    }
    fallback.map_or_else(Vec::new, |j| degrees[j..].iter().map(|&(_, col)| col).collect())
}

/// Each CSR entry points to its structural column and position in the input
/// CSC. Only the suffix starting at that position contributes to this triangle.
enum NormalEntries {
    Compact(Vec<(u32, u32)>),
    Wide(Vec<(usize, usize)>),
}

struct NormalRows {
    ptr: Vec<usize>,
    entries: NormalEntries,
    /// Per-row numeric assembly work (`sum_{(j, q)} (a.start[j + 1] - q)`).
    row_work: Vec<usize>,
}

impl NormalRows {
    fn is_compact(a: Csc<'_>) -> bool {
        a.cols <= u32::MAX as usize && a.row.len() <= u32::MAX as usize
    }
    fn entry_width(a: Csc<'_>) -> usize {
        if Self::is_compact(a) {
            size_of::<(u32, u32)>()
        } else {
            size_of::<(usize, usize)>()
        }
    }
    fn len(&self) -> usize {
        match &self.entries {
            NormalEntries::Compact(e) => e.len(),
            NormalEntries::Wide(e) => e.len(),
        }
    }
    #[inline]
    fn try_for_each_row(
        entries: &NormalEntries,
        range: std::ops::Range<usize>,
        mut f: impl FnMut(usize, usize) -> Result<bool, KktError>,
    ) -> Result<(), KktError> {
        match entries {
            NormalEntries::Compact(e) => {
                for &(j, q) in &e[range] {
                    if f(j as usize, q as usize)? {
                        break;
                    }
                }
            }
            NormalEntries::Wide(e) => {
                for &(j, q) in &e[range] {
                    if f(j, q)? {
                        break;
                    }
                }
            }
        }
        Ok(())
    }
}

/// Compact unpermuted lower-triangular assembly pattern (4-byte row indices).
struct AssemblyPattern {
    dim: usize,
    ptr: Vec<usize>,
    row: Vec<u32>,
}

impl AssemblyPattern {
    fn from_pattern(pattern: Pattern) -> Self {
        Self {
            dim: pattern.dim,
            ptr: pattern.ptr,
            row: pattern.row.into_iter().map(|r| r as u32).collect(),
        }
    }
}

enum CompactDest {
    U32(Vec<u32>),
    Usize(Vec<usize>),
}

impl CompactDest {
    fn from_vec(dest: Vec<usize>, max_slot: usize) -> Self {
        if max_slot <= u32::MAX as usize {
            Self::U32(dest.into_iter().map(|p| p as u32).collect())
        } else {
            Self::Usize(dest)
        }
    }

    #[inline]
    fn get(&self, p: usize) -> usize {
        match self {
            Self::U32(v) => v[p] as usize,
            Self::Usize(v) => v[p],
        }
    }

    fn scatter_slice(&self, offset: usize, src: &[f64], values: &mut [f64]) {
        match self {
            Self::U32(v) => {
                for (&p, &val) in v[offset..].iter().zip(src) {
                    values[p as usize] = val;
                }
            }
            Self::Usize(v) => {
                for (&p, &val) in v[offset..].iter().zip(src) {
                    values[p] = val;
                }
            }
        }
    }

    /// SAFETY: `self` must be a bijection onto `0..dst.len()`, and callers
    /// running concurrently must supply disjoint `offset..offset + src.len()` ranges.
    unsafe fn scatter_slice_unchecked(&self, offset: usize, src: &[f64], dst: SendMutFactor) {
        match self {
            Self::U32(v) => {
                for (&p, &val) in v[offset..].iter().zip(src) {
                    debug_assert!((p as usize) < dst.len);
                    unsafe { *dst.ptr.add(p as usize) = val };
                }
            }
            Self::Usize(v) => {
                for (&p, &val) in v[offset..].iter().zip(src) {
                    debug_assert!(p < dst.len);
                    unsafe { *dst.ptr.add(p) = val };
                }
            }
        }
    }
}

const PARALLEL_ASSEMBLY_ROWS: usize = 8_000;
const PARALLEL_ASSEMBLY_MIN_ROWS_FOR_NNZ: usize = 256;
const PARALLEL_ASSEMBLY_NNZ: usize = 100_000;
pub(crate) const PARALLEL_SPMV_NNZ: usize = 100_000;

pub(crate) fn spmv_row_tasks(m: usize, cols: usize, nnz: usize, threads: usize) -> usize {
    if threads <= 1 || nnz < PARALLEL_SPMV_NNZ || cols < 256 || m == 0 {
        return 1;
    }
    let mut tasks = threads.min(rayon::current_num_threads()).min(cols / 64);
    while tasks > 1
        && (m.saturating_mul(tasks).saturating_mul(4) > nnz || m.saturating_mul(tasks) > 2_000_000)
    {
        tasks /= 2;
    }
    tasks
}

/// Each lane owns consecutive unpermuted output columns. Its accumulator
/// covers only the row span actually touched by those columns.
struct AssemblyLane {
    first: usize,
    end: usize,
    accumulator: Vec<f64>,
    values: Vec<f64>,
}

impl AssemblyLane {
    fn assemble_with_skip(
        &mut self,
        rows: &NormalRows,
        a: Csc<'_>,
        d: &[f64],
        pattern: &AssemblyPattern,
        skip_rows: Option<&[bool]>,
        ctl: &Control<'_>,
    ) -> Result<(), KktError> {
        let offset = pattern.ptr[self.first];
        rows.assemble_columns(
            a,
            d,
            pattern,
            self.first..self.end,
            &mut self.accumulator,
            skip_rows,
            |p, v| self.values[p - offset] = v,
            ctl,
        )
    }

    fn select_mega_rows(row_work: &[usize], rows_ptr: &[usize], count: usize) -> Vec<usize> {
        if count <= 1 || row_work.is_empty() {
            return Vec::new();
        }
        let total_work: usize = row_work.iter().copied().fold(0usize, usize::saturating_add);
        let threshold = (total_work / (count.saturating_mul(2).max(1))).max(250_000);
        row_work
            .iter()
            .enumerate()
            .filter_map(|(i, &w)| {
                let deg = rows_ptr[i + 1] - rows_ptr[i];
                (w >= threshold && deg >= 16_384).then_some(i)
            })
            .collect()
    }

    fn partition_weighted(
        ptr: &[usize],
        row_work: &[usize],
        mega_rows: &[usize],
        dim: usize,
        count: usize,
    ) -> Vec<(usize, usize)> {
        if count <= 1 || dim == 0 {
            return vec![(0, dim)];
        }
        let mut cum = vec![0usize; dim + 1];
        let mut mega_iter = mega_rows.iter().copied().peekable();
        for i in 0..dim {
            let is_mega = mega_iter.next_if_eq(&i).is_some();
            let w = (ptr[i + 1] - ptr[i]).saturating_add(if is_mega { 0 } else { row_work[i] });
            cum[i + 1] = cum[i].saturating_add(w);
        }
        let total = cum[dim];
        let mut ranges = Vec::with_capacity(count);
        let mut first = 0;
        for k in 1..count {
            if first >= dim {
                break;
            }
            let target = ((total as u128 * k as u128) / count as u128) as usize;
            let end = (cum[first..=dim].partition_point(|&p| p < target) + first)
                .clamp(first + 1, dim.saturating_sub(count - k).max(first + 1));
            if end >= dim {
                break;
            }
            ranges.push((first, end));
            first = end;
        }
        if first < dim {
            ranges.push((first, dim));
        }
        ranges
    }

    fn span_for_range(
        ptr: &[usize],
        row_max: impl Fn(std::ops::Range<usize>) -> usize,
        first: usize,
        end: usize,
    ) -> (usize, usize) {
        let slots = ptr[first]..ptr[end];
        (row_max(slots.clone()) - first + 1, slots.len())
    }

    fn layout_with(
        ptr: &[usize],
        dim: usize,
        rows: &NormalRows,
        required: usize,
        ctl: &Control<'_>,
        row_max: impl Fn(std::ops::Range<usize>) -> usize,
    ) -> (Vec<(usize, usize)>, Vec<usize>, usize) {
        let rows_nz = rows.len();
        let parallel_eligible = dim >= PARALLEL_ASSEMBLY_ROWS
            || (dim >= PARALLEL_ASSEMBLY_MIN_ROWS_FOR_NNZ
                && ptr[dim].max(rows_nz) >= PARALLEL_ASSEMBLY_NNZ);
        let mut count = if parallel_eligible && ctl.threads > 1 {
            ctl.threads.min(rayon::current_num_threads()).min(dim)
        } else {
            1
        };
        while count > 1 {
            let mut mega_rows = Self::select_mega_rows(&rows.row_work, &rows.ptr, count);
            let ranges = Self::partition_weighted(ptr, &rows.row_work, &mega_rows, dim, count);
            // The baseline budget already includes one length-m accumulator.
            let entries = ranges
                .iter()
                .map(|&(first, end)| Self::span_for_range(ptr, &row_max, first, end))
                .fold(0, |total, (span, nz)| sum(total, sum(span, nz)));
            let lane_extra =
                sum(bytes(entries.saturating_sub(dim), 8), bytes(ranges.len(), size_of::<Self>()));
            let mega_extra = mega_rows
                .first()
                .map_or(0, |&first_mega| bytes(bytes(dim - first_mega, ranges.len()), 8));
            let peak_with_mega = sum(required, sum(lane_extra, mega_extra));
            if peak_with_mega != usize::MAX && peak_with_mega <= ctl.max_bytes {
                return (ranges, mega_rows, peak_with_mega);
            }
            if !mega_rows.is_empty() {
                mega_rows.clear();
                let ranges = Self::partition_weighted(ptr, &rows.row_work, &[], dim, count);
                let entries = ranges
                    .iter()
                    .map(|&(first, end)| Self::span_for_range(ptr, &row_max, first, end))
                    .fold(0, |total, (span, nz)| sum(total, sum(span, nz)));
                let extra = sum(
                    bytes(entries.saturating_sub(dim), 8),
                    bytes(ranges.len(), size_of::<Self>()),
                );
                let peak = sum(required, extra);
                if peak != usize::MAX && peak <= ctl.max_bytes {
                    return (ranges, mega_rows, peak);
                }
            }
            count /= 2;
        }
        (vec![(0, dim)], Vec::new(), required)
    }

    fn layout(
        pattern: &Pattern,
        rows: &NormalRows,
        required: usize,
        ctl: &Control<'_>,
    ) -> (Vec<(usize, usize)>, Vec<usize>, usize) {
        Self::layout_with(&pattern.ptr, pattern.dim, rows, required, ctl, |slots| {
            *pattern.row[slots].iter().max().unwrap()
        })
    }

    fn layout_compact(
        pattern: &AssemblyPattern,
        rows: &NormalRows,
        required: usize,
        ctl: &Control<'_>,
    ) -> (Vec<(usize, usize)>, Vec<usize>, usize) {
        Self::layout_with(&pattern.ptr, pattern.dim, rows, required, ctl, |slots| {
            *pattern.row[slots].iter().max().unwrap() as usize
        })
    }

    fn prepare(pattern: &AssemblyPattern, ranges: &[(usize, usize)]) -> Vec<Self> {
        if ranges.len() > 1 {
            return ranges
                .par_iter()
                .map(|&(first, end)| {
                    let (span, nz) = Self::span_for_range(
                        &pattern.ptr,
                        |slots| *pattern.row[slots].iter().max().unwrap() as usize,
                        first,
                        end,
                    );
                    Self {
                        first,
                        end,
                        accumulator: vec![0.0; span],
                        values: vec![0.0; nz],
                    }
                })
                .collect();
        }
        vec![Self {
            first: 0,
            end: pattern.dim,
            accumulator: vec![0.0; pattern.dim],
            values: Vec::new(),
        }]
    }
}

impl NormalRows {
    #[allow(clippy::too_many_arguments)]
    fn assemble_columns(
        &self,
        a: Csc<'_>,
        d: &[f64],
        pattern: &AssemblyPattern,
        lane: std::ops::Range<usize>,
        accumulator: &mut [f64],
        skip_rows: Option<&[bool]>,
        mut write: impl FnMut(usize, f64),
        ctl: &Control<'_>,
    ) -> Result<(), KktError> {
        let first = lane.start;
        let acc_len = accumulator.len();
        for i in lane {
            if (i - first) & 63 == 0 {
                check_stop(ctl)?;
            }
            if skip_rows.is_some_and(|skip| skip[i]) {
                continue;
            }
            let mut diag_acc = 0.0_f64;
            let mut step = 0usize;
            Self::try_for_each_row(&self.entries, self.ptr[i]..self.ptr[i + 1], |j, q| {
                if (step & 16_383) == 0 && step > 0 {
                    check_stop(ctl)?;
                }
                step += 1;
                let av = a.value[q];
                let scale = av * d[j];
                diag_acc = scale.mul_add(av, diag_acc);
                let end = a.start[j + 1];
                for p in (q + 1)..end {
                    // SAFETY: `p < a.start[j + 1] <= a.row.len() == a.value.len()`, and
                    // `a.row[p] >= i >= first` with `a.row[p] - first < acc_len` because
                    // `pattern` is the exact union of all column suffixes in this lane.
                    unsafe {
                        let r = *a.row.get_unchecked(p) as usize - first;
                        debug_assert!(r < acc_len);
                        let v = *a.value.get_unchecked(p);
                        *accumulator.get_unchecked_mut(r) += scale * v;
                    }
                }
                Ok(false)
            })?;
            accumulator[i - first] += diag_acc;
            for p in pattern.ptr[i]..pattern.ptr[i + 1] {
                write(p, std::mem::take(&mut accumulator[pattern.row[p] as usize - first]));
            }
        }
        Ok(())
    }

    fn assemble_row_slice(
        &self,
        a: Csc<'_>,
        d: &[f64],
        row_idx: usize,
        entry_range: std::ops::Range<usize>,
        accumulator: &mut [f64],
        ctl: &Control<'_>,
    ) -> Result<(), KktError> {
        let mut diag_acc = 0.0_f64;
        let mut step = 0usize;
        let acc_len = accumulator.len();
        Self::try_for_each_row(&self.entries, entry_range, |j, q| {
            if (step & 8191) == 0 {
                check_stop(ctl)?;
            }
            step += 1;
            let av = a.value[q];
            let scale = av * d[j];
            diag_acc = scale.mul_add(av, diag_acc);
            let end = a.start[j + 1];
            for p in (q + 1)..end {
                // SAFETY: `p < a.start[j + 1] <= a.row.len()` and `a.row[p] >= row_idx`.
                unsafe {
                    let r = *a.row.get_unchecked(p) as usize - row_idx;
                    debug_assert!(r < acc_len);
                    let v = *a.value.get_unchecked(p);
                    *accumulator.get_unchecked_mut(r) += scale * v;
                }
            }
            Ok(false)
        })?;
        accumulator[0] += diag_acc;
        Ok(())
    }
}

fn normal_pattern(
    f: Form<'_>,
    dense: &[bool],
    extra: usize,
    max_entries_cutoff: Option<usize>,
    ctl: &Control<'_>,
) -> Result<(Pattern, NormalRows, usize), KktError> {
    let (m, a) = (f.num_rows(), f.structural);
    // Row adjacency of the sparse structural matrix. Never store a scatter map
    // for every coefficient pair: a single dense column could make it quadratic.
    let base = sum(extra, sum(bytes(m.saturating_add(1), 128), bytes(a.row.len(), 48)));
    let mut peak = base;
    budget(base, ctl)?;
    // Convert both the construction peak and the downstream AMD/factor
    // lower bound to an entry limit once, outside the pair-enumeration loop.
    let required = |nz| sum(base, bytes(nz, 48)).max(SparsePlan::minimum_bytes(m, nz, extra));
    budget(required(m), ctl)?;
    let (mut lo, mut hi) = (m, (ctl.max_bytes - base) / 48);
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        let need = required(mid);
        if need != usize::MAX && need <= ctl.max_bytes {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    let budget_limit = lo;
    let entry_limit = max_entries_cutoff.map_or(budget_limit, |cap| budget_limit.min(cap));
    let exceed_err = |count: usize| {
        if count > budget_limit {
            KktError::MemoryBudget {
                required_bytes: required(count),
                limit_bytes: ctl.max_bytes,
            }
        } else {
            failed("normal equations pattern exceeded work cutoff")
        }
    };
    if m > entry_limit {
        return Err(exceed_err(m));
    }
    let (mut rp, mut suffix, mut row_work, mut guaranteed) =
        (vec![0usize; m + 1], vec![1; m], vec![0usize; m], m);
    for j in 0..a.cols {
        if (j & 4095) == 0 {
            check_stop(ctl)?;
        }
        if !dense[j] {
            let end = a.start[j + 1];
            for p in a.start[j]..end {
                let i = a.row[p] as usize;
                let rem = end - p;
                rp[i + 1] += 1;
                row_work[i] = row_work[i].saturating_add(rem);
                // Each suffix gives distinct entries in output column i.
                // A maximum per i is valid even for identical input columns.
                if rem > suffix[i] {
                    guaranteed = sum(guaranteed, rem - suffix[i]);
                    if guaranteed > entry_limit {
                        return Err(exceed_err(guaranteed));
                    }
                    suffix[i] = rem;
                }
            }
        }
    }
    for i in 0..m {
        rp[i + 1] += rp[i];
    }
    check_stop(ctl)?;
    let mut cursor = rp.clone();
    let entries = if NormalRows::is_compact(a) {
        let mut e = vec![(0u32, 0u32); rp[m]];
        for j in 0..a.cols {
            if (j & 4095) == 0 {
                check_stop(ctl)?;
            }
            if !dense[j] {
                for p in a.start[j]..a.start[j + 1] {
                    let r = a.row[p] as usize;
                    e[cursor[r]] = (j as u32, p as u32);
                    cursor[r] += 1;
                }
            }
        }
        NormalEntries::Compact(e)
    } else {
        let mut e = vec![(0usize, 0usize); rp[m]];
        for j in 0..a.cols {
            if (j & 4095) == 0 {
                check_stop(ctl)?;
            }
            if !dense[j] {
                for p in a.start[j]..a.start[j + 1] {
                    let r = a.row[p] as usize;
                    e[cursor[r]] = (j, p);
                    cursor[r] += 1;
                }
            }
        }
        NormalEntries::Wide(e)
    };
    let par_workers =
        if ctl.threads > 1 && m >= 512 && m < u32::MAX as usize && a.row.len() >= 20_000 {
            let mut w = ctl.threads.min(rayon::current_num_threads()).min(m);
            while w > 1 && sum(base, bytes(m, 4 * w)) > ctl.max_bytes {
                w /= 2;
            }
            w
        } else {
            1
        };
    if par_workers > 1 {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        drop(cursor);
        let (next_row, total_entries, failed_budget) =
            (AtomicUsize::new(0), AtomicUsize::new(guaranteed), AtomicBool::new(false));
        const ROW_BATCH: usize = 32;
        let parts: Vec<Vec<(usize, Vec<usize>)>> = (0..par_workers)
            .into_par_iter()
            .map(|_| -> Result<Vec<(usize, Vec<usize>)>, KktError> {
                let (mut marker, mut touched, mut local_cols) =
                    (vec![u32::MAX; m], Vec::new(), Vec::new());
                loop {
                    let start = next_row.fetch_add(ROW_BATCH, Ordering::Relaxed);
                    if start >= m {
                        break;
                    }
                    for i in start..(start + ROW_BATCH).min(m) {
                        check_stop(ctl)?;
                        if failed_budget.load(Ordering::Relaxed) {
                            return Err(exceed_err(entry_limit.saturating_add(1)));
                        }
                        let (max_len, stamp, row_suffix) = (m - i, i as u32, suffix[i]);
                        let mut slack =
                            entry_limit.saturating_sub(total_entries.load(Ordering::Relaxed));
                        touched.clear();
                        touched.push(i);
                        marker[i] = stamp;
                        let mut row_step = 0usize;
                        NormalRows::try_for_each_row(&entries, rp[i]..rp[i + 1], |j, q| {
                            if (row_step & 8191) == 0 && row_step > 0 {
                                check_stop(ctl)?;
                            }
                            row_step += 1;
                            for p in (q + 1)..a.start[j + 1] {
                                let r = a.row[p] as usize;
                                if marker[r] != stamp {
                                    marker[r] = stamp;
                                    touched.push(r);
                                    if touched.len() > row_suffix
                                        && touched.len() - row_suffix > slack
                                    {
                                        let cur = total_entries.load(Ordering::Relaxed);
                                        let count = sum(cur, touched.len() - row_suffix);
                                        if count > entry_limit {
                                            failed_budget.store(true, Ordering::Relaxed);
                                            return Err(exceed_err(count));
                                        }
                                        slack = entry_limit - cur;
                                    }
                                }
                            }
                            Ok(touched.len() == max_len)
                        })?;
                        let delta = touched.len().saturating_sub(row_suffix);
                        if delta > 0 {
                            let count =
                                sum(total_entries.fetch_add(delta, Ordering::Relaxed), delta);
                            if count > entry_limit {
                                failed_budget.store(true, Ordering::Relaxed);
                                return Err(exceed_err(count));
                            }
                        }
                        let col_vec = if touched.len() == max_len {
                            (i..m).collect()
                        } else {
                            touched.sort_unstable();
                            touched.to_vec()
                        };
                        local_cols.push((i, col_vec));
                    }
                }
                Ok(local_cols)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let (mut cols, mut total_nz) = (vec![Vec::new(); m], 0usize);
        for part in parts {
            for (i, col) in part {
                total_nz = sum(total_nz, col.len());
                cols[i] = col;
            }
        }
        peak = sum(base, bytes(total_nz, 48));
        budget(peak, ctl)?;
        let (mut ptr, mut row) = (Vec::with_capacity(m + 1), Vec::new());
        ptr.push(0);
        row.try_reserve(total_nz)
            .map_err(|_| failed("normal pattern allocation failed"))?;
        for col in cols {
            row.extend_from_slice(&col);
            ptr.push(row.len());
        }
        return Ok((
            Pattern { dim: m, ptr, row },
            NormalRows {
                ptr: rp,
                entries,
                row_work,
            },
            peak,
        ));
    }
    let mut marker = cursor;
    marker.fill(usize::MAX);
    let (mut ptr, mut row, mut touched) = (Vec::with_capacity(m + 1), Vec::new(), Vec::new());
    ptr.push(0);
    for i in 0..m {
        if (i & 63) == 0 {
            check_stop(ctl)?;
        }
        guaranteed -= suffix[i];
        let max_len = m - i;
        touched.clear();
        touched.push(i);
        marker[i] = i;
        let mut row_step = 0usize;
        NormalRows::try_for_each_row(&entries, rp[i]..rp[i + 1], |j, q| {
            if (row_step & 8191) == 0 && row_step > 0 {
                check_stop(ctl)?;
            }
            row_step += 1;
            for p in (q + 1)..a.start[j + 1] {
                let r = a.row[p] as usize;
                if marker[r] != i {
                    marker[r] = i;
                    // Later columns still need their longest known suffix.
                    let count = sum(row.len(), sum(touched.len() + 1, guaranteed));
                    if count > entry_limit {
                        return Err(exceed_err(count));
                    }
                    touched.push(r);
                }
            }
            Ok(touched.len() == max_len)
        })?;
        peak = sum(base, bytes(sum(row.len(), touched.len()), 48));
        budget(peak, ctl)?;
        row.try_reserve(touched.len())
            .map_err(|_| failed("normal pattern allocation failed"))?;
        if touched.len() == max_len {
            row.extend(i..m);
        } else {
            touched.sort_unstable();
            row.extend_from_slice(&touched);
        }
        ptr.push(row.len());
    }
    Ok((
        Pattern { dim: m, ptr, row },
        NormalRows {
            ptr: rp,
            entries,
            row_work,
        },
        peak,
    ))
}

/// Sparse normal equations with an optional dense-column Woodbury border.
pub struct NormalEquationsKkt<'a> {
    form: Form<'a>,
    opt: KktOptions,
    solve_state: NormalSolve<'a>,
    rows: NormalRows,
    pattern: AssemblyPattern,
    dest: CompactDest,
    lanes: Vec<AssemblyLane>,
    mega_rows: Vec<usize>,
    is_mega: Vec<bool>,
    mega_scratch: Vec<Vec<f64>>,
    col_major_cols: Vec<u32>,
    col_major_gram: Vec<f64>,
    diagonal_base: Vec<f64>,
    diag: Vec<f64>,
    reg: Reg,
    refinement: Refinement,
    ready: bool,
    prof: KktProf,
}

/// U and W share AMD row order. U keeps the structural sparsity of E_d,
/// sorted by AMD row index for sequential gathers and a contiguous SIMD path
/// when the column covers every row.
struct BorderColumn {
    variable: usize,
    row: Vec<u32>,
    coefficients: Vec<f64>,
    scaled: Vec<f64>,
}
impl BorderColumn {
    #[inline]
    fn dot_n<const K: usize>(&self, xs: [&[f64]; K]) -> [f64; K] {
        let len = self.row.len().min(self.scaled.len());
        let vals = &self.scaled[..len];
        if xs.iter().all(|x| x.len() == len) {
            let (vc, vr) = vals.as_chunks::<4>();
            let x_chunks = xs.map(|x| x.as_chunks::<4>());
            let mut sums = [[0.0_f64; 4]; K];
            for (i, v) in vc.iter().enumerate() {
                for c in 0..K {
                    let a = x_chunks[c].0[i];
                    for lane in 0..4 {
                        sums[c][lane] = v[lane].mul_add(a[lane], sums[c][lane]);
                    }
                }
            }
            let mut out =
                std::array::from_fn(|c| (sums[c][0] + sums[c][1]) + (sums[c][2] + sums[c][3]));
            for (i, &v) in vr.iter().enumerate() {
                for c in 0..K {
                    out[c] += v * x_chunks[c].1[i];
                }
            }
            return out;
        }
        let (rc, rr) = self.row[..len].as_chunks::<4>();
        let (vc, vr) = vals.as_chunks::<4>();
        let mut out = [0.0_f64; K];
        for (r, v) in rc.iter().zip(vc) {
            let idx = [r[0] as usize, r[1] as usize, r[2] as usize, r[3] as usize];
            for c in 0..K {
                let x = xs[c];
                out[c] +=
                    (v[0] * x[idx[0]] + v[1] * x[idx[1]]) + (v[2] * x[idx[2]] + v[3] * x[idx[3]]);
            }
        }
        for (&r, &v) in rr.iter().zip(vr) {
            let i = r as usize;
            for c in 0..K {
                out[c] += v * xs[c][i];
            }
        }
        out
    }

    #[inline]
    fn dot(&self, x: &[f64]) -> f64 {
        self.dot_n([x])[0]
    }
}

/// CSR view of the structural constraint matrix for lock-free row-parallel SpMV.
pub(crate) struct CsrMatrix {
    pub(crate) row_ptr: Vec<usize>,
    pub(crate) col_idx: Vec<u32>,
    pub(crate) value: Vec<f64>,
    /// Precomputed NNZ-balanced `(start_row, end_row)` chunks for skewed rows.
    pub(crate) row_chunks: Vec<(usize, usize)>,
}

impl CsrMatrix {
    /// Decide whether a CSR copy pays off over column-partitioned CSC.
    /// On wide matrices with small `m`, column-partitioned CSC keeps `m`-sized
    /// accumulators in L1/L2 cache, streams length-`n` vectors sequentially,
    /// avoids random gathers on skewed rows, and saves duplicating `A`.
    pub(crate) fn should_build(a: Csc<'_>, threads: usize) -> bool {
        if threads <= 1 || a.row.len() < PARALLEL_SPMV_NNZ {
            return false;
        }
        let avail = threads.min(rayon::current_num_threads());
        if avail <= 1 {
            return false;
        }
        let wide_csc = a.rows <= 32_768
            && a.cols >= a.rows.saturating_mul(4)
            && spmv_row_tasks(a.rows, a.cols, a.row.len(), threads) >= (avail / 2).max(2);
        !wide_csc
    }

    fn build_row_chunks(row_ptr: &[usize], m: usize) -> Vec<(usize, usize)> {
        if m == 0 {
            return Vec::new();
        }
        let nnz = row_ptr[m];
        let target_chunks = 64usize.min(m);
        if nnz == 0 || target_chunks <= 1 {
            return vec![(0, m)];
        }
        let mut chunks = Vec::with_capacity(target_chunks);
        let mut first = 0;
        for k in 1..target_chunks {
            if first >= m {
                break;
            }
            let target = ((nnz as u128 * k as u128) / target_chunks as u128) as usize;
            let end = (row_ptr[first..=m].partition_point(|&p| p < target) + first).max(first + 1);
            let end = end.min(m);
            if end > first {
                chunks.push((first, end));
                first = end;
            }
        }
        if first < m {
            chunks.push((first, m));
        }
        chunks
    }

    #[allow(dead_code)]
    pub(crate) fn from_csc(a: Csc<'_>) -> Self {
        Self::from_csc_checked(a, &Control::default()).expect("uninterrupted CSC->CSR")
    }

    pub(crate) fn from_csc_checked(a: Csc<'_>, ctl: &Control<'_>) -> Result<Self, KktError> {
        check_stop(ctl)?;
        let (m, nnz) = (a.rows, a.row.len());
        let mut row_ptr = vec![0usize; m + 1];
        for (idx, &r) in a.row.iter().enumerate() {
            if (idx & 65_535) == 0 {
                check_stop(ctl)?;
            }
            row_ptr[r as usize + 1] += 1;
        }
        for i in 0..m {
            row_ptr[i + 1] += row_ptr[i];
        }
        check_stop(ctl)?;
        let (mut col_idx, mut value) = (vec![0u32; nnz], vec![0.0_f64; nnz]);
        if ctl.threads > 1 && nnz >= 1_000_000 && m > 0 && m <= 250_000 && a.cols >= 1024 {
            let tasks =
                ctl.threads.min(rayon::current_num_threads()).min(8).min(a.cols / 256).max(1);
            if tasks > 1 {
                let col_chunk = a.cols.div_ceil(tasks);
                let counts: Vec<Vec<usize>> = (0..tasks)
                    .into_par_iter()
                    .map(|t| -> Result<Vec<usize>, KktError> {
                        let start = t * col_chunk;
                        let end = (start + col_chunk).min(a.cols);
                        let mut loc = vec![0usize; m];
                        for j in start..end {
                            if (j - start) & 4095 == 0 {
                                check_stop(ctl)?;
                            }
                            for &r in &a.row[a.start[j]..a.start[j + 1]] {
                                loc[r as usize] += 1;
                            }
                        }
                        Ok(loc)
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                check_stop(ctl)?;
                let mut offsets = vec![vec![0usize; m]; tasks];
                for i in 0..m {
                    let mut cur = row_ptr[i];
                    for t in 0..tasks {
                        offsets[t][i] = cur;
                        cur += counts[t][i];
                    }
                }
                #[derive(Clone, Copy)]
                struct SendColVal {
                    col: *mut u32,
                    val: *mut f64,
                }
                // SAFETY: Every task writes into strictly disjoint row sub-ranges
                // `[offsets[t][r] .. offsets[t][r] + counts[t][r])`.
                unsafe impl Send for SendColVal {}
                unsafe impl Sync for SendColVal {}
                let dst_ptrs = &SendColVal {
                    col: col_idx.as_mut_ptr(),
                    val: value.as_mut_ptr(),
                };
                offsets.into_par_iter().enumerate().try_for_each(
                    |(t, mut cur)| -> Result<(), KktError> {
                        let start = t * col_chunk;
                        let end = (start + col_chunk).min(a.cols);
                        for j in start..end {
                            if (j - start) & 4095 == 0 {
                                check_stop(ctl)?;
                            }
                            for p in a.start[j]..a.start[j + 1] {
                                let r = a.row[p] as usize;
                                let dst = cur[r];
                                unsafe {
                                    *dst_ptrs.col.add(dst) = j as u32;
                                    *dst_ptrs.val.add(dst) = a.value[p];
                                }
                                cur[r] = dst + 1;
                            }
                        }
                        Ok(())
                    },
                )?;
                let row_chunks = Self::build_row_chunks(&row_ptr, m);
                return Ok(Self {
                    row_ptr,
                    col_idx,
                    value,
                    row_chunks,
                });
            }
        }
        let mut cursor = row_ptr[..m].to_vec();
        for j in 0..a.cols {
            if (j & 4095) == 0 {
                check_stop(ctl)?;
            }
            for p in a.start[j]..a.start[j + 1] {
                let r = a.row[p] as usize;
                let dst = cursor[r];
                col_idx[dst] = j as u32;
                value[dst] = a.value[p];
                cursor[r] = dst + 1;
            }
        }
        let row_chunks = Self::build_row_chunks(&row_ptr, m);
        Ok(Self {
            row_ptr,
            col_idx,
            value,
            row_chunks,
        })
    }
}

struct NormalSolve<'a> {
    form: Form<'a>,
    csr: Option<CsrMatrix>,
    par_dy: Vec<Vec<f64>>,
    sparse: SparseFactor,
    dense: Vec<BorderColumn>,
    d: Vec<f64>,
    w: Vec<f64>,
    border_rhs: Vec<f64>,
    border_l: Mat<f64>,
    border_scratch: MemBuffer,
    threads: usize,
}

/// Bound the supernodal solve scratch while reusing each factor block across RHS.
const WOODBURY_BATCH: usize = 32;

struct NormalLayout {
    dense: Vec<usize>,
    extra: usize,
    border_req: StackReq,
    assembly_and_border: f64,
    largest_clique: usize,
    threads: usize,
}

impl NormalLayout {
    fn new(f: Form<'_>, opt: &KktOptions, ctl: &Control<'_>) -> Result<Self, KktError> {
        let mut dense = dense_columns(f, opt);
        let (k, m, threads) = (dense.len(), f.num_rows(), ctl.threads.max(1));
        let border_req =
            dense_llt::cholesky_in_place_scratch::<f64>(k, faer_par(threads), Default::default());
        let dense_nnz: usize =
            dense.iter().map(|&j| f.structural.start[j + 1] - f.structural.start[j]).sum();
        // Budget W and the dense Schur factor before allocating row-sized storage.
        let extra = [
            common_bytes(f),
            bytes(bytes(m, k), 8),
            bytes(bytes(k, k), 16),
            bytes(f.structural.cols, 24),
            bytes(dense_nnz, 20),
            bytes(f.structural.row.len() - dense_nnz, NormalRows::entry_width(f.structural)),
            border_req.unaligned_bytes_required(),
        ]
        .into_iter()
        .fold(0, sum);
        budget(extra, ctl)?;
        dense.sort_unstable();
        let mut excluded = dense.iter().copied().peekable();
        let (mut assembly, mut largest_clique) = (f.logical_row.len() as f64, 0);
        for (j, span) in f.structural.start.windows(2).enumerate() {
            if excluded.next_if_eq(&j).is_none() {
                let deg = span[1] - span[0];
                largest_clique = largest_clique.max(deg);
                let d = deg as f64;
                assembly += d + d * (d + 1.0);
            }
        }
        // W initialization and correction stream the full panel. The Gram
        // products visit every stored border coefficient for each of k RHS.
        let kf = k as f64;
        let assembly_and_border = assembly
            + 3.0 * m as f64 * kf
            + 2.0 * dense_nnz as f64 * (kf + 1.0)
            + kf.powi(3) / 3.0
            + 2.0 * kf.powi(2);
        Ok(Self {
            dense,
            extra,
            border_req,
            assembly_and_border,
            largest_clique,
            threads,
        })
    }

    /// Forward and backward sweeps, one ordinary RHS plus k columns of W.
    fn solve_work(&self, fill: usize) -> f64 {
        4.0 * fill as f64 * (1 + self.dense.len()) as f64
    }

    /// Even perfect ordering must eliminate the largest retained clique.
    /// Outside it each of the remaining columns has at least a diagonal.
    fn lower_bound(&self, m: usize) -> f64 {
        let d = self.largest_clique as f64;
        self.assembly_and_border
            + self.solve_work(m)
            + d * (d + 1.0) * (2.0 * d + 1.0) / 6.0
            + (m as f64 - d)
    }

    /// Analytic upper bound on `A D A^T` lower-triangle entries `nz` such that
    /// `assembly_and_border + nz^2 / m + solve_work(nz) <= cutoff`.
    /// By Cauchy-Schwarz `sum_i c_i^2 >= nz^2 / m` and every entry survives in `L`,
    /// so any pattern exceeding this bound is provably slower than `cutoff`.
    fn max_entries_for_work(&self, m: usize, cutoff: f64) -> usize {
        let rem = cutoff - self.assembly_and_border;
        if rem <= 0.0 || m == 0 {
            return 0;
        }
        let mf = m as f64;
        let solve_coeff = 4.0 * (1 + self.dense.len()) as f64;
        let b = mf * solve_coeff;
        let disc = b * b + 4.0 * mf * rem;
        let root = 0.5 * (-b + disc.sqrt());
        if !root.is_finite() || root <= 0.0 {
            0
        } else if root >= usize::MAX as f64 {
            usize::MAX
        } else {
            (root.floor() as usize).saturating_add(1)
        }
    }
}

struct NormalPlan {
    pattern: Pattern,
    rows: NormalRows,
    sparse: SparsePlan,
}

impl NormalPlan {
    fn analyze(
        f: Form<'_>,
        layout: &NormalLayout,
        enable_mlnd: bool,
        ctl: &Control<'_>,
    ) -> Result<Self, KktError> {
        Self::analyze_bounded(f, layout, None, enable_mlnd, ctl)
    }

    fn analyze_bounded(
        f: Form<'_>,
        layout: &NormalLayout,
        work_cutoff: Option<f64>,
        enable_mlnd: bool,
        ctl: &Control<'_>,
    ) -> Result<Self, KktError> {
        // All original diagonals and the largest clique must reach SparsePlan.
        let m = f.num_rows();
        let d = layout.largest_clique;
        let off_diag =
            (d as u128 * d.saturating_sub(1) as u128 / 2).try_into().unwrap_or(usize::MAX);
        budget(SparsePlan::minimum_bytes(m, sum(m, off_diag), layout.extra), ctl)?;
        let max_entries = work_cutoff.map(|c| layout.max_entries_for_work(m, c));
        if max_entries.is_some_and(|cap| m > cap) {
            return Err(failed("normal equations exceeded work cutoff"));
        }
        let mut is_dense = vec![false; f.structural.cols];
        for &j in &layout.dense {
            is_dense[j] = true;
        }
        let (pattern, rows, pattern_peak) =
            normal_pattern(f, &is_dense, layout.extra, max_entries, ctl)?;
        // Pre-AMD lower bound using the exact column lengths of `A D A^T`.
        let flops_cutoff = work_cutoff.map(|c| {
            let rem = c - layout.assembly_and_border - layout.solve_work(pattern.row.len());
            rem.max(0.0)
        });
        if let Some(limit) = flops_cutoff {
            let pre_flops: f64 = pattern
                .ptr
                .windows(2)
                .map(|w| {
                    let c = (w[1] - w[0]) as f64;
                    c * c
                })
                .sum();
            if pre_flops > limit {
                return Err(failed("normal equations pre-AMD lower bound exceeded cutoff"));
            }
        }
        let mut sparse = SparsePlan::analyze_bounded(
            &pattern,
            layout.extra,
            false,
            amd::Control::default(),
            layout.dense.len().clamp(1, WOODBURY_BATCH),
            flops_cutoff,
            enable_mlnd,
            ctl,
        )?;
        sparse.required = sparse.required.max(pattern_peak);
        Ok(Self {
            pattern,
            rows,
            sparse,
        })
    }

    fn work(&self, layout: &NormalLayout) -> f64 {
        self.sparse.work + layout.solve_work(self.sparse.fill) + layout.assembly_and_border
    }
}

impl<'a> NormalEquationsKkt<'a> {
    pub fn analyze(f: Form<'a>, opt: &KktOptions, ctl: &Control<'_>) -> Result<Self, KktError> {
        validate(f, opt, ctl)?;
        budget(common_bytes(f), ctl)?;
        let layout = NormalLayout::new(f, opt, ctl)?;
        let plan = NormalPlan::analyze(f, &layout, opt.enable_mlnd, ctl)?;
        Self::from_plan(f, opt, ctl, layout, plan)
    }

    fn from_plan(
        f: Form<'a>,
        opt: &KktOptions,
        ctl: &Control<'_>,
        layout: NormalLayout,
        plan: NormalPlan,
    ) -> Result<Self, KktError> {
        check_stop(ctl)?;
        let NormalPlan {
            pattern,
            rows,
            sparse,
        } = plan;
        // Shrink unpermuted row indices to u32 before allocating numeric factors.
        let pattern = AssemblyPattern::from_pattern(pattern);
        let (mut sparse, dest) = sparse.allocate(ctl)?;
        let dest = CompactDest::from_vec(dest, sparse.values.len());
        let (ranges, mega_rows, required) =
            AssemblyLane::layout_compact(&pattern, &rows, sparse.required, ctl);
        sparse.required = required;
        let lanes = AssemblyLane::prepare(&pattern, &ranges);
        let m = f.num_rows();
        let (is_mega, mega_scratch) = if let Some(&first_mega) = mega_rows.first() {
            let mut flags = vec![false; m];
            for &r in &mega_rows {
                flags[r] = true;
            }
            (flags, vec![vec![0.0; m - first_mega]; ranges.len()])
        } else {
            (Vec::new(), Vec::new())
        };
        let NormalLayout {
            dense,
            border_req,
            assembly_and_border,
            threads,
            ..
        } = layout;
        // `col_major_gram` is used only in the 1T path; skip allocating it under MT.
        let (col_major_cols, col_major_gram) = if ctl.threads <= 1
            && m > 0
            && m <= 4_096
            && assembly_and_border >= 10_000_000.0
            && m * m * 8 <= ctl.max_bytes / 16
        {
            let mut excluded = dense.iter().copied().peekable();
            let cols = (0..f.structural.cols)
                .filter(|&j| {
                    excluded.next_if_eq(&j).is_none()
                        && f.structural.start[j] < f.structural.start[j + 1]
                })
                .map(|j| j as u32)
                .collect();
            (cols, vec![0.0_f64; m * m])
        } else {
            (Vec::new(), Vec::new())
        };
        let k = dense.len();
        let mut inverse = vec![0; if k == 0 { 0 } else { m }];
        if k != 0 {
            for (i, &j) in sparse.permutation.iter().enumerate() {
                inverse[j] = i;
            }
        }
        let dense = dense
            .into_iter()
            .map(|j| {
                let range = f.structural.start[j]..f.structural.start[j + 1];
                let mut pairs: Vec<(u32, f64)> = f.structural.row[range.clone()]
                    .iter()
                    .zip(&f.structural.value[range])
                    .map(|(&i, &v)| (inverse[i as usize] as u32, v))
                    .collect();
                pairs.sort_unstable_by_key(|&(r, _)| r);
                let (row, coefficients): (Vec<u32>, Vec<f64>) = pairs.into_iter().unzip();
                let scaled = vec![0.0; row.len()];
                BorderColumn {
                    variable: j,
                    row,
                    coefficients,
                    scaled,
                }
            })
            .collect();
        let csr = if CsrMatrix::should_build(f.structural, threads) {
            Some(CsrMatrix::from_csc_checked(f.structural, ctl)?)
        } else {
            None
        };
        Ok(Self {
            form: f,
            opt: opt.clone(),
            rows,
            pattern,
            dest,
            lanes,
            mega_rows,
            is_mega,
            mega_scratch,
            col_major_cols,
            col_major_gram,
            diagonal_base: vec![0.0; m],
            diag: vec![0.0; f.num_vars()],
            reg: Reg::default(),
            ready: false,
            refinement: Refinement::new(f),
            solve_state: NormalSolve {
                form: f,
                csr,
                par_dy: Vec::new(),
                sparse,
                dense,
                d: vec![0.0; f.num_vars()],
                w: vec![0.0; m * k],
                border_rhs: vec![0.0; k],
                border_l: Mat::zeros(k, k),
                border_scratch: MemBuffer::try_new(border_req)
                    .map_err(|_| failed("border workspace allocation failed"))?,
                threads,
            },
            prof: KktProf {
                kind: "NE",
                ..Default::default()
            },
        })
    }

    fn assemble(&mut self, ctl: &Control<'_>) -> Result<(), KktError> {
        let (a, d) = (self.form.structural, &self.solve_state.d);
        let sparse = &mut self.solve_state.sparse;
        let (values, pattern, rows, dest) =
            (&mut sparse.values, &self.pattern, &self.rows, &self.dest);
        if !self.col_major_gram.is_empty() && ctl.threads <= 1 {
            let (m, gram) = (pattern.dim, &mut self.col_major_gram);
            gram.fill(0.0);
            for (step, &j_u32) in self.col_major_cols.iter().enumerate() {
                if (step & 255) == 0 {
                    check_stop(ctl)?;
                }
                let j = j_u32 as usize;
                let (beg, end) = (a.start[j], a.start[j + 1]);
                let (rows_j, vals_j, dj) = (&a.row[beg..end], &a.value[beg..end], d[j]);
                for p in 0..rows_j.len() {
                    let (rp, scale) = (rows_j[p] as usize, vals_j[p] * dj);
                    let dst = &mut gram[rp * m..rp * m + m];
                    let mut q = p;
                    while q + 4 <= rows_j.len() {
                        for o in 0..4 {
                            dst[rows_j[q + o] as usize] += scale * vals_j[q + o];
                        }
                        q += 4;
                    }
                    while q < rows_j.len() {
                        dst[rows_j[q] as usize] += scale * vals_j[q];
                        q += 1;
                    }
                }
            }
            for i in 0..m {
                let row_slice = &gram[i * m..i * m + m];
                for p in pattern.ptr[i]..pattern.ptr[i + 1] {
                    values[dest.get(p)] = row_slice[pattern.row[p] as usize];
                }
            }
        } else if let [lane] = self.lanes.as_mut_slice() {
            rows.assemble_columns(
                a,
                d,
                pattern,
                0..pattern.dim,
                &mut lane.accumulator,
                None,
                |p, v| values[dest.get(p)] = v,
                ctl,
            )?;
        } else {
            let use_mega_par = ctl.threads > 1 && !self.mega_rows.is_empty();
            let skip_rows = use_mega_par.then_some(self.is_mega.as_slice());
            let assemble = |lane: &mut AssemblyLane| {
                lane.assemble_with_skip(rows, a, d, pattern, skip_rows, ctl)
            };
            // A caller may lower the thread grant between refactorizations.
            // Groups cap the number of live tasks even in a larger Rayon pool.
            let group = self.lanes.len().div_ceil(ctl.threads.max(1));
            if ctl.threads <= 1 {
                self.lanes.iter_mut().try_for_each(assemble)?;
            } else {
                self.lanes
                    .par_chunks_mut(group)
                    .try_for_each(|l| l.iter_mut().try_for_each(assemble))?;
            }
            if ctl.threads > 1 && pattern.row.len() >= PAR_VEC_LEN {
                let dst_send = SendMutFactor {
                    ptr: values.as_mut_ptr(),
                    len: values.len(),
                };
                self.lanes.par_iter().for_each(|lane| {
                    // SAFETY: `dest` is a bijection on `0..values.len()` and each lane
                    // owns a disjoint slice `pattern.ptr[lane.first]..pattern.ptr[lane.end]`.
                    unsafe {
                        dest.scatter_slice_unchecked(
                            pattern.ptr[lane.first],
                            &lane.values,
                            dst_send,
                        );
                    }
                });
            } else {
                for lane in &self.lanes {
                    dest.scatter_slice(pattern.ptr[lane.first], &lane.values, values);
                }
            }
            if use_mega_par {
                let n_workers = self.mega_scratch.len().min(ctl.threads).max(1);
                for &i in &self.mega_rows {
                    check_stop(ctl)?;
                    let (r_start, r_end) = (rows.ptr[i], rows.ptr[i + 1]);
                    let span = pattern.dim - i;
                    let chunk = (r_end - r_start).div_ceil(n_workers);
                    self.mega_scratch[..n_workers].par_iter_mut().enumerate().try_for_each(
                        |(t, acc)| -> Result<(), KktError> {
                            let lo = r_start + t * chunk;
                            let hi = (lo + chunk).min(r_end);
                            if lo < hi {
                                rows.assemble_row_slice(a, d, i, lo..hi, &mut acc[..span], ctl)?;
                            }
                            Ok(())
                        },
                    )?;
                    for p in pattern.ptr[i]..pattern.ptr[i + 1] {
                        let off = pattern.row[p] as usize - i;
                        let mut acc_val = 0.0;
                        for acc in &mut self.mega_scratch[..n_workers] {
                            acc_val += std::mem::take(&mut acc[off]);
                        }
                        values[dest.get(p)] = acc_val;
                    }
                }
            }
        }
        for (&p, &i) in sparse.diagonal_slots.iter().zip(&sparse.permutation) {
            self.diagonal_base[i] = values[p];
        }
        for (k, &r) in self.form.logical_row.iter().enumerate() {
            self.diagonal_base[r as usize] += d[a.cols + k];
        }
        let nonfinite = if ctl.threads > 1 && values.len() >= PAR_VEC_LEN {
            values.par_chunks(16_384).any(|c| c.iter().any(|v| !v.is_finite()))
                || self.diagonal_base.iter().any(|v| !v.is_finite())
        } else {
            values.iter().chain(&self.diagonal_base).any(|v| !v.is_finite())
        };
        if nonfinite {
            return Err(failed("nonfinite normal equations"));
        }
        Ok(())
    }
}

impl NormalSolve<'_> {
    fn build_border(&mut self, ctl: &Control<'_>) -> Result<(), KktError> {
        let (m, k) = (self.form.num_rows(), self.dense.len());
        if k == 0 {
            return Ok(());
        }
        for (panel, columns) in self
            .w
            .chunks_mut(m * k.min(WOODBURY_BATCH))
            .zip(self.dense.chunks_mut(WOODBURY_BATCH))
        {
            check_stop(ctl)?;
            for (w, col) in panel.chunks_exact_mut(m).zip(columns.iter_mut()) {
                if col.row.len() < m {
                    w.fill(0.0);
                }
                let root = self.d[col.variable].sqrt();
                for ((&r, &a), v) in col.row.iter().zip(&col.coefficients).zip(&mut col.scaled) {
                    *v = a * root;
                    w[r as usize] = *v;
                }
            }
            self.sparse.numeric.solve(panel, m, columns.len());
        }
        // Stream one W column at a time; compute only the lower triangle of the
        // symmetric Gram matrix (dense_llt reads only the lower triangle).
        if ctl.threads > 1 && k >= 16 {
            let (dense, w_all) = (&self.dense, &self.w);
            self.border_l.par_col_iter_mut().enumerate().try_for_each(
                |(c, mut col_out)| -> Result<(), KktError> {
                    check_stop(ctl)?;
                    let w = &w_all[c * m..(c + 1) * m];
                    for (off, col) in dense[c..].iter().enumerate() {
                        let v = col.dot(w);
                        if !v.is_finite() {
                            return Err(failed("nonfinite Woodbury Schur complement"));
                        }
                        col_out[c + off] = v;
                    }
                    Ok(())
                },
            )?;
        } else {
            let mut c = 0;
            while c + 4 <= k {
                check_stop(ctl)?;
                let ws = std::array::from_fn::<_, 4, _>(|o| &self.w[(c + o) * m..(c + o + 1) * m]);
                for (off, col) in self.dense[c..].iter().enumerate() {
                    let (r, vs) = (c + off, col.dot_n(ws));
                    if vs.iter().any(|v| !v.is_finite()) {
                        return Err(failed("nonfinite Woodbury Schur complement"));
                    }
                    for o in 0..4 {
                        if r >= c + o {
                            self.border_l[(r, c + o)] = vs[o];
                        }
                    }
                }
                c += 4;
            }
            for col_idx in c..k {
                check_stop(ctl)?;
                let w = &self.w[col_idx * m..(col_idx + 1) * m];
                for (off, col) in self.dense[col_idx..].iter().enumerate() {
                    let v = col.dot(w);
                    if !v.is_finite() {
                        return Err(failed("nonfinite Woodbury Schur complement"));
                    }
                    self.border_l[(col_idx + off, col_idx)] = v;
                }
            }
        }
        for c in 0..k {
            self.border_l[(c, c)] += 1.0;
        }
        dense_llt::cholesky_in_place(
            self.border_l.as_mut(),
            Default::default(),
            faer_par(self.threads),
            MemStack::new(&mut self.border_scratch),
            Default::default(),
        )
        .map_err(|e| failed(format!("Woodbury Schur LLT: {e:?}")))?;
        Ok(())
    }

    fn direct(
        &mut self,
        rx: &[f64],
        ry: &[f64],
        dx: &mut [f64],
        dy: &mut [f64],
        ctl: &Control<'_>,
    ) -> Result<f64, KktError> {
        let (a, m, d_vec) = (self.form.structural, dy.len(), &self.d);
        if ctl.threads > 1
            && let Some(ref csr) = self.csr
        {
            let dy_send = SendMutFactor {
                ptr: dy.as_mut_ptr(),
                len: dy.len(),
            };
            csr.row_chunks.par_iter().try_for_each(|&(r0, r1)| -> Result<(), KktError> {
                check_stop(ctl)?;
                // SAFETY: `csr.row_chunks` partitions `0..m` into disjoint ranges.
                let dy_ch = unsafe { dy_send.slice_mut(r0, r1) };
                for (off, out) in dy_ch.iter_mut().enumerate() {
                    let i = r0 + off;
                    let mut acc = ry[i];
                    let (s, e) = (csr.row_ptr[i], csr.row_ptr[i + 1]);
                    for (&j, &v) in csr.col_idx[s..e].iter().zip(&csr.value[s..e]) {
                        acc = v.mul_add(d_vec[j as usize] * rx[j as usize], acc);
                    }
                    *out = acc;
                }
                Ok(())
            })?;
        } else {
            dy.copy_from_slice(ry);
            let row_tasks = spmv_row_tasks(m, a.cols, a.row.len(), ctl.threads);
            let accum_cols =
                |cols: std::ops::Range<usize>, dst: &mut [f64]| -> Result<(), KktError> {
                    for (off, j) in cols.enumerate() {
                        if (off & 1023) == 0 {
                            check_stop(ctl)?;
                        }
                        let scale = d_vec[j] * rx[j];
                        if scale != 0.0 {
                            let (s, e) = (a.start[j], a.start[j + 1]);
                            for (&i, &v) in a.row[s..e].iter().zip(&a.value[s..e]) {
                                dst[i as usize] += v * scale;
                            }
                        }
                    }
                    Ok(())
                };
            if row_tasks > 1 {
                let chunk_cols = a.cols.div_ceil(row_tasks);
                let n_chunks = a.cols.div_ceil(chunk_cols);
                if self.par_dy.len() < n_chunks {
                    self.par_dy.resize_with(n_chunks, || vec![0.0; m]);
                }
                self.par_dy[..n_chunks].par_iter_mut().enumerate().try_for_each(
                    |(task, loc)| -> Result<(), KktError> {
                        loc.fill(0.0);
                        let start = task * chunk_cols;
                        accum_cols(start..(start + chunk_cols).min(a.cols), loc)
                    },
                )?;
                for loc in &self.par_dy[..n_chunks] {
                    for (dst, &src) in dy.iter_mut().zip(loc) {
                        *dst += src;
                    }
                }
            } else {
                accum_cols(0..a.cols, dy)?;
            }
        }
        for (k, &r) in self.form.logical_row.iter().enumerate() {
            let j = a.cols + k;
            dy[r as usize] += d_vec[j] * rx[j];
        }
        check_stop(ctl)?;
        let y = &mut self.sparse.rhs;
        for (v, &i) in y.iter_mut().zip(&self.sparse.permutation) {
            *v = dy[i];
        }
        let t_tri = ipm_profile_enabled().then(Instant::now);
        self.sparse.numeric.solve(y, m, 1);
        let tri_secs = t_tri.map_or(0.0, |t| t.elapsed().as_secs_f64());
        let (k, t) = (self.dense.len(), &mut self.border_rhs);
        if ctl.threads > 1 && k >= 16 && m >= 4_096 {
            let y_ref: &[f64] = y;
            t.par_iter_mut().zip(&self.dense).for_each(|(v, col)| *v = col.dot(y_ref));
        } else {
            for (v, col) in t.iter_mut().zip(&self.dense) {
                *v = col.dot(y);
            }
        }
        for i in 0..k {
            for j in 0..i {
                t[i] -= self.border_l[(i, j)] * t[j];
            }
            t[i] /= self.border_l[(i, i)];
        }
        for i in (0..k).rev() {
            for j in i + 1..k {
                t[i] -= self.border_l[(j, i)] * t[j];
            }
            t[i] /= self.border_l[(i, i)];
        }
        if k != 0 {
            // Keep the output tile in L1 across border columns. Each W slice
            // is contiguous and each row sees corrections in the same order.
            const TILE_ROWS: usize = 1024;
            let (w_all, t_ref): (&[f64], &[f64]) = (&self.w, t);
            let apply_tile = |(tile, ys): (usize, &mut [f64])| -> Result<(), KktError> {
                check_stop(ctl)?;
                let first = tile * TILE_ROWS;
                for (w, &v) in w_all.chunks_exact(m).zip(t_ref) {
                    for (yi, &wi) in ys.iter_mut().zip(&w[first..]) {
                        *yi -= wi * v;
                    }
                }
                Ok(())
            };
            if ctl.threads > 1 && k >= 16 && m >= 4_096 {
                y.par_chunks_mut(TILE_ROWS).enumerate().try_for_each(apply_tile)?;
            } else {
                y.chunks_mut(TILE_ROWS).enumerate().try_for_each(apply_tile)?;
            }
        }
        for (&v, &i) in y.iter().zip(&self.sparse.permutation) {
            dy[i] = v;
        }
        let (dx_struct, dx_log) = dx.split_at_mut(a.cols);
        let recover = |base: usize, out_ch: &mut [f64]| {
            for (off, out) in out_ch.iter_mut().enumerate() {
                let j = base + off;
                let (s, e) = (a.start[j], a.start[j + 1]);
                let mut v = -rx[j];
                for (&i, &val) in a.row[s..e].iter().zip(&a.value[s..e]) {
                    v += val * dy[i as usize];
                }
                *out = d_vec[j] * v;
            }
        };
        if ctl.threads > 1 && a.row.len() >= PARALLEL_SPMV_NNZ {
            let chunk_cols = (dx_struct.len()
                / (ctl.threads.min(rayon::current_num_threads()) * 4))
                .clamp(64, 4096);
            dx_struct
                .par_chunks_mut(chunk_cols)
                .enumerate()
                .for_each(|(ci, ch)| recover(ci * chunk_cols, ch));
        } else {
            recover(0, dx_struct);
        }
        for ((out, &r), (&d, &row)) in dx_log
            .iter_mut()
            .zip(&rx[a.cols..])
            .zip(self.d[a.cols..].iter().zip(self.form.logical_row))
        {
            *out = d * (dy[row as usize] - r);
        }
        Ok(tri_secs)
    }
}

fn validate_solve_ready(required: usize, ready: bool, ctl: &Control<'_>) -> Result<(), KktError> {
    budget(required, ctl)?;
    if !ready {
        return Err(failed("refactor must succeed before solve"));
    }
    Ok(())
}

fn validate_rhs(
    f: Form<'_>,
    rx: &[f64],
    ry: &[f64],
    dx: &[f64],
    dy: &[f64],
    ctl: &Control<'_>,
) -> Result<(), KktError> {
    check_stop(ctl)?;
    if rx.len() != f.num_vars()
        || dx.len() != rx.len()
        || ry.len() != f.num_rows()
        || dy.len() != ry.len()
    {
        return Err(failed("invalid Newton RHS or output dimensions"));
    }
    let bad = if ctl.threads > 1 && rx.len() >= PAR_VEC_LEN {
        rx.par_chunks(16_384).any(|c| c.iter().any(|v| !v.is_finite()))
            || ry.iter().any(|v| !v.is_finite())
    } else {
        rx.iter().chain(ry).any(|v| !v.is_finite())
    };
    if bad {
        return Err(failed("invalid Newton RHS or output dimensions"));
    }
    Ok(())
}

impl NewtonSystem for NormalEquationsKkt<'_> {
    fn refactor(
        &mut self,
        h: &[f64],
        reg: Reg,
        ctl: &Control<'_>,
    ) -> Result<FactorStats, KktError> {
        self.ready = false;
        budget(self.solve_state.sparse.required, ctl)?;
        diagonal_par(h, &mut self.diag, reg, ctl.threads)?;
        let inv_ok = if ctl.threads > 1 && self.diag.len() >= PAR_VEC_LEN {
            let w = ctl.threads.min(rayon::current_num_threads()).max(1);
            let chunk = (self.diag.len() / (w * 4)).clamp(1024, 16_384);
            self.solve_state.d.par_chunks_mut(chunk).zip(self.diag.par_chunks(chunk)).all(
                |(d_ch, v_ch)| {
                    for (d, &v) in d_ch.iter_mut().zip(v_ch) {
                        *d = 1.0 / v;
                        if !d.is_finite() || *d <= 0.0 {
                            return false;
                        }
                    }
                    true
                },
            )
        } else {
            let mut ok = true;
            for (d, &v) in self.solve_state.d.iter_mut().zip(&self.diag) {
                *d = 1.0 / v;
                if !d.is_finite() || *d <= 0.0 {
                    ok = false;
                    break;
                }
            }
            ok
        };
        if !inv_ok {
            return Err(failed("normal equations require a positive finite inverse diagonal"));
        }
        let t_asm = Instant::now();
        self.assemble(ctl)?;
        self.prof.t_assemble += t_asm.elapsed().as_secs_f64();
        let state = &mut self.solve_state;
        let t_fac = Instant::now();
        let (changed, retried) =
            state.sparse.regularize(0, |i| self.diagonal_base[i] + reg.dual, ctl)?;
        self.prof.t_factor += t_fac.elapsed().as_secs_f64();
        self.prof.n_factor_retries += usize::from(retried);
        let t_brd = Instant::now();
        state.build_border(ctl)?;
        self.prof.t_border += t_brd.elapsed().as_secs_f64();
        self.prof.n_refactor += 1;
        (self.reg, self.ready) = (reg, true);
        Ok(FactorStats {
            nnz_l: state.sparse.nnz_l,
            factor_flops: state.sparse.factor_flops,
            pivot_perturbations: changed,
            used_woodbury: !state.dense.is_empty(),
            used_augmented: false,
        })
    }

    fn solve(
        &mut self,
        rx: &[f64],
        ry: &[f64],
        dx: &mut [f64],
        dy: &mut [f64],
        ctl: &Control<'_>,
    ) -> Result<SolveStats, KktError> {
        validate_solve_ready(self.solve_state.sparse.required, self.ready, ctl)?;
        refine(
            self.form,
            &self.diag,
            self.reg,
            &self.opt,
            rx,
            ry,
            dx,
            dy,
            ctl,
            &mut self.refinement,
            |rx, ry, dx, dy| self.solve_state.direct(rx, ry, dx, dy, ctl).map(|_| ()),
        )
    }

    fn solve_direct(
        &mut self,
        rx: &[f64],
        ry: &[f64],
        dx: &mut [f64],
        dy: &mut [f64],
        ctl: &Control<'_>,
    ) -> Result<(), KktError> {
        validate_solve_ready(self.solve_state.sparse.required, self.ready, ctl)?;
        validate_rhs(self.form, rx, ry, dx, dy, ctl)?;
        let t_dir = Instant::now();
        let r = self.solve_state.direct(rx, ry, dx, dy, ctl);
        self.prof.t_direct += t_dir.elapsed().as_secs_f64();
        if let Ok(tri) = r {
            self.prof.t_direct_tri += tri;
        }
        self.prof.n_direct += 1;
        r.map(|_| ())
    }
}

/// Mapping produced by analytically eliminating degree-0 (empty) and degree-1
/// (singleton structural + all logical slack) variables from the augmented KKT
/// matrix. Eliminating a degree-1 variable `j` with single entry `(r, a)` adds
/// `+a^2 / D_j > 0` to row `r`'s dual diagonal with zero fill-in, preserving the
/// exact quasi-definite Schur complement and inertia.
struct AugReduction {
    /// Original structural column indices retained in the reduced KKT matrix (`len >= 2`).
    kept_cols: Vec<u32>,
    /// Original structural column indices with zero nonzeros (`len == 0`).
    elim_empty: Vec<u32>,
    /// Original structural singleton columns `(col_j, row_r, coeff_a)` (`len == 1`).
    elim_single: Vec<(u32, u32, f64)>,
    /// Column pointers of the unpermuted reduced lower-triangle pattern.
    ptr: Vec<usize>,
}

struct AugSolveState<'a> {
    form: Form<'a>,
    sparse: SparseFactor,
    kept_cols: Vec<u32>,
    elim_empty: Vec<u32>,
    elim_single: Vec<(u32, u32, f64)>,
    empty_inv_d: Vec<f64>,
    single_inv_d: Vec<f64>,
    logical_inv_d: Vec<f64>,
    dual_diag_base: Vec<f64>,
    dual_rhs: Vec<f64>,
}

impl AugSolveState<'_> {
    fn direct_sparse(
        &mut self,
        rx: &[f64],
        ry: &[f64],
        dx: &mut [f64],
        dy: &mut [f64],
        ctl: &Control<'_>,
    ) -> Result<f64, KktError> {
        let n_kept = self.kept_cols.len();
        let m = ry.len();
        let n_struct = self.form.structural.cols;
        let dim = n_kept + m;
        self.dual_rhs.copy_from_slice(ry);
        for (&(j, r, a), &inv) in self.elim_single.iter().zip(&self.single_inv_d) {
            self.dual_rhs[r as usize] += a * rx[j as usize] * inv;
        }
        for (k, (&r, &inv)) in self.form.logical_row.iter().zip(&self.logical_inv_d).enumerate() {
            self.dual_rhs[r as usize] += rx[n_struct + k] * inv;
        }
        for (v, &idx) in self.sparse.rhs.iter_mut().zip(&self.sparse.permutation) {
            *v = if idx < n_kept {
                rx[self.kept_cols[idx] as usize]
            } else {
                self.dual_rhs[idx - n_kept]
            };
        }
        let t_tri = ipm_profile_enabled().then(Instant::now);
        self.sparse.numeric.solve(&mut self.sparse.rhs, dim, 1);
        let tri = t_tri.map_or(0.0, |t| t.elapsed().as_secs_f64());
        for (&v, &idx) in self.sparse.rhs.iter().zip(&self.sparse.permutation) {
            if idx < n_kept {
                dx[self.kept_cols[idx] as usize] = v;
            } else {
                dy[idx - n_kept] = v;
            }
        }
        for (&j, &inv) in self.elim_empty.iter().zip(&self.empty_inv_d) {
            dx[j as usize] = -rx[j as usize] * inv;
        }
        for (&(j, r, a), &inv) in self.elim_single.iter().zip(&self.single_inv_d) {
            dx[j as usize] = a.mul_add(dy[r as usize], -rx[j as usize]) * inv;
        }
        for (k, (&r, &inv)) in self.form.logical_row.iter().zip(&self.logical_inv_d).enumerate() {
            dx[n_struct + k] = (dy[r as usize] - rx[n_struct + k]) * inv;
        }
        check_stop(ctl)?;
        Ok(tri)
    }
}

/// Sparse signed quasi-definite system, analytically eliminating degree-0/1
/// variables (all logical slacks and structural singletons) before factorization.
pub struct AugmentedKkt<'a> {
    form: Form<'a>,
    opt: KktOptions,
    state: AugSolveState<'a>,
    diag: Vec<f64>,
    reg: Reg,
    refinement: Refinement,
    ready: bool,
    prof: KktProf,
}

impl<'a> AugmentedKkt<'a> {
    pub fn analyze(f: Form<'a>, opt: &KktOptions, ctl: &Control<'_>) -> Result<Self, KktError> {
        validate(f, opt, ctl)?;
        let plan = Self::plan(f, opt.enable_mlnd, ctl)?;
        Self::from_plan(f, opt, ctl, plan)
    }

    fn plan(
        f: Form<'_>,
        enable_mlnd: bool,
        ctl: &Control<'_>,
    ) -> Result<(SparsePlan, AugReduction), KktError> {
        let a = f.structural;
        let m = f.num_rows();
        let mut kept_cols = Vec::with_capacity(a.cols);
        let mut elim_empty = Vec::new();
        let mut elim_single = Vec::new();
        let mut kept_nnz = 0usize;
        for j in 0..a.cols {
            if (j & 4095) == 0 {
                check_stop(ctl)?;
            }
            let (s, e) = (a.start[j], a.start[j + 1]);
            match e - s {
                0 => elim_empty.push(j as u32),
                1 => elim_single.push((j as u32, a.row[s], a.value[s])),
                len => {
                    kept_cols.push(j as u32);
                    kept_nnz += len;
                }
            }
        }
        let n_kept = kept_cols.len();
        let dim = n_kept.checked_add(m).ok_or_else(|| failed("KKT dimension overflow"))?;
        let nnz = sum(dim, kept_nnz);
        budget(SparsePlan::minimum_bytes(dim, nnz, common_bytes(f)), ctl)?;
        let (mut ptr, mut row) = (Vec::with_capacity(dim + 1), Vec::with_capacity(nnz));
        ptr.push(0);
        for (k, &orig_j) in kept_cols.iter().enumerate() {
            if (k & 1023) == 0 {
                check_stop(ctl)?;
            }
            row.push(k);
            let j = orig_j as usize;
            for &r in &a.row[a.start[j]..a.start[j + 1]] {
                row.push(n_kept + r as usize);
            }
            ptr.push(row.len());
        }
        for i in 0..m {
            if (i & 4095) == 0 {
                check_stop(ctl)?;
            }
            row.push(n_kept + i);
            ptr.push(row.len());
        }
        check_stop(ctl)?;
        let pattern = Pattern { dim, ptr, row };
        let mut ordering = amd::Control::default();
        if m > n_kept.saturating_add(n_kept / 2) && n_kept > 0 {
            // AMD puts dense vertices last on both sides of the bipartite
            // graph. Scale its degree cutoff to the structural side while
            // keeping a reasonable floor (1.5) so medium-degree columns are
            // not lumped into a giant dense root clique.
            ordering.dense = (2.0 * (n_kept as f64 / dim as f64).sqrt()).clamp(1.5, 3.0);
        }
        let mut row_has_slack = vec![false; m];
        for &(_, r, _) in &elim_single {
            row_has_slack[r as usize] = true;
        }
        for &r in f.logical_row {
            row_has_slack[r as usize] = true;
        }
        let mut sparse = SparsePlan::analyze_augmented(
            &pattern,
            common_bytes(f),
            ordering,
            n_kept,
            &row_has_slack,
            enable_mlnd,
            ctl,
        )?;
        // Account for per-refactor Schur elimination of degree-0/1 columns.
        let n_elim = elim_empty.len() + elim_single.len() + f.logical_row.len();
        sparse.work += 3.0 * n_elim as f64;
        let reduction = AugReduction {
            kept_cols,
            elim_empty,
            elim_single,
            ptr: pattern.ptr,
        };
        Ok((sparse, reduction))
    }

    fn from_plan(
        f: Form<'a>,
        opt: &KktOptions,
        ctl: &Control<'_>,
        (plan, red): (SparsePlan, AugReduction),
    ) -> Result<Self, KktError> {
        let a = f.structural;
        let (mut sparse, dest) = plan.allocate(ctl)?;
        // Off-diagonal coefficients never depend on the IPM iterate.
        for (k, &orig_j) in red.kept_cols.iter().enumerate() {
            if (k & 4095) == 0 {
                check_stop(ctl)?;
            }
            let j = orig_j as usize;
            for (p, &v) in (red.ptr[k] + 1..).zip(&a.value[a.start[j]..a.start[j + 1]]) {
                sparse.values[dest[p]] = v;
            }
        }
        let m = f.num_rows();
        let n = f.num_vars();
        let state = AugSolveState {
            form: f,
            sparse,
            empty_inv_d: vec![0.0; red.elim_empty.len()],
            single_inv_d: vec![0.0; red.elim_single.len()],
            logical_inv_d: vec![0.0; f.logical_row.len()],
            kept_cols: red.kept_cols,
            elim_empty: red.elim_empty,
            elim_single: red.elim_single,
            dual_diag_base: vec![0.0; m],
            dual_rhs: vec![0.0; m],
        };
        Ok(Self {
            form: f,
            opt: opt.clone(),
            state,
            diag: vec![0.0; n],
            reg: Reg::default(),
            refinement: Refinement::new(f),
            ready: false,
            prof: KktProf {
                kind: "AUG",
                ..Default::default()
            },
        })
    }
}

impl NewtonSystem for AugmentedKkt<'_> {
    fn refactor(
        &mut self,
        h: &[f64],
        reg: Reg,
        ctl: &Control<'_>,
    ) -> Result<FactorStats, KktError> {
        self.ready = false;
        budget(self.state.sparse.required, ctl)?;
        diagonal_par(h, &mut self.diag, reg, ctl.threads)?;
        let n_struct = self.form.structural.cols;
        let n_kept = self.state.kept_cols.len();
        self.state.dual_diag_base.fill(0.0);
        let mut elim_changed = 0usize;
        #[inline]
        fn safe_inv_d(d: f64, changed: &mut usize) -> f64 {
            if d > 0.0 {
                d.recip()
            } else {
                *changed += 1;
                (1e-12_f64).recip()
            }
        }
        for (&j, inv_out) in self.state.elim_empty.iter().zip(&mut self.state.empty_inv_d) {
            *inv_out = safe_inv_d(self.diag[j as usize], &mut elim_changed);
        }
        for (&(j, r, a), inv_out) in self.state.elim_single.iter().zip(&mut self.state.single_inv_d)
        {
            let inv = safe_inv_d(self.diag[j as usize], &mut elim_changed);
            *inv_out = inv;
            self.state.dual_diag_base[r as usize] += a * a * inv;
        }
        for (k, (&r, inv_out)) in
            self.form.logical_row.iter().zip(&mut self.state.logical_inv_d).enumerate()
        {
            let inv = safe_inv_d(self.diag[n_struct + k], &mut elim_changed);
            *inv_out = inv;
            self.state.dual_diag_base[r as usize] += inv;
        }
        if self.state.dual_diag_base.iter().any(|v| !v.is_finite()) {
            return Err(failed("nonfinite reduced augmented diagonal"));
        }
        let t_fac = Instant::now();
        let kept_cols = &self.state.kept_cols;
        let diag = &self.diag;
        let dual_base = &self.state.dual_diag_base;
        let (changed, retried) = self.state.sparse.regularize(
            n_kept,
            |i| {
                if i < n_kept {
                    -diag[kept_cols[i] as usize]
                } else {
                    reg.dual + dual_base[i - n_kept]
                }
            },
            ctl,
        )?;
        self.prof.t_factor += t_fac.elapsed().as_secs_f64();
        let total_changed = changed + elim_changed;
        self.prof.n_factor_retries += usize::from(retried);
        self.prof.n_refactor += 1;
        (self.reg, self.ready) = (reg, true);
        Ok(FactorStats {
            nnz_l: self.state.sparse.nnz_l,
            factor_flops: self.state.sparse.factor_flops,
            pivot_perturbations: total_changed,
            used_woodbury: false,
            used_augmented: true,
        })
    }

    fn solve(
        &mut self,
        rx: &[f64],
        ry: &[f64],
        dx: &mut [f64],
        dy: &mut [f64],
        ctl: &Control<'_>,
    ) -> Result<SolveStats, KktError> {
        validate_solve_ready(self.state.sparse.required, self.ready, ctl)?;
        let state = &mut self.state;
        refine(
            self.form,
            &self.diag,
            self.reg,
            &self.opt,
            rx,
            ry,
            dx,
            dy,
            ctl,
            &mut self.refinement,
            |rx, ry, dx, dy| state.direct_sparse(rx, ry, dx, dy, ctl).map(|_| ()),
        )
    }

    fn solve_direct(
        &mut self,
        rx: &[f64],
        ry: &[f64],
        dx: &mut [f64],
        dy: &mut [f64],
        ctl: &Control<'_>,
    ) -> Result<(), KktError> {
        validate_solve_ready(self.state.sparse.required, self.ready, ctl)?;
        validate_rhs(self.form, rx, ry, dx, dy, ctl)?;
        let t_dir = Instant::now();
        let tri = self.state.direct_sparse(rx, ry, dx, dy, ctl)?;
        self.prof.t_direct_tri += tri;
        self.prof.t_direct += t_dir.elapsed().as_secs_f64();
        self.prof.n_direct += 1;
        Ok(())
    }
}

/// The correction doubles as the candidate iterate, so a rejected step
/// leaves the last accepted output intact without saving a second copy.
/// Precomputed row/column 1-norms of `A` supply the Arioli–Demmel–Duff (1989)
/// normwise fallback scale for exact-zero equations without per-solve overhead.
struct Refinement {
    /// Primal residual scratch (`n`).
    ex: Vec<f64>,
    /// Dual residual scratch (`m`).
    ey: Vec<f64>,
    /// Candidate primal iterate (`n`).
    cx: Vec<f64>,
    /// Candidate dual iterate (`m`).
    cy: Vec<f64>,
    /// Componentwise dual denominator scratch (`m`).
    row_scale: Vec<f64>,
    /// Matrix row 1-norms `||A_{i,:}||_1` including logical slacks (`m`).
    row_l1: Vec<f64>,
    /// Matrix column 1-norms `||A_{:,j}||_1` for structural columns (`a.cols`).
    col_l1: Vec<f64>,
}
impl Refinement {
    fn new(f: Form<'_>) -> Self {
        let (n, m, a) = (f.num_vars(), f.num_rows(), f.structural);
        let mut row_l1 = vec![0.0; m];
        let mut col_l1 = vec![0.0; a.cols];
        for j in 0..a.cols {
            let mut c_sum = 0.0_f64;
            for p in a.start[j]..a.start[j + 1] {
                let v = a.value[p].abs();
                c_sum += v;
                row_l1[a.row[p] as usize] += v;
            }
            col_l1[j] = c_sum;
        }
        for &r in f.logical_row {
            row_l1[r as usize] += 1.0;
        }
        Self {
            ex: vec![0.0; n],
            ey: vec![0.0; m],
            cx: vec![0.0; n],
            cy: vec![0.0; m],
            row_scale: vec![0.0; m],
            row_l1,
            col_l1,
        }
    }
}

/// Arioli–Demmel–Duff (1989) threshold below which an equation's componentwise
/// scale `|b_i| + (|M| |x|)_i` represents pure floating-point dust on an
/// exact-zero component; such equations use the row/column normwise backward
/// error `|r_i| / norm_scale` so `1e-32 / 1e-32 = 1.0` noise cannot abort
/// iterative refinement or make refinement depend on SpMV summation order.
const ZERO_SCALE_TAU: f64 = 100.0 * f64::EPSILON;

#[inline]
fn backward_error(r: f64, scale: f64, norm_scale: f64) -> f64 {
    if !r.is_finite() || !scale.is_finite() || !norm_scale.is_finite() {
        f64::INFINITY
    } else if scale == 0.0 {
        r.abs()
    } else if scale > ZERO_SCALE_TAU * norm_scale {
        r.abs() / scale
    } else {
        r.abs() / norm_scale
    }
}

/// Componentwise backward error of both blocks (with Arioli–Demmel–Duff
/// normwise fallback on machine-noise zero equations), including all dense columns.
#[allow(clippy::too_many_arguments)]
fn residual(
    f: Form<'_>,
    diag: &[f64],
    reg: Reg,
    rx: &[f64],
    ry: &[f64],
    dx: &[f64],
    dy: &[f64],
    ex: &mut [f64],
    ey: &mut [f64],
    sy: &mut [f64],
    row_l1: &[f64],
    col_l1: &[f64],
    ctl: &Control<'_>,
) -> Result<f64, KktError> {
    let mut dx_inf = 0.0_f64;
    for &v in dx {
        let a = v.abs();
        if !a.is_finite() {
            return Ok(f64::INFINITY);
        }
        if a > dx_inf {
            dx_inf = a;
        }
    }
    let mut dy_inf = 0.0_f64;
    for &v in dy {
        let a = v.abs();
        if !a.is_finite() {
            return Ok(f64::INFINITY);
        }
        if a > dy_inf {
            dy_inf = a;
        }
    }
    for i in 0..ry.len() {
        ey[i] = (-reg.dual).mul_add(dy[i], ry[i]);
        sy[i] = ry[i].abs() + (reg.dual * dy[i]).abs();
    }
    let (a, m) = (f.structural, ry.len());
    let eval_chunk = |base: usize,
                      ex_ch: &mut [f64],
                      ey_dst: &mut [f64],
                      sy_dst: &mut [f64]|
     -> Result<f64, KktError> {
        let mut loc_worst = 0.0_f64;
        for (off, ex_j) in ex_ch.iter_mut().enumerate() {
            if off % 256 == 0 {
                check_stop(ctl)?;
            }
            let j = base + off;
            let mut r = diag[j].mul_add(dx[j], rx[j]);
            let base_scale = rx[j].abs() + (diag[j] * dx[j]).abs();
            let mut scale = base_scale;
            for p in a.start[j]..a.start[j + 1] {
                let (i, v) = (a.row[p] as usize, a.value[p]);
                r = (-v).mul_add(dy[i], r);
                ey_dst[i] = (-v).mul_add(dx[j], ey_dst[i]);
                scale += (v * dy[i]).abs();
                sy_dst[i] += (v * dx[j]).abs();
            }
            *ex_j = r;
            let norm_scale = base_scale + col_l1[j] * dy_inf;
            loc_worst = loc_worst.max(backward_error(r, scale, norm_scale));
        }
        Ok(loc_worst)
    };
    let row_tasks = spmv_row_tasks(m, a.cols, a.row.len(), ctl.threads);
    let mut worst = if row_tasks > 1 {
        let chunk_cols = a.cols.div_ceil(row_tasks);
        let partials = ex[..a.cols]
            .par_chunks_mut(chunk_cols)
            .enumerate()
            .map(|(ci, ex_ch)| -> Result<(Vec<f64>, Vec<f64>, f64), KktError> {
                let (mut ey_loc, mut sy_loc) = (vec![0.0; m], vec![0.0; m]);
                let w = eval_chunk(ci * chunk_cols, ex_ch, &mut ey_loc, &mut sy_loc)?;
                Ok((ey_loc, sy_loc, w))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut w = 0.0_f64;
        for (ey_loc, sy_loc, lw) in &partials {
            w = w.max(*lw);
            for (dst, &src) in ey.iter_mut().zip(ey_loc) {
                *dst += src;
            }
            for (dst, &src) in sy.iter_mut().zip(sy_loc) {
                *dst += src;
            }
        }
        w
    } else {
        eval_chunk(0, &mut ex[..a.cols], ey, sy)?
    };
    for (k, &row_idx) in f.logical_row.iter().enumerate() {
        let (j, i) = (a.cols + k, row_idx as usize);
        let r = diag[j].mul_add(dx[j], rx[j]) - dy[i];
        let base_scale = rx[j].abs() + (diag[j] * dx[j]).abs();
        let scale = base_scale + dy[i].abs();
        let norm_scale = base_scale + dy_inf;
        ey[i] -= dx[j];
        sy[i] += dx[j].abs();
        ex[j] = r;
        worst = worst.max(backward_error(r, scale, norm_scale));
    }
    let reg_dy_inf = reg.dual * dy_inf;
    for i in 0..m {
        let norm_scale = ry[i].abs() + reg_dy_inf + row_l1[i] * dx_inf;
        worst = worst.max(backward_error(ey[i], sy[i], norm_scale));
    }
    Ok(worst)
}

#[allow(clippy::too_many_arguments)]
fn refine(
    f: Form<'_>,
    diag: &[f64],
    reg: Reg,
    opt: &KktOptions,
    rx: &[f64],
    ry: &[f64],
    dx: &mut [f64],
    dy: &mut [f64],
    ctl: &Control<'_>,
    work: &mut Refinement,
    mut direct: impl FnMut(&[f64], &[f64], &mut [f64], &mut [f64]) -> Result<(), KktError>,
) -> Result<SolveStats, KktError> {
    validate_rhs(f, rx, ry, dx, dy, ctl)?;
    direct(rx, ry, dx, dy)?;
    let Refinement {
        ex,
        ey,
        cx,
        cy,
        row_scale,
        row_l1,
        col_l1,
    } = work;
    let mut error = residual(f, diag, reg, rx, ry, dx, dy, ex, ey, row_scale, row_l1, col_l1, ctl)?;
    let mut steps = 0;
    while error > opt.refinement_tol && steps < opt.max_refinement_steps {
        check_stop(ctl)?;
        direct(ex, ey, cx, cy)?;
        for (c, &x) in cx.iter_mut().zip(dx.iter()) {
            *c += x;
        }
        for (c, &y) in cy.iter_mut().zip(dy.iter()) {
            *c += y;
        }
        let next = residual(f, diag, reg, rx, ry, cx, cy, ex, ey, row_scale, row_l1, col_l1, ctl)?;
        steps += 1;
        if next >= error {
            break;
        }
        dx.copy_from_slice(cx);
        dy.copy_from_slice(cy);
        error = next;
    }
    if error > opt.refinement_tol {
        return Err(KktError::InaccurateSolve { residual: error });
    }
    Ok(SolveStats {
        refinement_steps: steps,
        max_residual: error,
    })
}

/// Symbolic estimates for the formulation selected under the caller's memory grant.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct KktProbeSummary {
    pub selected_augmented: bool,
    /// Structural entries in the sparse triangular factor, including its diagonal.
    pub nnz_factor: usize,
    /// Sparse factorization FLOPs estimated as the sum of squared factor column
    /// lengths. The selection score also charges indexing, assembly and solves.
    pub estimated_flops: f64,
    /// Conservative peak byte estimate used by the solver's budget checks,
    /// including symbolic analysis, numeric workspace and any Woodbury panel.
    pub estimated_bytes: usize,
    /// Columns handled by the selected Woodbury border (zero for augmented).
    pub dense_cols: usize,
}

impl KktProbeSummary {
    /// Estimate effective factorization throughput (FLOP/s) from arithmetic
    /// intensity (`flops / nnz_factor`) and thread count.
    ///
    /// Sparse simplicial factors (`flops <= 64 * nnz_factor`) are memory-bound
    /// and single-threaded, staying at a conservative 2.5 GFLOP/s.
    /// Supernodal BLAS-3 factors scale along a deterministic roofline with
    /// arithmetic intensity (up to dense GEMM rates) and sub-linearly with
    /// thread count (`threads^0.65` weighted by front size).
    pub fn estimated_throughput_flops_per_sec(&self, threads: usize) -> f64 {
        const SPARSE_FLOPS_PER_SEC: f64 = 2.5e9;
        if !uses_blocked_factor(self.estimated_flops, self.nnz_factor) {
            return SPARSE_FLOPS_PER_SEC;
        }
        let excess = (self.estimated_flops / self.nnz_factor.max(1) as f64 - 64.0).max(0.0);
        const SUPERNODAL_BASE_1T: f64 = 4.0e9;
        const SUPERNODAL_PEAK_1T: f64 = 40.0e9;
        const INTENSITY_RIDGE: f64 = 2_400.0;
        let base_1t = SUPERNODAL_BASE_1T
            + (SUPERNODAL_PEAK_1T - SUPERNODAL_BASE_1T) * (excess / (excess + INTENSITY_RIDGE));
        let t = threads.max(1);
        if t == 1 {
            return base_1t;
        }
        let par_fraction = excess / (excess + 1_000.0);
        base_1t * (1.0 + par_fraction * ((t as f64).powf(0.65) - 1.0))
    }

    /// Forecast one numeric factorization from the ordered pattern for a given thread count.
    pub fn estimated_factor_seconds_for_threads(&self, threads: usize) -> f64 {
        self.estimated_flops / self.estimated_throughput_flops_per_sec(threads)
    }

    /// Forecast one numeric factorization from the ordered pattern (1 thread).
    pub fn estimated_factor_seconds(&self) -> f64 {
        self.estimated_factor_seconds_for_threads(1)
    }
}

fn uses_blocked_factor(flops: f64, fill: usize) -> bool {
    flops > 64.0 * fill as f64 || (fill >= 250_000 && flops > 36.0 * fill as f64)
}

enum KktPlan {
    Normal(NormalLayout, NormalPlan),
    Augmented((SparsePlan, AugReduction)),
}

fn log_sparse_plan(tag: &str, p: &SparsePlan, work: f64, dt: f64) {
    let (kind, n_sn, mean_w) = match &p.symbolic {
        PlannedCholesky::Simplicial { .. } => ("Simp", 0, 1.0),
        PlannedCholesky::Supernodal(s) => {
            ("SupN", s.n_supernodes(), p.input.dim as f64 / s.n_supernodes().max(1) as f64)
        }
    };
    eprintln!(
        "  [KKT plan {tag}] dim={} fill={} flops={:.2e} flops/fill={:.1} {kind}(sn={n_sn},w={mean_w:.1}) thr={} work={:.2e} dt={:.3}s",
        p.input.dim,
        p.fill,
        p.factor_flops,
        p.factor_flops / p.fill.max(1) as f64,
        p.threads,
        work,
        dt
    );
}

fn select_plan(f: Form<'_>, opt: &KktOptions, ctl: &Control<'_>) -> Result<KktPlan, KktError> {
    validate(f, opt, ctl)?;
    let prof = ipm_profile_enabled();
    if prof {
        let a = f.structural;
        let mut rdeg = vec![0usize; f.num_rows()];
        for &r in a.row {
            rdeg[r as usize] += 1;
        }
        let (max_rdeg, r50, r100, r200) = (
            rdeg.iter().copied().max().unwrap_or(0),
            rdeg.iter().filter(|&&d| d >= 50).count(),
            rdeg.iter().filter(|&&d| d >= 100).count(),
            rdeg.iter().filter(|&&d| d >= 200).count(),
        );
        let max_cdeg = a.start.windows(2).map(|w| w[1] - w[0]).max().unwrap_or(0);
        eprintln!(
            "  [KKT form] m={} n_struct={} n_log={} nnz={} max_rdeg={} (r>=50:{}, r>=100:{}, r>=200:{}) max_cdeg={} ctl_thr={}",
            f.num_rows(),
            a.cols,
            f.logical_row.len(),
            a.row.len(),
            max_rdeg,
            r50,
            r100,
            r200,
            max_cdeg,
            ctl.threads
        );
    }
    if opt.formulation == KktFormulation::Augmented {
        return AugmentedKkt::plan(f, opt.enable_mlnd, ctl).map(KktPlan::Augmented);
    }
    budget(common_bytes(f), ctl)?;
    let layout = match NormalLayout::new(f, opt, ctl) {
        Ok(layout) => layout,
        Err(KktError::Interrupted) => return Err(KktError::Interrupted),
        Err(e) if opt.formulation == KktFormulation::NormalEquations => return Err(e),
        Err(_) => return AugmentedKkt::plan(f, opt.enable_mlnd, ctl).map(KktPlan::Augmented),
    };
    if prof {
        eprintln!(
            "  [KKT layout] dense_cols={} largest_clique={} ne_lb={:.2e}",
            layout.dense.len(),
            layout.largest_clique,
            layout.lower_bound(f.num_rows())
        );
    }
    if opt.formulation == KktFormulation::NormalEquations {
        let t0 = Instant::now();
        let ne = NormalPlan::analyze(f, &layout, opt.enable_mlnd, ctl)?;
        if prof {
            log_sparse_plan("NE(forced)", &ne.sparse, ne.work(&layout), t0.elapsed().as_secs_f64());
        }
        return Ok(KktPlan::Normal(layout, ne));
    }
    // On very wide matrices (e.g. set-cover 10k x 1.1M, stat96v2 28k x 941k) where
    // NormalLayout already succeeded without a heavy dense-column border, running
    // AMD on the (m + n)-dimensional augmented graph can burn hundreds of seconds
    // only to lose to NormalEquations. Skip AugmentedKkt::plan directly.
    if f.num_vars() >= 50_000
        && f.num_vars() >= f.num_rows().saturating_mul(8)
        && layout.dense.len() <= 64
    {
        match NormalPlan::analyze(f, &layout, opt.enable_mlnd, ctl) {
            Ok(ne) => return Ok(KktPlan::Normal(layout, ne)),
            Err(KktError::Interrupted) => return Err(KktError::Interrupted),
            Err(_) => {}
        }
    }
    // On wide sparse-column matrices (no dense-column border, tiny max clique <= 24,
    // and significantly more structural columns than rows — e.g. `bab6`, `neos-873061`),
    // NormalEquations has a much smaller dimension than Augmented and analyzes rapidly.
    // Analyze NE first; if its factor fill stays within 2x of the zero-fill augmented
    // input size and FLOPs are modest, skip the multi-second Augmented AMD ordering.
    if layout.dense.is_empty()
        && layout.largest_clique <= 24
        && f.num_rows() >= 5_000
        && f.structural.cols >= f.num_rows().saturating_add(f.num_rows() / 2)
    {
        let t_ne = Instant::now();
        match NormalPlan::analyze(f, &layout, opt.enable_mlnd, ctl) {
            Ok(ne) => {
                let aug_min_nnz = f
                    .num_rows()
                    .saturating_add(f.structural.cols)
                    .saturating_add(f.structural.row.len());
                let ne_work = ne.work(&layout);
                if prof {
                    log_sparse_plan(
                        "NE(wide-sparse)",
                        &ne.sparse,
                        ne_work,
                        t_ne.elapsed().as_secs_f64(),
                    );
                }
                if ne.sparse.fill <= aug_min_nnz.saturating_mul(2)
                    && ne.sparse.factor_flops <= 1.5e9
                {
                    if prof {
                        eprintln!("  [KKT select] WINNER=NE (wide sparse-col fast path)");
                    }
                    return Ok(KktPlan::Normal(layout, ne));
                }
            }
            Err(KktError::Interrupted) => return Err(KktError::Interrupted),
            Err(_) => {}
        }
    }
    let aug_mult =
        if opt.augmented_cost_multiplier.is_finite() && opt.augmented_cost_multiplier > 0.0 {
            opt.augmented_cost_multiplier
        } else {
            1.0
        };
    // When both threads and memory budget are ample, analyze Augmented and
    // NormalEquations symbolic plans concurrently so AMD orderings overlap.
    // Skip speculative parallel NE analysis on tall-skinny or high-clique
    // matrices (e.g. `sorrell3` 169k x 1024): Augmented finishes quickly and
    // `layout.lower_bound(m) > aug_work` short-circuits NE without burning
    // seconds inside an uninterruptible dense-clique AMD ordering.
    let speculatively_join = ctl.threads >= 4
        && ctl.max_bytes >= (4usize << 30)
        && f.num_rows() >= 10_000
        && f.num_rows() <= f.structural.cols.saturating_add(f.structural.cols / 2)
        && layout.largest_clique < 128
        && layout.assembly_and_border < 20_000_000.0;
    if speculatively_join {
        let half_ctl = Control {
            max_bytes: ctl.max_bytes / 2,
            ..*ctl
        };
        let t_both = Instant::now();
        let (aug_res, ne_res) = rayon::join(
            || AugmentedKkt::plan(f, opt.enable_mlnd, &half_ctl),
            || NormalPlan::analyze(f, &layout, opt.enable_mlnd, &half_ctl),
        );
        if matches!(aug_res, Err(KktError::Interrupted))
            || matches!(ne_res, Err(KktError::Interrupted))
            || ctl.is_stopped()
        {
            return Err(KktError::Interrupted);
        }
        if let (Ok(aug), Ok(ne)) = (aug_res, ne_res) {
            let (dt, aug_work, ne_work) = (
                t_both.elapsed().as_secs_f64(),
                aug.0.augmented_work() * aug_mult,
                ne.work(&layout),
            );
            if prof {
                log_sparse_plan("AUG(par)", &aug.0, aug_work, dt);
                log_sparse_plan("NE(par)", &ne.sparse, ne_work, dt);
                eprintln!(
                    "  [KKT select] WINNER={}",
                    if ne_work <= aug_work { "NE" } else { "AUG" }
                );
            }
            return Ok(if ne_work <= aug_work {
                KktPlan::Normal(layout, ne)
            } else {
                KktPlan::Augmented(aug)
            });
        }
    }
    let t_aug = Instant::now();
    let aug = match AugmentedKkt::plan(f, opt.enable_mlnd, ctl) {
        Ok(plan) => plan,
        Err(KktError::Interrupted) => return Err(KktError::Interrupted),
        Err(_) => {
            let ne = NormalPlan::analyze(f, &layout, opt.enable_mlnd, ctl)?;
            return Ok(KktPlan::Normal(layout, ne));
        }
    };
    let aug_work = aug.0.augmented_work() * aug_mult;
    if prof {
        log_sparse_plan("AUG", &aug.0, aug_work, t_aug.elapsed().as_secs_f64());
    }
    if layout.lower_bound(f.num_rows()) > aug_work {
        if prof {
            eprintln!("  [KKT select] WINNER=AUG (ne_lb > aug_work)");
        }
        return Ok(KktPlan::Augmented(aug));
    }
    // Charge the retained augmented plan against the grant. If that prevents
    // comparing two individually feasible plans, release it and retry NE with
    // the full budget. Only rebuild AS if it ultimately wins.
    let remaining = Control {
        max_bytes: ctl.max_bytes - aug.0.required,
        ..*ctl
    };
    let t_ne = Instant::now();
    let mut normal =
        NormalPlan::analyze_bounded(f, &layout, Some(aug_work), opt.enable_mlnd, &remaining);
    if matches!(&normal, Err(KktError::MemoryBudget { required_bytes, .. }) if *required_bytes > ctl.max_bytes)
    {
        if prof {
            eprintln!("  [KKT select] WINNER=AUG (NE over budget)");
        }
        return Ok(KktPlan::Augmented(aug));
    }
    let mut retained = Some(aug);
    if matches!(normal, Err(KktError::MemoryBudget { .. })) {
        drop(retained.take());
        normal = NormalPlan::analyze_bounded(f, &layout, Some(aug_work), opt.enable_mlnd, ctl);
    }
    if prof {
        match &normal {
            Ok(ne) => {
                log_sparse_plan("NE", &ne.sparse, ne.work(&layout), t_ne.elapsed().as_secs_f64())
            }
            Err(e) => eprintln!(
                "  [KKT plan NE] pruned/failed ({e:?}) dt={:.3}s",
                t_ne.elapsed().as_secs_f64()
            ),
        }
    }
    match normal {
        Ok(ne) if ne.work(&layout) <= aug_work => {
            if prof {
                eprintln!("  [KKT select] WINNER=NE");
            }
            drop(retained);
            Ok(KktPlan::Normal(layout, ne))
        }
        Err(KktError::Interrupted) => Err(KktError::Interrupted),
        other => {
            if prof {
                eprintln!("  [KKT select] WINNER=AUG");
            }
            drop(other);
            check_stop(ctl)?;
            Ok(KktPlan::Augmented(match retained {
                Some(plan) => plan,
                None => AugmentedKkt::plan(f, opt.enable_mlnd, ctl)?,
            }))
        }
    }
}

/// Owned symbolic KKT plan returned by Step-0 probing so the router can reuse
/// the exact AMD ordering and symbolic factorization without recomputing them.
pub struct ProbedKkt {
    pub summary: KktProbeSummary,
    plan: KktPlan,
}

/// Probe the ordered KKT pattern and retain the owned symbolic plan for reuse.
pub fn probe_kkt_plan(
    f: Form<'_>,
    opt: &KktOptions,
    ctl: &Control<'_>,
) -> Result<ProbedKkt, KktError> {
    let plan = select_plan(f, opt, ctl)?;
    let (sparse, selected_augmented, estimated_bytes, dense_cols) = match &plan {
        KktPlan::Normal(layout, ne) => {
            let (_, _, req) = AssemblyLane::layout(&ne.pattern, &ne.rows, ne.sparse.required, ctl);
            (&ne.sparse, false, req, layout.dense.len())
        }
        KktPlan::Augmented((sparse, _)) => (sparse, true, sparse.required, 0),
    };
    check_stop(ctl)?;
    Ok(ProbedKkt {
        summary: KktProbeSummary {
            selected_augmented,
            nnz_factor: sparse.fill,
            estimated_flops: sparse.factor_flops,
            estimated_bytes,
            dense_cols,
        },
        plan,
    })
}

fn materialize_plan<'a>(
    f: Form<'a>,
    opt: &KktOptions,
    ctl: &Control<'_>,
    plan: KktPlan,
) -> Result<Box<dyn NewtonSystem + 'a>, KktError> {
    check_stop(ctl)?;
    match plan {
        KktPlan::Normal(layout, ne) => {
            Ok(Box::new(NormalEquationsKkt::from_plan(f, opt, ctl, layout, ne)?))
        }
        KktPlan::Augmented(as_plan) => Ok(Box::new(AugmentedKkt::from_plan(f, opt, ctl, as_plan)?)),
    }
}

/// Materialize a previously probed symbolic KKT plan without redoing AMD or
/// symbolic Cholesky analysis.
pub fn materialize_kkt<'a>(
    f: Form<'a>,
    opt: &KktOptions,
    ctl: &Control<'_>,
    probed: ProbedKkt,
) -> Result<Box<dyn NewtonSystem + 'a>, KktError> {
    materialize_plan(f, opt, ctl, probed.plan)
}

pub fn probe_kkt_cost(
    f: Form<'_>,
    opt: &KktOptions,
    ctl: &Control<'_>,
) -> Result<KktProbeSummary, KktError> {
    Ok(probe_kkt_plan(f, opt, ctl)?.summary)
}

/// Select and materialize the Newton system using the same cost model as the probe.
pub fn analyze_kkt<'a>(
    f: Form<'a>,
    opt: &KktOptions,
    ctl: &Control<'_>,
) -> Result<Box<dyn NewtonSystem + 'a>, KktError> {
    let plan = select_plan(f, opt, ctl)?;
    materialize_plan(f, opt, ctl, plan)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;
    use std::time::{Duration, Instant};

    // Count only this test thread; the Rust test harness runs other cases in
    // parallel. Leave argument construction and the dense oracle outside.
    mod allocations {
        use std::alloc::{GlobalAlloc, Layout, System};
        use std::cell::Cell;

        thread_local! {
            static CALLS: Cell<Option<usize>> = const { Cell::new(None) };
            static SIZE: Cell<Option<usize>> = const { Cell::new(None) };
        }
        struct CountingAllocator;
        #[global_allocator]
        static ALLOCATOR: CountingAllocator = CountingAllocator;

        fn record(size: usize) {
            CALLS.with(|v| {
                if let Some(n) = v.get()
                    && SIZE.get().is_none_or(|wanted| size == wanted)
                {
                    v.set(Some(n + 1));
                }
            });
        }

        // Delegate every operation, including zeroing and resizing, to the
        // same system allocator with exactly the caller's pointer and layout.
        unsafe impl GlobalAlloc for CountingAllocator {
            unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
                record(layout.size());
                unsafe { System.alloc(layout) }
            }
            unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
                record(layout.size());
                unsafe { System.alloc_zeroed(layout) }
            }
            unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
                record(size);
                unsafe { System.realloc(ptr, layout, size) }
            }
            unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
                unsafe { System.dealloc(ptr, layout) }
            }
        }

        pub fn count<T>(run: impl FnOnce() -> T) -> (T, usize) {
            CALLS.set(Some(0));
            let result = run();
            (result, CALLS.replace(None).unwrap())
        }

        pub fn count_size<T>(size: usize, run: impl FnOnce() -> T) -> (T, usize) {
            SIZE.set(Some(size));
            let counted = count(run);
            SIZE.set(None);
            counted
        }
    }

    struct Problem {
        m: usize,
        ptr: Vec<usize>,
        row: Vec<u32>,
        val: Vec<f64>,
        logical: Vec<u32>,
    }
    impl Problem {
        fn new(m: usize, columns: &[Vec<(u32, f64)>], logical: Vec<u32>) -> Self {
            let mut p = Self {
                m,
                ptr: vec![0],
                row: Vec::new(),
                val: Vec::new(),
                logical,
            };
            for c in columns {
                for &(r, v) in c {
                    p.row.push(r);
                    p.val.push(v);
                }
                p.ptr.push(p.row.len());
            }
            p
        }
        fn form(&self) -> Form<'_> {
            Form {
                structural: Csc {
                    rows: self.m,
                    cols: self.ptr.len() - 1,
                    start: &self.ptr,
                    row: &self.row,
                    value: &self.val,
                },
                logical_row: &self.logical,
                b: &[],
                c: &[],
                lower: &[],
                upper: &[],
                offset: 0.0,
            }
        }
    }

    fn compare(
        system: &mut dyn NewtonSystem,
        f: Form<'_>,
        h: &[f64],
        reg: Reg,
        ctl: &Control<'_>,
    ) -> f64 {
        let mut max_error = 0.0_f64;
        let mut oracle = crate::test_oracle::DenseOracleNewton::from_form(f);
        system.refactor(h, reg, ctl).unwrap();
        oracle.refactor(h, reg, ctl).unwrap();
        for seed in 1..=3 {
            let rx: Vec<_> = (0..f.num_vars()).map(|j| ((j * 17 + seed) as f64).sin()).collect();
            let ry: Vec<_> = (0..f.num_rows()).map(|i| ((i * 7 + seed) as f64).cos()).collect();
            let mut dx = vec![0.0; rx.len()];
            let mut dy = vec![0.0; ry.len()];
            let mut ox = dx.clone();
            let mut oy = dy.clone();
            let stats = system.solve(&rx, &ry, &mut dx, &mut dy, ctl).unwrap();
            oracle.solve(&rx, &ry, &mut ox, &mut oy, ctl).unwrap();
            let norm = ox.iter().chain(&oy).fold(0.0_f64, |a, v| a.max(v.abs()));
            let error = dx
                .iter()
                .chain(&dy)
                .zip(ox.iter().chain(&oy))
                .fold(0.0_f64, |a, (x, y)| a.max((x - y).abs()));
            max_error = max_error.max(error);
            assert!(error / norm.max(f64::MIN_POSITIVE) < 1e-10, "relative error {}", error / norm);
            assert!(stats.max_residual <= KktOptions::default().refinement_tol);
            assert!(stats.refinement_steps <= KktOptions::default().max_refinement_steps);
            // Independently verify the signed equations, rather than trusting
            // either backend's residual statistic.
            let mut ax = vec![0.0; rx.len()];
            let mut ay = vec![0.0; ry.len()];
            for j in 0..rx.len() {
                ax[j] = -(h[j] + reg.primal) * dx[j];
                column(f, j, |i, v| {
                    ax[j] += v * dy[i];
                    ay[i] += v * dx[j];
                });
            }
            for i in 0..ry.len() {
                ay[i] += reg.dual * dy[i];
            }
            for (a, b) in ax.iter().chain(&ay).zip(rx.iter().chain(&ry)) {
                assert!((a - b).abs() < 1e-9 * (1.0 + b.abs()));
            }
        }
        max_error
    }

    fn factor_rows(sparse: &SparseFactor) -> &[usize] {
        match &sparse.numeric.symbolic {
            SymbolicCholeskyRaw::Simplicial(s) => s.row_idx(),
            SymbolicCholeskyRaw::Supernodal(s) => s.row_idx(),
        }
    }

    #[test]
    fn both_formulations_match_oracle_and_reuse_symbolic_analysis() {
        let ctl = Control::default();
        let opt = KktOptions::default();
        for m in 1..=9 {
            let columns: Vec<_> = (0..m + 3)
                .map(|j| {
                    (0..m)
                        .filter(|i| (i * 7 + j * 3) % 4 != 0)
                        .map(|i| (i as u32, ((i * 13 + j * 5 + 1) as f64).sin()))
                        .collect()
                })
                .collect();
            let p = Problem::new(m, &columns, (0..m as u32).collect());
            let f = p.form();
            let mut ne = NormalEquationsKkt::analyze(f, &opt, &ctl).unwrap();
            let mut aug = AugmentedKkt::analyze(f, &opt, &ctl).unwrap();
            let ne_pattern = factor_rows(&ne.solve_state.sparse).to_vec();
            let aug_pattern = factor_rows(&aug.state.sparse).to_vec();
            for round in 0..3 {
                let h: Vec<_> =
                    (0..f.num_vars()).map(|j| 0.2 + (j + round * 3) as f64 / 7.0).collect();
                let reg = if round == 0 {
                    Reg {
                        primal: 0.0,
                        dual: 0.0,
                    }
                } else {
                    Reg::default()
                };
                compare(&mut ne, f, &h, reg, &ctl);
                compare(&mut aug, f, &h, reg, &ctl);
                assert_eq!(factor_rows(&ne.solve_state.sparse), ne_pattern);
                assert_eq!(factor_rows(&aug.state.sparse), aug_pattern);
            }
        }
    }

    #[test]
    fn woodbury_multiple_dense_columns_match_oracle_with_refactors() {
        let m = 64;
        let mut columns: Vec<Vec<_>> = (0..m).map(|i| vec![(i as u32, 1.5)]).collect();
        columns.push((0..m).map(|i| (i as u32, 1.0 + (i as f64).sin() * 0.2)).collect());
        columns.push((0..m).map(|i| (i as u32, (i as f64 * 0.3).cos())).collect());
        let p = Problem::new(m, &columns, (0..m as u32).step_by(3).collect());
        let f = p.form();
        let ctl = Control::default();
        let opt = KktOptions::default();
        let mut ne = NormalEquationsKkt::analyze(f, &opt, &ctl).unwrap();
        assert_eq!(ne.solve_state.dense.len(), 2);
        assert_eq!(ne.pattern.row.len(), m, "border must not create a row clique");
        let mut aug = AugmentedKkt::analyze(f, &opt, &ctl).unwrap();
        let mut no_border = NormalEquationsKkt::analyze(
            f,
            &KktOptions {
                enable_woodbury: false,
                ..opt
            },
            &ctl,
        )
        .unwrap();
        assert_eq!(no_border.pattern.row.len(), m * (m + 1) / 2);
        for round in 0..3 {
            let h: Vec<_> = (0..f.num_vars()).map(|j| 0.5 + ((j + round) % 7) as f64).collect();
            assert!(ne.refactor(&h, Reg::default(), &ctl).unwrap().used_woodbury);
            compare(&mut ne, f, &h, Reg::default(), &ctl);
            compare(&mut no_border, f, &h, Reg::default(), &ctl);
            compare(&mut aug, f, &h, Reg::default(), &ctl);
        }
    }

    #[test]
    fn dense_column_supplies_rank_missing_from_sparse_remainder() {
        let columns = vec![
            vec![],
            (0..48).map(|i| (i, 1.0 + i as f64 / 48.0)).collect(),
        ];
        let p = Problem::new(48, &columns, vec![]);
        let f = p.form();
        let opt = KktOptions::default();
        let ctl = Control::default();
        let mut ne = NormalEquationsKkt::analyze(f, &opt, &ctl).unwrap();
        let mut aug = AugmentedKkt::analyze(f, &opt, &ctl).unwrap();
        let reg = Reg {
            primal: 1e-4,
            dual: 0.1,
        };
        assert_eq!(ne.solve_state.dense.len(), 1);
        compare(&mut ne, f, &[1.0, 2.0], reg, &ctl);
        compare(&mut aug, f, &[1.0, 2.0], reg, &ctl);
    }

    #[test]
    fn dependent_rows_and_empty_columns_match_oracle() {
        let p = Problem::new(
            4,
            &[vec![(0, 1.0), (1, 2.0)], vec![], vec![(0, -2.0), (1, -4.0)]],
            vec![2, 2],
        );
        let f = p.form();
        let ctl = Control::default();
        let opt = KktOptions::default();
        let reg = Reg {
            primal: 0.01,
            dual: 0.01,
        };
        let h = vec![1.0; f.num_vars()];
        compare(&mut NormalEquationsKkt::analyze(f, &opt, &ctl).unwrap(), f, &h, reg, &ctl);
        compare(&mut AugmentedKkt::analyze(f, &opt, &ctl).unwrap(), f, &h, reg, &ctl);
    }

    #[test]
    fn logical_columns_only_update_diagonals() {
        let p = Problem::new(3, &[], vec![0, 1, 1, 2]);
        let f = p.form();
        let ctl = Control::default();
        let opt = KktOptions::default();
        let mut ne = NormalEquationsKkt::analyze(f, &opt, &ctl).unwrap();
        assert_eq!(ne.pattern.row, [0, 1, 2]);
        compare(&mut ne, f, &[1.0, 2.0, 3.0, 4.0], Reg::default(), &ctl);
        compare(
            &mut AugmentedKkt::analyze(f, &opt, &ctl).unwrap(),
            f,
            &[1.0, 2.0, 3.0, 4.0],
            Reg::default(),
            &ctl,
        );
    }

    #[test]
    fn dense_detection_respects_jump_and_cap() {
        let opt = KktOptions::default();
        let dense: Vec<_> = (0..50).map(|i| (i, 1.0)).collect();
        let p = Problem::new(50, &[vec![(0, 1.0)], dense.clone()], vec![]);
        assert_eq!(dense_columns(p.form(), &opt), [1]);
        let no_jump = Problem::new(50, &[dense.clone(), dense.clone()], vec![]);
        assert!(dense_columns(no_jump.form(), &opt).is_empty());
        let mut cols = vec![vec![(0, 1.0)]];
        cols.extend(vec![dense.clone(); 1000]);
        assert_eq!(dense_columns(Problem::new(50, &cols, vec![]).form(), &opt).len(), 1000);
        cols.push(dense);
        assert!(dense_columns(Problem::new(50, &cols, vec![]).form(), &opt).is_empty());
        let boundary =
            Problem::new(40, &[vec![(0, 1.0)], (0..40).map(|i| (i, 1.0)).collect()], vec![]);
        assert!(dense_columns(boundary.form(), &opt).is_empty());
    }

    #[test]
    fn memory_budget_rejects_analysis_and_later_operations() {
        let p = Problem::new(3, &[vec![(0, 1.0), (1, 2.0), (2, 1.0)]], vec![0, 1, 2]);
        let f = p.form();
        let tiny = Control {
            max_bytes: 1,
            ..Control::default()
        };
        let opt = KktOptions::default();
        assert!(matches!(
            NormalEquationsKkt::analyze(f, &opt, &tiny),
            Err(KktError::MemoryBudget { .. })
        ));
        assert!(matches!(
            AugmentedKkt::analyze(f, &opt, &tiny),
            Err(KktError::MemoryBudget { .. })
        ));
        assert!(matches!(analyze_kkt(f, &opt, &tiny), Err(KktError::MemoryBudget { .. })));
        let ctl = Control::default();
        for formulation in [KktFormulation::NormalEquations, KktFormulation::Augmented] {
            let opt = KktOptions {
                formulation,
                ..opt.clone()
            };
            let mut kkt = analyze_kkt(f, &opt, &ctl).unwrap();
            assert!(matches!(
                kkt.refactor(&[1.0; 4], Reg::default(), &tiny),
                Err(KktError::MemoryBudget { .. })
            ));
            kkt.refactor(&[1.0; 4], Reg::default(), &ctl).unwrap();
            assert!(matches!(
                kkt.solve(&[1.0; 4], &[1.0; 3], &mut [0.0; 4], &mut [0.0; 3], &tiny),
                Err(KktError::MemoryBudget { .. })
            ));
        }
        let normal = NormalEquationsKkt::analyze(f, &opt, &ctl).unwrap();
        let limit = Control {
            max_bytes: normal.solve_state.sparse.required - 1,
            ..Control::default()
        };
        assert!(matches!(
            NormalEquationsKkt::analyze(f, &opt, &limit),
            Err(KktError::MemoryBudget { .. })
        ));
    }

    #[test]
    fn rejects_woodbury_panel_that_exceeds_budget() {
        let p = Problem::new(64, &[vec![(0, 1.0)], (0..64).map(|i| (i, 1.0)).collect()], vec![]);
        let ctl = Control {
            max_bytes: common_bytes(p.form()) + 8 * 64 - 1,
            ..Control::default()
        };
        assert!(matches!(
            NormalEquationsKkt::analyze(p.form(), &KktOptions::default(), &ctl),
            Err(KktError::MemoryBudget { .. })
        ));
    }

    #[test]
    fn cancellation_and_expired_deadline_are_honored() {
        let p = Problem::new(1, &[vec![(0, 1.0)]], vec![]);
        let f = p.form();
        let flag = AtomicBool::new(true);
        let stopped = Control {
            cancel: Cancel::new(&flag),
            ..Control::default()
        };
        let expired = Control {
            deadline: Some(Instant::now() - Duration::from_secs(1)),
            ..Control::default()
        };
        for ctl in [&stopped, &expired] {
            assert!(matches!(
                analyze_kkt(f, &KktOptions::default(), ctl),
                Err(KktError::Interrupted)
            ));
            for formulation in [KktFormulation::NormalEquations, KktFormulation::Augmented] {
                let opt = KktOptions {
                    formulation,
                    ..Default::default()
                };
                let mut kkt = analyze_kkt(f, &opt, &Control::default()).unwrap();
                assert!(matches!(
                    kkt.refactor(&[1.0], Reg::default(), ctl),
                    Err(KktError::Interrupted)
                ));
                kkt.refactor(&[1.0], Reg::default(), &Control::default()).unwrap();
                assert!(matches!(
                    kkt.solve(&[1.0], &[1.0], &mut [0.0], &mut [0.0], ctl),
                    Err(KktError::Interrupted)
                ));
            }
        }
    }

    #[test]
    fn invalid_inputs_and_failed_refactor_invalidate_old_factors() {
        let p = Problem::new(2, &[vec![(0, 1.0)], vec![(1, 1.0)]], vec![]);
        let f = p.form();
        let ctl = Control::default();
        for formulation in [KktFormulation::NormalEquations, KktFormulation::Augmented] {
            let opt = KktOptions {
                formulation,
                ..Default::default()
            };
            let mut kkt = analyze_kkt(f, &opt, &ctl).unwrap();
            assert!(kkt.solve(&[1.0; 2], &[1.0; 2], &mut [0.0; 2], &mut [0.0; 2], &ctl).is_err());
            for h in [&[f64::NAN, 1.0][..], &[-1.0, 1.0], &[1.0]] {
                kkt.refactor(&[1.0; 2], Reg::default(), &ctl).unwrap();
                assert!(kkt.refactor(h, Reg::default(), &ctl).is_err());
                assert!(
                    kkt.solve(&[1.0; 2], &[1.0; 2], &mut [0.0; 2], &mut [0.0; 2], &ctl).is_err()
                );
            }
            kkt.refactor(&[1.0; 2], Reg::default(), &ctl).unwrap();
            assert!(
                kkt.solve(&[f64::INFINITY; 2], &[1.0; 2], &mut [0.0; 2], &mut [0.0; 2], &ctl)
                    .is_err()
            );
            assert!(kkt.solve(&[], &[1.0; 2], &mut [0.0; 2], &mut [0.0; 2], &ctl).is_err());
        }
        let invalid = Problem::new(2, &[vec![(1, 1.0), (0, 1.0)]], vec![]);
        assert!(NormalEquationsKkt::analyze(invalid.form(), &KktOptions::default(), &ctl).is_err());
        let opt = KktOptions {
            refinement_tol: f64::NAN,
            ..Default::default()
        };
        assert!(AugmentedKkt::analyze(f, &opt, &ctl).is_err());
    }

    #[test]
    fn explicit_regularization_retry_does_not_hide_original_system_error() {
        // The null row makes the requested system inconsistent for ry != 0.
        let p = Problem::new(1, &[vec![]], vec![]);
        let f = p.form();
        let ctl = Control::default();
        let reg = Reg {
            primal: 0.0,
            dual: 0.0,
        };
        for formulation in [KktFormulation::NormalEquations, KktFormulation::Augmented] {
            let opt = KktOptions {
                formulation,
                ..Default::default()
            };
            let mut kkt = analyze_kkt(f, &opt, &ctl).unwrap();
            let stats = kkt.refactor(&[1.0], reg, &ctl).unwrap();
            assert!(stats.pivot_perturbations > 0);
            assert!(matches!(
                kkt.solve(&[1.0], &[1.0], &mut [0.0], &mut [0.0], &ctl),
                Err(KktError::InaccurateSolve { .. })
            ));
        }
    }

    #[test]
    fn refinement_corrects_both_blocks_and_retains_improving_iterates() {
        // Exercise the shared full-system refinement independently of the
        // rounding behavior of a particular machine's triangular kernels.
        let p = Problem::new(1, &[vec![(0, 1.0)]], vec![]);
        let f = p.form();
        let ctl = Control::default();
        let opt = KktOptions {
            max_refinement_steps: 3,
            refinement_tol: 1e-12,
            ..Default::default()
        };
        let mut calls = 0;
        let mut work = Refinement::new(f);
        let (result, allocs) = allocations::count(|| {
            refine(
                f,
                &[2.0],
                Reg {
                    primal: 0.0,
                    dual: 0.5,
                },
                &opt,
                &[1.0],
                &[3.0],
                &mut [0.0],
                &mut [0.0],
                &ctl,
                &mut work,
                |rx, ry, dx, dy| {
                    let scale = if calls == 0 { 0.99 } else { 1.0 };
                    calls += 1;
                    dy[0] = (ry[0] + rx[0] / 2.0) * scale;
                    dx[0] = (dy[0] - rx[0]) / 2.0;
                    Ok(())
                },
            )
        });
        let stats = result.unwrap();
        assert_eq!(allocs, 0);
        assert_eq!(stats.refinement_steps, 1);
        assert!(stats.max_residual < 1e-12);
        let opt = KktOptions {
            max_refinement_steps: 0,
            ..opt
        };
        assert!(matches!(
            refine(
                f,
                &[2.0],
                Reg {
                    primal: 0.0,
                    dual: 0.5
                },
                &opt,
                &[1.0],
                &[3.0],
                &mut [0.0],
                &mut [0.0],
                &ctl,
                &mut Refinement::new(f),
                |_, _, dx, dy| {
                    dx.fill(0.0);
                    dy.fill(0.0);
                    Ok(())
                }
            ),
            Err(KktError::InaccurateSolve { .. })
        ));
    }

    #[test]
    fn auto_prefers_augmented_for_expensive_cliques_and_normal_for_sparse_rows() {
        let ctl = Control::default();
        let opt = KktOptions::default();
        let columns: Vec<_> = (0..3)
            .map(|j| (0..64).map(|i| (i, 1.0 + ((i + j) as f64).sin())).collect())
            .collect();
        let p = Problem::new(64, &columns, vec![]);
        let f = p.form();
        let mut auto = analyze_kkt(f, &opt, &ctl).unwrap();
        assert!(auto.refactor(&[1.0; 3], Reg::default(), &ctl).unwrap().used_augmented);
        compare(
            &mut *auto,
            f,
            &[1.0; 3],
            Reg {
                primal: 0.01,
                dual: 0.1,
            },
            &ctl,
        );
        let p = Problem::new(3, &[vec![(0, 1.0)], vec![(1, -2.0)], vec![(2, 1.0)]], vec![]);
        let mut auto = analyze_kkt(p.form(), &opt, &ctl).unwrap();
        assert!(!auto.refactor(&[1.0; 3], Reg::default(), &ctl).unwrap().used_augmented);
    }

    // Local grid edges and a short dense tail with no tenfold degree jump.
    fn coupled_grid(side: usize) -> Problem {
        let m = side * side;
        let mut columns = Vec::new();
        for i in 0..m {
            for j in [i + 1, i + side] {
                if j < m && (j != i + 1 || j % side != 0) {
                    columns.push(vec![(i as u32, 1.0), (j as u32, -1.0)]);
                }
            }
        }
        columns.push((0..32).map(|i| (i, 0.25)).collect());
        for j in 0..3 {
            columns.push((j..m).step_by(9).map(|i| (i as u32, 0.125)).collect());
        }
        Problem::new(m, &columns, (0..m as u32).collect())
    }

    #[test]
    fn profile_coupled_grid_refactor_and_solve() {
        let p = coupled_grid(42);
        let f = p.form();
        let ctl = Control::default();
        let mut ne = NormalEquationsKkt::analyze(f, &Default::default(), &ctl).unwrap();
        let unsplit = KktOptions {
            formulation: KktFormulation::NormalEquations,
            enable_woodbury: false,
            ..Default::default()
        };
        let unsplit_fill = probe_kkt_cost(f, &unsplit, &ctl).unwrap().nnz_factor;
        assert_eq!(ne.solve_state.dense.len(), 3);
        assert!(ne.solve_state.sparse.nnz_l * 4 < unsplit_fill);
        let mut h = vec![1.0; f.num_vars()];
        let rx: Vec<_> = (0..f.num_vars()).map(|j| (j % 13) as f64 * 0.1).collect();
        let ry: Vec<_> = (0..f.num_rows()).map(|i| (i % 7) as f64 * 0.2).collect();
        let mut dx = vec![0.0; rx.len()];
        let mut dy = vec![0.0; ry.len()];
        let mut factor = Duration::ZERO;
        let mut solve = Duration::ZERO;
        let mut nnz = 0;
        let reg = Reg {
            primal: 0.01,
            dual: 0.02,
        };
        for round in 0..6 {
            h[round] += 0.25;
            let start = Instant::now();
            nnz = ne.refactor(&h, reg, &ctl).unwrap().nnz_l;
            factor += start.elapsed();
            let start = Instant::now();
            ne.solve(&rx, &ry, &mut dx, &mut dy, &ctl).unwrap();
            solve += start.elapsed();
            let mut row_activity: Vec<_> = dy.iter().map(|v| reg.dual * v).collect();
            for j in 0..dx.len() {
                let mut stationarity = -(h[j] + reg.primal) * dx[j];
                column(f, j, |i, a| {
                    stationarity += a * dy[i];
                    row_activity[i] += a * dx[j];
                });
                assert!((stationarity - rx[j]).abs() <= 1e-8);
            }
            assert!(row_activity.iter().zip(&ry).all(|(a, b)| (a - b).abs() <= 1e-8));
        }
        eprintln!("coupled grid: nnz(L)={nnz}, refactor={:?}, solve={:?}", factor / 6, solve / 6);
    }

    #[test]
    fn profile_numeric_kernels_at_fixed_fill() {
        let problem = coupled_grid(42);
        let f = problem.form();
        let ctl = Control::default();
        for split in [true, false] {
            let opt = KktOptions {
                enable_woodbury: split,
                ..Default::default()
            };
            let mut ne = NormalEquationsKkt::analyze(f, &opt, &ctl).unwrap();
            ne.refactor(
                &vec![1.0; f.num_vars()],
                Reg {
                    primal: 0.1,
                    dual: 0.2,
                },
                &ctl,
            )
            .unwrap();
            let sparse = &mut ne.solve_state.sparse;
            let n = f.num_rows();
            let rounds = 12;
            let num = &mut sparse.numeric;
            match &num.symbolic {
                SymbolicCholeskyRaw::Simplicial(sym) => {
                    assert!(split);
                    let lower = SparseColMatRef::new(sparse.input.as_ref(), &sparse.values);
                    let upper = lower.transpose().to_col_major().unwrap();
                    let mut reference = vec![0.0; num.factor.len()];
                    let mut work =
                        MemBuffer::new(simplicial::factorize_simplicial_numeric_llt_scratch::<
                            usize,
                            f64,
                        >(n));
                    let start = Instant::now();
                    for _ in 0..rounds {
                        simplicial::factorize_simplicial_numeric_llt(
                            &mut reference,
                            upper.as_ref(),
                            Default::default(),
                            sym,
                            MemStack::new(&mut work),
                        )
                        .unwrap();
                        assert!(reference.iter().all(|v| v.is_finite()));
                    }
                    let reference_time = start.elapsed() / rounds;
                    let start = Instant::now();
                    for _ in 0..rounds {
                        sparse.factorize(0).unwrap();
                    }
                    let ours = start.elapsed() / rounds;
                    assert!(
                        reference
                            .iter()
                            .zip(&sparse.numeric.factor)
                            .all(|(a, b)| (a - b).abs() <= 1e-10 * (1.0 + a.abs()))
                    );
                    eprintln!(
                        "fixed-fill simplicial LLT: baseline {reference_time:?}, current {ours:?}"
                    );
                }
                SymbolicCholeskyRaw::Supernodal(sym) => {
                    assert!(!split);
                    let factor = supernodal::SupernodalLltRef::new(sym, &num.factor);
                    let rhs: Vec<_> = (0..n).map(|i| (i % 17) as f64).collect();
                    let mut reference = rhs.clone();
                    let mut current = rhs.clone();
                    let start = Instant::now();
                    for _ in 0..rounds {
                        reference.copy_from_slice(&rhs);
                        factor.solve_in_place_with_conj(
                            Conj::No,
                            faer::MatMut::from_column_major_slice_mut(&mut reference, n, 1),
                            Par::Seq,
                            MemStack::new(&mut num.scratch),
                        );
                    }
                    let reference_time = start.elapsed() / rounds;
                    let start = Instant::now();
                    for _ in 0..rounds {
                        current.copy_from_slice(&rhs);
                        num.solve(&mut current, n, 1);
                    }
                    let ours = start.elapsed() / rounds;
                    assert!(
                        reference
                            .iter()
                            .zip(&current)
                            .all(|(a, b)| (a - b).abs() <= 1e-10 * (1.0 + a.abs()))
                    );
                    eprintln!(
                        "fixed-fill supernodal LLT solve: baseline {reference_time:?}, current {ours:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn banded_supernodes_reduce_panel_count_and_recover_the_rhs() {
        let n = 1100;
        let bandwidth = 96;
        let mut pattern = Pattern {
            dim: n,
            ptr: vec![0],
            row: Vec::new(),
        };
        for i in 0..n {
            pattern.row.extend(i..(i + bandwidth).min(n));
            pattern.ptr.push(pattern.row.len());
        }
        let analyze = |ctl: &Control<'_>| {
            SparsePlan::analyze(&pattern, 0, false, Default::default(), 1, ctl).unwrap()
        };
        let wide = analyze(&Control::default());
        let exact = analyze(&Control {
            max_bytes: wide.required,
            ..Default::default()
        });
        let nodes = |p: &SparsePlan| match &p.symbolic {
            PlannedCholesky::Supernodal(s) => s.n_supernodes(),
            _ => panic!("expected dense frontal panels"),
        };
        // Compare always-on amalgamated supernode count against unrelaxed
        // fundamental supernodes on the same elimination ordering.
        let mut inv = vec![0usize; n];
        for (pos, &orig) in wide.permutation.iter().enumerate() {
            inv[orig] = pos;
        }
        let (upper, _) = permuted_upper(&pattern, &inv, &Control::default()).unwrap();
        let mut scratch = MemBuffer::new(SparsePlan::analysis_scratch(n, pattern.row.len()));
        let mut etree_buf = vec![0usize; n];
        let tree = qr::col_etree(upper.view(), None, &mut etree_buf, MemStack::new(&mut scratch));
        let (counts, _) =
            bounded_column_counts(&upper, tree.into_inner(), 0, &Control::default()).unwrap();
        let tree = qr::col_etree(upper.view(), None, &mut etree_buf, MemStack::new(&mut scratch));
        let unrelaxed = supernodal::factorize_supernodal_symbolic_cholesky(
            upper.view(),
            tree,
            &counts,
            MemStack::new(&mut scratch),
            faer::sparse::linalg::SymbolicSupernodalParams { relax: None },
        )
        .unwrap();
        assert!(
            nodes(&wide) < unrelaxed.n_supernodes(),
            "expected relaxed amalgamation ({}) < unrelaxed fundamental ({})",
            nodes(&wide),
            unrelaxed.n_supernodes()
        );
        assert_eq!(nodes(&wide), nodes(&exact));
        let rhs: Vec<_> = (0..n).map(|i| (i % 7) as f64).collect();
        for plan in [exact, wide] {
            let count = nodes(&plan);
            let (mut s, dest) = plan.allocate(&Control::default()).unwrap();
            s.values.fill(-0.125);
            for &j in &pattern.ptr[..n] {
                s.values[dest[j]] = 256.0;
            }
            let t = Instant::now();
            for _ in 0..5 {
                s.factorize(0).unwrap();
            }
            eprintln!("banded LLT: {count} panels, refactor {:?}", t.elapsed() / 5);
            for (v, &i) in s.rhs.iter_mut().zip(&s.permutation) {
                *v = rhs[i];
            }
            s.numeric.solve(&mut s.rhs, n, 1);
            let mut x = vec![0.0; n];
            for (&v, &i) in s.rhs.iter().zip(&s.permutation) {
                x[i] = v;
            }
            for i in 0..n {
                let band = &x[i.saturating_sub(bandwidth - 1)..(i + bandwidth).min(n)];
                let ax = 256.125 * x[i] - 0.125 * band.iter().sum::<f64>();
                assert!((ax - rhs[i]).abs() <= 1e-8);
            }
        }
    }

    fn border_problem(m: usize, k: u32) -> Problem {
        // Each border column touches one of two disjoint groups. AMD can
        // exploit both groups in AS, while Woodbury builds the entire panel.
        let mut columns = vec![vec![(0, 1.0)]];
        columns.extend((0..k).map(|j| {
            (0..48)
                .map(|i| (i + 48 * (j % 2), (1.0 + (i + j) as f64).sin() * 0.1))
                .collect()
        }));
        Problem::new(m, &columns, vec![])
    }

    #[test]
    fn probe_reports_factor_cost_and_enforces_the_solver_budget() {
        let p = Problem::new(1, &[vec![(0, 2.0)]], vec![]);
        let f = p.form();
        let ctl = Control::default();
        for (formulation, nnz, flops) in [
            (KktFormulation::NormalEquations, 1, 1.0),
            (KktFormulation::Augmented, 1, 1.0),
        ] {
            let opt = KktOptions {
                formulation,
                ..Default::default()
            };
            let augmented = formulation == KktFormulation::Augmented;
            let required = if augmented {
                AugmentedKkt::analyze(f, &opt, &ctl).unwrap().state.sparse.required
            } else {
                NormalEquationsKkt::analyze(f, &opt, &ctl).unwrap().solve_state.sparse.required
            };
            let summary = probe_kkt_cost(f, &opt, &ctl).unwrap();
            assert_eq!(
                summary,
                KktProbeSummary {
                    selected_augmented: augmented,
                    nnz_factor: nnz,
                    estimated_flops: flops,
                    estimated_bytes: required,
                    dense_cols: 0,
                }
            );
            let exact = Control {
                max_bytes: required,
                ..ctl
            };
            assert_eq!(probe_kkt_cost(f, &opt, &exact).unwrap(), summary);
            let short = Control {
                max_bytes: required - 1,
                ..ctl
            };
            assert_eq!(
                probe_kkt_cost(f, &opt, &short),
                Err(KktError::MemoryBudget {
                    required_bytes: required,
                    limit_bytes: required - 1,
                })
            );
            let stopped = Control {
                deadline: Some(Instant::now()),
                ..ctl
            };
            assert_eq!(probe_kkt_cost(f, &opt, &stopped), Err(KktError::Interrupted));
        }
    }

    #[test]
    fn probe_includes_row_adjacency_peak_for_repeated_singletons() {
        // Many input columns collapse to one normal-equation entry. Building
        // row adjacency sets the high-water mark before AMD sees the matrix.
        let p = Problem::new(1, &vec![vec![(0, 1.0)]; 1024], vec![]);
        let opt = KktOptions {
            formulation: KktFormulation::NormalEquations,
            ..Default::default()
        };
        let ctl = Control::default();
        let summary = probe_kkt_cost(p.form(), &opt, &ctl).unwrap();
        let exact = Control {
            max_bytes: summary.estimated_bytes,
            ..ctl
        };
        NormalEquationsKkt::analyze(p.form(), &opt, &exact).unwrap();
        let short = Control {
            max_bytes: exact.max_bytes - 1,
            ..ctl
        };
        assert_eq!(
            probe_kkt_cost(p.form(), &opt, &short),
            Err(KktError::MemoryBudget {
                required_bytes: exact.max_bytes,
                limit_bytes: short.max_bytes,
            })
        );
    }

    #[test]
    fn probe_never_allocates_the_factor_or_woodbury_panel() {
        // Eliminating any vertex of a cycle leaves a smaller cycle, so L has
        // column lengths 3, ..., 3, 2, 1. The factor and panel sizes differ.
        let m = 79u32;
        let k = WOODBURY_BATCH + 1;
        let mut columns: Vec<_> = (0..m - 1).map(|i| vec![(i, 1.0), (i + 1, -0.5)]).collect();
        columns.push(vec![(0, -0.5), (m - 1, 1.0)]);
        columns
            .extend((0..k).map(|j| (0..m).map(|i| (i, ((i as usize + j) as f64).cos())).collect()));
        let p = Problem::new(m as usize, &columns, vec![]);
        let opt = KktOptions {
            formulation: KktFormulation::NormalEquations,
            ..Default::default()
        };
        let ctl = Control::default();
        let fill = 3 * m as usize - 3;
        for size in [fill * 8, m as usize * k * 8] {
            let (result, calls) =
                allocations::count_size(size, || probe_kkt_cost(p.form(), &opt, &ctl));
            let summary = result.unwrap();
            assert_eq!(calls, 0, "probe allocated {size} bytes");
            assert_eq!(summary.nnz_factor, fill);
            assert_eq!(summary.estimated_flops, f64::from(9 * (m - 2) + 5));
            assert_eq!(summary.dense_cols, k);
            let (result, calls) =
                allocations::count_size(size, || NormalEquationsKkt::analyze(p.form(), &opt, &ctl));
            let mut ne = result.unwrap();
            assert!(calls > 0, "allocator missed the numeric allocation of {size} bytes");
            assert_eq!(summary.estimated_bytes, ne.solve_state.sparse.required);
            compare(
                &mut ne,
                p.form(),
                &vec![1.0; columns.len()],
                Reg {
                    primal: 0.1,
                    dual: 0.2,
                },
                &ctl,
            );
        }
    }

    #[test]
    fn bounded_counts_match_faer_on_all_five_vertex_patterns() {
        let n = 5;
        for mask in 0..1 << (n * (n - 1) / 2) {
            let mut upper = Pattern {
                dim: n,
                ptr: vec![0],
                row: Vec::new(),
            };
            let mut bit = 1;
            for j in 0..n {
                for i in 0..j {
                    if mask & bit != 0 {
                        upper.row.push(i);
                    }
                    bit <<= 1;
                }
                upper.row.push(j);
                upper.ptr.push(upper.row.len());
            }
            let mut scratch = MemBuffer::new(qr::col_etree_scratch::<usize>(n, n));
            let mut expected = vec![0; n];
            let mut parents = vec![0isize; n];
            simplicial::prefactorize_symbolic_cholesky(
                &mut parents,
                &mut expected,
                upper.view(),
                MemStack::new(&mut scratch),
            );
            let mut etree = vec![0; n];
            let tree = qr::col_etree(upper.view(), None, &mut etree, MemStack::new(&mut scratch));
            assert_eq!(tree.into_inner(), parents);
            let (counts, fill) =
                bounded_column_counts(&upper, &parents, 0, &Control::default()).unwrap();
            assert_eq!(counts, expected, "graph mask {mask}");
            assert_eq!(fill, expected.iter().sum::<usize>());
        }
    }

    #[test]
    fn symbolic_cutoff_counts_dense_fill_without_expanding_it() {
        // In this ordering the first pivot of a sparse star makes all leaves
        // adjacent. Exact L would contain more than 60 billion entries.
        let n = 350_000;
        let mut upper = Pattern {
            dim: n,
            ptr: vec![0],
            row: Vec::with_capacity(2 * n),
        };
        for j in 0..n {
            if j != 0 {
                upper.row.push(0);
            }
            upper.row.push(j);
            upper.ptr.push(upper.row.len());
        }
        let mut scratch = MemBuffer::new(qr::col_etree_scratch::<usize>(n, n));
        let mut etree = vec![0; n];
        let ctl = Control::default();
        let start = Instant::now();
        let tree = qr::col_etree(upper.view(), None, &mut etree, MemStack::new(&mut scratch));
        let result = bounded_column_counts(&upper, tree.into_inner(), 0, &ctl);
        let elapsed = start.elapsed();
        assert!(matches!(result, Err(KktError::MemoryBudget { required_bytes, limit_bytes })
            if required_bytes > limit_bytes && required_bytes <= limit_bytes + n * 16));
        assert!(elapsed < Duration::from_millis(200), "symbolic cutoff took {elapsed:?}");
    }

    #[test]
    fn tall_disjoint_cliques_abort_before_normal_pattern_expansion() {
        let m = 754_204;
        let width = 1024;
        let n = 318_341;
        // Each retained column fits on its own. Their disjoint row supports
        // force over 16 GiB, even though the remaining columns are empty.
        let blocks = 384;
        let p = Problem {
            m,
            ptr: (0..=n).map(|j| j.min(blocks) * width).collect(),
            row: (0..(blocks * width) as u32).collect(),
            val: vec![1.0; blocks * width],
            logical: Vec::new(),
        };
        let opt = KktOptions {
            formulation: KktFormulation::NormalEquations,
            enable_woodbury: false,
            ..Default::default()
        };
        let ctl = Control::default();
        let start = Instant::now();
        let result = probe_kkt_cost(p.form(), &opt, &ctl);
        let elapsed = start.elapsed();
        assert!(matches!(result, Err(KktError::MemoryBudget {required_bytes, limit_bytes})
            if required_bytes > limit_bytes && limit_bytes == ctl.max_bytes));
        assert!(elapsed < Duration::from_millis(200), "normal cutoff took {elapsed:?}");
    }

    #[test]
    fn tall_augmented_order_defers_both_dense_rows_and_dense_columns() {
        let m = 256;
        let n = 64;
        let columns = (0..n)
            .map(|j| {
                if j == 0 {
                    (0..m as u32).map(|i| (i, 1.0)).collect()
                } else {
                    vec![(0, 1.0), (j as u32, -1.0)]
                }
            })
            .collect::<Vec<_>>();
        let p = Problem::new(m, &columns, (0..m as u32).collect());
        let (plan, red) = AugmentedKkt::plan(p.form(), true, &Control::default()).unwrap();
        let mut last = plan.permutation[plan.permutation.len() - 2..].to_vec();
        last.sort_unstable();
        assert_eq!(last, [0, red.kept_cols.len()]);
    }

    #[test]
    fn tall_thin_probe_selects_by_graph_and_matches_materialized_factor() {
        let ctl = Control::default();
        let m = 96u32;
        let n = 24u32;
        for dense_hubs in [false, true] {
            let columns = (0..n)
                .map(|j| {
                    if dense_hubs && j < 2 {
                        (0..m).map(|i| (i, 1.0)).collect()
                    } else {
                        vec![(j, 1.0)]
                    }
                })
                .collect::<Vec<_>>();
            let p = Problem::new(m as usize, &columns, Vec::new());
            let opt = KktOptions {
                enable_woodbury: false,
                ..Default::default()
            };
            let auto = probe_kkt_cost(p.form(), &opt, &ctl).unwrap();
            let forced = |formulation| {
                probe_kkt_cost(
                    p.form(),
                    &KktOptions {
                        formulation,
                        ..opt.clone()
                    },
                    &ctl,
                )
                .unwrap()
            };
            let as_cost = forced(KktFormulation::Augmented);
            let ne_cost = forced(KktFormulation::NormalEquations);
            assert_eq!(auto, if dense_hubs { as_cost } else { ne_cost });
            assert_eq!(as_cost.estimated_flops < ne_cost.estimated_flops, dense_hubs);
            let mut system = analyze_kkt(p.form(), &opt, &ctl).unwrap();
            let h = vec![1.0; n as usize];
            let reg = Reg {
                primal: 0.1,
                dual: 1.0,
            };
            let stats = system.refactor(&h, reg, &ctl).unwrap();
            assert_eq!(stats.used_augmented, dense_hubs);
            assert_eq!(stats.nnz_l, auto.nnz_factor);
            assert!(compare(&mut *system, p.form(), &h, reg, &ctl) < 1e-10);
        }
    }

    #[test]
    fn probe_selects_augmented_for_a_100k_row_clique_under_budget() {
        // The same column gives a clique in NE and a star in AS. AMD on the
        // star yields m columns of length two and one column of length one.
        let m = 100_000u32;
        let p = Problem::new(m as usize, &[(0..m).map(|i| (i, 1.0)).collect()], vec![]);
        let ctl = Control {
            max_bytes: 256 << 20,
            ..Default::default()
        };
        let probe = probe_kkt_cost(p.form(), &KktOptions::default(), &ctl).unwrap();
        assert!(probe.selected_augmented);
        assert_eq!(probe.nnz_factor, 2 * m as usize + 1);
        assert_eq!(probe.estimated_flops, f64::from(4 * m + 1));
        assert!(probe.estimated_bytes <= ctl.max_bytes);
        assert_eq!(probe.dense_cols, 0);
    }

    #[test]
    fn woodbury_batches_and_partial_row_tiles_recover_a_known_large_solution() {
        let m = 100_003u32;
        let k = WOODBURY_BATCH + 1;
        let mut columns = vec![vec![(0, 1.0)]];
        columns.extend((0..k).map(|j| {
            (j as u32..m)
                .step_by(97)
                .map(|i| (i, 0.01 * (0.013 * f64::from(i) + j as f64).cos()))
                .collect()
        }));
        let p = Problem::new(m as usize, &columns, vec![]);
        let f = p.form();
        let ctl = Control::default();
        let opt = KktOptions {
            formulation: KktFormulation::NormalEquations,
            ..Default::default()
        };
        let probe = probe_kkt_cost(f, &opt, &ctl).unwrap();
        assert_eq!(
            (probe.nnz_factor, probe.estimated_flops, probe.dense_cols),
            (m as usize, f64::from(m), k)
        );
        let mut ne = NormalEquationsKkt::analyze(f, &opt, &ctl).unwrap();
        let reg = Reg {
            primal: 0.25,
            dual: 0.5,
        };
        let expected_x: Vec<_> = (0..f.num_vars()).map(|j| j as f64 / 7.0).collect();
        let expected_y: Vec<_> = (0..m).map(|i| f64::from(i % 13) / 9.0).collect();
        let mut dx = vec![0.0; f.num_vars()];
        let mut dy = vec![0.0; f.num_rows()];
        for h in [0.5, 2.0] {
            let mut rx: Vec<_> = expected_x.iter().map(|x| -(h + reg.primal) * x).collect();
            let mut ry: Vec<_> = expected_y.iter().map(|y| reg.dual * y).collect();
            for (j, col) in columns.iter().enumerate() {
                for &(row, a) in col {
                    rx[j] += a * expected_y[row as usize];
                    ry[row as usize] += a * expected_x[j];
                }
            }
            ne.refactor(&vec![h; f.num_vars()], reg, &ctl).unwrap();
            ne.solve(&rx, &ry, &mut dx, &mut dy, &ctl).unwrap();
            assert!(dx.iter().zip(&expected_x).all(|(x, v)| (x - v).abs() < 1e-10));
            assert!(dy.iter().zip(&expected_y).all(|(y, v)| (y - v).abs() < 1e-10));
        }
    }

    #[test]
    fn auto_scores_sparse_factors_and_the_entire_border_before_allocation() {
        let opt = KktOptions {
            augmented_cost_multiplier: 1.0,
            ..Default::default()
        };
        let ctl = Control::default();
        let reg = Reg {
            primal: 0.2,
            dual: 1.0,
        };
        for (k, augmented) in [(1, false), (64, true)] {
            let p = border_problem(128, k);
            let f = p.form();
            let layout = NormalLayout::new(f, &opt, &ctl).unwrap();
            assert_eq!(layout.dense.len(), k as usize);
            let ne = NormalPlan::analyze(f, &layout, true, &ctl).unwrap();
            let (as_plan, _) = AugmentedKkt::plan(f, true, &ctl).unwrap();
            let as_work = as_plan.augmented_work();
            assert_eq!(ne.work(&layout) > as_work, augmented);
            // Each candidate fits alone. The comparison must not require the
            // sum of their memory grants or discard the cheaper candidate.
            let tight = Control {
                max_bytes: ne.sparse.required.max(as_plan.required),
                ..ctl
            };
            let h = vec![2.0; f.num_vars()];
            let probe = probe_kkt_cost(f, &opt, &tight).unwrap();
            let mut auto = analyze_kkt(f, &opt, &tight).unwrap();
            let stats = auto.refactor(&h, reg, &tight).unwrap();
            assert_eq!(probe.selected_augmented, stats.used_augmented);
            assert_eq!(probe.nnz_factor, stats.nnz_l);
            assert_eq!(probe.dense_cols, if augmented { 0 } else { k as usize });
            assert_eq!(stats.used_augmented, augmented);
            assert_eq!(stats.used_woodbury, !augmented);
            assert!(compare(&mut *auto, f, &h, reg, &tight) < 1e-10);
        }
    }

    #[test]
    fn normal_symbolic_fill_can_reverse_the_preanalysis_cost_comparison() {
        let columns = (0..8)
            .map(|j| {
                (0..64)
                    .filter(|i| (i + 3 * j) % 8 < 2)
                    .map(|i| (i, (i + j + 1) as f64 / 64.0))
                    .collect()
            })
            .collect::<Vec<_>>();
        let p = Problem::new(64, &columns, vec![]);
        let f = p.form();
        let ctl = Control::default();
        let opt = KktOptions::default();
        let layout = NormalLayout::new(f, &opt, &ctl).unwrap();
        let as_work = AugmentedKkt::plan(f, true, &ctl).unwrap().0.augmented_work();
        assert!(layout.lower_bound(f.num_rows()) < as_work);
        assert!(NormalPlan::analyze(f, &layout, true, &ctl).unwrap().work(&layout) > as_work);
        let reg = Reg {
            primal: 0.2,
            dual: 1.0,
        };
        let mut auto = analyze_kkt(f, &opt, &ctl).unwrap();
        assert!(auto.refactor(&[1.0; 8], reg, &ctl).unwrap().used_augmented);
        assert!(compare(&mut *auto, f, &[1.0; 8], reg, &ctl) < 1e-10);
    }

    #[test]
    fn rejects_a_15gb_panel_before_building_row_storage_and_falls_back_when_as_fits() {
        let opt = KktOptions::default();
        let massive = border_problem(30_000_000, 64);
        let panel_bytes = 15_360_000_000;
        let f = massive.form();
        assert!(matches!(
            NormalLayout::new(f, &opt, &Control::default()),
            Err(KktError::MemoryBudget { required_bytes, .. })
                if required_bytes >= common_bytes(f) + panel_bytes
        ));

        let scaled = border_problem(4096, 160);
        let f = scaled.form();
        let ctl = Control {
            max_bytes: common_bytes(f) + 8 * 4096 * 160 - 1,
            ..Control::default()
        };
        assert!(matches!(NormalLayout::new(f, &opt, &ctl), Err(KktError::MemoryBudget { .. })));
        let mut auto = analyze_kkt(f, &opt, &ctl).unwrap();
        let stats = auto
            .refactor(
                &vec![1.0; f.num_vars()],
                Reg {
                    primal: 0.1,
                    dual: 1.0,
                },
                &ctl,
            )
            .unwrap();
        assert!(stats.used_augmented);
    }

    #[test]
    fn parallel_assembly_is_bitwise_deterministic_and_reuses_its_workspace() {
        let workers = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();
        workers.install(|| {
            let m = PARALLEL_ASSEMBLY_ROWS;
            let last = m as u32 - 1;
            let mid = m as u32 / 2;
            let columns = [
                vec![(0, 0.1), (mid, 2.0), (last, 0.2)],
                vec![(0, 0.3), (mid, -0.7)],
                vec![(mid, -2.0), (last, 1.0)],
            ];
            let p = Problem::new(m, &columns, vec![0, mid, mid, last]);
            let f = p.form();
            let seq = Control::default();
            let par = Control { threads: 2, ..seq };
            let opt = KktOptions::default();
            let mut serial = NormalEquationsKkt::analyze(f, &opt, &seq).unwrap();
            let mut parallel = NormalEquationsKkt::analyze(f, &opt, &par).unwrap();
            let ne_opt = KktOptions {
                formulation: KktFormulation::NormalEquations,
                ..opt.clone()
            };
            assert_eq!(
                probe_kkt_cost(f, &ne_opt, &par).unwrap().estimated_bytes,
                parallel.solve_state.sparse.required
            );
            assert_eq!(serial.lanes.len(), 1);
            assert_eq!(parallel.lanes.len(), 2);
            let bitwise_equal = |a: &[f64], b: &[f64]| {
                a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
            };
            for round in 1..=3 {
                for j in 0..f.num_vars() {
                    let v = (round + j) as f64 / 3.0;
                    serial.solve_state.d[j] = v;
                    parallel.solve_state.d[j] = v;
                }
                serial.assemble(&seq).unwrap();
                // Count inside each Rayon task. The runtime may initialize an
                // OS condition variable the first time an idle worker parks.
                parallel.lanes.par_iter_mut().for_each(|lane| {
                    let (result, calls) = allocations::count(|| {
                        lane.assemble_with_skip(
                            &parallel.rows,
                            f.structural,
                            &parallel.solve_state.d,
                            &parallel.pattern,
                            None,
                            &par,
                        )
                    });
                    result.unwrap();
                    assert_eq!(calls, 0, "numeric lane allocated");
                });
                // Exercise the same staging and permutation with a reduced
                // grant, including all coordinator work in the allocation count.
                let (result, calls) = allocations::count(|| parallel.assemble(&seq));
                result.unwrap();
                assert_eq!(calls, 0, "normal assembly allocated");
                parallel.assemble(&par).unwrap();
                assert!(bitwise_equal(
                    &parallel.solve_state.sparse.values,
                    &serial.solve_state.sparse.values
                ));
                assert!(bitwise_equal(&parallel.diagonal_base, &serial.diagonal_base));
            }

            // Only three rows couple to variables. Collapsing the isolated
            // diagonal equations gives a small independent dense oracle.
            let compact_columns = columns.map(|col| {
                col.into_iter()
                    .map(|(r, v)| {
                        let i = if r == 0 {
                            0
                        } else if r == mid {
                            1
                        } else {
                            2
                        };
                        (i, v)
                    })
                    .collect()
            });
            let compact = Problem::new(3, &compact_columns, vec![0, 1, 1, 2]);
            let mut oracle = crate::test_oracle::DenseOracleNewton::from_form(compact.form());
            let h = [0.2, 0.5, 0.3, 0.1, 0.7, 0.8, 1.3];
            let reg = Reg {
                primal: 0.1,
                dual: 0.5,
            };
            let rx = [0.3; 7];
            let mut ry = vec![0.25; m];
            ry[mid as usize] = -0.125;
            let mut dx = [0.0; 7];
            let mut dy = vec![0.0; m];
            let mut ox = [0.0; 7];
            let mut oy = [0.0; 3];
            parallel.refactor(&h, reg, &par).unwrap();
            parallel.solve(&rx, &ry, &mut dx, &mut dy, &par).unwrap();
            oracle.refactor(&h, reg, &seq).unwrap();
            oracle.solve(&rx, &[0.25, -0.125, 0.25], &mut ox, &mut oy, &seq).unwrap();
            assert!(dx.iter().zip(ox).all(|(x, y)| (x - y).abs() < 1e-10));
            for (i, &y) in dy.iter().enumerate() {
                let expected = if i == 0 {
                    oy[0]
                } else if i == mid as usize {
                    oy[1]
                } else if i == last as usize {
                    oy[2]
                } else {
                    ry[i] / reg.dual
                };
                assert!((y - expected).abs() < 1e-10);
            }
        });
    }

    #[test]
    fn strongly_varying_barrier_diagonal_matches_oracle() {
        let p = Problem::new(
            3,
            &[
                vec![(0, 1.0), (1, 1e-3)],
                vec![(0, -0.1), (2, 2.0)],
                vec![(1, 1.0), (2, -0.3)],
            ],
            vec![0, 1, 2],
        );
        let f = p.form();
        let ctl = Control::default();
        let opt = KktOptions::default();
        let h = [1e-6, 1e6, 1.0, 0.01, 100.0, 0.2];
        compare(
            &mut NormalEquationsKkt::analyze(f, &opt, &ctl).unwrap(),
            f,
            &h,
            Reg::default(),
            &ctl,
        );
        compare(&mut AugmentedKkt::analyze(f, &opt, &ctl).unwrap(), f, &h, Reg::default(), &ctl);
    }

    fn check_reuse(system: &mut dyn NewtonSystem, f: Form<'_>, reg: Reg, ctl: &Control<'_>) {
        let mut h = vec![1.0; f.num_vars()];
        let rx = vec![0.375; h.len()];
        let ry = vec![-0.5; f.num_rows()];
        let mut dx = vec![0.0; rx.len()];
        let mut dy = vec![0.0; ry.len()];
        // Include changes to the diagonal and multiple RHS solves per factor.
        for round in 1..=2 {
            h[0] = round as f64;
            let (result, calls) = allocations::count(|| system.refactor(&h, reg, ctl));
            result.unwrap();
            assert_eq!(calls, 0, "refactor allocated");
            for _ in 0..2 {
                let (result, calls) =
                    allocations::count(|| system.solve(&rx, &ry, &mut dx, &mut dy, ctl));
                result.unwrap();
                assert_eq!(calls, 0, "solve allocated");
            }
        }
        compare(system, f, &h, reg, ctl);
    }

    #[test]
    fn repeated_sparse_and_batched_border_solves_allocate_nothing() {
        let m = 64;
        let mut cols: Vec<Vec<_>> = (1..m).map(|i| vec![(0, 0.2), (i, 1.0)]).collect();
        for c in 0..5 {
            cols.push(
                (0..m)
                    .filter(|i| (i + c) % 6 != 0)
                    .map(|i| (i, ((3 * i + c + 1) as f64).sin()))
                    .collect(),
            );
        }
        let p = Problem::new(m as usize, &cols, (0..m).collect());
        let f = p.form();
        let opt = KktOptions::default();
        let ctl = Control::default();
        let reg = Reg {
            primal: 0.1,
            dual: 0.2,
        };
        let mut ne = NormalEquationsKkt::analyze(f, &opt, &ctl).unwrap();
        assert_eq!(ne.solve_state.dense.len(), 5);
        assert!(ne.solve_state.sparse.permutation.iter().enumerate().any(|(i, &j)| i != j));
        check_reuse(&mut ne, f, reg, &ctl);
        let mut aug = AugmentedKkt::analyze(f, &opt, &ctl).unwrap();
        check_reuse(&mut aug, f, reg, &ctl);
    }

    #[test]
    fn supernodal_llt_and_ldlt_match_oracle_after_diagonal_updates() {
        let m = 150;
        let cols: Vec<Vec<_>> = (0..m)
            .map(|j| {
                (0..m)
                    .filter(|i| (i + j) % 7 != 0)
                    .map(|i| (i, ((i * 17 + j * 31) as f64).cos() * 0.05))
                    .collect()
            })
            .collect();
        let p = Problem::new(m as usize, &cols, vec![]);
        let f = p.form();
        let opt = KktOptions::default();
        let ctl = Control::default();
        let reg = Reg {
            primal: 0.1,
            dual: 0.5,
        };
        let mut ne = NormalEquationsKkt::analyze(f, &opt, &ctl).unwrap();
        let mut aug = AugmentedKkt::analyze(f, &opt, &ctl).unwrap();
        assert!(matches!(
            ne.solve_state.sparse.numeric.symbolic,
            SymbolicCholeskyRaw::Supernodal(_)
        ));
        assert!(matches!(aug.state.sparse.numeric.symbolic, SymbolicCholeskyRaw::Supernodal(_)));
        let mut h = vec![1.0; f.num_vars()];
        let storage = |s: &SparseFactor| {
            (s.values.as_ptr(), s.numeric.factor.as_ptr(), s.numeric.scratch.as_ptr())
        };
        let buffers = (storage(&ne.solve_state.sparse), storage(&aug.state.sparse));
        ne.refactor(&h, reg, &ctl).unwrap();
        aug.refactor(&h, reg, &ctl).unwrap();
        for round in 1..=2 {
            h[round] += 0.5;
            let (result, calls) = allocations::count(|| ne.assemble(&ctl));
            result.unwrap();
            assert_eq!(calls, 0, "normal assembly allocated");

            // Some faer GEMM backends allocate packing buffers internally.
            // Compare each complete refactor with its bare numeric kernel on
            // the same input, after any one-time backend initialization.
            let (result, ne_calls) = allocations::count(|| ne.refactor(&h, reg, &ctl));
            result.unwrap();
            let (result, kernel_calls) = allocations::count(|| ne.solve_state.sparse.factorize(0));
            result.unwrap();
            assert_eq!(ne_calls, kernel_calls, "normal assembly added allocations");
            let (result, aug_calls) = allocations::count(|| aug.refactor(&h, reg, &ctl));
            result.unwrap();
            let (result, kernel_calls) =
                allocations::count(|| aug.state.sparse.factorize(aug.state.kept_cols.len()));
            result.unwrap();
            assert_eq!(aug_calls, kernel_calls, "augmented assembly added allocations");
            assert_eq!((storage(&ne.solve_state.sparse), storage(&aug.state.sparse)), buffers);
            compare(&mut ne, f, &h, reg, &ctl);
            compare(&mut aug, f, &h, reg, &ctl);
        }
    }

    #[test]
    fn regularization_reaches_large_duplicate_diagonals_on_retry() {
        let v = 2.0_f64.powi(40);
        let p = Problem::new(3, &[vec![(0, v), (1, v)]], vec![]);
        let ctl = Control::default();
        let mut ne = NormalEquationsKkt::analyze(p.form(), &KktOptions::default(), &ctl).unwrap();
        let (result, calls) = allocations::count(|| {
            ne.refactor(
                &[1.0],
                Reg {
                    primal: 0.0,
                    dual: 0.0,
                },
                &ctl,
            )
        });
        assert_eq!(result.unwrap().pivot_perturbations, 3);
        assert_eq!(calls, 0);
        let stats = ne.solve(&[1.0], &[v, v, 0.0], &mut [0.0], &mut [0.0; 3], &ctl).unwrap();
        assert!(stats.max_residual <= 1e-12);
    }

    #[test]
    fn empty_dimensions_are_supported() {
        let ctl = Control::default();
        let opt = KktOptions::default();
        for p in [
            Problem::new(0, &[], vec![]),
            Problem::new(0, &[vec![], vec![]], vec![]),
            Problem::new(2, &[], vec![]),
        ] {
            let f = p.form();
            let h = vec![1.0; f.num_vars()];
            let mut ne = NormalEquationsKkt::analyze(f, &opt, &ctl).unwrap();
            let mut aug = AugmentedKkt::analyze(f, &opt, &ctl).unwrap();
            ne.refactor(&h, Reg::default(), &ctl).unwrap();
            aug.refactor(&h, Reg::default(), &ctl).unwrap();
            for sys in [&mut ne as &mut dyn NewtonSystem, &mut aug] {
                let stats = sys
                    .solve(
                        &vec![0.0; h.len()],
                        &vec![0.0; f.num_rows()],
                        &mut vec![0.0; h.len()],
                        &mut vec![0.0; f.num_rows()],
                        &ctl,
                    )
                    .unwrap();
                assert_eq!(stats.max_residual, 0.0);
            }
        }
    }

    #[test]
    fn supernodal_factor_budget_avoids_16_byte_overcharge() {
        // A 3D-like coupled stencil produces a supernodal Cholesky factor whose
        // compressed supernode row-index list is much smaller than nnz(L).
        let n = 1024usize;
        let offsets = [0, 1, 17, 67, 193];
        let columns: Vec<Vec<(u32, f64)>> = (0..n)
            .map(|j| {
                let mut col: Vec<_> = offsets
                    .iter()
                    .enumerate()
                    .map(|(k, &off)| (((j + off) % n) as u32, if k == 0 { 4.0 } else { -0.5 }))
                    .collect();
                col.sort_unstable_by_key(|&(r, _)| r);
                col
            })
            .collect();
        let p = Problem::new(n, &columns, vec![]);
        let opt = KktOptions {
            formulation: KktFormulation::NormalEquations,
            enable_woodbury: false,
            ..Default::default()
        };
        let ctl = Control::default();
        let probe = probe_kkt_cost(p.form(), &opt, &ctl).unwrap();
        assert!(uses_blocked_factor(probe.estimated_flops, probe.nnz_factor));
        // Old accounting charged 16 bytes/val on top of base + numeric_req (and
        // double-counted AMD scratch + 16 bytes/fill). With exact supernodal
        // index accounting, estimated_bytes drops by ~7-8 bytes per factor entry.
        let layout = NormalLayout::new(p.form(), &opt, &ctl).unwrap();
        let plan = NormalPlan::analyze(p.form(), &layout, true, &ctl).unwrap();
        let base = SparsePlan::base_bytes(plan.pattern.dim, plan.pattern.row.len(), layout.extra);
        let old_numeric_peak = sum(
            base,
            sum(bytes(plan.sparse.len, 16), plan.sparse.numeric_req.unaligned_bytes_required()),
        );
        assert!(
            probe.estimated_bytes + bytes(plan.sparse.len, 6) <= old_numeric_peak,
            "expected supernodal estimate {} to save >= 6 bytes/val vs old numeric peak {} (len={})",
            probe.estimated_bytes,
            old_numeric_peak,
            plan.sparse.len
        );
        let exact = Control {
            max_bytes: probe.estimated_bytes,
            ..ctl
        };
        NormalEquationsKkt::analyze(p.form(), &opt, &exact).unwrap();
        let short = Control {
            max_bytes: probe.estimated_bytes - 1,
            ..ctl
        };
        assert!(matches!(
            probe_kkt_cost(p.form(), &opt, &short),
            Err(KktError::MemoryBudget { .. })
        ));
    }

    #[test]
    fn dense_detection_preserves_fallback_cliff_before_ten_x_jump() {
        // Two-step dense cliff: sparse columns (degree 4), a moderate bridge
        // column (degree 25), a dense column (degree 180, <= 10x of 25 so it
        // sets `fallback` via clique-area > 4*m*rank), and a super-dense column
        // (degree 1900, > 10x of 180). The later 10x jump must preserve the
        // earlier fallback split and return BOTH dense columns.
        let m = 2000usize;
        let mut cols: Vec<Vec<(u32, f64)>> = (0..100)
            .map(|j| (0..4).map(|k| (((j * 4 + k) % m) as u32, 1.0)).collect())
            .collect();
        cols.push((0..25).map(|r| (r as u32, 1.0)).collect());
        let mid_dense = cols.len();
        cols.push((0..180).map(|r| (r as u32, 1.0)).collect());
        let top_dense = cols.len();
        cols.push((0..1900).map(|r| (r as u32, 1.0)).collect());
        let p = Problem::new(m, &cols, vec![]);
        let opt = KktOptions::default();
        let mut detected = dense_columns(p.form(), &opt);
        detected.sort_unstable();
        assert_eq!(
            detected,
            vec![mid_dense, top_dense],
            "later 10x jump must not drop earlier fallback-qualified dense column"
        );
    }

    #[test]
    fn parallel_supernodal_llt_and_ldlt_match_sequential() {
        let n = 1024usize;
        let offsets = [0, 1, 17, 67, 193];
        let columns: Vec<Vec<(u32, f64)>> = (0..n)
            .map(|j| {
                let mut col: Vec<_> = offsets
                    .iter()
                    .enumerate()
                    .map(|(k, &off)| (((j + off) % n) as u32, if k == 0 { 4.0 } else { -0.5 }))
                    .collect();
                col.sort_unstable_by_key(|&(r, _)| r);
                col
            })
            .collect();
        let p = Problem::new(n, &columns, vec![]);
        let f = p.form();
        let h: Vec<f64> = (0..f.num_vars()).map(|j| 0.5 + ((j % 13) as f64) * 0.25).collect();
        let rx: Vec<f64> = (0..f.num_vars()).map(|j| ((j * 7) % 19) as f64 - 9.0).collect();
        let ry: Vec<f64> = (0..f.num_rows()).map(|i| ((i * 5) % 17) as f64 - 8.0).collect();
        let reg = Reg::default();

        let workers = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();

        for formulation in [KktFormulation::NormalEquations, KktFormulation::Augmented] {
            let opt = KktOptions {
                formulation,
                enable_woodbury: false,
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

            let mut seq_kkt = analyze_kkt(f, &opt, &seq_ctl).unwrap();
            seq_kkt.refactor(&h, reg, &seq_ctl).unwrap();
            let mut dx_seq = vec![0.0; f.num_vars()];
            let mut dy_seq = vec![0.0; f.num_rows()];
            let seq_stats = seq_kkt.solve(&rx, &ry, &mut dx_seq, &mut dy_seq, &seq_ctl).unwrap();
            assert!(seq_stats.max_residual <= 1e-10, "{formulation:?} seq residual");

            let (dx_par, dy_par, par_stats) = workers.install(|| {
                let mut par_kkt = analyze_kkt(f, &opt, &par_ctl).unwrap();
                par_kkt.refactor(&h, reg, &par_ctl).unwrap();
                let mut dx = vec![0.0; f.num_vars()];
                let mut dy = vec![0.0; f.num_rows()];
                let stats = par_kkt.solve(&rx, &ry, &mut dx, &mut dy, &par_ctl).unwrap();
                (dx, dy, stats)
            });
            assert!(par_stats.max_residual <= 1e-10, "{formulation:?} par residual");
            for (a, b) in dx_seq.iter().zip(&dx_par) {
                assert!(
                    (a - b).abs() <= 1e-10 * (1.0 + a.abs()),
                    "{formulation:?} dx mismatch: seq={a} par={b}"
                );
            }
            for (a, b) in dy_seq.iter().zip(&dy_par) {
                assert!(
                    (a - b).abs() <= 1e-10 * (1.0 + a.abs()),
                    "{formulation:?} dy mismatch: seq={a} par={b}"
                );
            }
        }
    }

    #[test]
    fn throughput_model_scales_with_intensity_and_threads() {
        let sparse = KktProbeSummary {
            selected_augmented: false,
            nnz_factor: 1_000_000,
            estimated_flops: 32e6,
            estimated_bytes: 0,
            dense_cols: 0,
        };
        assert_eq!(sparse.estimated_throughput_flops_per_sec(1), 2.5e9);
        assert_eq!(sparse.estimated_throughput_flops_per_sec(4), 2.5e9);
        assert_eq!(sparse.estimated_throughput_flops_per_sec(12), 2.5e9);

        let linf_520c = KktProbeSummary {
            selected_augmented: false,
            nnz_factor: 20_000_000,
            estimated_flops: 81.2e9,
            estimated_bytes: 0,
            dense_cols: 0,
        };
        let set_cover = KktProbeSummary {
            selected_augmented: false,
            nnz_factor: 50_000_000,
            estimated_flops: 333e9,
            estimated_bytes: 0,
            dense_cols: 0,
        };
        let fhnw_bin1 = KktProbeSummary {
            selected_augmented: false,
            nnz_factor: 73_000_000,
            estimated_flops: 589e9,
            estimated_bytes: 0,
            dense_cols: 0,
        };
        for probe in [linf_520c, set_cover, fhnw_bin1] {
            let t1 = probe.estimated_throughput_flops_per_sec(1);
            let t4 = probe.estimated_throughput_flops_per_sec(4);
            let t12 = probe.estimated_throughput_flops_per_sec(12);
            assert!(t1 > 15e9 && t1 < 40e9, "unexpected 1T rate {t1}");
            assert!(t4 > t1 * 1.8 && t4 < t1 * 4.0, "unexpected 4T rate {t4} vs {t1}");
            assert!(t12 > t4 * 1.5 && t12 < t1 * 12.0, "unexpected 12T rate {t12} vs {t4}");
            assert!(
                40.0 * probe.estimated_factor_seconds_for_threads(1) <= 750.0,
                "40 iters at 1T should fit 1500s TL (allowance 750s)"
            );
        }
        assert!(set_cover.estimated_throughput_flops_per_sec(12) >= 100e9);
    }

    #[test]
    fn parallel_4t_matches_1t_on_symbolic_numeric_assembly_woodbury_and_spmv() {
        let workers = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();

        // 1. Symbolic normal_pattern (with dense rows for early exit), nnz-triggered
        //    parallel AssemblyLane (m = 600 < 8_000, nnz = 120_000 >= 100_000),
        //    parallel NormalSolve::direct SpMV, and parallel KKT residual.
        let m = 600usize;
        let n = 12_000usize;
        let mut columns = Vec::with_capacity(n);
        for j in 0..n {
            let mut rows = Vec::with_capacity(10);
            for k in 0..10 {
                let r = if j < 60 && k == 0 {
                    // Dense coupling across early rows
                    (j * 10 + k) % m
                } else {
                    (j.wrapping_mul(17) + k.wrapping_mul(59)) % m
                };
                rows.push(r as u32);
            }
            rows.sort_unstable();
            rows.dedup();
            let col: Vec<(u32, f64)> = rows
                .into_iter()
                .enumerate()
                .map(|(idx, r)| (r, if (j + idx) % 2 == 0 { 1.0 } else { -0.5 }))
                .collect();
            columns.push(col);
        }
        let p = Problem::new(m, &columns, vec![0, 1, (m - 1) as u32]);
        let f = p.form();
        assert!(f.structural.row.len() >= PARALLEL_SPMV_NNZ);
        let dense_mask = vec![false; f.structural.cols];
        let seq_ctl = Control {
            threads: 1,
            ..Default::default()
        };
        let par_ctl = Control {
            threads: 4,
            ..Default::default()
        };
        let (pat_seq, _, _) = normal_pattern(f, &dense_mask, 0, None, &seq_ctl).unwrap();
        let (pat_par, _, _) =
            workers.install(|| normal_pattern(f, &dense_mask, 0, None, &par_ctl).unwrap());
        assert_eq!(pat_seq.ptr, pat_par.ptr);
        assert_eq!(pat_seq.row, pat_par.row);

        let opt = KktOptions {
            formulation: KktFormulation::NormalEquations,
            enable_woodbury: false,
            ..Default::default()
        };
        let mut ne_seq = NormalEquationsKkt::analyze(f, &opt, &seq_ctl).unwrap();
        let (mut ne_par, probe_par) = workers.install(|| {
            (
                NormalEquationsKkt::analyze(f, &opt, &par_ctl).unwrap(),
                probe_kkt_cost(f, &opt, &par_ctl).unwrap(),
            )
        });
        assert_eq!(ne_seq.lanes.len(), 1);
        assert!(
            ne_par.lanes.len() > 1,
            "expected nnz-triggered parallel assembly lanes for m={m}, nnz={}",
            f.structural.row.len()
        );
        assert_eq!(probe_par.estimated_bytes, ne_par.solve_state.sparse.required);

        let h: Vec<f64> = (0..f.num_vars()).map(|j| 0.5 + (j % 13) as f64 * 0.25).collect();
        let rx: Vec<f64> = (0..f.num_vars()).map(|j| ((j * 7) % 19) as f64 - 9.0).collect();
        let ry: Vec<f64> = (0..f.num_rows()).map(|i| ((i * 5) % 17) as f64 - 8.0).collect();
        let reg = Reg::default();

        ne_seq.refactor(&h, reg, &seq_ctl).unwrap();
        let mut dx_seq = vec![0.0; f.num_vars()];
        let mut dy_seq = vec![0.0; f.num_rows()];
        ne_seq.solve(&rx, &ry, &mut dx_seq, &mut dy_seq, &seq_ctl).unwrap();

        let (dx_par, dy_par) = workers.install(|| {
            ne_par.refactor(&h, reg, &par_ctl).unwrap();
            let mut dx = vec![0.0; f.num_vars()];
            let mut dy = vec![0.0; f.num_rows()];
            ne_par.solve(&rx, &ry, &mut dx, &mut dy, &par_ctl).unwrap();
            (dx, dy)
        });
        for (a, b) in ne_seq.solve_state.sparse.values.iter().zip(&ne_par.solve_state.sparse.values)
        {
            assert!(
                (a - b).abs() <= 1e-12 * (1.0 + a.abs()),
                "mega-row 4T assembled value mismatch: seq={a} par={b}"
            );
        }
        for (a, b) in dx_seq.iter().zip(&dx_par) {
            assert!((a - b).abs() <= 1e-10 * (1.0 + a.abs()), "4T NE dx mismatch: seq={a} par={b}");
        }
        for (a, b) in dy_seq.iter().zip(&dy_par) {
            assert!((a - b).abs() <= 1e-10 * (1.0 + a.abs()), "4T NE dy mismatch: seq={a} par={b}");
        }

        // 2. Parallel Woodbury border (k >= 16).
        let wm = 200usize;
        let mut wcols = Vec::new();
        for i in 0..wm {
            let next = (i + 1) % wm;
            let mut col = vec![(i as u32, 2.0), (next as u32, -0.5)];
            col.sort_unstable_by_key(|&(r, _)| r);
            wcols.push(col);
        }
        for k in 0..20usize {
            let mut col = Vec::with_capacity(150);
            for r in 0..150usize {
                let row = ((r + k * 7) % wm) as u32;
                col.push((row, 0.1 * (((r + k) % 5) as f64 - 2.0) + 0.05));
            }
            col.sort_unstable_by_key(|&(r, _)| r);
            wcols.push(col);
        }
        let wp = Problem::new(wm, &wcols, vec![]);
        let wf = wp.form();
        let wopt = KktOptions {
            formulation: KktFormulation::NormalEquations,
            enable_woodbury: true,
            ..Default::default()
        };
        let mut w_seq = NormalEquationsKkt::analyze(wf, &wopt, &seq_ctl).unwrap();
        let mut w_par =
            workers.install(|| NormalEquationsKkt::analyze(wf, &wopt, &par_ctl).unwrap());
        assert!(w_seq.solve_state.dense.len() >= 16);
        assert_eq!(w_seq.solve_state.dense.len(), w_par.solve_state.dense.len());

        let wh: Vec<f64> = (0..wf.num_vars()).map(|j| 1.0 + (j % 7) as f64 * 0.3).collect();
        let wrx: Vec<f64> = (0..wf.num_vars()).map(|j| ((j * 3) % 11) as f64 - 5.0).collect();
        let wry: Vec<f64> = (0..wf.num_rows()).map(|i| ((i * 7) % 13) as f64 - 6.0).collect();

        let stats_seq = w_seq.refactor(&wh, reg, &seq_ctl).unwrap();
        assert!(stats_seq.used_woodbury);
        let mut wdx_seq = vec![0.0; wf.num_vars()];
        let mut wdy_seq = vec![0.0; wf.num_rows()];
        w_seq.solve(&wrx, &wry, &mut wdx_seq, &mut wdy_seq, &seq_ctl).unwrap();

        let (wdx_par, wdy_par) = workers.install(|| {
            let stats_par = w_par.refactor(&wh, reg, &par_ctl).unwrap();
            assert!(stats_par.used_woodbury);
            let mut dx = vec![0.0; wf.num_vars()];
            let mut dy = vec![0.0; wf.num_rows()];
            w_par.solve(&wrx, &wry, &mut dx, &mut dy, &par_ctl).unwrap();
            (dx, dy)
        });
        for (a, b) in wdx_seq.iter().zip(&wdx_par) {
            assert!(
                (a - b).abs() <= 1e-11 * (1.0 + a.abs()),
                "4T Woodbury dx mismatch: seq={a} par={b}"
            );
        }
        for (a, b) in wdy_seq.iter().zip(&wdy_par) {
            assert!(
                (a - b).abs() <= 1e-11 * (1.0 + a.abs()),
                "4T Woodbury dy mismatch: seq={a} par={b}"
            );
        }
    }

    #[test]
    fn supernodal_sweep_par_matches_sequential_llt_and_ldlt() {
        // Multi-branch grid coupled to a separator exercises multi-child
        // etree forward merge and backward parallel sweeps on both LLT & LDLT.
        let n_rows = 1024usize;
        let offsets = [0, 1, 17, 67, 193];
        let columns: Vec<Vec<(u32, f64)>> = (0..n_rows)
            .map(|j| {
                let mut col: Vec<_> = offsets
                    .iter()
                    .enumerate()
                    .map(|(k, &off)| (((j + off) % n_rows) as u32, if k == 0 { 4.0 } else { -0.5 }))
                    .collect();
                col.sort_unstable_by_key(|&(r, _)| r);
                col
            })
            .collect();
        let p = Problem::new(n_rows, &columns, vec![]);
        let f = p.form();
        let h = vec![1.7; f.num_vars()];
        let reg = Reg {
            primal: 1e-4,
            dual: 1e-4,
        };
        let workers = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
        let ctl = Control {
            threads: 4,
            ..Control::default()
        };
        for form_kind in [KktFormulation::NormalEquations, KktFormulation::Augmented] {
            let opt = KktOptions {
                formulation: form_kind,
                ..Default::default()
            };
            let (s, etree, factor, bk_perm, bk_piv2, sn_flags, ldlt, n) = match form_kind {
                KktFormulation::NormalEquations => {
                    let mut ne = NormalEquationsKkt::analyze(f, &opt, &ctl).unwrap();
                    workers.install(|| ne.refactor(&h, reg, &ctl).unwrap());
                    let sp = ne.solve_state.sparse;
                    let SymbolicCholeskyRaw::Supernodal(s) = sp.numeric.symbolic else {
                        panic!("expected supernodal NE");
                    };
                    (
                        s,
                        sp.numeric.etree.unwrap(),
                        sp.numeric.factor,
                        sp.numeric.bk_perm,
                        sp.numeric.bk_pivot_2x2,
                        sp.numeric.sn_pivot_flags,
                        false,
                        sp.rhs.len(),
                    )
                }
                KktFormulation::Augmented => {
                    let mut aug = AugmentedKkt::analyze(f, &opt, &ctl).unwrap();
                    workers.install(|| aug.refactor(&h, reg, &ctl).unwrap());
                    let sp = aug.state.sparse;
                    let SymbolicCholeskyRaw::Supernodal(s) = sp.numeric.symbolic else {
                        panic!("expected supernodal AUG");
                    };
                    (
                        s,
                        sp.numeric.etree.unwrap(),
                        sp.numeric.factor,
                        sp.numeric.bk_perm,
                        sp.numeric.bk_pivot_2x2,
                        sp.numeric.sn_pivot_flags,
                        true,
                        sp.rhs.len(),
                    )
                }
                _ => unreachable!(),
            };
            let bk = BkPivotRef {
                perm: &bk_perm,
                pivot_2x2: &bk_piv2,
                flags: &sn_flags,
            };
            let rhs_orig: Vec<f64> = (0..n).map(|i| ((i * 7 + 3) % 29) as f64 - 14.0).collect();
            let mut rhs_seq = rhs_orig.clone();
            let mut rhs_par = rhs_orig;
            let mut stack_buf = MemBuffer::new(StackReq::new::<f64>(etree.max_front));
            supernodal_sweep::<false>(
                &s,
                &factor,
                bk,
                &mut rhs_seq,
                ldlt,
                1,
                MemStack::new(&mut stack_buf),
            );
            supernodal_sweep::<true>(
                &s,
                &factor,
                bk,
                &mut rhs_seq,
                ldlt,
                1,
                MemStack::new(&mut stack_buf),
            );
            workers.install(|| {
                supernodal_sweep_par(&s, &etree, &factor, bk, &mut rhs_par, ldlt, 4);
            });
            for (i, (a, b)) in rhs_seq.iter().zip(&rhs_par).enumerate() {
                assert!(
                    (a - b).abs() <= 1e-9 * (1.0 + a.abs()),
                    "supernodal_sweep_par mismatch (ldlt={ldlt}, i={i}): seq={a} par={b}"
                );
            }
        }
    }

    #[test]
    fn mega_row_parallel_assembly_and_wide_csc_spmv_match_1t() {
        // Wide dualized-like matrix: m = 300, n = 70_000, with rows 0 and 1
        // acting as mega-rows (degree >= 35_000, row_work >= 250_000).
        let m = 300usize;
        let n = 70_000usize;
        let mut columns = Vec::with_capacity(n);
        for j in 0..n {
            let mut rows = Vec::with_capacity(8);
            rows.push(0u32);
            for k in 0..7usize {
                let r = 1 + ((j.wrapping_mul(17) + k.wrapping_mul(59)) % (m - 1));
                rows.push(r as u32);
            }
            rows.sort_unstable();
            rows.dedup();
            let col: Vec<(u32, f64)> = rows
                .into_iter()
                .enumerate()
                .map(|(idx, r)| (r, if (j + idx) % 2 == 0 { 1.0 } else { -0.5 }))
                .collect();
            columns.push(col);
        }
        let p = Problem::new(m, &columns, vec![0, 1, (m - 1) as u32]);
        let f = p.form();
        let workers = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
        let seq_ctl = Control {
            threads: 1,
            ..Default::default()
        };
        let par_ctl = Control {
            threads: 4,
            ..Default::default()
        };
        let opt = KktOptions {
            formulation: KktFormulation::NormalEquations,
            enable_woodbury: false,
            ..Default::default()
        };
        let mut ne_seq = NormalEquationsKkt::analyze(f, &opt, &seq_ctl).unwrap();
        let (mut ne_par, probe_par) = workers.install(|| {
            assert!(
                !CsrMatrix::should_build(f.structural, 4),
                "wide matrix with small m should skip CSR and use cache-local CSC"
            );
            (
                NormalEquationsKkt::analyze(f, &opt, &par_ctl).unwrap(),
                probe_kkt_cost(f, &opt, &par_ctl).unwrap(),
            )
        });
        assert!(
            !ne_par.mega_rows.is_empty(),
            "expected mega-row detection for skewed rows 0 and 1"
        );
        assert_eq!(
            probe_par.estimated_bytes, ne_par.solve_state.sparse.required,
            "probe budget must match materialized mega-row budget"
        );
        assert!(ne_par.solve_state.csr.is_none());

        let h: Vec<f64> = (0..f.num_vars()).map(|j| 0.5 + (j % 11) as f64 * 0.25).collect();
        let rx: Vec<f64> = (0..f.num_vars()).map(|j| ((j * 7) % 19) as f64 * 0.1 - 0.9).collect();
        let ry: Vec<f64> = (0..f.num_rows()).map(|i| ((i * 5) % 17) as f64 * 0.1 - 0.8).collect();
        let reg = Reg::default();

        ne_seq.refactor(&h, reg, &seq_ctl).unwrap();
        let mut dx_seq = vec![0.0; f.num_vars()];
        let mut dy_seq = vec![0.0; f.num_rows()];
        ne_seq.solve(&rx, &ry, &mut dx_seq, &mut dy_seq, &seq_ctl).unwrap();

        let (dx_par, dy_par) = workers.install(|| {
            ne_par.refactor(&h, reg, &par_ctl).unwrap();
            let mut dx = vec![0.0; f.num_vars()];
            let mut dy = vec![0.0; f.num_rows()];
            ne_par.solve(&rx, &ry, &mut dx, &mut dy, &par_ctl).unwrap();
            (dx, dy)
        });
        for (a, b) in ne_seq.solve_state.sparse.values.iter().zip(&ne_par.solve_state.sparse.values)
        {
            assert!(
                (a - b).abs() <= 1e-12 * (1.0 + a.abs()),
                "mega-row 4T assembled value mismatch: seq={a} par={b}"
            );
        }
        for (a, b) in dx_seq.iter().zip(&dx_par) {
            assert!(
                (a - b).abs() <= 1e-10 * (1.0 + a.abs()),
                "mega-row 4T dx mismatch: seq={a} par={b}"
            );
        }
        for (a, b) in dy_seq.iter().zip(&dy_par) {
            assert!(
                (a - b).abs() <= 1e-10 * (1.0 + a.abs()),
                "mega-row 4T dy mismatch: seq={a} par={b}"
            );
        }
    }

    #[test]
    fn supernodal_syrk_contiguous_and_blocked_par_solve_match_1t() {
        // Banded + separator matrix with wide frontal panels (width >= 256,
        // stride >= 1024) exercises TriangularLower SYRK, contiguous in-place
        // updates, top-of-etree parallel GEMM, and blocked parallel solve.
        let n = 1100usize;
        let band = 260usize;
        let mut pattern = Pattern {
            dim: n,
            ptr: vec![0],
            row: Vec::new(),
        };
        for i in 0..n {
            pattern.row.extend(i..(i + band).min(n));
            pattern.ptr.push(pattern.row.len());
        }
        let workers = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
        let seq_ctl = Control {
            threads: 1,
            ..Default::default()
        };
        let par_ctl = Control {
            threads: 4,
            ..Default::default()
        };
        for ldlt in [false, true] {
            let plan_seq =
                SparsePlan::analyze(&pattern, 0, ldlt, Default::default(), 1, &seq_ctl).unwrap();
            let plan_par = workers.install(|| {
                SparsePlan::analyze(&pattern, 0, ldlt, Default::default(), 1, &par_ctl).unwrap()
            });
            let (mut f_seq, dest_seq) = plan_seq.allocate(&seq_ctl).unwrap();
            let (mut f_par, dest_par) = plan_par.allocate(&par_ctl).unwrap();
            f_seq.values.fill(-0.02);
            f_par.values.fill(-0.02);
            for (j, &p) in pattern.ptr[..n].iter().enumerate() {
                let diag = if ldlt && j < n / 2 { -512.0 } else { 512.0 };
                f_seq.values[dest_seq[p]] = diag;
                f_par.values[dest_par[p]] = diag;
            }
            let primal = if ldlt { n / 2 } else { 0 };
            f_seq.factorize(primal).unwrap();
            workers.install(|| f_par.factorize(primal).unwrap());

            let rhs: Vec<f64> = (0..n).map(|i| ((i * 7 + 3) % 23) as f64 - 11.0).collect();
            for (v, &i) in f_seq.rhs.iter_mut().zip(&f_seq.permutation) {
                *v = rhs[i];
            }
            for (v, &i) in f_par.rhs.iter_mut().zip(&f_par.permutation) {
                *v = rhs[i];
            }
            f_seq.numeric.solve(&mut f_seq.rhs, n, 1);
            workers.install(|| {
                let SymbolicCholeskyRaw::Supernodal(ref s) = f_par.numeric.symbolic else {
                    panic!("expected supernodal factor");
                };
                let etree = f_par.numeric.etree.as_ref().unwrap();
                let bk = f_par.numeric.bk_ref();
                supernodal_sweep_par(s, etree, &f_par.numeric.factor, bk, &mut f_par.rhs, ldlt, 4);
            });
            let mut x_seq = vec![0.0; n];
            let mut x_par = vec![0.0; n];
            for (&v, &i) in f_seq.rhs.iter().zip(&f_seq.permutation) {
                x_seq[i] = v;
            }
            for (&v, &i) in f_par.rhs.iter().zip(&f_par.permutation) {
                x_par[i] = v;
            }
            for (i, (a, b)) in x_seq.iter().zip(&x_par).enumerate() {
                assert!(
                    (a - b).abs() <= 1e-9 * (1.0 + a.abs()),
                    "large supernode ldlt={ldlt} i={i}: seq={a} par={b}"
                );
            }
        }
    }

    #[test]
    fn tall_skinny_select_plan_skips_speculative_ne_and_honors_cancel() {
        // Tall-skinny sorrell3-like shape: m = 15_000 rows, n = 200 columns
        // each of degree 200. Augmented must be chosen quickly without running
        // speculative parallel NormalPlan analysis.
        let m = 15_000usize;
        let n = 200usize;
        let columns: Vec<Vec<(u32, f64)>> = (0..n)
            .map(|j| {
                let mut rows: Vec<u32> = (0..200).map(|k| ((j * 73 + k * 71) % m) as u32).collect();
                rows.sort_unstable();
                rows.dedup();
                rows.into_iter().map(|r| (r, 1.0)).collect()
            })
            .collect();
        let p = Problem::new(m, &columns, (0..m as u32).collect());
        let f = p.form();
        let workers = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
        let ctl = Control {
            threads: 4,
            max_bytes: 8usize << 30,
            ..Default::default()
        };
        let t0 = Instant::now();
        let probed = workers.install(|| probe_kkt_plan(f, &KktOptions::default(), &ctl)).unwrap();
        assert!(probed.summary.selected_augmented);
        assert!(
            t0.elapsed() < Duration::from_secs(2),
            "tall-skinny probe took {:?}",
            t0.elapsed()
        );
        // Cancellation exits immediately.
        let flag = AtomicBool::new(true);
        let cancelled = Control {
            cancel: Cancel::new(&flag),
            ..ctl
        };
        let t_c = Instant::now();
        assert!(matches!(
            probe_kkt_plan(f, &KktOptions::default(), &cancelled),
            Err(KktError::Interrupted)
        ));
        assert!(t_c.elapsed() < Duration::from_millis(20));
    }

    #[test]
    fn amd_interruptible_parity_and_mid_ordering_cancel() {
        // 1. Verify bijection and fill parity against faer::amd::order on a grid.
        let p = coupled_grid(24);
        let f = p.form();
        let ctl = Control::default();
        let layout = NormalLayout::new(f, &KktOptions::default(), &ctl).unwrap();
        let mut is_dense = vec![false; f.structural.cols];
        for &j in &layout.dense {
            is_dense[j] = true;
        }
        let (pattern, _, _) = normal_pattern(f, &is_dense, layout.extra, None, &ctl).unwrap();
        let n = pattern.dim;
        let nz = pattern.row.len();
        let mut scratch = MemBuffer::new(amd_interruptible_scratch(n, nz));
        let (perm, inv) = amd_order_interruptible(
            &pattern,
            amd::Control::default(),
            MemStack::new(&mut scratch),
            &ctl,
        )
        .unwrap();
        assert_eq!(perm.len(), n);
        assert_eq!(inv.len(), n);
        for i in 0..n {
            assert_eq!(perm[inv[i]], i);
            assert_eq!(inv[perm[i]], i);
        }
        let (upper_ours, _) = permuted_upper(&pattern, &inv, &ctl).unwrap();
        let mut etree = vec![0usize; n];
        let mut cnt_buf = MemBuffer::new(qr::col_etree_scratch::<usize>(n, n));
        let tree = qr::col_etree(upper_ours.view(), None, &mut etree, MemStack::new(&mut cnt_buf));
        let (_, fill_ours) =
            bounded_column_counts(&upper_ours, tree.into_inner(), 0, &ctl).unwrap();

        let mut faer_perm = vec![0usize; n];
        let mut faer_inv = vec![0usize; n];
        let mut faer_buf = MemBuffer::new(amd::order_scratch::<usize>(n, nz));
        amd::order(
            &mut faer_perm,
            &mut faer_inv,
            pattern.view(),
            amd::Control::default(),
            MemStack::new(&mut faer_buf),
        )
        .unwrap();
        let (upper_faer, _) = permuted_upper(&pattern, &faer_inv, &ctl).unwrap();
        let tree_faer =
            qr::col_etree(upper_faer.view(), None, &mut etree, MemStack::new(&mut cnt_buf));
        let (_, fill_faer) =
            bounded_column_counts(&upper_faer, tree_faer.into_inner(), 0, &ctl).unwrap();
        assert!(
            fill_ours <= fill_faer + fill_faer / 10 + 16,
            "interruptible AMD fill regression: ours={fill_ours} vs faer={fill_faer}"
        );

        // 2. Mid-ordering cancellation on a 170k-node graph must abort promptly.
        let big_n = 170_000usize;
        let mut ptr = Vec::with_capacity(big_n + 1);
        let mut row = Vec::with_capacity(big_n * 4);
        ptr.push(0);
        for j in 0..big_n {
            row.push(j);
            if j + 1 < big_n {
                row.push(j + 1);
            }
            if j + 257 < big_n {
                row.push(j + 257);
            }
            if j + 1021 < big_n {
                row.push(j + 1021);
            }
            ptr.push(row.len());
        }
        let big_pat = Pattern {
            dim: big_n,
            ptr,
            row,
        };
        let cancel = std::sync::Arc::new(AtomicBool::new(false));
        let cancel_bg = cancel.clone();
        let trigger = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(5));
            cancel_bg.store(true, AtomicOrdering::Relaxed);
        });
        let cancel_ctl = Control {
            cancel: Cancel::new(&cancel),
            ..Control::default()
        };
        let mut big_scratch = MemBuffer::new(amd_interruptible_scratch(big_n, big_pat.row.len()));
        let t0 = Instant::now();
        let res = amd_order_interruptible(
            &big_pat,
            amd::Control::default(),
            MemStack::new(&mut big_scratch),
            &cancel_ctl,
        );
        let dt = t0.elapsed();
        trigger.join().unwrap();
        assert!(
            matches!(res, Err(KktError::Interrupted)),
            "expected Interrupted, got ok={}",
            res.is_ok()
        );
        assert!(dt < Duration::from_millis(250), "mid-AMD cancel took {dt:?} on 170k-node graph");
    }

    #[test]
    fn repair_zero_slack_dual_order_defers_saturated_equality_row() {
        // Primal columns: 0, 1 (sparse), 2, 3 (deferred dense tail).
        // Dual rows (indices 4..8):
        //   r0 (4, zero-slack): touches {0, 2}
        //   r1 (5, zero-slack): touches {0, 3} -> shares only sparse col 0 with r0!
        //   r2 (6, slacked):    touches {2, 3} -> has slack, must NOT be deferred
        //   r3 (7, zero-slack): touches {1}    -> matched directly to col 1
        // Initial AMD-like order puts sparse cols {0, 1} first, then dual rows {4, 5, 6, 7},
        // then dense primal cols {2, 3} last. Without repair, r1 (5) is eliminated before
        // dense col 3 after r0 already saturated col 0, giving an O(reg.dual) pivot.
        let n_kept = 4;
        let dim = 8;
        let cols: [Vec<usize>; 8] = [
            vec![0, 4, 5],
            vec![1, 7],
            vec![2, 4, 6],
            vec![3, 5, 6],
            vec![4],
            vec![5],
            vec![6],
            vec![7],
        ];
        let mut ptr = vec![0usize];
        let mut row = Vec::new();
        for c in &cols {
            row.extend_from_slice(c);
            ptr.push(row.len());
        }
        let pattern = Pattern { dim, ptr, row };
        let row_has_slack = [false, false, true, false];
        let mut perm = vec![0, 1, 4, 5, 6, 7, 2, 3];
        let mut inv = vec![0; dim];
        for (pos, &orig) in perm.iter().enumerate() {
            inv[orig] = pos;
        }
        let deferred = repair_zero_slack_dual_order(
            &pattern,
            n_kept,
            &row_has_slack,
            &mut perm,
            &mut inv,
            &Control::default(),
        )
        .unwrap();
        assert_eq!(deferred, 1);
        for i in 0..dim {
            assert_eq!(perm[inv[i]], i);
            assert_eq!(inv[perm[i]], i);
        }
        // Row r1 (vertex 5) must be placed strictly after its dense primal neighbor 3.
        assert!(inv[5] > inv[3], "perm={perm:?} inv={inv:?}");
        // Matched zero-slack rows (4, 7) and slacked row (6) remain ahead of dense tail.
        assert!(inv[4] < inv[2]);
        assert!(inv[6] < inv[2]);
        assert!(inv[7] < inv[2]);
    }

    #[test]
    fn augmented_kkt_dense_primal_equality_rows_avoid_reg_pivot_growth() {
        // Construct an augmented system where m > 1.5 * n_kept triggers aggressive
        // AMD dense deferral of primal columns `0..4`, while two zero-slack equality
        // rows share a single sparse column and depend on the dense columns.
        // Without prefix-matching repair, LDL^T hits an O(reg.dual) pivot and loses
        // ~10 digits even with H = I.
        let n_dense = 4usize;
        let n_sparse = 12usize;
        let n_cols = n_dense + n_sparse;
        let m = 40usize; // m > 1.5 * n_cols triggers ordering.dense scaling
        let mut start = vec![0usize];
        let mut row = Vec::new();
        let mut value = Vec::new();
        // 4 dense primal columns touching all 40 rows.
        for j in 0..n_dense {
            for r in 0..m {
                row.push(r as u32);
                value.push(1.0 + 0.1 * ((j + r) % 7) as f64);
            }
            start.push(row.len());
        }
        // Sparse columns: col 4 touches rows 0 and 1 (creating k=2 > p=1 with
        // dense cols 0..4), remaining sparse cols touch rows 2..m.
        row.extend_from_slice(&[0, 1]);
        value.extend_from_slice(&[1.0, 1.0]);
        start.push(row.len());
        for s in 1..n_sparse {
            let r0 = (2 + (s - 1) * 3) % m;
            let r1 = (r0 + 1) % m;
            let r2 = (r0 + 2) % m;
            let mut rs = [r0, r1, r2];
            rs.sort_unstable();
            for &r in &rs {
                row.push(r as u32);
                value.push(1.0);
            }
            start.push(row.len());
        }
        // Logical slacks on rows 2..m, leaving rows 0 and 1 as zero-slack equalities.
        let logical_row: Vec<u32> = (2..m as u32).collect();
        let n_total = n_cols + logical_row.len();
        let csc = Csc {
            rows: m,
            cols: n_cols,
            start: &start,
            row: &row,
            value: &value,
        };
        let b = vec![1.0; m];
        let c = vec![0.5; n_total];
        let lower = vec![0.0; n_total];
        let upper = vec![f64::INFINITY; n_total];
        let f = Form {
            structural: csc,
            logical_row: &logical_row,
            b: &b,
            c: &c,
            lower: &lower,
            upper: &upper,
            offset: 0.0,
        };
        let ctl = Control::default();
        let opt = KktOptions::default();
        let mut kkt = AugmentedKkt::analyze(f, &opt, &ctl).unwrap();
        let h = vec![1.0; n_total];
        let reg = Reg {
            primal: 1e-12,
            dual: 1e-10,
        };
        let fstats = kkt.refactor(&h, reg, &ctl).unwrap();
        assert_eq!(fstats.pivot_perturbations, 0);
        let rx: Vec<f64> = (0..n_total).map(|j| ((j % 11) as f64 - 5.0) * 0.25).collect();
        let ry: Vec<f64> = (0..m).map(|i| ((i % 9) as f64 - 4.0) * 0.5).collect();
        let mut dx = vec![0.0; n_total];
        let mut dy = vec![0.0; m];
        let sstats = kkt.solve(&rx, &ry, &mut dx, &mut dy, &ctl).unwrap();
        assert!(
            sstats.max_residual <= 1e-12,
            "expected accurate augmented solve, got residual={:e}",
            sstats.max_residual
        );
    }

    #[test]
    fn refinement_ignores_machine_noise_on_zero_components_without_masking_real_errors() {
        // 4 rows, 4 structural cols:
        // - row 0 & col 0: active O(1) block
        // - row 1 & col 1: coupled zero-RHS block carrying 1e-32 / 1e-43 roundoff dust
        //   (pure |r|/scale == 1.0, which previously aborted refinement on ns1687037)
        // - row 2: null row (row_l1 == 0) to verify inconsistent null rows are never masked
        // - row 3 & col 3: active variable with huge diag = 1e14 and dx = 1e-14
        let p = Problem::new(
            4,
            &[
                vec![(0, 2.0)],
                vec![(1, 1.5)],
                vec![(0, 0.5), (1, 0.5)],
                vec![(3, 1.0)],
            ],
            vec![],
        );
        let f = p.form();
        let ctl = Control::default();
        let reg = Reg {
            primal: 1e-12,
            dual: 1e-10,
        };
        let opt = KktOptions {
            max_refinement_steps: 2,
            refinement_tol: 1e-12,
            ..Default::default()
        };
        let diag = [1.0, 1.0, 1.0, 1e14];
        let mut work = Refinement::new(f);

        // 1. Exact on active rows/cols, but row 1 and col 1 carry 1e-32 / 1e-43 dust
        //    so pure componentwise |r| / scale == 1.0. Arioli-Demmel-Duff fallback
        //    must recognize this as machine-noise and accept without allocation.
        let rx = [1.0, 0.0, 0.5, 0.0];
        let ry = [2.0, 0.0, 0.0, 0.0];
        // Solve row 0 & cols 0, 2 exactly:
        //   dy0 = (2.0 + 2.0*1.0 + 0.5*0.5) / (4.0 + 0.25 + 1e-10)
        //   dx0 = 2.0 * dy0 - 1.0, dx2 = 0.5 * dy0 - 0.5
        let dy0 = (2.0 + 2.0 * 1.0 + 0.5 * 0.5) / (4.25 + reg.dual);
        let dx0 = 2.0 * dy0 - 1.0;
        let dx2 = 0.5 * dy0 - 0.5;
        let mut dx = [dx0, 1.79e-43, dx2, 0.0];
        let dy = [dy0, 8.96e-44, 0.0, 0.0];
        // Ensure pure componentwise error on row 1 would have been ~1.0.
        let raw_r1 = (ry[1] - reg.dual * dy[1] - 1.5 * dx[1] - 0.5 * dx[2]).abs();
        assert!(raw_r1 > 0.0);
        // Zero out dx[2]'s contribution to row 1 by testing a decoupled zero row:
        let p_decoupled =
            Problem::new(4, &[vec![(0, 2.0)], vec![(1, 1.5)], vec![], vec![(3, 1.0)]], vec![]);
        let fd = p_decoupled.form();
        let mut work_d = Refinement::new(fd);
        let dy0_d = (2.0 + 2.0 * 1.0) / (4.0 + reg.dual);
        let dx0_d = 2.0 * dy0_d - 1.0;
        let (res, allocs) = allocations::count(|| {
            refine(
                fd,
                &diag,
                reg,
                &opt,
                &[1.0, 0.0, 0.0, 0.0],
                &[2.0, 0.0, 0.0, 0.0],
                &mut [0.0; 4],
                &mut [0.0; 4],
                &ctl,
                &mut work_d,
                |_, _, out_x, out_y| {
                    out_x.copy_from_slice(&[dx0_d, 1.793_752e-43, 0.0, 0.0]);
                    out_y.copy_from_slice(&[dy0_d, 8.968_310e-44, 0.0, 0.0]);
                    Ok(())
                },
            )
        });
        let stats = res.unwrap();
        assert_eq!(allocs, 0);
        assert!(
            stats.max_residual <= 1e-12,
            "zero-component dust must not fail refine, got {:e}",
            stats.max_residual
        );

        // 2. Inconsistent null row (row 2 has row_l1 == 0) must still be rejected even
        //    when another row has huge RHS 1e15.
        let huge_dy0 = (1e15 + 2.0) / (4.0 + reg.dual);
        let huge_dx0 = 2.0 * huge_dy0 - 1.0;
        let null_row_err = residual(
            fd,
            &diag,
            Reg {
                primal: 0.0,
                dual: 0.0,
            },
            &[1.0, 0.0, 0.0, 0.0],
            &[1e15, 0.0, 1.0, 0.0],
            &[huge_dx0, 0.0, 0.0, 0.0],
            &[huge_dy0, 0.0, 0.0, 0.0],
            &mut work_d.ex,
            &mut work_d.ey,
            &mut work_d.row_scale,
            &work_d.row_l1,
            &work_d.col_l1,
            &ctl,
        )
        .unwrap();
        assert!(
            (null_row_err - 1.0).abs() <= 1e-12,
            "null row error must remain 1.0, got {null_row_err:e}"
        );

        // 3. Active variable with huge diag[3] = 1e14 and dx[3] = 1e-14 (diag*dx = 1.0)
        //    must still catch a real 1e-6 residual.
        let active_err = residual(
            f,
            &diag,
            reg,
            &[1.0, 0.0, 0.5, 0.0],
            &[2.0, 0.0, 0.0, 0.0],
            &[dx0, 0.0, dx2, 1e-14],
            &[dy0, 0.0, 0.0, 1.0 - 1e-6],
            &mut work.ex,
            &mut work.ey,
            &mut work.row_scale,
            &work.row_l1,
            &work.col_l1,
            &ctl,
        )
        .unwrap();
        assert!(
            active_err >= 1e-7,
            "huge diag active variable error must not be masked, got {active_err:e}"
        );

        // 4. Nonfinite solution entries must report INFINITY.
        dx[0] = f64::NAN;
        let nan_err = residual(
            f,
            &diag,
            reg,
            &rx,
            &ry,
            &dx,
            &dy,
            &mut work.ex,
            &mut work.ey,
            &mut work.row_scale,
            &work.row_l1,
            &work.col_l1,
            &ctl,
        )
        .unwrap();
        assert!(!nan_err.is_finite());
    }

    #[test]
    fn parallel_supernodal_ldlt_and_refine_match_1t_across_thread_counts() {
        // Part A: Sparse augmented-like indefinite matrix with many narrow descendants
        // feeding into a wide dense root separator (`width >= 96`, `use_stripe_par = true`).
        // Verify SupernodalEtree LDL^T produces bit-close factors and solves across
        // 1, 4, 8, 14, and 16 threads.
        let n_sep = 96usize;
        let n_leaves = 480usize;
        let n = n_leaves + n_sep;
        let primal = n_leaves;
        let mut pattern = Pattern {
            dim: n,
            ptr: vec![0],
            row: Vec::new(),
        };
        for j in 0..n_leaves {
            pattern.row.push(j);
            let s0 = n_leaves + (j % n_sep);
            let s1 = n_leaves + ((j * 7 + 13) % n_sep);
            let s2 = n_leaves + ((j * 17 + 29) % n_sep);
            let mut sep = [s0, s1, s2];
            sep.sort_unstable();
            let mut prev = j;
            for r in sep {
                if r != prev {
                    pattern.row.push(r);
                    prev = r;
                }
            }
            pattern.ptr.push(pattern.row.len());
        }
        for j in n_leaves..n {
            pattern.row.extend(j..n);
            pattern.ptr.push(pattern.row.len());
        }
        let fill_values = |f: &mut SparseFactor, dest: &[usize]| {
            f.values.fill(0.05);
            for (j, &p) in pattern.ptr[..n].iter().enumerate() {
                f.values[dest[p]] = if j < primal { -12.0 } else { 128.0 };
            }
        };
        let rhs: Vec<f64> = (0..n)
            .map(|i| {
                if i % 5 == 0 {
                    0.0
                } else {
                    ((i * 11 + 3) % 19) as f64 - 9.0
                }
            })
            .collect();

        let seq_ctl = Control {
            threads: 1,
            ..Default::default()
        };
        let plan_seq =
            SparsePlan::analyze(&pattern, 0, true, Default::default(), 1, &seq_ctl).unwrap();
        let (mut f_seq, dest_seq) = plan_seq.allocate(&seq_ctl).unwrap();
        fill_values(&mut f_seq, &dest_seq);
        f_seq.factorize(primal).unwrap();
        for (v, &i) in f_seq.rhs.iter_mut().zip(&f_seq.permutation) {
            *v = rhs[i];
        }
        f_seq.numeric.solve(&mut f_seq.rhs, n, 1);
        let mut x_seq = vec![0.0; n];
        for (&v, &i) in f_seq.rhs.iter().zip(&f_seq.permutation) {
            x_seq[i] = v;
        }

        for &threads in &[4usize, 8, 14, 16] {
            let workers = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
            let par_ctl = Control {
                threads,
                ..Default::default()
            };
            let (fac_par, x_par) = workers.install(|| {
                let plan_par =
                    SparsePlan::analyze(&pattern, 0, true, Default::default(), 1, &par_ctl)
                        .unwrap();
                let (mut f_par, dest_par) = plan_par.allocate(&par_ctl).unwrap();
                fill_values(&mut f_par, &dest_par);
                // Force full thread count into SupernodalEtree to exercise stripe_par
                // at every requested thread count (including 14 and 16).
                f_par.numeric.threads = threads;
                f_par.factorize(primal).unwrap();
                for (v, &i) in f_par.rhs.iter_mut().zip(&f_par.permutation) {
                    *v = rhs[i];
                }
                f_par.numeric.solve(&mut f_par.rhs, n, 1);
                let mut x = vec![0.0; n];
                for (&v, &i) in f_par.rhs.iter().zip(&f_par.permutation) {
                    x[i] = v;
                }
                (f_par.numeric.factor, x)
            });
            for (k, (&a, &b)) in f_seq.numeric.factor.iter().zip(&fac_par).enumerate() {
                assert!(
                    (a - b).abs() <= 1e-11 * (1.0 + a.abs()),
                    "etree LDLT factor mismatch at threads={threads} idx={k}: seq={a} par={b}"
                );
            }
            for (i, (&a, &b)) in x_seq.iter().zip(&x_par).enumerate() {
                assert!(
                    (a - b).abs() <= 1e-10 * (1.0 + a.abs()),
                    "etree LDLT solve mismatch at threads={threads} i={i}: seq={a} par={b}"
                );
            }
        }

        // Part B: Parallel SpMV residual (`nnz > PARALLEL_SPMV_NNZ`, `row_tasks > 1`)
        // with exact-zero rows carrying 1e-32 roundoff dust must stay <= 1e-12 across
        // 1, 4, 8, 14, and 16 threads despite chunk-summation reordering.
        let m = 400usize;
        let cols = 2600usize;
        let mut columns = Vec::with_capacity(cols);
        for j in 0..cols {
            let mut col = Vec::with_capacity(44);
            let parity = j & 1;
            let half = m / 2;
            let base = (j * 13) % half;
            for k in 0..44 {
                let row_idx = (((base + k) % half) * 2) + parity;
                col.push((row_idx as u32, if (j + k) % 3 == 0 { -1.0 } else { 1.0 }));
            }
            col.sort_unstable_by_key(|&(r, _)| r);
            col.dedup_by_key(|&mut (r, _)| r);
            columns.push(col);
        }
        let p = Problem::new(m, &columns, vec![]);
        let f = p.form();
        assert!(f.structural.row.len() >= PARALLEL_SPMV_NNZ);
        let diag = vec![1.0; cols];
        let reg = Reg {
            primal: 1e-12,
            dual: 1e-10,
        };
        let dx: Vec<f64> = (0..cols)
            .map(|j| {
                if j % 2 == 0 {
                    1.0 + (j % 7) as f64 * 0.1
                } else {
                    1.23e-32 * if j % 4 == 1 { 1.0 } else { -1.0 }
                }
            })
            .collect();
        let dy: Vec<f64> = (0..m)
            .map(|i| {
                if i % 2 == 0 {
                    0.5 - (i % 5) as f64 * 0.1
                } else {
                    2.46e-32 * if i % 4 == 1 { 1.0 } else { -1.0 }
                }
            })
            .collect();
        // Construct exact RHS for even (active) equations and exact 0.0 for odd (zero) equations.
        let mut rx = vec![0.0; cols];
        let mut ry = vec![0.0; m];
        for j in 0..cols {
            if j % 2 == 0 {
                let mut at_y = 0.0;
                for idx in f.structural.start[j]..f.structural.start[j + 1] {
                    let i = f.structural.row[idx] as usize;
                    let v = f.structural.value[idx];
                    at_y += v * dy[i];
                    ry[i] += v * dx[j];
                }
                rx[j] = at_y - diag[j] * dx[j];
            }
        }
        for i in (0..m).step_by(2) {
            ry[i] += reg.dual * dy[i];
        }
        for &threads in &[1usize, 4, 8, 14, 16] {
            let workers = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
            let ctl = Control {
                threads,
                ..Default::default()
            };
            let err = workers.install(|| {
                if threads >= 4 {
                    assert!(
                        spmv_row_tasks(m, cols, f.structural.row.len(), threads) > 1,
                        "expected parallel residual SpMV at threads={threads}"
                    );
                }
                let mut work = Refinement::new(f);
                residual(
                    f,
                    &diag,
                    reg,
                    &rx,
                    &ry,
                    &dx,
                    &dy,
                    &mut work.ex,
                    &mut work.ey,
                    &mut work.row_scale,
                    &work.row_l1,
                    &work.col_l1,
                    &ctl,
                )
                .unwrap()
            });
            assert!(
                err <= 1e-12,
                "parallel residual with zero-row dust failed at threads={threads}: err={err:e}"
            );
        }
    }

    #[test]
    fn hopcroft_karp_konig_vertex_separator_is_valid_and_minimal() {
        // Construct an asymmetric bipartite cut graph: 10 vertices on side 0 all
        // connecting only to 3 hub vertices on side 1, plus an isolated vertex
        // on each side. Minimum vertex cover size is 3 (all 3 hubs on side 1).
        let n = 15usize;
        let mut adj = vec![Vec::<u32>::new(); n];
        for u in 0..10 {
            for v in 10..13 {
                adj[u].push(v as u32);
                adj[v].push(u as u32);
            }
        }
        // Internal edges inside side 0 (0..10 + 13) and side 1 (10..13 + 14).
        adj[0].push(13);
        adj[13].push(0);
        adj[10].push(14);
        adj[14].push(10);
        let mut xadj = vec![0usize];
        let mut adjncy = Vec::new();
        for nbrs in &adj {
            adjncy.extend_from_slice(nbrs);
            xadj.push(adjncy.len());
        }
        let g = NdGraph {
            nv: n,
            vwgt: vec![1u32; n],
            xadj,
            adjncy: adjncy.clone(),
            adjwgt: vec![1u32; adjncy.len()],
        };
        let mut part = vec![0u8; n];
        for v in [10usize, 11, 12, 14] {
            part[v] = 1;
        }
        let sep = g.edge_cut_to_vertex_sep(&part);
        let sep_cnt = sep.iter().filter(|&&p| p == 2).count();
        assert_eq!(sep_cnt, 3, "exact Konig cover must select the 3 hubs");
        // Verify separator invariant: zero edges connect part 0 and part 1.
        for u in 0..n {
            for &v in &g.adjncy[g.xadj[u]..g.xadj[u + 1]] {
                assert!(
                    !((sep[u] == 0 && sep[v as usize] == 1)
                        || (sep[u] == 1 && sep[v as usize] == 0)),
                    "direct edge between side 0 and side 1 across separator: ({u}, {v})"
                );
            }
        }
    }

    #[test]
    fn mlnd_order_is_deterministic_bijection_and_reduces_3d_grid_flops() {
        // Build a 16x16x16 3D 27-point finite-element stencil (4096 nodes) +
        // 1 isolated node + 1 dense border node connected to 400 grid vertices.
        // On 3D FEM meshes greedy AMD suffers severe separator drift while MLND
        // cuts clean planar separators and cuts factorization FLOPs.
        let side = 16usize;
        let grid_n = side * side * side;
        let n = grid_n + 2;
        let iso = grid_n;
        let dense = grid_n + 1;
        let mut cols = vec![Vec::<usize>::new(); n];
        for z in 0..side {
            for y in 0..side {
                for x in 0..side {
                    let u = (z * side + y) * side + x;
                    for dz in -1isize..=1 {
                        for dy in -1isize..=1 {
                            for dx in -1isize..=1 {
                                let (nx, ny, nz) =
                                    (x as isize + dx, y as isize + dy, z as isize + dz);
                                if nx >= 0
                                    && nx < side as isize
                                    && ny >= 0
                                    && ny < side as isize
                                    && nz >= 0
                                    && nz < side as isize
                                {
                                    let v =
                                        ((nz as usize) * side + ny as usize) * side + nx as usize;
                                    if v > u {
                                        cols[u].push(v);
                                    }
                                }
                            }
                        }
                    }
                    if u < 400 {
                        cols[u].push(dense);
                    }
                }
            }
        }
        let mut ptr = vec![0usize];
        let mut row = Vec::new();
        for (j, nbrs) in cols.iter_mut().enumerate() {
            row.push(j);
            nbrs.sort_unstable();
            nbrs.dedup();
            row.extend(nbrs.iter().copied());
            ptr.push(row.len());
        }
        let pat = Pattern { dim: n, ptr, row };

        let ctl1 = Control {
            threads: 1,
            ..Default::default()
        };
        let ctl4 = Control {
            threads: 4,
            ..Default::default()
        };
        let (perm1, inv1) = mlnd_order_interruptible(&pat, amd::Control::default(), &ctl1).unwrap();
        let (perm4, inv4) = mlnd_order_interruptible(&pat, amd::Control::default(), &ctl4).unwrap();
        assert_eq!(perm1, perm4, "MLND permutation must be deterministic across threads");
        assert_eq!(inv1, inv4);
        assert_eq!(perm1.len(), n);
        // Bijection check + isolated first, dense last.
        let mut seen = vec![false; n];
        for (pos, &orig) in perm1.iter().enumerate() {
            assert!(!seen[orig], "duplicate vertex {orig} in MLND permutation");
            seen[orig] = true;
            assert_eq!(inv1[orig], pos);
        }
        assert_eq!(perm1[0], iso, "isolated vertex should be ordered first");
        assert_eq!(perm1[n - 1], dense, "dense vertex should be ordered last");

        // Compare symbolic factorization FLOPs of AMD vs MLND on the 3D grid.
        let mut scratch = MemBuffer::new(SparsePlan::analysis_scratch(n, pat.row.len()));
        let (_, amd_inv) = amd_order_interruptible(
            &pat,
            amd::Control::default(),
            MemStack::new(&mut scratch),
            &ctl1,
        )
        .unwrap();
        let eval_flops = |inv: &[usize], scratch: &mut MemBuffer| -> f64 {
            let (upper, _) = permuted_upper(&pat, inv, &ctl1).unwrap();
            let mut etree = vec![0usize; n];
            let tree = qr::col_etree(upper.view(), None, &mut etree, MemStack::new(scratch));
            let (counts, _) = bounded_column_counts(&upper, tree.into_inner(), 0, &ctl1).unwrap();
            counts.iter().map(|&c| (c as f64).powi(2)).sum()
        };
        let amd_flops = eval_flops(&amd_inv, &mut scratch);
        let nd_flops = eval_flops(&inv1, &mut scratch);
        assert!(
            nd_flops < amd_flops,
            "MLND should beat AMD on 3D grid: nd={nd_flops:.2e} amd={amd_flops:.2e}"
        );
    }

    #[test]
    fn supernodal_multi_rhs_solve_matches_single_rhs_bit_exact() {
        // Build a dense-enough SPD matrix so `SparsePlan` selects `Supernodal`
        // and verify `NumericFactor::solve` for `cols = 2, 3, 4` matches
        // repeated `cols = 1` solves bit-for-bit.
        let n = 160usize;
        let mut ptr = vec![0usize];
        let mut row = Vec::new();
        for j in 0..n {
            row.extend(j..n);
            ptr.push(row.len());
        }
        let pat = Pattern { dim: n, ptr, row };
        let ctl = Control {
            threads: 1,
            ..Default::default()
        };
        let plan = SparsePlan::analyze(&pat, 0, false, Default::default(), 4, &ctl).unwrap();
        assert!(matches!(plan.symbolic, PlannedCholesky::Supernodal(_)));
        let (mut factor, dest) = plan.allocate(&ctl).unwrap();
        factor.values.fill(0.01);
        for (j, &p) in pat.ptr[..n].iter().enumerate() {
            factor.values[dest[p]] = 40.0 + (j % 7) as f64;
        }
        factor.factorize(0).unwrap();

        for cols in [2usize, 3, 4] {
            let mut rhs_multi = vec![0.0; n * cols];
            let mut expected = vec![0.0; n * cols];
            for c in 0..cols {
                for i in 0..n {
                    let v = ((i * 13 + c * 7 + 1) % 23) as f64 - 11.0;
                    rhs_multi[c * n + i] = v;
                    expected[c * n + i] = v;
                }
                factor.numeric.solve(&mut expected[c * n..(c + 1) * n], n, 1);
            }
            factor.numeric.solve(&mut rhs_multi, n, cols);
            assert_eq!(
                rhs_multi, expected,
                "multi-RHS supernodal solve cols={cols} must match single-RHS bit-for-bit"
            );
        }
    }

    #[test]
    fn blocked_bk_2x2_pivots_solve_indefinite_saddle_point_across_threads() {
        // Part A: Two-branch indefinite saddle-point supernodal system whose
        // fronts exceed `BK_BLOCK_SIZE = 128` and contain exact-zero diagonals
        // paired with strong off-diagonal couplings, forcing multi-block 2x2
        // Bunch-Kaufman pivots, intra-block swaps, and 2x2 descendant updates.
        let half_child = 70usize; // 2 * 70 = 140 > BK_BLOCK_SIZE (128)
        let child_sz = 2 * half_child;
        let sep_half = 70usize;
        let sep_sz = 2 * sep_half;
        let n = 2 * child_sz + sep_sz; // 420
        let primal = n / 2;

        // Build full dense symmetric matrix values so we can verify exact K*x = b.
        let mut dense = vec![vec![0.0_f64; n]; n];
        let mut set_sym = |i: usize, j: usize, v: f64| {
            dense[i][j] = v;
            dense[j][i] = v;
        };
        // Interleave primal/dual pairs inside each 140-node block:
        // Block 0: indices 0..140, Block 1: 140..280, Separator: 280..420.
        // Put exact-zero diagonals on most pairs and strong saddle couplings so
        // 2x2 pivots are mandatory inside both children and the root separator.
        for blk in 0..3 {
            let base = blk * child_sz;
            for k in 0..half_child {
                let p = base + 2 * k;
                let d = base + 2 * k + 1;
                // Alternate pure 0-diagonal saddle pairs with small-diagonal pairs.
                if k % 3 == 0 {
                    set_sym(p, p, 0.0);
                    set_sym(d, d, 0.0);
                } else {
                    set_sym(p, p, -1e-10 * (1.0 + (k % 5) as f64));
                    set_sym(d, d, 1e-10 * (1.0 + (k % 7) as f64));
                }
                let off = 2.0 + 0.1 * ((k + blk) % 9) as f64;
                set_sym(p, d, off);
                if k + 1 < half_child {
                    let p2 = base + 2 * (k + 1);
                    let d2 = base + 2 * (k + 1) + 1;
                    set_sym(p, d2, 0.15 * if (k + blk) % 2 == 0 { 1.0 } else { -1.0 });
                    set_sym(d, p2, 0.12 * if k % 3 == 0 { -1.0 } else { 1.0 });
                }
                if k + 2 < half_child {
                    let d3 = base + 2 * (k + 2) + 1;
                    set_sym(p, d3, 0.05);
                }
            }
            // Couple each child block to the separator block (280..420).
            if blk < 2 {
                let sep_base = 2 * child_sz;
                for k in 0..half_child {
                    let p = base + 2 * k;
                    let d = base + 2 * k + 1;
                    let sp = sep_base + 2 * ((k * 3 + blk) % sep_half);
                    let sd = sep_base + 2 * ((k * 5 + blk) % sep_half) + 1;
                    set_sym(p, sd, 0.08);
                    set_sym(d, sp, -0.07);
                }
            }
        }
        // Build lower-triangular CSC Pattern with dense intra-block cliques so
        // supernodes are wide (> 128) and exercise multi-block BK.
        let mut ptr = vec![0usize];
        let mut row = Vec::new();
        let mut pat_vals = Vec::new();
        for j in 0..n {
            let blk = j / child_sz;
            let blk_end = (blk + 1) * child_sz;
            for i in j..n {
                let same_blk = i < blk_end;
                let into_sep = blk < 2 && i >= 2 * child_sz;
                if same_blk || into_sep || dense[i][j] != 0.0 {
                    row.push(i);
                    pat_vals.push(dense[i][j]);
                }
            }
            ptr.push(row.len());
        }
        let pat = Pattern { dim: n, ptr, row };
        let k_norm1 = dense
            .iter()
            .map(|r| r.iter().map(|v| v.abs()).sum::<f64>())
            .fold(0.0_f64, f64::max);
        let rhs: Vec<f64> = (0..n).map(|i| ((i * 13 + 5) % 29) as f64 - 14.0).collect();
        let b_inf = rhs.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);

        let mut x_ref: Option<Vec<f64>> = None;
        for &threads in &[1usize, 4, 8, 16] {
            let workers = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
            let ctl = Control {
                threads,
                ..Default::default()
            };
            let x = workers.install(|| {
                let plan =
                    SparsePlan::analyze(&pat, 0, true, Default::default(), 1, &ctl).unwrap();
                assert!(matches!(plan.symbolic, PlannedCholesky::Supernodal(_)));
                let (mut factor, dest) = plan.allocate(&ctl).unwrap();
                factor.numeric.threads = threads;
                for (p, &v) in pat_vals.iter().enumerate() {
                    factor.values[dest[p]] = v;
                }
                let inline_reg = factor.factorize(primal).unwrap();
                assert_eq!(
                    inline_reg, 0,
                    "nonsingular zero-diagonal saddle-point must need 0 inline clamps (threads={threads})"
                );
                assert!(
                    factor
                        .numeric
                        .sn_pivot_flags
                        .iter()
                        .any(|&f| (f & SN_FLAG_HAS_2X2) != 0),
                    "expected 2x2 BK pivots on zero-diagonal saddle-point (threads={threads})"
                );
                for (dst, &orig) in factor.rhs.iter_mut().zip(&factor.permutation) {
                    *dst = rhs[orig];
                }
                factor.numeric.solve(&mut factor.rhs, n, 1);
                let mut x = vec![0.0; n];
                for (&v, &orig) in factor.rhs.iter().zip(&factor.permutation) {
                    x[orig] = v;
                }
                x
            });
            let x_inf = x.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
            let mut max_res = 0.0_f64;
            for i in 0..n {
                let kx: f64 = dense[i].iter().zip(&x).map(|(&a, &xv)| a * xv).sum();
                max_res = max_res.max((kx - rhs[i]).abs());
            }
            let rel_res = max_res / (b_inf + k_norm1 * x_inf);
            assert!(
                rel_res < 1e-12,
                "blocked BK 2x2 residual too large at threads={threads}: rel={rel_res:e}"
            );
            if let Some(ref xr) = x_ref {
                for (i, (&a, &b)) in xr.iter().zip(&x).enumerate() {
                    assert!(
                        (a - b).abs() <= 1e-11 * (1.0 + a.abs()),
                        "blocked BK 2x2 parity mismatch at threads={threads} i={i}: 1T={a} nT={b}"
                    );
                }
            } else {
                x_ref = Some(x);
            }
        }

        // Part B: End-to-end AugmentedKkt with near-zero primal diagonals (1e-8)
        // and exact-zero dual diagonals (zero-slack equality rows, reg = 0)
        // succeeds on attempt 1 with retries = 0 and solves to < 1e-12 across
        // 1, 4, 8, 16 threads.
        let m = 150usize;
        let ncols = 160usize;
        let mut columns = Vec::with_capacity(ncols);
        for j in 0..ncols {
            let mut col = Vec::new();
            for i in 0..m {
                if i == j % m || (i + j) % 7 != 0 {
                    let v = if i == j % m {
                        2.5
                    } else {
                        ((i * i + j * 31 + i * j) as f64).sin() * 0.05
                    };
                    col.push((i as u32, v));
                }
            }
            columns.push(col);
        }
        let prob = Problem::new(m, &columns, vec![]);
        let f = prob.form();
        // Near-zero barrier diagonal on the first 32 variables + exact-zero dual reg.
        let h: Vec<f64> = (0..ncols).map(|j| if j < 32 { 1e-8 } else { 1.5 }).collect();
        let reg = Reg {
            primal: 0.0,
            dual: 0.0,
        };
        let rx: Vec<f64> = (0..ncols).map(|j| ((j * 7 + 1) % 19) as f64 - 9.0).collect();
        let ry: Vec<f64> = (0..m).map(|i| ((i * 5 + 2) % 17) as f64 - 8.0).collect();

        for &threads in &[1usize, 4, 8, 16] {
            let workers = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
            let ctl = Control {
                threads,
                ..Default::default()
            };
            workers.install(|| {
                let opt = KktOptions {
                    formulation: KktFormulation::Augmented,
                    ..Default::default()
                };
                let mut aug = AugmentedKkt::analyze(f, &opt, &ctl).unwrap();
                assert!(matches!(
                    aug.state.sparse.numeric.symbolic,
                    SymbolicCholeskyRaw::Supernodal(_)
                ));
                let fstats = aug.refactor(&h, reg, &ctl).unwrap();
                assert_eq!(
                    aug.prof.n_factor_retries, 0,
                    "expected 0 global retries at threads={threads}"
                );
                assert_eq!(
                    fstats.pivot_perturbations, 0,
                    "expected 0 pivot perturbations at threads={threads}"
                );
                let mut dx = vec![0.0; ncols];
                let mut dy = vec![0.0; m];
                let sstats = aug.solve(&rx, &ry, &mut dx, &mut dy, &ctl).unwrap();
                assert!(
                    sstats.max_residual < 1e-12,
                    "AugmentedKkt BK solve residual too large at threads={threads}: {:e}",
                    sstats.max_residual
                );
            });
        }
    }

    #[test]
    fn inline_dynamic_regularization_handles_rank_deficient_augmented_without_abort() {
        // Test both Supernodal (large coupled) and Simplicial (small) rank-deficient
        // Augmented KKT systems with reg = {0, 0} and duplicate constraint rows.
        for &(m_indep, ncols, expect_supernodal) in
            &[(6usize, 10usize, false), (150usize, 160usize, true)]
        {
            let m = m_indep + 2;
            let mut columns = Vec::with_capacity(ncols);
            for j in 0..ncols {
                let mut col = Vec::new();
                if expect_supernodal {
                    for i in 0..m_indep {
                        if i == j % m_indep || (i + j) % 7 != 0 {
                            let v = if i == j % m_indep {
                                2.5
                            } else {
                                ((i * i + j * 31 + i * j) as f64).sin() * 0.05
                            };
                            col.push((i as u32, v));
                        }
                    }
                } else {
                    for k in 0..3usize {
                        let r = (j + k * 7) % m_indep;
                        let v = if k == 0 {
                            2.0
                        } else if (j + k) % 2 == 0 {
                            0.4
                        } else {
                            -0.3
                        };
                        col.push((r as u32, v));
                    }
                    col.sort_unstable_by_key(|&(r, _)| r);
                    col.dedup_by_key(|&mut (r, _)| r);
                }
                // Append two linearly dependent rows:
                // row `m_indep` = copy of row 0; row `m_indep + 1` = copy of row 1.
                let mut extra = Vec::new();
                for &(r, v) in &col {
                    if r == 0 {
                        extra.push((m_indep as u32, v));
                    } else if r == 1 {
                        extra.push(((m_indep + 1) as u32, v));
                    }
                }
                col.extend(extra);
                col.sort_unstable_by_key(|&(r, _)| r);
                columns.push(col);
            }
            let prob = Problem::new(m, &columns, vec![]);
            let f = prob.form();
            let h = vec![1.25; ncols];
            let reg = Reg {
                primal: 0.0,
                dual: 0.0,
            };
            // Build a consistent RHS from a known `(x_true, y_true)` so a true solution exists.
            let x_true: Vec<f64> =
                (0..ncols).map(|j| ((j * 3 + 1) % 11) as f64 * 0.2 - 1.0).collect();
            let y_true: Vec<f64> = (0..m).map(|i| ((i * 5 + 2) % 9) as f64 * 0.25 - 1.0).collect();
            let mut rx = vec![0.0; ncols];
            let mut ry = vec![0.0; m];
            for (j, col) in columns.iter().enumerate() {
                let mut at_y = 0.0;
                for &(r, v) in col {
                    at_y += v * y_true[r as usize];
                    ry[r as usize] += v * x_true[j];
                }
                rx[j] = at_y - h[j] * x_true[j];
            }
            let ctl = Control::default();
            let opt = KktOptions {
                formulation: KktFormulation::Augmented,
                ..Default::default()
            };
            let mut aug = AugmentedKkt::analyze(f, &opt, &ctl).unwrap();
            assert_eq!(
                matches!(aug.state.sparse.numeric.symbolic, SymbolicCholeskyRaw::Supernodal(_)),
                expect_supernodal
            );
            let fstats = aug.refactor(&h, reg, &ctl).unwrap();
            assert_eq!(
                aug.prof.n_factor_retries, 0,
                "rank-deficient Augmented must succeed inline without global retry"
            );
            assert!(
                fstats.pivot_perturbations > 0 && fstats.pivot_perturbations <= 4,
                "expected only the 2 singular pivots clamped inline, got {}",
                fstats.pivot_perturbations
            );
            let mut dx = vec![0.0; ncols];
            let mut dy = vec![0.0; m];
            let sstats = aug.solve(&rx, &ry, &mut dx, &mut dy, &ctl).unwrap();
            assert!(dx.iter().all(|v| v.is_finite()) && dy.iter().all(|v| v.is_finite()));
            assert!(
                sstats.max_residual <= 1e-12,
                "rank-deficient Augmented IR residual too large (supernodal={expect_supernodal}): {:e}",
                sstats.max_residual
            );
        }
    }

    #[test]
    fn parallel_supernodal_solve_300k_and_relaxed_amalgamation_parity() {
        // Build a two-branch coupled graph with fill > 1.25 * nz, factor_flops >= 1e7,
        // and supernodal len_val in [250_000, 4_000_000) so:
        //  1) always-on supernode amalgamation relaxes a fill-heavy matrix,
        //  2) `factor_threads` scales all the way to 16T (uncapped),
        //  3) `NumericFactor::solve` activates `supernodal_sweep_par` (>= 250k)
        //     and matches 1T across 4T and 16T for both LLT and LDLT.
        // Two identical 13x13x13 3D 7-point grids coupled only through a 16-node
        // interface separator: gives `len_val` around 340k (in `[250k, 4M)`),
        // `factor_flops >= 1e7`, and `has_parallel_solve = true`.
        let side = 13usize;
        let grid = side * side * side; // 2197 per branch
        let sep = 16usize;
        let n = 2 * grid + sep; // 4410
        let mut cols = vec![Vec::<usize>::new(); n];
        for b in 0..2 {
            let base = b * grid;
            for z in 0..side {
                for y in 0..side {
                    for x in 0..side {
                        let u = base + (z * side + y) * side + x;
                        for (dx, dy, dz) in [(1, 0, 0), (0, 1, 0), (0, 0, 1)] {
                            let (nx, ny, nz) = (x + dx, y + dy, z + dz);
                            if nx < side && ny < side && nz < side {
                                let v = base + (nz * side + ny) * side + nx;
                                cols[u].push(v);
                            }
                        }
                        if z == side - 1 && y * side + x < sep {
                            cols[u].push(2 * grid + (y * side + x));
                        }
                    }
                }
            }
        }
        for j in (2 * grid)..n {
            for i in (j + 1)..n {
                cols[j].push(i);
            }
        }
        let mut ptr = vec![0usize];
        let mut row = Vec::new();
        for (j, nbrs) in cols.iter_mut().enumerate() {
            row.push(j);
            nbrs.sort_unstable();
            nbrs.dedup();
            row.extend(nbrs.iter().copied());
            ptr.push(row.len());
        }
        let nz = row.len();
        let pat = Pattern { dim: n, ptr, row };
        let rhs: Vec<f64> = (0..n).map(|i| ((i * 11 + 3) % 23) as f64 - 11.0).collect();

        for ldlt in [false, true] {
            let primal = if ldlt { n / 2 } else { 0 };
            let ctl1 = Control {
                threads: 1,
                ..Default::default()
            };
            let plan1 = SparsePlan::analyze(&pat, 0, ldlt, Default::default(), 1, &ctl1).unwrap();
            assert!(
                plan1.fill > nz + nz / 4,
                "test graph must be fill-heavy (fill={} vs nz={nz})",
                plan1.fill
            );
            assert!(
                plan1.factor_flops >= 10_000_000.0,
                "expected factor_flops >= 1e7, got {:.2e}",
                plan1.factor_flops
            );
            let PlannedCholesky::Supernodal(ref s1) = plan1.symbolic else {
                panic!("expected supernodal factor");
            };
            assert!(
                s1.len_val() >= 250_000 && s1.len_val() < 4_000_000,
                "expected len_val in [250k, 4M), got {}",
                s1.len_val()
            );
            // Verify always-on relaxed amalgamation reduced supernode count on this
            // fill-heavy matrix (`fill > 1.25 * nz`).
            let mut inv = vec![0usize; n];
            for (pos, &orig) in plan1.permutation.iter().enumerate() {
                inv[orig] = pos;
            }
            let (upper, _) = permuted_upper(&pat, &inv, &ctl1).unwrap();
            let mut scratch = MemBuffer::new(SparsePlan::analysis_scratch(n, nz));
            let mut etree_buf = vec![0usize; n];
            let tree =
                qr::col_etree(upper.view(), None, &mut etree_buf, MemStack::new(&mut scratch));
            let (counts, _) = bounded_column_counts(&upper, tree.into_inner(), 0, &ctl1).unwrap();
            let tree =
                qr::col_etree(upper.view(), None, &mut etree_buf, MemStack::new(&mut scratch));
            let unrelaxed = supernodal::factorize_supernodal_symbolic_cholesky(
                upper.view(),
                tree,
                &counts,
                MemStack::new(&mut scratch),
                faer::sparse::linalg::SymbolicSupernodalParams { relax: None },
            )
            .unwrap();
            assert!(
                s1.n_supernodes() < unrelaxed.n_supernodes(),
                "expected always-on amalgamation to reduce supernodes on fill-heavy matrix ({} vs {})",
                s1.n_supernodes(),
                unrelaxed.n_supernodes()
            );

            let (mut f1, dest1) = plan1.allocate(&ctl1).unwrap();
            f1.values.fill(-0.02);
            for (j, &p) in pat.ptr[..n].iter().enumerate() {
                f1.values[dest1[p]] = if ldlt && j < primal { -64.0 } else { 64.0 };
            }
            f1.factorize(primal).unwrap();
            for (dst, &orig) in f1.rhs.iter_mut().zip(&f1.permutation) {
                *dst = rhs[orig];
            }
            f1.numeric.solve(&mut f1.rhs, n, 1);
            let mut x1 = vec![0.0; n];
            for (&v, &orig) in f1.rhs.iter().zip(&f1.permutation) {
                x1[orig] = v;
            }

            for &threads in &[4usize, 16] {
                let workers = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
                let ctl_p = Control {
                    threads,
                    ..Default::default()
                };
                let xp = workers.install(|| {
                    let plan_p =
                        SparsePlan::analyze(&pat, 0, ldlt, Default::default(), 1, &ctl_p).unwrap();
                    assert_eq!(
                        plan_p.permutation, f1.permutation,
                        "parallel AMD+MLND permutation must match 1T deterministically (threads={threads})"
                    );
                    assert_eq!(
                        plan_p.threads, threads,
                        "expected uncapped factor_threads == {threads} for flops={:.2e}",
                        plan_p.factor_flops
                    );
                    let (mut fp, dest_p) = plan_p.allocate(&ctl_p).unwrap();
                    let etree = fp.numeric.etree.as_ref().unwrap();
                    assert!(
                        etree.has_parallel_solve,
                        "expected two-branch 300k+ factor to enable parallel supernodal solve"
                    );
                    fp.values.fill(-0.02);
                    for (j, &p) in pat.ptr[..n].iter().enumerate() {
                        fp.values[dest_p[p]] = if ldlt && j < primal { -64.0 } else { 64.0 };
                    }
                    fp.factorize(primal).unwrap();
                    for (dst, &orig) in fp.rhs.iter_mut().zip(&fp.permutation) {
                        *dst = rhs[orig];
                    }
                    fp.numeric.solve(&mut fp.rhs, n, 1);
                    let mut x = vec![0.0; n];
                    for (&v, &orig) in fp.rhs.iter().zip(&fp.permutation) {
                        x[orig] = v;
                    }
                    x
                });
                for (i, (&a, &b)) in x1.iter().zip(&xp).enumerate() {
                    assert!(
                        (a - b).abs() <= 1e-10 * (1.0 + a.abs()),
                        "300k parallel supernodal solve mismatch (ldlt={ldlt}, threads={threads}, i={i}): 1T={a} nT={b}"
                    );
                }
            }
        }
    }

    #[test]
    fn kkt_options_enable_mlnd_defaults_true_and_disables_mlnd_ordering() {
        assert!(KktOptions::default().enable_mlnd);

        // Build a 24x24x24 3D 7-point grid (n = 13824 >= 2000) where AMD triggers
        // `want_mlnd` (`flops >= 2e8 && flops/fill >= 350`) and verify that
        // `enable_mlnd = false` skips MLND and keeps the exact AMD permutation.
        let (gx, gy, gz) = (24usize, 24usize, 24usize);
        let n = gx * gy * gz;
        let id = |x: usize, y: usize, z: usize| (z * gy + y) * gx + x;
        let (mut ptr, mut row) = (Vec::with_capacity(n + 1), Vec::with_capacity(n * 4));
        ptr.push(0);
        for z in 0..gz {
            for y in 0..gy {
                for x in 0..gx {
                    let c = id(x, y, z);
                    row.push(c);
                    if x + 1 < gx {
                        row.push(id(x + 1, y, z));
                    }
                    if y + 1 < gy {
                        row.push(id(x, y + 1, z));
                    }
                    if z + 1 < gz {
                        row.push(id(x, y, z + 1));
                    }
                    ptr.push(row.len());
                }
            }
        }
        let pat = Pattern { dim: n, ptr, row };
        let ctl = Control {
            threads: 4,
            ..Default::default()
        };
        let plan_amd_only =
            SparsePlan::analyze_bounded(&pat, 0, false, Default::default(), 1, None, false, &ctl)
                .unwrap();
        let plan_with_mlnd =
            SparsePlan::analyze_bounded(&pat, 0, false, Default::default(), 1, None, true, &ctl)
                .unwrap();
        assert!(
            plan_amd_only.factor_flops >= 2.0e8
                && plan_amd_only.factor_flops >= 350.0 * plan_amd_only.fill as f64,
            "3D grid test must exercise the want_mlnd gate (flops={:.2e}, fill={})",
            plan_amd_only.factor_flops,
            plan_amd_only.fill
        );
        assert!(
            plan_with_mlnd.factor_flops <= plan_amd_only.factor_flops,
            "MLND-enabled plan must never choose a strictly worse FLOP ordering"
        );
        let mut scratch = MemBuffer::new(SparsePlan::analysis_scratch(n, pat.row.len()));
        let (pure_amd_perm, _) =
            SparsePlan::order(&pat, Default::default(), MemStack::new(&mut scratch), &ctl).unwrap();
        assert_eq!(
            plan_amd_only.permutation, pure_amd_perm,
            "enable_mlnd=false must strictly keep the pure AMD permutation"
        );
    }

    #[test]
    fn gemv_colmajor_parallel_matches_serial_bit_exact() {
        let (m, k, stride) = (613usize, 275usize, 900usize);
        let (row0, col0) = (275usize, 12usize);
        let mut panel = vec![0.0_f64; stride * (col0 + k + 5)];
        for c in 0..(col0 + k + 5) {
            for r in 0..stride {
                panel[c * stride + r] = (((c * 31 + r * 17 + 5) % 97) as f64 - 48.0) * 0.0125;
            }
        }
        let x_fwd: Vec<f64> = (0..k).map(|j| ((j * 19 + 3) % 41) as f64 * 0.1 - 2.0).collect();
        let y_fwd_init: Vec<f64> =
            (0..m).map(|i| ((i * 11 + 7) % 53) as f64 * 0.05 - 1.3).collect();
        let x_tr: Vec<f64> = (0..m).map(|i| ((i * 23 + 9) % 47) as f64 * 0.07 - 1.6).collect();
        let y_tr_init: Vec<f64> = (0..k).map(|j| ((j * 13 + 1) % 37) as f64 * 0.09 - 1.5).collect();

        let mut y_fwd_1 = y_fwd_init.clone();
        gemv_colmajor_sub(&panel, stride, row0, col0, &x_fwd, &mut y_fwd_1, 1);
        let mut y_tr_1 = y_tr_init.clone();
        gemv_colmajor_t_sub(&panel, stride, row0, col0, &x_tr, &mut y_tr_1, 1);

        for threads in [4usize, 16usize] {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
            let (y_fwd_p, y_tr_p) = pool.install(|| {
                let mut yf = y_fwd_init.clone();
                gemv_colmajor_sub(&panel, stride, row0, col0, &x_fwd, &mut yf, threads);
                let mut yt = y_tr_init.clone();
                gemv_colmajor_t_sub(&panel, stride, row0, col0, &x_tr, &mut yt, threads);
                (yf, yt)
            });
            assert_eq!(
                y_fwd_1, y_fwd_p,
                "forward parallel GEMV must match 1T bit-for-bit ({threads}T)"
            );
            assert_eq!(
                y_tr_1, y_tr_p,
                "transpose parallel GEMV must match 1T bit-for-bit ({threads}T)"
            );
        }
    }

    #[test]
    fn wide_fanout_and_caterpillar_parallel_solve_match_1t_across_threads() {
        // Multi-unit UC-like graph: 24 independent unit blocks (each a dense
        // 104-node clique with small per-unit subtree_nnz << 350k) coupled to a
        // 128-node shared coupling spine so supernodal Cholesky is selected and
        // wide-fanout bucketed sibling parallelism + spine continuation run.
        let n_units = 24usize;
        let unit_sz = 104usize;
        let spine_sz = 128usize;
        let n = n_units * unit_sz + spine_sz;
        let spine_base = n_units * unit_sz;

        let mut ptr = Vec::with_capacity(n + 1);
        let mut row = Vec::new();
        ptr.push(0);
        for u in 0..n_units {
            let base = u * unit_sz;
            for loc in 0..unit_sz {
                let j = base + loc;
                for r in j..(base + unit_sz) {
                    row.push(r);
                }
                // Couple every unit into a band of the shared spine.
                let s0 = (u * 3) % spine_sz;
                let mut s_rows = [
                    spine_base + s0,
                    spine_base + (s0 + 1) % spine_sz,
                    spine_base + (s0 + 2) % spine_sz,
                    spine_base + (s0 + 3) % spine_sz,
                ];
                s_rows.sort_unstable();
                row.extend_from_slice(&s_rows);
                ptr.push(row.len());
            }
        }
        for s in 0..spine_sz {
            let j = spine_base + s;
            for r in j..(spine_base + spine_sz) {
                row.push(r);
            }
            ptr.push(row.len());
        }
        let pat = Pattern { dim: n, ptr, row };
        let rhs: Vec<f64> = (0..n).map(|i| ((i * 19 + 5) % 43) as f64 - 21.0).collect();

        for ldlt in [false, true] {
            let primal = if ldlt { n / 2 } else { 0 };
            let ctl1 = Control {
                threads: 1,
                ..Default::default()
            };
            let plan1 = SparsePlan::analyze(&pat, 0, ldlt, Default::default(), 1, &ctl1).unwrap();
            assert!(matches!(plan1.symbolic, PlannedCholesky::Supernodal(_)));
            let (mut f1, dest1) = plan1.allocate(&ctl1).unwrap();
            f1.values.fill(-0.02);
            for (j, &p) in pat.ptr[..n].iter().enumerate() {
                f1.values[dest1[p]] = if ldlt && j < primal { -64.0 } else { 64.0 };
            }
            f1.factorize(primal).unwrap();
            for (dst, &orig) in f1.rhs.iter_mut().zip(&f1.permutation) {
                *dst = rhs[orig];
            }
            f1.numeric.solve(&mut f1.rhs, n, 1);
            let mut x1 = vec![0.0; n];
            for (&v, &orig) in f1.rhs.iter().zip(&f1.permutation) {
                x1[orig] = v;
            }

            for threads in [4usize, 16usize] {
                let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
                let xp = pool.install(|| {
                    let ctl_p = Control {
                        threads,
                        ..Default::default()
                    };
                    let plan_p =
                        SparsePlan::analyze(&pat, 0, ldlt, Default::default(), 1, &ctl_p).unwrap();
                    let (mut fp, dest_p) = plan_p.allocate(&ctl_p).unwrap();
                    assert!(
                        fp.numeric.etree.as_ref().unwrap().has_parallel_solve,
                        "wide-fanout multi-unit graph must enable parallel supernodal solve"
                    );
                    fp.values.fill(-0.02);
                    for (j, &p) in pat.ptr[..n].iter().enumerate() {
                        fp.values[dest_p[p]] = if ldlt && j < primal { -64.0 } else { 64.0 };
                    }
                    fp.factorize(primal).unwrap();
                    for (dst, &orig) in fp.rhs.iter_mut().zip(&fp.permutation) {
                        *dst = rhs[orig];
                    }
                    // Force `supernodal_sweep_par` directly even when `len_val < 250k`.
                    let SymbolicCholeskyRaw::Supernodal(s) = &fp.numeric.symbolic else {
                        unreachable!();
                    };
                    let etree = fp.numeric.etree.as_ref().unwrap();
                    let bk = fp.numeric.bk_ref();
                    supernodal_sweep_par(
                        s,
                        etree,
                        &fp.numeric.factor,
                        bk,
                        &mut fp.rhs,
                        ldlt,
                        threads,
                    );
                    let mut x = vec![0.0; n];
                    for (&v, &orig) in fp.rhs.iter().zip(&fp.permutation) {
                        x[orig] = v;
                    }
                    x
                });
                for (i, (&a, &b)) in x1.iter().zip(&xp).enumerate() {
                    assert!(
                        (a - b).abs() <= 1e-10 * (1.0 + a.abs()),
                        "wide-fanout parallel solve mismatch (ldlt={ldlt}, threads={threads}, i={i}): 1T={a} nT={b}"
                    );
                }
            }
        }
    }
}
