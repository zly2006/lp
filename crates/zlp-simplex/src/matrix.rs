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

//! Sparse constraint matrix (CSC + partitioned CSR) for Simplex operations.

use crate::vector::{SparseVec, TINY};

#[derive(Clone, Debug)]
pub struct SparseMatrix {
    pub num_row: usize,
    pub num_col: usize,
    /// Column-wise (CSC)
    pub a_start: Vec<usize>,
    pub a_index: Vec<u32>,
    pub a_value: Vec<f64>,
    /// Row-wise (CSR) partitioned so nonbasic columns occupy [ar_start[r] .. ar_start[r] + ar_ncount[r]].
    /// Keep these arrays in sync when moving entries across the partition.
    ar_start: Vec<usize>,
    ar_ncount: Vec<usize>,
    /// Stores nonbasic position `0..num_col` for entries in the nonbasic prefix,
    /// and original column id `0..num_col` for basic entries in the suffix.
    ar_index: Vec<u32>,
    ar_value: Vec<f64>,
    /// Exact O(1) bijection between CSC positions `0..nnz` and CSR positions `0..nnz`
    /// so `update_partition` locates each moved entry without linear row scans.
    csc_to_csr: Vec<u32>,
    csr_to_csc: Vec<u32>,
    pub pivot_row_density_thresh: f64,
    /// One bit per nonbasic slot, cleared during sparse result compaction.
    touch_mark: Vec<u64>,
    /// Reusable row cursors for single-pass `rebuild_partition` (zero heap allocs).
    nb_pos: Vec<usize>,
    b_pos: Vec<usize>,
    /// Exact bound for slots in the private CSR. The public num_col can be
    /// changed by a caller and the final word of touch_mark may have padding.
    partition_cols: usize,
}

/// Scratch for Primal pricing. Its consumers update independent nonbasic slots,
/// so they can visit the result in cache-line order. Dual pricing uses the
/// encounter-ordered SparseVec instead, to preserve ratio-test tie breaking.
pub(crate) struct PrimalRow {
    values: Vec<f64>,
    /// One bit per nonbasic slot. Record nonempty words so that a
    /// unit BTRAN on a wide LP never needs to scan or clear the whole vector.
    blocks: Vec<u64>,
    dirty_words: Vec<usize>,
    dense: bool,
}

impl PrimalRow {
    pub(crate) fn new(cols: usize) -> Self {
        Self {
            values: vec![0.0; cols],
            blocks: vec![0; cols.div_ceil(64)],
            dirty_words: Vec::new(),
            dense: false,
        }
    }

    pub(crate) fn coefficient(&self, i: usize) -> f64 {
        let v = self.values[i];
        if v.abs() > TINY { v } else { 0.0 }
    }

    /// The leaving variable replaces the entering slot with a unit column.
    pub(crate) fn replace_entering(&mut self, slot: usize) {
        debug_assert!(self.coefficient(slot).abs() > TINY);
        self.values[slot] = 1.0;
    }

    /// Consume and clear while each cache line is still hot. Each retained
    /// coefficient is visited exactly once, after all cancellation.
    pub(crate) fn drain(&mut self, mut apply: impl FnMut(usize, f64)) {
        if self.dense {
            for (i, slot) in self.values.iter_mut().enumerate() {
                let v = std::mem::take(slot);
                if v.abs() > TINY {
                    apply(i, v);
                }
            }
            self.dense = false;
        } else {
            for word in self.dirty_words.drain(..) {
                let mut mask = std::mem::take(&mut self.blocks[word]);
                while mask != 0 {
                    let i = word * 64 + mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    let v = std::mem::take(&mut self.values[i]);
                    if v.abs() > TINY {
                        apply(i, v);
                    }
                }
            }
        }
    }
}

impl SparseMatrix {
    pub fn from_csc(
        num_row: usize,
        num_col: usize,
        mut a_start: Vec<usize>,
        mut a_index: Vec<usize>,
        mut a_value: Vec<f64>,
    ) -> Self {
        assert!(num_row <= u32::MAX as usize && num_col <= u32::MAX as usize);
        assert_eq!(a_start.len(), num_col + 1);
        assert_eq!(a_index.len(), a_value.len());
        assert_eq!(a_start[num_col], a_index.len());

        zlp_core::canonicalize_csc(num_row, num_col, &mut a_start, &mut a_index, &mut a_value)
            .expect("invalid CSC matrix");

        let mut a_index_u32 = Vec::with_capacity(a_index.len());
        let mut row_counts = vec![0usize; num_row];
        for &r in &a_index {
            assert!(r < num_row, "CSC row index {} out of bounds {}", r, num_row);
            a_index_u32.push(r as u32);
            row_counts[r] += 1;
        }
        let mut ar_start = vec![0usize; num_row + 1];
        for r in 0..num_row {
            ar_start[r + 1] = ar_start[r] + row_counts[r];
        }
        let nnz = ar_start[num_row];
        assert!(nnz <= u32::MAX as usize);
        let mut ar_index = vec![0u32; nnz];
        let mut ar_value = vec![0.0; nnz];
        let mut csc_to_csr = vec![0u32; nnz];
        let mut csr_to_csc = vec![0u32; nnz];
        let mut pos = ar_start[..num_row].to_vec();
        for c in 0..num_col {
            let c_u32 = c as u32;
            for k in a_start[c]..a_start[c + 1] {
                let r = a_index_u32[k] as usize;
                let p = pos[r];
                ar_index[p] = c_u32;
                ar_value[p] = a_value[k];
                csc_to_csr[k] = p as u32;
                csr_to_csc[p] = k as u32;
                pos[r] = p + 1;
            }
        }
        Self {
            num_row,
            num_col,
            a_start,
            a_index: a_index_u32,
            a_value,
            ar_start,
            ar_ncount: vec![0; num_row],
            ar_index,
            ar_value,
            csc_to_csr,
            csr_to_csc,
            pivot_row_density_thresh: 0.5,
            touch_mark: vec![0; num_col.div_ceil(64)],
            nb_pos: vec![0; num_row],
            b_pos: vec![0; num_row],
            partition_cols: num_col,
        }
    }

    /// Original column IDs and coefficients in a freshly constructed CSR row.
    /// Call before the first partition rebuild, which remaps the column IDs.
    pub(crate) fn unpartitioned_row(&self, row: usize) -> (&[u32], &[f64]) {
        debug_assert_eq!(self.ar_ncount[row], 0);
        let range = self.ar_start[row]..self.ar_start[row + 1];
        (&self.ar_index[range.clone()], &self.ar_value[range])
    }

    /// Partition every CSR row so nonbasic structural columns come first, mapped to nonbasic index `0..num_col`.
    pub fn rebuild_partition(&mut self, inverse_nonbase: &[i32]) {
        assert_eq!(self.num_col, self.partition_cols);
        assert!(inverse_nonbase.len() >= self.num_col);
        let num_row = self.num_row;
        let num_col = self.num_col;
        // `ar_start` is structurally invariant after `from_csc`. Fill nonbasic
        // entries forward from `ar_start[r]` (preserving ascending column order)
        // and basic entries backward from `ar_start[r + 1]` in a single CSC pass.
        self.nb_pos.resize(num_row, 0);
        self.b_pos.resize(num_row, 0);
        self.nb_pos.copy_from_slice(&self.ar_start[..num_row]);
        self.b_pos.copy_from_slice(&self.ar_start[1..=num_row]);

        let a_start = &self.a_start;
        let a_index = &self.a_index;
        let a_value = &self.a_value;
        let ar_index = &mut self.ar_index;
        let ar_value = &mut self.ar_value;
        let csc_to_csr = &mut self.csc_to_csr;
        let csr_to_csc = &mut self.csr_to_csc;
        let nb_pos = &mut self.nb_pos[..num_row];
        let b_pos = &mut self.b_pos[..num_row];

        for (c, &nb) in inverse_nonbase[..num_col].iter().enumerate() {
            let start = a_start[c];
            let end = a_start[c + 1];
            let rows = &a_index[start..end];
            let vals = &a_value[start..end];
            if nb >= 0 {
                let nb_u = nb as usize;
                assert!(
                    nb_u < num_col,
                    "rebuild_partition: nonbasic slot {} out of bounds (num_col={})",
                    nb_u,
                    num_col
                );
                let nb_u32 = nb_u as u32;
                for (offset, (&r, &v)) in rows.iter().zip(vals).enumerate() {
                    let k = start + offset;
                    let r = r as usize;
                    let p = nb_pos[r];
                    ar_index[p] = nb_u32;
                    ar_value[p] = v;
                    csc_to_csr[k] = p as u32;
                    csr_to_csc[p] = k as u32;
                    nb_pos[r] = p + 1;
                }
            } else {
                let c_u32 = c as u32;
                for (offset, (&r, &v)) in rows.iter().zip(vals).enumerate() {
                    let k = start + offset;
                    let r = r as usize;
                    let p = b_pos[r] - 1;
                    b_pos[r] = p;
                    ar_index[p] = c_u32;
                    ar_value[p] = v;
                    csc_to_csr[k] = p as u32;
                    csr_to_csc[p] = k as u32;
                }
            }
        }
        for r in 0..num_row {
            self.ar_ncount[r] = self.nb_pos[r] - self.ar_start[r];
        }
    }

    #[inline]
    fn move_csr_slot(&mut self, p: usize, dst: usize, k: usize, new_idx: u32, new_val: f64) {
        if p != dst {
            let dst_csc = self.csr_to_csc[dst] as usize;
            self.ar_index[p] = self.ar_index[dst];
            self.ar_value[p] = self.ar_value[dst];
            self.csr_to_csc[p] = dst_csc as u32;
            self.csc_to_csr[dst_csc] = p as u32;
            self.csr_to_csc[dst] = k as u32;
            self.csc_to_csr[k] = dst as u32;
        }
        self.ar_index[dst] = new_idx;
        self.ar_value[dst] = new_val;
    }

    /// Update CSR nonbasic partition after swapping nonbasic slot `entering_nb_pos`
    /// (currently holding `col_in`) with basic variable `col_out`.
    pub fn update_partition(&mut self, entering_nb_pos: usize, col_in: usize, col_out: usize) {
        assert!(
            entering_nb_pos < self.partition_cols && self.num_col == self.partition_cols,
            "update_partition: invalid nonbasic slot {entering_nb_pos} (num_col={})",
            self.num_col
        );
        let entering_nb_u32 = entering_nb_pos as u32;
        // 1. Move `col_in` (if structural) from nonbasic prefix to basic suffix.
        if col_in < self.num_col {
            for k in self.a_start[col_in]..self.a_start[col_in + 1] {
                let r = self.a_index[k] as usize;
                let (start, ncnt) = (self.ar_start[r], self.ar_ncount[r]);
                let end = start + ncnt;
                let p = self.csc_to_csr[k] as usize;
                if p >= start && p < end && self.ar_index[p] == entering_nb_u32 {
                    self.move_csr_slot(p, end - 1, k, col_in as u32, self.a_value[k]);
                    self.ar_ncount[r] = ncnt - 1;
                }
            }
        }
        // 2. Move `col_out` (if structural) from basic suffix to nonbasic prefix at `entering_nb_pos`.
        if col_out < self.num_col {
            let col_out_u32 = col_out as u32;
            for k in self.a_start[col_out]..self.a_start[col_out + 1] {
                let r = self.a_index[k] as usize;
                let (start, ncnt) = (self.ar_start[r], self.ar_ncount[r]);
                let mid = start + ncnt;
                let p = self.csc_to_csr[k] as usize;
                if p >= mid && p < self.ar_start[r + 1] && self.ar_index[p] == col_out_u32 {
                    let val = self.ar_value[p];
                    self.move_csr_slot(p, mid, k, entering_nb_u32, val);
                    self.ar_ncount[r] = ncnt + 1;
                }
            }
        }
    }

    #[inline]
    fn scatter_row(&self, r: usize, mult: f64, logical: &[i32], mut add: impl FnMut(usize, f64)) {
        let start = self.ar_start[r];
        let end = start + self.ar_ncount[r];
        for (&col, &a) in self.ar_index[start..end]
            .iter()
            .zip(&self.ar_value[start..end])
        {
            add(col as usize, mult * a);
        }
        if logical[r] >= 0 {
            add(logical[r] as usize, mult);
        }
    }

    #[inline]
    fn scatter_row_dense(&self, r: usize, mult: f64, logical: &[i32], values: &mut [f64]) {
        let start = self.ar_start[r];
        let end = start + self.ar_ncount[r];
        axpy_u4(
            &self.ar_index[start..end],
            &self.ar_value[start..end],
            mult,
            values,
        );
        if logical[r] >= 0 {
            values[logical[r] as usize] += mult;
        }
    }

    fn scatter_dense_input(&self, input: &[f64], logical: &[i32], values: &mut [f64]) {
        for (r, &mult) in input[..self.num_row].iter().enumerate() {
            if mult != 0.0 {
                self.scatter_row_dense(r, mult, logical, values);
            }
        }
    }

    fn scatter_sparse_input_dense_output(
        &mut self,
        input: &SparseVec,
        logical: &[i32],
        values: &mut [f64],
    ) {
        self.nb_pos.clear();
        self.nb_pos.extend_from_slice(&input.index[..input.count]);
        self.nb_pos.sort_unstable();
        for i in 0..self.nb_pos.len() {
            let r = self.nb_pos[i];
            let mult = input.array[r];
            if mult != 0.0 {
                self.scatter_row_dense(r, mult, logical, values);
            }
        }
    }

    pub(crate) fn collect_primal_row(
        &self,
        input: &SparseVec,
        inverse_nonbase: &[i32],
        result: &mut PrimalRow,
    ) {
        // A rejected pivot may still be pending. Successful pivots and Phase-1
        // corrections drain their row as part of the numerical update.
        result.drain(|_, _| {});
        if input.count == 0 {
            return;
        }
        let logical = &inverse_nonbase[self.num_col..][..self.num_row];
        let dense_input = input.count as f64 >= input.size as f64 * self.pivot_row_density_thresh;
        let rows = &input.index[..input.count];
        // A sparse input can include a dense linking row. Switch the output
        // representation independently, without changing the summation order.
        result.dense = dense_input
            || rows.iter().map(|&r| self.ar_ncount[r]).sum::<usize>() >= self.num_col.div_ceil(3);
        let values = &mut result.values;
        if dense_input {
            self.scatter_dense_input(&input.array, logical, values);
        } else if result.dense {
            for &r in rows {
                self.scatter_row(r, input.array[r], logical, |c, v| values[c] += v);
            }
        } else {
            for &r in rows {
                self.scatter_row(r, input.array[r], logical, |c, v| {
                    let word = c / 64;
                    let bits = &mut result.blocks[word];
                    if *bits == 0 {
                        result.dirty_words.push(word);
                    }
                    *bits |= 1 << (c % 64);
                    values[c] += v;
                });
            }
        }
    }

    /// Total nonbasic CSR entries across the active rows of `input`.
    #[inline]
    pub fn nonbasic_row_work(&self, input: &SparseVec) -> usize {
        input.index[..input.count]
            .iter()
            .map(|&r| self.ar_ncount[r])
            .sum()
    }

    /// Estimate whether dense scatter + linear compaction is cheaper than
    /// sparse `touch_mark` tracking for `input^T * A_N`.
    #[inline]
    pub fn should_collect_dense(&self, input: &SparseVec) -> bool {
        let thresh = (self.num_row + self.num_col).div_ceil(3);
        let mut work = input.count;
        if work >= thresh {
            return true;
        }
        for &r in &input.index[..input.count] {
            work += self.ar_ncount[r];
            if work >= thresh {
                return true;
            }
        }
        false
    }

    /// Compute `result = input^T * A_N` (pivot row for dual simplex).
    pub fn collect_nonbasic_row(
        &mut self,
        input: &SparseVec,
        inverse_nonbase: &[i32],
        result: &mut SparseVec,
        force_dense: bool,
    ) {
        result.clear();
        if input.count == 0 {
            return;
        }
        let (num_row, num_col) = (self.num_row, self.num_col);
        assert!(
            input.array.len() >= num_row
                && input.index.len() >= input.count
                && num_col == self.partition_cols
                && result.array.len() >= num_col
                && result.index.len() >= num_col
                && inverse_nonbase.len() >= num_col + num_row
                && self.ar_start.len() > num_row
                && self.ar_ncount.len() >= num_row
                && self.ar_index.len() == self.ar_value.len()
                && self.touch_mark.len() >= num_col.div_ceil(64)
        );

        let use_dense = force_dense
            || (input.count as f64) >= (input.size as f64) * self.pivot_row_density_thresh;
        if use_dense {
            let res_arr = &mut result.array[..num_col];
            let res_idx = &mut result.index[..num_col];
            if num_row >= 1024 && input.count * 8 < num_row {
                self.scatter_sparse_input_dense_output(input, &inverse_nonbase[num_col..], res_arr);
            } else {
                self.scatter_dense_input(&input.array, &inverse_nonbase[num_col..], res_arr);
            }
            let mut cnt = 0;
            // Process 8-f64 (64-byte cache line) chunks: skip all-zero lines in
            // one bitwise OR, emit all-retained lines without per-element count
            // dependencies, and handle mixed lines scalarly.
            let (chunks, rem) = res_arr.as_chunks_mut::<8>();
            for (group, chunk) in chunks.iter_mut().enumerate() {
                let first = group * 8;
                if chunk.iter().fold(0u64, |acc, v| acc | v.to_bits()) == 0 {
                    continue;
                }
                if chunk.iter().fold(true, |all, v| all & (v.abs() > TINY)) {
                    for (j, slot) in res_idx[cnt..cnt + 8].iter_mut().enumerate() {
                        *slot = first + j;
                    }
                    cnt += 8;
                } else {
                    for (j, v) in chunk.iter_mut().enumerate() {
                        let keep = v.abs() > TINY;
                        res_idx[cnt] = first + j;
                        cnt += usize::from(keep);
                        if !keep && *v != 0.0 {
                            *v = 0.0;
                        }
                    }
                }
            }
            let tail_first = chunks.len() * 8;
            for (j, v) in rem.iter_mut().enumerate() {
                let keep = v.abs() > TINY;
                res_idx[cnt] = tail_first + j;
                cnt += usize::from(keep);
                if !keep && *v != 0.0 {
                    *v = 0.0;
                }
            }
            result.count = cnt;
            return;
        }
        self.collect_nonbasic_sparse::<false>(input, inverse_nonbase, result);
    }

    /// Compute exact `result = input^T * A_N` keeping every nonzero (`v != 0.0`).
    /// Returns `false` if `input` is too dense and the caller should fall back to column dots.
    pub fn collect_nonbasic_row_exact(
        &mut self,
        input: &SparseVec,
        inverse_nonbase: &[i32],
        result: &mut SparseVec,
    ) -> bool {
        result.clear();
        if input.count == 0 {
            return true;
        }
        let (num_row, num_col) = (self.num_row, self.num_col);
        if input.count * 2 >= num_row {
            return false;
        }
        let limit = (self.a_value.len() / 2).max(64);
        let mut work = 0usize;
        for &r in &input.index[..input.count] {
            work += self.ar_ncount[r];
            if work >= limit {
                return false;
            }
        }
        assert!(
            input.array.len() >= num_row
                && input.index.len() >= input.count
                && num_col == self.partition_cols
                && result.array.len() >= num_col
                && result.index.len() >= num_col
                && inverse_nonbase.len() >= num_col + num_row
                && self.touch_mark.len() >= num_col.div_ceil(64)
        );
        self.collect_nonbasic_sparse::<true>(input, inverse_nonbase, result);
        true
    }

    fn collect_nonbasic_sparse<const EXACT: bool>(
        &mut self,
        input: &SparseVec,
        inverse_nonbase: &[i32],
        result: &mut SparseVec,
    ) {
        let num_col = self.num_col;
        let res_arr = &mut result.array[..num_col];
        let res_idx = &mut result.index[..num_col];
        let inp_arr = input.array.as_slice();
        let inp_idx = &input.index[..input.count];
        let keep_val = |v: f64| if EXACT { v != 0.0 } else { v.abs() > TINY };

        // Hyper-sparse single-row fast path: every column in one CSR row is
        // unique and `res_arr` is already zero, so skip `touch_mark` and compaction.
        if input.count == 1 {
            let r = inp_idx[0];
            let mult = inp_arr[r];
            let start = self.ar_start[r];
            let end = start + self.ar_ncount[r];
            let mut cnt = 0usize;
            for (&col, &a) in self.ar_index[start..end]
                .iter()
                .zip(&self.ar_value[start..end])
            {
                let v = mult * a;
                if keep_val(v) {
                    let nb_col = col as usize;
                    res_arr[nb_col] = v;
                    res_idx[cnt] = nb_col;
                    cnt += 1;
                }
            }
            let log_nb = inverse_nonbase[num_col + r];
            if log_nb >= 0 && keep_val(mult) {
                let nb_col = log_nb as usize;
                res_arr[nb_col] = mult;
                res_idx[cnt] = nb_col;
                cnt += 1;
            }
            result.count = cnt;
            return;
        }

        let mark = self.touch_mark.as_mut_slice();
        let mut touched = 0usize;
        for (idx_pos, &r) in inp_idx.iter().enumerate() {
            let mult = inp_arr[r];
            if EXACT && mult == 0.0 {
                continue;
            }
            let start = self.ar_start[r];
            let row_len = self.ar_ncount[r];
            let columns = &self.ar_index[start..start + row_len];
            let coeffs = &self.ar_value[start..start + row_len];
            // First row in non-exact mode: every entry is unseen and `res_arr[nb_col] == 0.0`.
            if idx_pos == 0 && !EXACT {
                for (slot, (&col, &a)) in res_idx[..row_len]
                    .iter_mut()
                    .zip(columns.iter().zip(coeffs))
                {
                    let nb_col = col as usize;
                    mark[nb_col >> 6] |= 1u64 << (nb_col & 63);
                    *slot = nb_col;
                    res_arr[nb_col] = mult * a;
                }
                touched = row_len;
            } else if touched == num_col {
                axpy_u4(columns, coeffs, mult, res_arr);
            } else if touched + columns.len() < num_col {
                // Branchless encounter-order tracking: `touched < num_col` holds
                // for every element in this row, so `res_idx[touched]` stays in bounds.
                let mark_ptr = mark.as_mut_ptr();
                let idx_ptr = res_idx.as_mut_ptr();
                let arr_ptr = res_arr.as_mut_ptr();
                // SAFETY: Every `col` in canonical partitioned CSR satisfies `col < num_col`,
                // `mark.len() >= num_col.div_ceil(64)`, `res_idx.len() >= num_col`,
                // `res_arr.len() >= num_col`, and `touched + columns.len() < num_col`.
                unsafe {
                    for (&col, &a) in columns.iter().zip(coeffs) {
                        let nb = col as usize;
                        debug_assert!(nb < num_col);
                        let bit = 1u64 << (nb & 63);
                        let w = mark_ptr.add(nb >> 6);
                        let old = *w;
                        *w = old | bit;
                        *idx_ptr.add(touched) = nb;
                        touched += usize::from((old & bit) == 0);
                        *arr_ptr.add(nb) += mult * a;
                    }
                }
            } else {
                for (&col, &a) in columns.iter().zip(coeffs) {
                    let nb = col as usize;
                    touch_mark_checked(mark, res_idx, &mut touched, nb);
                    res_arr[nb] += mult * a;
                }
            }
            let log_nb = inverse_nonbase[num_col + r];
            if log_nb >= 0 {
                let nb = log_nb as usize;
                touch_mark_checked(mark, res_idx, &mut touched, nb);
                res_arr[nb] += mult;
            }
        }

        let clear_all = !EXACT && touched >= mark.len() * 4;
        if clear_all {
            mark.fill(0);
        }
        let mut cnt = 0usize;
        for k in 0..touched {
            let c = res_idx[k];
            if !clear_all {
                mark[c >> 6] = 0;
            }
            if keep_val(res_arr[c]) {
                res_idx[cnt] = c;
                cnt += 1;
            } else {
                res_arr[c] = 0.0;
            }
        }
        result.count = cnt;
    }

    /// Collect a single column `col` (structural or logical) into `out`.
    #[inline]
    pub fn collect_col(&self, col: usize, out: &mut SparseVec) {
        out.clear();
        if col < self.num_col {
            let (s, e) = (self.a_start[col], self.a_start[col + 1]);
            for (cnt, (&r, &v)) in self.a_index[s..e]
                .iter()
                .zip(&self.a_value[s..e])
                .enumerate()
            {
                out.array[r as usize] = v;
                out.index[cnt] = r as usize;
            }
            out.count = e - s;
        } else {
            let r = col - self.num_col;
            out.array[r] = 1.0;
            out.index[0] = r;
            out.count = 1;
        }
    }

    /// Add `scale * col` into dense accumulator `acc`.
    #[inline]
    pub fn axpy_col(&self, col: usize, scale: f64, acc: &mut [f64]) {
        if col < self.num_col {
            let (s, e) = (self.a_start[col], self.a_start[col + 1]);
            axpy_u4(&self.a_index[s..e], &self.a_value[s..e], scale, acc);
        } else {
            acc[col - self.num_col] += scale;
        }
    }
}

#[inline(always)]
fn axpy_u4(indices: &[u32], values: &[f64], mult: f64, acc: &mut [f64]) {
    debug_assert_eq!(indices.len(), values.len());
    let (idx_chunks, idx_rem) = indices.as_chunks::<4>();
    let (val_chunks, val_rem) = values.as_chunks::<4>();
    let acc_len = acc.len();
    // SAFETY: Canonical CSC columns and partitioned CSR rows have distinct
    // indices strictly less than `acc.len()`, so loading all 4 target slots
    // before storing allows out-of-order L2 gather pipelining without aliasing.
    unsafe {
        let ptr = acc.as_mut_ptr();
        for (ic, vc) in idx_chunks.iter().zip(val_chunks) {
            let (i0, i1, i2, i3) = (
                ic[0] as usize,
                ic[1] as usize,
                ic[2] as usize,
                ic[3] as usize,
            );
            debug_assert!(i0 < acc_len && i1 < acc_len && i2 < acc_len && i3 < acc_len);
            debug_assert!(i0 != i1 && i0 != i2 && i0 != i3 && i1 != i2 && i1 != i3 && i2 != i3);
            let a0 = *ptr.add(i0) + mult * vc[0];
            let a1 = *ptr.add(i1) + mult * vc[1];
            let a2 = *ptr.add(i2) + mult * vc[2];
            let a3 = *ptr.add(i3) + mult * vc[3];
            *ptr.add(i0) = a0;
            *ptr.add(i1) = a1;
            *ptr.add(i2) = a2;
            *ptr.add(i3) = a3;
        }
        for (&col, &a) in idx_rem.iter().zip(val_rem) {
            let i = col as usize;
            debug_assert!(i < acc_len);
            *ptr.add(i) += mult * a;
        }
    }
}

#[inline(always)]
fn touch_mark_checked(mark: &mut [u64], res_idx: &mut [usize], touched: &mut usize, nb: usize) {
    let bit = 1u64 << (nb & 63);
    let w = &mut mark[nb >> 6];
    if *w & bit == 0 {
        *w |= bit;
        res_idx[*touched] = nb;
        *touched += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn duplicate_csc_entries_are_summed_before_sparse_collection() {
        // More input entries than rows used to overrun SparseVec.index.
        let matrix = SparseMatrix::from_csc(
            2,
            2,
            vec![0, 5, 8],
            vec![1, 0, 1, 0, 0, 1, 1, 1],
            vec![4.0, 1.0, -4.0, 2.0, 3.0, 1.0, 2.0, 3.0],
        );
        assert_eq!(matrix.a_start, [0, 1, 2]);
        assert_eq!(matrix.a_value, [6.0, 6.0]);
        let mut sparse = SparseVec::new(2);
        for c in 0..2 {
            let mut dense = vec![0.0; 2];
            matrix.axpy_col(c, 1.0, &mut dense);
            matrix.collect_col(c, &mut sparse);
            assert_eq!(sparse.count, 1);
            assert_eq!(sparse.array, dense);
        }
        matrix.collect_col(2, &mut sparse);
        assert_eq!(sparse.array, [1.0, 0.0]);
    }

    #[test]
    fn collected_rows_preserve_bits_and_dual_encounter_order() {
        // One dense linking row plus short rows, with cancellation sensitive
        // to row order, duplicate structural entries, and a partial final word.
        let (m, n) = (8, 131);
        let mut starts = vec![0];
        let mut indices = Vec::new();
        let mut coefficients = Vec::new();
        for c in 0..n {
            let entries: &[(usize, f64)] = match c {
                0 => &[(0, 1e16), (1, 1.0), (2, -1e16)],
                1 => &[(0, -1.0), (1, 1.0), (2, TINY * 0.5)],
                2 => &[(0, 1.0), (1, -1.0), (1, 2.0 * TINY)],
                _ => &[(0, 0.25), (3 + c % 5, c as f64 / 7.0)],
            };
            for &(r, v) in entries {
                indices.push(r);
                coefficients.push(v);
            }
            starts.push(indices.len());
        }
        let mut matrix = SparseMatrix::from_csc(m, n, starts, indices, coefficients);
        let mut inverse: Vec<i32> = (0..n as i32).chain(vec![-1; m]).collect();
        matrix.rebuild_partition(&inverse);
        matrix.update_partition(64, 64, n + 1);
        inverse.swap(64, n + 1);
        matrix.update_partition(130, 130, 64);
        inverse.swap(130, 64);

        let mut dual = SparseVec::new(n);
        let mut primal = PrimalRow::new(n);
        for active in [&[2, 0, 1][..], &[2, 1], &[7, 4, 1, 0], &[6], &[]] {
            let mut input = SparseVec::new(m);
            for &r in active {
                input.index[input.count] = r;
                input.count += 1;
                input.array[r] = 1.0;
            }

            for force in [false, true] {
                let dense = force || active.len() * 2 >= m;
                let rows: Vec<_> = if dense {
                    (0..m).filter(|&r| input.array[r] != 0.0).collect()
                } else {
                    active.to_vec()
                };
                // Scalar CSC oracle computes each coefficient independently
                // of the partitioned CSR and both output representations.
                let mut expected = vec![0.0_f64; n];
                for (col, &slot) in inverse.iter().enumerate().filter(|&(_, &s)| s >= 0) {
                    let mut sum = 0.0;
                    for &r in &rows {
                        if col < n {
                            for k in matrix.a_start[col]..matrix.a_start[col + 1] {
                                if matrix.a_index[k] as usize == r {
                                    sum += input.array[r] * matrix.a_value[k];
                                }
                            }
                        } else if col == n + r {
                            sum += input.array[r];
                        }
                    }
                    if sum.abs() > TINY {
                        expected[slot as usize] = sum;
                    }
                }
                matrix.collect_nonbasic_row(&input, &inverse, &mut dual, force);
                assert!(
                    dual.array
                        .iter()
                        .zip(&expected)
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                );
                let mut order = Vec::new();
                for &r in &rows {
                    let start = matrix.ar_start[r];
                    for &c in &matrix.ar_index[start..start + matrix.ar_ncount[r]] {
                        let i = c as usize;
                        if expected[i] != 0.0 && !order.contains(&i) {
                            order.push(i);
                        }
                    }
                    let i = inverse[n + r];
                    if i >= 0 && expected[i as usize] != 0.0 {
                        order.push(i as usize);
                    }
                }
                if dense {
                    order.sort_unstable();
                }
                assert_eq!(dual.index[..dual.count], order);

                if !force {
                    // The second collect discards an unconsumed, rejected pivot.
                    matrix.collect_primal_row(&input, &inverse, &mut primal);
                    matrix.collect_primal_row(&input, &inverse, &mut primal);
                    let mut actual = vec![0.0_f64; n];
                    primal.drain(|i, v| {
                        assert_eq!(actual[i], 0.0);
                        actual[i] = v;
                    });
                    assert!(
                        actual
                            .iter()
                            .zip(&expected)
                            .all(|(a, b)| a.to_bits() == b.to_bits())
                    );
                }
            }
        }
    }
}
