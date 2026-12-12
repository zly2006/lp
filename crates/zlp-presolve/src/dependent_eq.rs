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

use super::{LoopOutcome, Presolver};
use std::time::Instant;

impl Presolver {
    /// Eliminate linearly dependent (and consistent) equality rows via sparse LU
    /// on the normalized augmented transpose `[A_eq, b_eq]^T`. Because `b_eq` is
    /// included as an extra row, an inconsistent equation gets a nonzero pivot in
    /// the RHS row and is never mistakenly dropped.
    pub(super) fn run_dependent_equations(&mut self) -> (LoopOutcome, bool) {
        if self.deadline.is_some_and(|end| Instant::now() >= end) {
            return (LoopOutcome::TimeLimit, false);
        }
        let mut eq_rows = Vec::new();
        let mut eq_nnz = 0usize;
        for r in 0..self.num_row {
            if self.row_active[r] && self.is_eq_row(r) && !self.row_entries[r].is_empty() {
                eq_rows.push(r);
                eq_nnz = eq_nnz.saturating_add(self.row_entries[r].len() + 1);
            }
        }
        let eq_count = eq_rows.len();
        if eq_count < 16 {
            return (LoopOutcome::Continue, false);
        }

        // Compact only the columns touched by active equality rows.
        let mut col_map = vec![u32::MAX; self.num_col];
        let mut touched_cols = 0usize;
        for &r in &eq_rows {
            for &e in &self.row_entries[r] {
                let c = self.entries[e as usize].col as usize;
                if col_map[c] == u32::MAX {
                    col_map[c] = touched_cols as u32;
                    touched_cols += 1;
                }
            }
        }
        let overdetermined = eq_count > touched_cols;
        let rhs_row = touched_cols;
        let size_new = (touched_cols + 1).max(eq_count);
        let avg_eq_len = eq_nnz / eq_count;
        // Speculative sparse LU on huge or dense non-overdetermined equality systems
        // (e.g. wide set-partitioning LPs or dense matrices like square47 with avg
        // row length 2,700+) suffers catastrophic fill-in and burns 500ms+ to
        // remove 0-2 rows, whereas IPM LDLT regularization and Dual Simplex
        // already handle isolated dependent rows natively.
        if !overdetermined
            && (size_new > 100_000 || eq_nnz > 500_000 || (eq_nnz > 100_000 && avg_eq_len > 64))
        {
            return (LoopOutcome::Continue, false);
        }
        // Even overdetermined systems with huge dense rows suffer dense LU blowup.
        if overdetermined && eq_nnz > 2_000_000 && avg_eq_len > 256 {
            return (LoopOutcome::Continue, false);
        }
        // Budget-driven admission based on estimated sparse-LU workspace bytes
        // (~160 B/row + ~48 B/nnz) rather than hardcoded row/nnz constants.
        // Strictly overdetermined systems guarantee rank deficiency and earn a
        // larger share (1/16) of the host memory budget; square/underdetermined
        // systems are speculative and stay within 1/64.
        let est_bytes = size_new
            .saturating_mul(160)
            .saturating_add(eq_nnz.saturating_mul(48));
        let mem_budget =
            zlp_core::host_memory_budget_bytes() / if overdetermined { 16 } else { 64 };
        if est_bytes > mem_budget {
            return (LoopOutcome::Continue, false);
        }

        let mut a_start = Vec::with_capacity(size_new + 1);
        let mut a_index = Vec::with_capacity(eq_nnz);
        let mut a_value = Vec::with_capacity(eq_nnz);
        a_start.push(0);
        for &r in &eq_rows {
            let rhs = self.row_bounds[r].lb;
            let mut scale = rhs.abs();
            for &e in &self.row_entries[r] {
                scale = scale.max(self.entries[e as usize].val.abs());
            }
            if !scale.is_finite() || scale == 0.0 {
                a_start.push(a_index.len());
                continue;
            }
            let inv_scale = 1.0 / scale;
            for &e in &self.row_entries[r] {
                let entry = self.entries[e as usize];
                a_index.push(col_map[entry.col as usize] as usize);
                a_value.push(entry.val * inv_scale);
            }
            if rhs != 0.0 {
                a_index.push(rhs_row);
                a_value.push(rhs * inv_scale);
            }
            a_start.push(a_index.len());
        }
        a_start.resize(size_new + 1, a_index.len());

        let matrix = zlp_simplex::matrix::SparseMatrix::from_csc(
            size_new, size_new, a_start, a_index, a_value,
        );
        let mut base_index: Vec<usize> = (0..size_new).collect();
        let mut nonbase_index: Vec<usize> = (size_new..2 * size_new).collect();
        let mut inverse_nonbase = vec![-1i32; 2 * size_new];
        for r in 0..size_new {
            inverse_nonbase[size_new + r] = r as i32;
        }

        let mut factor = zlp_simplex::factor::LuFactor::new(size_new);
        // Strictly overdetermined systems guarantee rank deficiency (e.g. L1_sixm
        // eliminates 720k+ dependent rows), so allow the full presolve deadline;
        // cap only speculative non-overdetermined LU runs at 500 ms.
        let lu_deadline = if overdetermined {
            self.deadline
        } else {
            let pass_cap = Instant::now() + std::time::Duration::from_millis(500);
            Some(match self.deadline {
                Some(outer) => outer.min(pass_cap),
                None => pass_cap,
            })
        };
        let singular = match factor.build_with_deadline(
            &matrix,
            &mut base_index,
            &mut nonbase_index,
            &mut inverse_nonbase,
            lu_deadline,
        ) {
            Ok(s) => s,
            Err(_) => {
                return if self.deadline.is_some_and(|end| Instant::now() >= end) {
                    (LoopOutcome::TimeLimit, false)
                } else {
                    (LoopOutcome::Continue, false)
                };
            }
        };
        if singular == 0 {
            return (LoopOutcome::Continue, false);
        }

        let mut removed = 0usize;
        for (i, &r) in eq_rows.iter().enumerate() {
            if inverse_nonbase[i] >= 0 && self.row_active[r] {
                self.delete_row(r);
                self.stats.redundant_rows += 1;
                removed += 1;
            }
        }
        (LoopOutcome::Continue, removed > 0)
    }
}
