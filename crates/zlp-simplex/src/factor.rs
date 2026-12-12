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

//! Sparse Markowitz LU factorization with Forrest-Tomlin updates
//! and three-tier (hyper-sparse DFS / sparse / dense) FTRAN & BTRAN.

use std::time::Instant;

use crate::matrix::SparseMatrix;
use crate::vector::SparseVec;
#[cfg(test)]
use crate::vector::TINY;

const NONE_U32: u32 = u32::MAX;
const PIVOT_REL_TOL: f64 = 0.1;
const PIVOT_ABS_TOL: f64 = 1e-10;
const MARKOWITZ_SEARCH_LIMIT: usize = 4;
const UR_EXTRA_SLACK: usize = 4;

/// During zero-fill column peeling the active entries still have their CSC values.
enum BasisColumn<'a> {
    Structural(&'a [u32], &'a [f64]),
    Slack(u32),
}

impl<'a> BasisColumn<'a> {
    fn new(matrix: &'a SparseMatrix, var: usize) -> Self {
        if var < matrix.num_col {
            let range = matrix.a_start[var]..matrix.a_start[var + 1];
            Self::Structural(&matrix.a_index[range.clone()], &matrix.a_value[range])
        } else {
            Self::Slack((var - matrix.num_col) as u32)
        }
    }

    fn value_at(&self, row: u32) -> f64 {
        match self {
            Self::Structural(rows, values) => {
                // CSC from SparseMatrix is sorted. Public CSC storage may also
                // be supplied in encounter order.
                let pos = rows
                    .binary_search(&row)
                    .unwrap_or_else(|_| rows.iter().position(|&r| r == row).expect("incident row"));
                values[pos]
            }
            Self::Slack(_) => 1.0,
        }
    }

    fn entries(&self) -> impl Iterator<Item = (u32, f64)> + '_ {
        let (rows, values) = match self {
            Self::Structural(rows, values) => (*rows, *values),
            Self::Slack(row) => (std::slice::from_ref(row), &[1.0][..]),
        };
        rows.iter()
            .copied()
            .zip(values.iter().copied())
            .filter(|&(_, value)| value != 0.0)
    }
}

#[derive(Clone, Debug)]
pub struct LuFactor {
    pub num_row: usize,
    pub u_pivot_count: usize,
    /// L column-wise (unit lower triangular, strictly below diagonal in pivot order)
    pub l_pivot_index: Vec<u32>,
    pub l_pivot_lookup: Vec<u32>,
    pub l_start: Vec<usize>,
    pub l_index: Vec<u32>,
    pub l_value: Vec<f64>,
    /// LR row-wise (transpose of L, indexed by pivot step `k = l_pivot_lookup[row]`)
    pub lr_start: Vec<usize>,
    pub lr_index: Vec<u32>,
    pub lr_value: Vec<f64>,
    /// U column-wise & UR row-wise (strictly above diagonal in pivot order)
    pub u_pivot_index: Vec<i32>, // -1 if deleted by FT update
    pub u_pivot_lookup: Vec<u32>,
    pub u_pivot_value: Vec<f64>,
    u_pivot_inv: Vec<f64>,
    u_meta: Vec<UPivMeta>,
    l_nonempty: Vec<TriangularSpan>,
    lr_nonempty: Vec<TriangularSpan>,
    u_col_nontrivial: Vec<u32>,
    u_col_stale: usize,
    /// FT can add an edge to any earlier UR row. Keep its traversal in pivot order.
    ur_nontrivial: PivotRows,
    pub u_start: Vec<usize>,
    pub u_lastp: Vec<usize>,
    pub u_index: Vec<u32>,
    pub u_value: Vec<f64>,
    pub ur_start: Vec<usize>,
    pub ur_lastp: Vec<usize>,
    pub ur_index: Vec<u32>,
    pub ur_value: Vec<f64>,
    /// Forrest-Tomlin row-ETA updates: B = L * T_0^-1 ... T_{k-1}^-1 * U * Q
    pub pf_pivot_index: Vec<u32>,
    pub pf_start: Vec<usize>,
    pub pf_index: Vec<u32>,
    pub pf_value: Vec<f64>,
    eta_reach: EtaReach,
    relative_pivot_tol: f64,
    abs_pivot_tol: f64,
    /// Dispatch thresholds
    pub hyper_current_density: f64,
    pub hyper_history_density: f64,
    pub dense_vector_density: f64,
    pub half_sparsity_density: f64,
    /// Scratch for hyper-sparse DFS
    reach: TriangularReach,
    /// Column permutation Q between basis slot j and pivot row r:
    /// Q e_j = e_{col_to_row[j]}, Q^T e_r = e_{row_to_col[r]}
    col_to_row: Vec<u32>,
    row_to_col: Vec<u32>,
    has_col_perm: bool,
    /// Exclusive end capacity per UR row for O(1) amortized in-place FT appends
    ur_cap: Vec<usize>,
    /// Scratch buffers for permutations and FT updates
    perm_idx: Vec<u32>,
    perm_val: Vec<f64>,
    ft_eta: SparseVec,
    /// Persistent reusable workspaces for Markowitz LU `build()`, `build_lr()`, `build_ur()`
    ws: BuildWorkspace,
}

#[derive(Clone, Debug, Default)]
struct BuildWorkspace {
    col_rows: Vec<Vec<u32>>,
    col_vals: Vec<Vec<f64>>,
    row_cols: Vec<Vec<u32>>,
    u_col_rows: Vec<Vec<u32>>,
    u_col_vals: Vec<Vec<f64>>,
    col_deg: Vec<u32>,
    col_max: Vec<f64>,
    row_deg: Vec<u32>,
    col_buckets: DegreeBuckets,
    row_buckets: DegreeBuckets,
    row_pivoted: Vec<u8>,
    col_pivoted: Vec<u8>,
    work_pos: Vec<u32>,
    sing_queue: Vec<u32>,
    row_incidence: Vec<u32>,
    piv_row: Vec<u32>,
    counts: Vec<usize>,
    pos: Vec<usize>,
    singular_replacements: Vec<(usize, usize)>,
    dense_mat: Vec<f64>,
    dense_rows: Vec<u32>,
    dense_cols: Vec<u32>,
}

struct DeadlineClock {
    deadline: Option<Instant>,
    countdown: u32,
}

impl DeadlineClock {
    #[inline]
    fn new(deadline: Option<Instant>) -> Self {
        Self {
            deadline,
            countdown: 0,
        }
    }

    #[inline]
    fn check(&mut self) -> Result<(), String> {
        if let Some(end) = self.deadline {
            if self.countdown == 0 {
                self.countdown = 127;
                if Instant::now() >= end {
                    return Err("Factorization time limit".to_string());
                }
            } else {
                self.countdown -= 1;
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug)]
struct TriangularSpan {
    pivot: u32,
    start: u32,
    end: u32,
}

#[derive(Clone, Copy, Debug, Default)]
struct UPivMeta {
    pivot: i32,
    u_start: u32,
    u_end: u32,
    ur_start: u32,
    ur_end: u32,
    inv: f64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SolveMode {
    HyperSparse,
    Sparse,
    Dense,
}

/// FT appends and removals can toggle any UR row. Group 64 adjacent pivot
/// steps in one word and 64 words in one summary word (4096 steps/u64) so
/// dense sweeps stream bits in L1 cache with zero heap pointer chasing, while
/// an almost-identity factor still visits only nonempty groups.
#[derive(Clone, Debug, Default)]
struct PivotRows {
    words: Vec<u64>,
    summary: Vec<u64>,
}

impl PivotRows {
    fn clear(&mut self) {
        self.words.clear();
        self.summary.clear();
    }

    #[inline]
    fn insert(&mut self, step: usize) {
        let block = step >> 6;
        if block >= self.words.len() {
            self.words.resize(block + 1, 0);
            let sblock = block >> 6;
            if sblock >= self.summary.len() {
                self.summary.resize(sblock + 1, 0);
            }
        }
        let word = &mut self.words[block];
        if *word == 0 {
            self.summary[block >> 6] |= 1u64 << (block & 63);
        }
        *word |= 1u64 << (step & 63);
    }

    #[inline]
    fn remove(&mut self, step: usize) {
        let block = step >> 6;
        if let Some(word) = self.words.get_mut(block) {
            if *word != 0 {
                *word &= !(1u64 << (step & 63));
                if *word == 0 {
                    self.summary[block >> 6] &= !(1u64 << (block & 63));
                }
            }
        }
    }

    fn iter(&self) -> impl Iterator<Item = usize> + '_ {
        self.summary
            .iter()
            .enumerate()
            .flat_map(move |(sblock, &sword_init)| {
                let mut sword = sword_init;
                std::iter::from_fn(move || {
                    if sword == 0 {
                        return None;
                    }
                    let b = sword.trailing_zeros() as usize;
                    sword &= sword - 1;
                    Some((sblock << 6) + b)
                })
            })
            .flat_map(move |block| {
                let mut word = self.words[block];
                std::iter::from_fn(move || {
                    if word == 0 {
                        return None;
                    }
                    let step = (block << 6) + word.trailing_zeros() as usize;
                    word &= word - 1;
                    Some(step)
                })
            })
    }
}

/// Keep the physical row for scatter, its pivot step for ordering, and its
/// cached edge span so the numeric pass never re-reads `start`/`end` arrays.
#[derive(Clone, Copy, Debug)]
struct ReachPivot {
    row: u32,
    step: u32,
    start: u32,
    end: u32,
}

#[derive(Clone, Debug, Default)]
struct TriangularReach {
    stack: Vec<(ReachPivot, u32)>,
    postorder: Vec<ReachPivot>,
}

struct TriangularFile<'a> {
    lookup: &'a [u32],
    start: &'a [usize],
    end: &'a [usize],
    index: &'a [u32],
    value: &'a [f64],
}

impl TriangularReach {
    /// No arithmetic is performed until reach succeeds, so the same RHS can
    /// go straight into a dense solve if the symbolic reach grows too large.
    fn solve<const ASCENDING: bool>(
        &mut self,
        file: TriangularFile<'_>,
        diagonal_inv: Option<&[f64]>,
        rhs: &mut SparseVec,
        limit: usize,
    ) -> bool {
        if rhs.count == 1 {
            let row = rhs.index[0];
            let k = file.lookup[row] as usize;
            if file.start[k] == file.end[k] {
                if rhs.array[row] != 0.0
                    && let Some(inv) = diagonal_inv
                {
                    rhs.array[row] *= inv[k];
                }
                rhs.count = usize::from(rhs.array[row] != 0.0);
                return true;
            }
        } else if rhs.index[..rhs.count].iter().all(|&row| {
            let k = file.lookup[row] as usize;
            file.start[k] == file.end[k]
        }) {
            // Independent leaves need no DFS scratch. Keep the general
            // traversal's reverse seed order and deduplicate touched rows.
            let mut count = 0;
            for i in 0..rhs.count {
                let row = rhs.index[i];
                let x = &mut rhs.array[row];
                if rhs.marks[row] == 0 && *x != 0.0 {
                    if let Some(inv) = diagonal_inv {
                        *x *= inv[file.lookup[row] as usize];
                    }
                    if *x != 0.0 {
                        rhs.marks[row] = 1;
                        rhs.index[count] = row;
                        count += 1;
                    }
                }
            }
            rhs.count = count;
            for &row in &rhs.index[..count] {
                rhs.marks[row] = 0;
            }
            rhs.index[..count].reverse();
            return true;
        }
        self.postorder.clear();
        let mut cross_edge = false;
        debug_assert!(self.stack.is_empty());
        assert!(file.index.len() <= u32::MAX as usize);
        let m = rhs.array.len();
        assert!(rhs.index.len() >= m && rhs.marks.len() >= m);
        assert_eq!(file.index.len(), file.value.len());
        let f_lookup = file.lookup;
        let f_start = file.start;
        let f_end = file.end;
        let f_index = file.index;
        let marks = rhs.marks.as_mut_slice();
        for &seed in &rhs.index[..rhs.count] {
            if marks[seed] != 0 {
                continue;
            }
            let mut row = seed as u32;
            loop {
                marks[row as usize] = 1;
                let step = f_lookup[row as usize];
                let k = step as usize;
                let start = f_start[k] as u32;
                let end = f_end[k] as u32;
                let pivot = ReachPivot {
                    row,
                    step,
                    start,
                    end,
                };
                let edge_len = (end - start) as usize;
                // A triangular column has distinct children. Its fan-out
                // alone can exceed the reach budget, before visiting a child.
                let wide = edge_len >= limit;
                if edge_len == 0 {
                    self.postorder.push(pivot);
                } else {
                    self.stack.push((pivot, start));
                }
                if wide || self.stack.len() + self.postorder.len() > limit {
                    for &(pivot, _) in &self.stack {
                        marks[pivot.row as usize] = 0;
                    }
                    for pivot in &self.postorder {
                        marks[pivot.row as usize] = 0;
                    }
                    self.stack.clear();
                    return false;
                }
                while let Some((parent, next)) = self.stack.last_mut() {
                    let mut t = *next;
                    let end = parent.end;
                    let mut found = None;
                    while t < end {
                        let child = f_index[t as usize];
                        t += 1;
                        if marks[child as usize] == 0 {
                            found = Some(child);
                            break;
                        }
                        cross_edge = true;
                    }
                    *next = t;
                    if let Some(child) = found {
                        row = child;
                        break;
                    }
                    self.postorder.push(*parent);
                    self.stack.pop();
                }
                if self.stack.is_empty() {
                    break;
                }
            }
        }
        if cross_edge {
            let order = |p: &ReachPivot| if ASCENDING { !p.step } else { p.step };
            if !self.postorder.is_sorted_by_key(order) {
                self.postorder.sort_unstable_by_key(order);
            }
        }
        // SAFETY: All pivot rows and edge targets are `< m`, `k < inv.len()`,
        // `pivot.end <= f_index.len() == f_value.len()`, and each row in `postorder` is distinct.
        rhs.count = unsafe {
            if let Some(inv) = diagonal_inv {
                reach_numeric::<true>(&self.postorder, file.index, file.value, inv, rhs)
            } else {
                reach_numeric::<false>(&self.postorder, file.index, file.value, &[], rhs)
            }
        };
        true
    }
}

#[inline(always)]
unsafe fn reach_numeric<const HAS_DIAG: bool>(
    postorder: &[ReachPivot],
    f_index: &[u32],
    f_value: &[f64],
    inv: &[f64],
    rhs: &mut SparseVec,
) -> usize {
    let arr = rhs.array.as_mut_slice();
    let idx = rhs.index.as_mut_slice();
    let marks = rhs.marks.as_mut_slice();
    let mut count = 0usize;
    unsafe {
        for pivot in postorder.iter().rev() {
            let row = pivot.row as usize;
            *marks.get_unchecked_mut(row) = 0;
            let val = *arr.get_unchecked(row);
            if val != 0.0 {
                let x = if HAS_DIAG {
                    let scaled = val * *inv.get_unchecked(pivot.step as usize);
                    *arr.get_unchecked_mut(row) = scaled;
                    scaled
                } else {
                    val
                };
                if x != 0.0 {
                    *idx.get_unchecked_mut(count) = row;
                    count += 1;
                    for t in pivot.start as usize..pivot.end as usize {
                        let target = *f_index.get_unchecked(t) as usize;
                        *arr.get_unchecked_mut(target) -= x * *f_value.get_unchecked(t);
                    }
                }
            }
        }
    }
    count
}

/// In the time-ordered ETA graph, a nonzero on row r can activate later
/// ETAs reading r (FTRAN), or earlier ETAs with pivot r (BTRAN). Incidence
/// lists store only step numbers and links; the numeric files stay contiguous.
#[derive(Clone, Debug, Default)]
struct EtaReach {
    read_head: Vec<u32>,
    write_head: Vec<u32>,
    reads: Vec<(u32, u32)>, // (ETA step, previous read of this row)
    previous_write: Vec<u32>,
    pending: Vec<u64>, // one bit per ETA in chronological order
    steps: Vec<u32>,
}

impl EtaReach {
    fn clear(&mut self) {
        self.read_head.clear();
        self.write_head.clear();
        self.reads.clear();
        self.previous_write.clear();
        self.pending.clear();
        self.steps.clear();
    }

    fn append(&mut self, pivot: u32, rows: &[u32]) {
        let step = self.previous_write.len() as u32;
        let head = &mut self.write_head[pivot as usize];
        self.previous_write.push(*head);
        *head = step;
        for &r in rows {
            let head = &mut self.read_head[r as usize];
            self.reads.push((step, *head));
            *head = (self.reads.len() - 1) as u32;
        }
        if step % 64 == 0 {
            self.pending.push(0);
        }
    }

    /// Follow only edges on the correct side of the originating ETA. A row
    /// can be the pivot repeatedly, so visiting the physical row once would
    /// miss dependencies. Each pending bit represents an ETA time instead.
    fn visit_row<const TRANSPOSE: bool>(
        &mut self,
        row: usize,
        boundary: usize,
        budget: &mut usize,
    ) -> bool {
        let mut link = if TRANSPOSE {
            self.write_head[row]
        } else {
            self.read_head[row]
        };
        while link != NONE_U32 {
            if *budget == 0 {
                return false;
            }
            *budget -= 1;
            let (step, prev) = if TRANSPOSE {
                (link, self.previous_write[link as usize])
            } else {
                self.reads[link as usize]
            };
            let t = step as usize;
            if !TRANSPOSE && t < boundary {
                break;
            }
            if !TRANSPOSE || t < boundary {
                self.pending[t / 64] |= 1 << (t % 64);
            }
            link = prev;
        }
        true
    }

    fn collect<const TRANSPOSE: bool>(
        &mut self,
        rhs: &SparseVec,
        pivots: &[u32],
        start: &[usize],
        rows: &[u32],
    ) -> bool {
        let count = pivots.len();
        let scan_cost = if TRANSPOSE { count } else { count + rows.len() };
        if self.previous_write.len() != count || rhs.count >= scan_cost / 4 {
            return false;
        }
        self.steps.clear();
        self.pending.fill(0);
        let boundary = if TRANSPOSE { count } else { 0 };
        let mut budget = scan_cost / 2;
        for &r in &rhs.index[..rhs.count] {
            if !self.visit_row::<TRANSPOSE>(r, boundary, &mut budget) {
                return false;
            }
        }
        // Dependencies point strictly forward in solve order. Bits added
        // while draining a word can never reschedule a processed ETA.
        let words = self.pending.len();
        for i in 0..words {
            let w = if TRANSPOSE { words - 1 - i } else { i };
            while self.pending[w] != 0 {
                let mask = self.pending[w];
                let bit = if TRANSPOSE {
                    mask.ilog2()
                } else {
                    mask.trailing_zeros()
                };
                self.pending[w] &= !(1 << bit);
                let t = 64 * w + bit as usize;
                self.steps.push(t as u32);
                if TRANSPOSE {
                    if t != 0 {
                        for &r in &rows[start[t]..start[t + 1]] {
                            if budget == 0 {
                                return false;
                            }
                            budget -= 1;
                            if !self.visit_row::<true>(r as usize, t, &mut budget) {
                                return false;
                            }
                        }
                    }
                } else if t + 1 < count
                    && !self.visit_row::<false>(pivots[t] as usize, t + 1, &mut budget)
                {
                    return false;
                }
            }
        }
        if TRANSPOSE {
            self.steps.reverse();
        }
        true
    }
}

impl LuFactor {
    pub fn new(num_row: usize) -> Self {
        assert!(num_row < u32::MAX as usize);
        Self {
            num_row,
            u_pivot_count: 0,
            l_pivot_index: Vec::with_capacity(num_row),
            l_pivot_lookup: vec![0; num_row],
            l_start: Vec::with_capacity(num_row + 1),
            l_index: Vec::new(),
            l_value: Vec::new(),
            lr_start: Vec::with_capacity(num_row + 1),
            lr_index: Vec::new(),
            lr_value: Vec::new(),
            u_pivot_index: Vec::with_capacity(num_row + 128),
            u_pivot_lookup: vec![0; num_row],
            u_pivot_value: Vec::with_capacity(num_row + 128),
            u_pivot_inv: Vec::with_capacity(num_row + 128),
            u_meta: Vec::with_capacity(num_row + 128),
            l_nonempty: Vec::new(),
            lr_nonempty: Vec::new(),
            u_col_nontrivial: Vec::new(),
            u_col_stale: 0,
            ur_nontrivial: PivotRows::default(),
            u_start: Vec::with_capacity(num_row + 128),
            u_lastp: Vec::with_capacity(num_row + 128),
            u_index: Vec::new(),
            u_value: Vec::new(),
            ur_start: Vec::with_capacity(num_row + 128),
            ur_lastp: Vec::with_capacity(num_row + 128),
            ur_index: Vec::new(),
            ur_value: Vec::new(),
            pf_pivot_index: Vec::new(),
            pf_start: vec![0],
            pf_index: Vec::new(),
            pf_value: Vec::new(),
            eta_reach: EtaReach::default(),
            relative_pivot_tol: PIVOT_REL_TOL,
            abs_pivot_tol: PIVOT_ABS_TOL,
            hyper_current_density: if num_row >= 10_000 { 0.075 } else { 0.05 },
            hyper_history_density: 0.10,
            dense_vector_density: 0.10,
            half_sparsity_density: 0.2,
            reach: TriangularReach::default(),
            col_to_row: (0..num_row as u32).collect(),
            row_to_col: (0..num_row as u32).collect(),
            has_col_perm: false,
            ur_cap: Vec::with_capacity(num_row + 128),
            perm_idx: vec![0; num_row],
            perm_val: vec![0.0; num_row],
            ft_eta: SparseVec::new(num_row),
            ws: BuildWorkspace::default(),
        }
    }

    pub(crate) fn singular_replacements(&self) -> &[(usize, usize)] {
        &self.ws.singular_replacements
    }

    /// Limit elimination multipliers to two on a numerical recovery build.
    pub(crate) fn tighten_pivot_threshold(&mut self) {
        self.relative_pivot_tol = 0.5;
    }

    /// Temporarily tighten both absolute and relative pivot thresholds (e.g.
    /// IPX-style numerical pruning during crossover crash basis construction).
    pub fn set_pivot_thresholds(&mut self, abs_tol: f64, rel_tol: f64) {
        self.abs_pivot_tol = abs_tol;
        self.relative_pivot_tol = rel_tol;
    }

    pub fn reset_pivot_thresholds(&mut self) {
        self.abs_pivot_tol = PIVOT_ABS_TOL;
        self.relative_pivot_tol = PIVOT_REL_TOL;
    }

    /// Factor the basis matrix `B` given by `base_index[0..num_row]`.
    /// Returns `Ok(num_singular_replacements)` on success.
    pub fn build(
        &mut self,
        matrix: &SparseMatrix,
        base_index: &mut [usize],
        nonbase_index: &mut [usize],
        inverse_nonbase: &mut [i32],
    ) -> Result<usize, String> {
        self.build_with_deadline(matrix, base_index, nonbase_index, inverse_nonbase, None)
    }

    #[inline]
    fn record_pivot(&mut self, step: usize, r_k: usize, c_k: usize, pivot_val: f64) -> f64 {
        let r_u32 = r_k as u32;
        let step_u32 = step as u32;
        let inv = 1.0 / pivot_val;
        self.l_pivot_index[step] = r_u32;
        self.l_pivot_lookup[r_k] = step_u32;
        self.u_pivot_index[step] = r_k as i32;
        self.u_pivot_lookup[r_k] = step_u32;
        self.u_pivot_value[step] = pivot_val;
        self.u_pivot_inv[step] = inv;
        self.col_to_row[c_k] = r_u32;
        self.row_to_col[r_k] = c_k as u32;
        self.has_col_perm |= c_k != r_k;
        inv
    }

    pub fn build_with_deadline(
        &mut self,
        matrix: &SparseMatrix,
        base_index: &mut [usize],
        nonbase_index: &mut [usize],
        inverse_nonbase: &mut [i32],
        deadline: Option<Instant>,
    ) -> Result<usize, String> {
        let mut clock = DeadlineClock::new(deadline);
        clock.check()?;
        let m = self.num_row;
        debug_assert_eq!(base_index.len(), m);

        // Reset factor storage (keep lr_index/lr_value/ur_index/ur_value lengths so
        // build_lr/build_ur can overwrite in-place without re-zeroing on every refactor).
        self.l_pivot_lookup.resize(m, 0);
        self.l_index.clear();
        self.l_value.clear();

        self.u_pivot_lookup.resize(m, 0);
        self.l_nonempty.clear();
        self.lr_nonempty.clear();
        self.u_col_nontrivial.clear();
        self.u_col_stale = 0;
        self.ur_nontrivial.clear();
        self.u_index.clear();
        self.u_value.clear();

        self.pf_pivot_index.clear();
        self.pf_start.clear();
        self.pf_start.push(0);
        self.pf_index.clear();
        self.pf_value.clear();
        self.eta_reach.clear();
        self.ws.singular_replacements.clear();

        self.col_to_row.resize(m, 0);
        self.row_to_col.resize(m, 0);
        self.has_col_perm = false;
        self.u_pivot_count = 0;

        if m == 0 {
            self.l_pivot_index.clear();
            self.u_pivot_index.clear();
            self.u_pivot_value.clear();
            self.u_pivot_inv.clear();
            self.u_meta.clear();
            self.l_start.clear();
            self.l_start.push(0);
            self.lr_start.clear();
            self.lr_start.push(0);
            self.lr_index.clear();
            self.lr_value.clear();
            self.u_start.clear();
            self.u_lastp.clear();
            self.ur_start.clear();
            self.ur_lastp.clear();
            self.ur_cap.clear();
            self.ur_index.clear();
            self.ur_value.clear();
            return Ok(0);
        }

        // Pre-size per-step metadata arrays once; subsequent rebuilds overwrite
        // [0..m] directly without clear + m capacity-checked pushes.
        self.l_pivot_index.resize(m, 0);
        self.l_start.resize(m + 1, 0);
        self.l_start[0] = 0;
        self.u_pivot_index.resize(m, 0);
        self.u_pivot_value.resize(m, 0.0);
        self.u_pivot_inv.resize(m, 0.0);
        self.u_start.resize(m, 0);
        self.u_lastp.resize(m, 0);

        // The initial all-slack basis is the identity. Match the singleton
        // queue's reverse pivot order without allocating columns and row lists.
        if base_index
            .iter()
            .copied()
            .eq(matrix.num_col..matrix.num_col + m)
        {
            for (step, row) in (0..m as u32).rev().enumerate() {
                self.l_pivot_index[step] = row;
                self.u_pivot_index[step] = row as i32;
                self.l_pivot_lookup[row as usize] = step as u32;
                self.u_pivot_lookup[row as usize] = step as u32;
                self.col_to_row[row as usize] = row;
                self.row_to_col[row as usize] = row;
            }
            self.u_pivot_count = m;
            self.l_start[..=m].fill(0);
            self.lr_start.resize(m + 1, 0);
            self.lr_start[..=m].fill(0);
            self.lr_index.clear();
            self.lr_value.clear();
            self.u_start[..m].fill(0);
            self.u_lastp[..m].fill(0);
            self.u_pivot_value[..m].fill(1.0);
            self.u_pivot_inv[..m].fill(1.0);
            self.build_ur();
            return Ok(0);
        }

        // Take the workspace out temporarily so `self.record_pivot` can borrow `&mut self`
        // while keeping all workspace allocations persistent across rebuilds.
        let mut ws = std::mem::take(&mut self.ws);
        let result = self.build_core(
            matrix,
            base_index,
            nonbase_index,
            inverse_nonbase,
            &mut clock,
            &mut ws,
        );
        self.ws = ws;
        let singular_count = result?;
        self.u_pivot_count = m;
        self.build_lr();
        self.build_ur();
        Ok(singular_count)
    }

    fn build_core(
        &mut self,
        matrix: &SparseMatrix,
        base_index: &mut [usize],
        nonbase_index: &mut [usize],
        inverse_nonbase: &mut [i32],
        clock: &mut DeadlineClock,
        ws: &mut BuildWorkspace,
    ) -> Result<usize, String> {
        let m = self.num_row;
        let col_rows = &mut ws.col_rows;
        let col_vals = &mut ws.col_vals;
        let row_cols = &mut ws.row_cols;
        let u_col_rows = &mut ws.u_col_rows;
        let u_col_vals = &mut ws.u_col_vals;
        let col_deg = &mut ws.col_deg;
        let row_deg = &mut ws.row_deg;
        let col_buckets = &mut ws.col_buckets;
        let row_buckets = &mut ws.row_buckets;
        let row_pivoted = &mut ws.row_pivoted;
        let col_pivoted = &mut ws.col_pivoted;
        let work_pos = &mut ws.work_pos;
        let sing_queue = &mut ws.sing_queue;
        let piv_row = &mut ws.piv_row;

        col_deg.resize(m, 0);
        row_deg.resize(m, 0);
        row_pivoted.resize(m, 0);
        col_pivoted.resize(m, 0);
        row_pivoted[..m].fill(0);
        col_pivoted[..m].fill(0);
        sing_queue.clear();
        piv_row.clear();

        // Count on the original CSC. Only the Schur core needs growable columns.
        row_deg.fill(0);
        let num_col = matrix.num_col;
        let a_start = matrix.a_start.as_slice();
        let a_index = matrix.a_index.as_slice();
        let a_value = matrix.a_value.as_slice();
        for (c, &var) in base_index.iter().enumerate() {
            clock.check()?;
            if var < num_col {
                let s = a_start[var];
                let e = a_start[var + 1];
                let mut degree = 0u32;
                for (&row, &val) in a_index[s..e].iter().zip(&a_value[s..e]) {
                    if val != 0.0 {
                        row_deg[row as usize] += 1;
                        degree += 1;
                    }
                }
                col_deg[c] = degree;
                if degree == 1 {
                    sing_queue.push(c as u32);
                }
            } else {
                let row = var - num_col;
                if row >= m {
                    return Err(format!("Logical variable row {} out of range {}", row, m));
                }
                row_deg[row] += 1;
                col_deg[c] = 1;
                sing_queue.push(c as u32);
            }
        }

        if !sing_queue.is_empty() || row_deg.contains(&1) {
            ws.counts.resize(m + 1, 0);
            ws.counts[0] = 0;
            for r in 0..m {
                ws.counts[r + 1] = ws.counts[r] + row_deg[r] as usize;
            }
            let total_nnz = ws.counts[m];
            ws.pos.resize(m, 0);
            ws.pos.copy_from_slice(&ws.counts[..m]);
            if ws.row_incidence.len() < total_nnz {
                ws.row_incidence.resize(total_nnz, 0);
            }
            let ws_pos = ws.pos.as_mut_slice();
            let ws_inc = ws.row_incidence.as_mut_slice();
            for (c, &var) in base_index.iter().enumerate() {
                clock.check()?;
                let c_u32 = c as u32;
                if var < num_col {
                    let s = a_start[var];
                    let e = a_start[var + 1];
                    for (&row, &val) in a_index[s..e].iter().zip(&a_value[s..e]) {
                        if val != 0.0 {
                            let cursor = &mut ws_pos[row as usize];
                            ws_inc[*cursor] = c_u32;
                            *cursor += 1;
                        }
                    }
                } else {
                    let cursor = &mut ws_pos[var - num_col];
                    ws_inc[*cursor] = c_u32;
                    *cursor += 1;
                }
            }
        }

        let mut step = 0usize;
        let mut singular_count = 0usize;

        // Phase A: Deferred-compaction column-singleton peeling (zero fill, no L entries).
        while let Some(c_u32) = sing_queue.pop() {
            clock.check()?;
            let c_k = c_u32 as usize;
            if col_pivoted[c_k] != 0 || col_deg[c_k] != 1 {
                continue;
            }
            let var = base_index[c_k];
            let u_start = self.u_index.len();
            let (r_k, pivot_val) = if var < num_col {
                let s = a_start[var];
                let e = a_start[var + 1];
                let mut candidate = None;
                for (&row, &value) in a_index[s..e].iter().zip(&a_value[s..e]) {
                    if value == 0.0 {
                        continue;
                    }
                    if row_pivoted[row as usize] == 0 {
                        candidate = Some((row, value));
                    } else {
                        self.u_index.push(row);
                        self.u_value.push(value);
                    }
                }
                let Some((r_k, pivot_val)) =
                    candidate.filter(|(_, v)| v.abs() >= self.abs_pivot_tol)
                else {
                    self.u_index.truncate(u_start);
                    self.u_value.truncate(u_start);
                    continue;
                };
                (r_k, pivot_val)
            } else {
                let r = var - num_col;
                if row_pivoted[r] != 0 {
                    continue;
                }
                (r as u32, 1.0)
            };
            let r_k_usize = r_k as usize;
            self.record_pivot(step, r_k_usize, c_k, pivot_val);
            self.u_start[step] = u_start;
            self.u_lastp[step] = self.u_index.len();
            self.l_start[step + 1] = self.l_index.len();

            col_pivoted[c_k] = 1;
            row_pivoted[r_k_usize] = 1;
            col_deg[c_k] = 0;
            row_deg[r_k_usize] = 0;
            step += 1;

            let incident = ws.counts[r_k_usize]..ws.counts[r_k_usize + 1];
            for &cc_u32 in &ws.row_incidence[incident] {
                let cc = cc_u32 as usize;
                if col_pivoted[cc] == 0 {
                    let nd = col_deg[cc] - 1;
                    col_deg[cc] = nd;
                    if nd == 1 {
                        sing_queue.push(cc_u32);
                    }
                }
            }
        }

        // Phase B: Row-singleton peeling.
        let col_max = &mut ws.col_max;
        if step < m {
            col_max.resize(m, -1.0);
            for (r, &degree) in row_deg.iter().enumerate() {
                if degree == 1 {
                    sing_queue.push(r as u32);
                }
            }
            if !sing_queue.is_empty() {
                for c in 0..m {
                    if col_pivoted[c] == 0 {
                        col_max[c] = -1.0;
                    }
                }
            }
            while let Some(r_u32) = sing_queue.pop() {
                clock.check()?;
                let r = r_u32 as usize;
                if row_deg[r] != 1 {
                    continue;
                }
                let incident = ws.counts[r]..ws.counts[r + 1];
                let &c_u32 = ws.row_incidence[incident]
                    .iter()
                    .find(|&&c| col_pivoted[c as usize] == 0)
                    .expect("singleton row has an active column");
                let c = c_u32 as usize;
                let column = BasisColumn::new(matrix, base_index[c]);
                let pivot = column.value_at(r_u32);
                if pivot.abs() < self.abs_pivot_tol {
                    continue;
                }
                if col_max[c] < 0.0 {
                    col_max[c] = column
                        .entries()
                        .filter(|&(i, _)| row_pivoted[i as usize] == 0)
                        .fold(0.0_f64, |largest, (_, v)| largest.max(v.abs()));
                }
                if pivot.abs() < self.relative_pivot_tol * col_max[c] {
                    continue;
                }

                let inv = self.record_pivot(step, r, c, pivot);
                self.u_start[step] = self.u_index.len();
                for (i_u32, value) in column.entries() {
                    let i = i_u32 as usize;
                    if row_pivoted[i] != 0 {
                        self.u_index.push(i_u32);
                        self.u_value.push(value);
                    } else if i != r {
                        let multiplier = value * inv;
                        if multiplier != 0.0 {
                            self.l_index.push(i_u32);
                            self.l_value.push(multiplier);
                        }
                        row_deg[i] -= 1;
                        if row_deg[i] == 1 {
                            sing_queue.push(i_u32);
                        }
                    }
                }
                self.u_lastp[step] = self.u_index.len();
                self.l_start[step + 1] = self.l_index.len();
                col_pivoted[c] = 1;
                row_pivoted[r] = 1;
                col_deg[c] = 0;
                row_deg[r] = 0;
                step += 1;
            }

            if step < m {
                // Phase C: Markowitz 2-core elimination with intrusive degree buckets.
                let rem = m - step;
                col_buckets.reset(m, rem);
                row_buckets.reset(m, rem);
                work_pos.resize(m, NONE_U32);

                col_rows.resize_with(m, Vec::new);
                col_vals.resize_with(m, Vec::new);
                u_col_rows.resize_with(m, Vec::new);
                u_col_vals.resize_with(m, Vec::new);
                row_cols.resize_with(m, Vec::new);
                for (r, cols) in row_cols.iter_mut().enumerate() {
                    if row_pivoted[r] == 0 {
                        cols.clear();
                        let degree = row_deg[r] as usize;
                        cols.reserve(degree);
                        row_buckets.insert(r as u32, degree);
                    }
                }
                let mut normal_reciprocals = true;
                for (c, &var) in base_index.iter().enumerate() {
                    clock.check()?;
                    if col_pivoted[c] != 0 {
                        continue;
                    }
                    col_rows[c].clear();
                    col_vals[c].clear();
                    u_col_rows[c].clear();
                    u_col_vals[c].clear();
                    let degree = col_deg[c] as usize;
                    col_rows[c].reserve(degree);
                    col_vals[c].reserve(degree);
                    let mut largest = 0.0_f64;
                    for (r, v) in BasisColumn::new(matrix, var).entries() {
                        if row_pivoted[r as usize] != 0 {
                            u_col_rows[c].push(r);
                            u_col_vals[c].push(v);
                        } else {
                            largest = largest.max(v.abs());
                            col_rows[c].push(r);
                            col_vals[c].push(v);
                            row_cols[r as usize].push(c as u32);
                        }
                    }
                    normal_reciprocals &= largest <= 1.0 / f64::MIN_POSITIVE;
                    col_max[c] = largest;
                    debug_assert_eq!(col_rows[c].len(), degree);
                    if largest >= self.abs_pivot_tol {
                        col_buckets.insert(c as u32, degree);
                    }
                }

                let mut dense = DensePivot::default();
                let mut eligible_rows = None;
                let mut singular_tail = None;
                let mut active_nnz: usize = (0..m)
                    .filter(|&c| col_pivoted[c] == 0)
                    .map(|c| col_deg[c] as usize)
                    .sum();
                while step < m {
                    clock.check()?;
                    let remaining = m - step;
                    if singular_tail.is_none()
                        && (16..=1024).contains(&remaining)
                        && active_nnz * 10 >= remaining * remaining * 3
                    {
                        let dense_sing = factor_dense_schur(
                            self,
                            matrix,
                            base_index,
                            nonbase_index,
                            inverse_nonbase,
                            step,
                            remaining,
                            col_rows,
                            col_vals,
                            u_col_rows,
                            u_col_vals,
                            row_pivoted,
                            col_pivoted,
                            work_pos,
                            &mut ws.dense_mat,
                            &mut ws.dense_rows,
                            &mut ws.dense_cols,
                            &mut ws.singular_replacements,
                            clock,
                        )?;
                        singular_count += dense_sing;
                        break;
                    }
                    let pivot = if singular_tail.is_some() {
                        PivotSearch::Singular
                    } else {
                        select_pivot(
                            remaining > 2000 && normal_reciprocals,
                            self.abs_pivot_tol,
                            self.relative_pivot_tol,
                            col_rows,
                            col_vals,
                            col_max,
                            row_cols,
                            col_deg,
                            row_deg,
                            col_buckets,
                            row_buckets,
                            eligible_rows.as_ref(),
                            clock,
                        )
                    };

                    let (r_k, c_k, pivot_val, is_singular) = match pivot {
                        PivotSearch::Found(r, c, v) => (r, c, v, false),
                        PivotSearch::TimedOut => return Err("Factorization time limit".into()),
                        PivotSearch::IndexRows => {
                            eligible_rows = Some(EligibleRows::new(
                                row_buckets,
                                row_deg,
                                col_rows,
                                col_vals,
                                col_max,
                                col_pivoted,
                                self.abs_pivot_tol,
                                self.relative_pivot_tol,
                                clock,
                            )?);
                            continue;
                        }
                        PivotSearch::Singular => {
                            let (first_row, first_col) = singular_tail.unwrap_or((0, 0));
                            let r_k = (first_row..m).find(|&r| row_pivoted[r] == 0);
                            let c_k = (first_col..m).find(|&c| col_pivoted[c] == 0);
                            let (r_k, c_k) = match (r_k, c_k) {
                                (Some(r), Some(c)) => (r, c),
                                _ => {
                                    return Err("Internal error: no unpivoted row/col".to_string());
                                }
                            };
                            singular_tail = Some((r_k + 1, c_k + 1));
                            let slack_var = matrix.num_col + r_k;
                            let old_var = base_index[c_k];
                            base_index[c_k] = slack_var;
                            if slack_var < inverse_nonbase.len() && inverse_nonbase[slack_var] >= 0
                            {
                                let nb_pos = inverse_nonbase[slack_var] as usize;
                                if nb_pos < nonbase_index.len() {
                                    ws.singular_replacements
                                        .push((nb_pos, nonbase_index[nb_pos]));
                                    nonbase_index[nb_pos] = old_var;
                                }
                                inverse_nonbase[slack_var] = -1;
                                if old_var < inverse_nonbase.len() {
                                    inverse_nonbase[old_var] = nb_pos as i32;
                                }
                            }
                            u_col_rows[c_k].clear();
                            u_col_vals[c_k].clear();
                            singular_count += 1;
                            (r_k, c_k, 1.0, true)
                        }
                    };

                    let r_k_u32 = r_k as u32;
                    let c_k_u32 = c_k as u32;
                    let inv_piv = self.record_pivot(step, r_k, c_k, pivot_val);

                    self.u_start[step] = self.u_index.len();
                    self.u_index.extend_from_slice(&u_col_rows[c_k]);
                    self.u_value.extend_from_slice(&u_col_vals[c_k]);
                    self.u_lastp[step] = self.u_index.len();
                    u_col_rows[c_k].clear();
                    u_col_vals[c_k].clear();

                    let c_deg = col_deg[c_k] as usize;
                    if col_max[c_k] >= self.abs_pivot_tol {
                        col_buckets.remove(c_k_u32, c_deg);
                    }
                    if let Some(index) = &mut eligible_rows {
                        index.column::<false>(
                            &col_rows[c_k],
                            &col_vals[c_k],
                            col_max[c_k],
                            row_deg,
                        );
                    }
                    col_deg[c_k] = 0;
                    col_pivoted[c_k] = 1;

                    let l_col_start = self.l_index.len();
                    for (&i_u32, &val) in col_rows[c_k].iter().zip(&col_vals[c_k]) {
                        clock.check()?;
                        let i = i_u32 as usize;
                        if let Some(pos) = find_u32(&row_cols[i], c_k_u32) {
                            row_cols[i].swap_remove(pos);
                            if i != r_k {
                                update_row_degree(
                                    i_u32,
                                    -1,
                                    row_deg,
                                    row_buckets,
                                    &mut eligible_rows,
                                );
                            }
                        }
                        if !is_singular && i != r_k {
                            let l_val = val * inv_piv;
                            if l_val != 0.0 {
                                self.l_index.push(i_u32);
                                self.l_value.push(l_val);
                            }
                        }
                    }
                    let l_col_end = self.l_index.len();
                    let wide = l_col_end - l_col_start >= 32
                        && l_col_end - l_col_start + 1 == c_deg
                        && row_deg[r_k] >= 8;
                    if wide {
                        dense.pack(&col_rows[c_k], &col_vals[c_k], r_k_u32, inv_piv);
                        if c_deg == remaining {
                            dense.index_rows(m);
                        }
                    }
                    col_rows[c_k].clear();
                    col_vals[c_k].clear();
                    self.l_start[step + 1] = l_col_end;

                    let r_deg = row_deg[r_k] as usize;
                    row_buckets.remove(r_k_u32, r_deg);
                    if let Some(index) = &mut eligible_rows {
                        index.move_row(r_k_u32, r_deg, 0);
                    }
                    row_deg[r_k] = 0;
                    row_pivoted[r_k] = 1;

                    piv_row.clear();
                    std::mem::swap(&mut row_cols[r_k], piv_row);
                    let has_l = l_col_end > l_col_start;

                    for &c_u32 in piv_row.iter() {
                        clock.check()?;
                        let c = c_u32 as usize;
                        if col_pivoted[c] != 0 {
                            continue;
                        }
                        let old_c_deg = col_deg[c] as usize;
                        if col_max[c] >= self.abs_pivot_tol {
                            col_buckets.remove(c_u32, old_c_deg);
                        }
                        if let Some(index) = &mut eligible_rows {
                            index.column::<false>(&col_rows[c], &col_vals[c], col_max[c], row_deg);
                        }

                        let mut u_val = 0.0;
                        if let Some(pos) = find_u32(&col_rows[c], r_k_u32) {
                            u_val = col_vals[c][pos];
                            col_rows[c].swap_remove(pos);
                            col_vals[c].swap_remove(pos);
                        }

                        if u_val != 0.0 {
                            u_col_rows[c].push(r_k_u32);
                            u_col_vals[c].push(u_val);

                            if has_l {
                                let cr = &mut col_rows[c];
                                let cv = &mut col_vals[c];
                                let dense_max = if wide {
                                    dense.update(cr, cv, u_val, remaining)
                                } else {
                                    None
                                };
                                if let Some(max_abs) = dense_max {
                                    col_max[c] = max_abs;
                                } else {
                                    for (idx, &r) in cr.iter().enumerate() {
                                        work_pos[r as usize] = idx as u32;
                                    }
                                    for l_k in l_col_start..l_col_end {
                                        let i_u32 = self.l_index[l_k];
                                        let i = i_u32 as usize;
                                        let delta = -self.l_value[l_k] * u_val;
                                        let pos = work_pos[i];
                                        if pos != NONE_U32 {
                                            cv[pos as usize] += delta;
                                        } else if delta != 0.0 {
                                            work_pos[i] = cr.len() as u32;
                                            cr.push(i_u32);
                                            cv.push(delta);
                                            row_cols[i].push(c_u32);
                                            update_row_degree(
                                                i_u32,
                                                1,
                                                row_deg,
                                                row_buckets,
                                                &mut eligible_rows,
                                            );
                                        }
                                    }
                                    for &r in cr.iter() {
                                        work_pos[r as usize] = NONE_U32;
                                    }
                                    col_max[c] = column_max(cv);
                                }

                                if cv.contains(&0.0) {
                                    let mut idx = 0usize;
                                    while idx < cr.len() {
                                        clock.check()?;
                                        let r_u32 = cr[idx];
                                        let r = r_u32 as usize;
                                        if cv[idx] == 0.0 {
                                            cr.swap_remove(idx);
                                            cv.swap_remove(idx);
                                            if let Some(rpos) = find_u32(&row_cols[r], c_u32) {
                                                row_cols[r].swap_remove(rpos);
                                                update_row_degree(
                                                    r_u32,
                                                    -1,
                                                    row_deg,
                                                    row_buckets,
                                                    &mut eligible_rows,
                                                );
                                            }
                                        } else {
                                            idx += 1;
                                        }
                                    }
                                }
                            } else if u_val.abs() == col_max[c] {
                                col_max[c] = column_max(&col_vals[c]);
                            }
                        }

                        normal_reciprocals &= col_max[c] <= 1.0 / f64::MIN_POSITIVE;
                        let new_c_deg = col_rows[c].len();
                        active_nnz = active_nnz + new_c_deg - old_c_deg;
                        col_deg[c] = new_c_deg as u32;
                        if col_max[c] >= self.abs_pivot_tol {
                            col_buckets.insert(c_u32, new_c_deg);
                        }
                        if let Some(index) = &mut eligible_rows {
                            index.column::<true>(&col_rows[c], &col_vals[c], col_max[c], row_deg);
                        }
                    }

                    active_nnz = active_nnz.saturating_sub(c_deg);
                    step += 1;
                }
            }
        }
        Ok(singular_count)
    }

    fn build_lr(&mut self) {
        let m = self.num_row;
        self.l_nonempty.clear();
        self.lr_nonempty.clear();
        if self.l_index.is_empty() {
            self.lr_start.resize(m + 1, 0);
            self.lr_start[..=m].fill(0);
            self.lr_index.clear();
            self.lr_value.clear();
            return;
        }
        assert!(self.l_index.len() <= u32::MAX as usize);
        for k in 0..m {
            let s = self.l_start[k];
            let e = self.l_start[k + 1];
            if s < e {
                self.l_nonempty.push(TriangularSpan {
                    pivot: self.l_pivot_index[k],
                    start: s as u32,
                    end: e as u32,
                });
            }
        }

        self.ws.counts.resize(m, 0);
        self.ws.counts[..m].fill(0);
        let l_lookup = self.l_pivot_lookup.as_slice();
        let counts = self.ws.counts.as_mut_slice();
        // SAFETY: All `l_index` entries and `l_lookup` values are `< m`.
        unsafe {
            for &row_i in &self.l_index {
                let s = *l_lookup.get_unchecked(row_i as usize) as usize;
                *counts.get_unchecked_mut(s) += 1;
            }
        }
        self.lr_start.resize(m + 1, 0);
        self.lr_start[0] = 0;
        for k in 0..m {
            let c = self.ws.counts[k];
            let s = self.lr_start[k];
            let e = s + c;
            self.lr_start[k + 1] = e;
            if c > 0 {
                self.lr_nonempty.push(TriangularSpan {
                    pivot: self.l_pivot_index[k],
                    start: s as u32,
                    end: e as u32,
                });
            }
        }
        let nnz = self.lr_start[m];
        if self.lr_index.len() < nnz {
            self.lr_index.resize(nnz, 0);
            self.lr_value.resize(nnz, 0.0);
        } else {
            self.lr_index.truncate(nnz);
            self.lr_value.truncate(nnz);
        }
        self.ws.pos.resize(m, 0);
        self.ws.pos[..m].copy_from_slice(&self.lr_start[..m]);

        let l_index = self.l_index.as_slice();
        let l_value = self.l_value.as_slice();
        let lr_index = self.lr_index.as_mut_slice();
        let lr_value = self.lr_value.as_mut_slice();
        let pos = self.ws.pos.as_mut_slice();
        // SAFETY: `pos` sums to `nnz == lr_index.len() == lr_value.len()`, all indices `< m`.
        unsafe {
            for &span in &self.l_nonempty {
                let p = span.pivot;
                let s = span.start as usize;
                let e = span.end as usize;
                for t in s..e {
                    let i = *l_index.get_unchecked(t) as usize;
                    let step_i = *l_lookup.get_unchecked(i) as usize;
                    let dst = *pos.get_unchecked(step_i);
                    *lr_index.get_unchecked_mut(dst) = p;
                    *lr_value.get_unchecked_mut(dst) = *l_value.get_unchecked(t);
                    *pos.get_unchecked_mut(step_i) = dst + 1;
                }
            }
        }
    }

    fn build_ur(&mut self) {
        let m = self.num_row;
        self.u_col_nontrivial.clear();
        self.u_col_stale = 0;
        self.ur_nontrivial.clear();
        for k in 0..m {
            if self.u_start[k] < self.u_lastp[k] || self.u_pivot_value[k] != 1.0 {
                self.u_col_nontrivial.push(k as u32);
            }
        }
        self.ws.counts.resize(m, 0);
        self.ws.counts[..m].fill(0);
        let u_lookup = self.u_pivot_lookup.as_slice();
        let u_start = self.u_start.as_slice();
        let u_lastp = self.u_lastp.as_slice();
        let u_index = self.u_index.as_slice();
        let counts = self.ws.counts.as_mut_slice();
        // SAFETY: All `u_index` entries and `u_lookup` values are `< m`.
        unsafe {
            for &step in &self.u_col_nontrivial {
                let k = step as usize;
                let s = *u_start.get_unchecked(k);
                let e = *u_lastp.get_unchecked(k);
                for t in s..e {
                    let row_i = *u_index.get_unchecked(t) as usize;
                    let s_i = *u_lookup.get_unchecked(row_i) as usize;
                    *counts.get_unchecked_mut(s_i) += 1;
                }
            }
        }
        self.ur_start.resize(m, 0);
        self.ur_lastp.resize(m, 0);
        self.ur_cap.resize(m, 0);
        let num_blocks = m.div_ceil(64);
        let num_sblocks = num_blocks.div_ceil(64);
        self.ur_nontrivial.words.resize(num_blocks, 0);
        self.ur_nontrivial.summary.resize(num_sblocks, 0);
        let mut total = 0usize;
        for block in 0..num_blocks {
            let base = block * 64;
            let end = (base + 64).min(m);
            let mut word = 0u64;
            for k in base..end {
                let cnt = self.ws.counts[k];
                if cnt > 0 || self.u_pivot_value[k] != 1.0 {
                    word |= 1u64 << (k - base);
                }
                self.ur_start[k] = total;
                self.ur_lastp[k] = total;
                if cnt != 0 {
                    total += cnt + UR_EXTRA_SLACK;
                }
                self.ur_cap[k] = total;
            }
            self.ur_nontrivial.words[block] = word;
            if word != 0 {
                self.ur_nontrivial.summary[block >> 6] |= 1u64 << (block & 63);
            }
        }
        if self.ur_index.len() < total {
            self.ur_index.resize(total, 0);
            self.ur_value.resize(total, 0.0);
        } else {
            self.ur_index.truncate(total);
            self.ur_value.truncate(total);
        }

        let u_piv = self.u_pivot_index.as_slice();
        let u_value = self.u_value.as_slice();
        let ur_index = self.ur_index.as_mut_slice();
        let ur_value = self.ur_value.as_mut_slice();
        let ur_lastp = self.ur_lastp.as_mut_slice();
        // SAFETY: `ur_lastp[step_i]` starts at `ur_start[step_i]` and advances by `counts[step_i] < ur_cap[step_i] <= total`.
        unsafe {
            for &step in &self.u_col_nontrivial {
                let k = step as usize;
                let j = *u_piv.get_unchecked(k) as u32;
                let s = *u_start.get_unchecked(k);
                let e = *u_lastp.get_unchecked(k);
                for t in s..e {
                    let row_i = *u_index.get_unchecked(t) as usize;
                    let step_i = *u_lookup.get_unchecked(row_i) as usize;
                    let dst = *ur_lastp.get_unchecked(step_i);
                    *ur_index.get_unchecked_mut(dst) = j;
                    *ur_value.get_unchecked_mut(dst) = *u_value.get_unchecked(t);
                    *ur_lastp.get_unchecked_mut(step_i) = dst + 1;
                }
            }
        }
        assert!(self.u_index.len() <= u32::MAX as usize && total <= u32::MAX as usize);
        self.u_meta.resize(m, UPivMeta::default());
        for k in 0..m {
            self.u_meta[k] = UPivMeta {
                pivot: self.u_pivot_index[k],
                u_start: self.u_start[k] as u32,
                u_end: self.u_lastp[k] as u32,
                ur_start: self.ur_start[k] as u32,
                ur_end: self.ur_lastp[k] as u32,
                inv: self.u_pivot_inv[k],
            };
        }
    }

    #[inline]
    pub(crate) fn has_col_perm(&self) -> bool {
        self.has_col_perm
    }

    #[inline]
    pub(crate) fn col_to_row(&self) -> &[u32] {
        &self.col_to_row
    }

    /// Solve `B x = rhs` in-place for DSE weight update. When the U-solve uses
    /// `SolveMode::Dense`, skips the full `O(m)` inverse column permutation and
    /// index rebuild; returns `true` when callers must index via `col_to_row[r]`
    /// and clear `rhs.array[..num_row]` directly.
    pub fn ftran_dse(&mut self, rhs: &mut SparseVec, history_density: f64) -> bool {
        self.ftran_core(rhs, None, history_density, true)
    }

    /// Solve `B x = rhs` in-place.
    pub fn ftran(&mut self, rhs: &mut SparseVec, history_density: f64) {
        self.ftran_core(rhs, None, history_density, false);
    }

    /// Solve `B x = rhs` in-place, also saving `mid = T_{s-1} ... T_0 L^-1 rhs`.
    pub fn ftran_save_mid(
        &mut self,
        rhs: &mut SparseVec,
        mid: &mut SparseVec,
        history_density: f64,
    ) {
        self.ftran_core(rhs, Some(mid), history_density, false);
    }

    #[inline(always)]
    fn ftran_l_dispatch(&mut self, rhs: &mut SparseVec, mode: SolveMode) {
        match mode {
            SolveMode::HyperSparse => self.ftran_l_hyper(rhs),
            SolveMode::Sparse => self.ftran_l_sparse(rhs),
            SolveMode::Dense => self.ftran_l_dense(rhs),
        }
    }

    fn ftran_core(
        &mut self,
        rhs: &mut SparseVec,
        save_mid: Option<&mut SparseVec>,
        history_density: f64,
        dse_mode: bool,
    ) -> bool {
        if self.num_row == 0 || rhs.count == 0 {
            if let Some(mid) = save_mid {
                mid.clear();
            }
            return false;
        }
        let mode_l = self.choose_mode_first(rhs.density(), history_density);
        self.ftran_l_dispatch(rhs, mode_l);
        self.ftran_ft(rhs, mode_l != SolveMode::Dense);
        if let Some(mid) = save_mid {
            save_intermediate(rhs, mid, mode_l);
        }
        let mode_u = if mode_l == SolveMode::Dense {
            SolveMode::Dense
        } else {
            self.choose_mode(rhs.density(), history_density)
        };
        match mode_u {
            SolveMode::HyperSparse | SolveMode::Sparse => {
                if mode_u == SolveMode::HyperSparse {
                    self.ftran_u_hyper(rhs);
                } else {
                    self.ftran_u_sparse(rhs);
                }
                if self.has_col_perm {
                    self.apply_perm(rhs, false);
                }
                false
            }
            SolveMode::Dense => {
                self.ftran_u_dense_values(rhs);
                if dse_mode {
                    rhs.count = rhs.array[..self.num_row]
                        .iter()
                        .filter(|&&v| v != 0.0)
                        .count();
                    return true;
                }
                if self.has_col_perm {
                    self.apply_perm_inv_and_reindex(rhs);
                } else {
                    reindex(rhs);
                }
                false
            }
        }
    }

    /// Solve `B^T y = rhs` in-place.
    pub fn btran(&mut self, rhs: &mut SparseVec, history_density: f64) {
        self.btran_core(rhs, None, history_density);
    }

    /// Solve `B^T y = rhs` in-place, also saving `u_out = U^-T Q rhs`.
    pub fn btran_save_u(
        &mut self,
        rhs: &mut SparseVec,
        u_out: &mut SparseVec,
        history_density: f64,
    ) {
        self.btran_core(rhs, Some(u_out), history_density);
    }

    fn btran_core(
        &mut self,
        rhs: &mut SparseVec,
        save_u: Option<&mut SparseVec>,
        history_density: f64,
    ) {
        if self.num_row == 0 || rhs.count == 0 {
            if let Some(u_out) = save_u {
                u_out.clear();
            }
            return;
        }
        if self.has_col_perm {
            self.apply_perm(rhs, true);
        }
        let mode_u = self.choose_mode_first(rhs.density(), history_density);
        match mode_u {
            SolveMode::HyperSparse => self.btran_u_hyper(rhs),
            SolveMode::Sparse => self.btran_u_sparse(rhs),
            SolveMode::Dense => self.btran_u_dense(rhs),
        }
        if let Some(u_out) = save_u {
            save_intermediate(rhs, u_out, mode_u);
        }
        self.btran_ft(rhs, mode_u != SolveMode::Dense);
        let mode_l = if mode_u == SolveMode::Dense {
            SolveMode::Dense
        } else {
            self.choose_mode(rhs.density(), history_density)
        };
        match mode_l {
            SolveMode::HyperSparse => self.btran_l_hyper(rhs),
            SolveMode::Sparse => self.btran_l_sparse(rhs),
            SolveMode::Dense => self.btran_l_dense(rhs),
        }
    }

    /// Fast Forrest-Tomlin update reusing precomputed `aq_mid = T_{s-1}...T_0 L^-1 a_q`
    /// and `btran_u_ep = U^-T e_p` from the current simplex iteration (zero triangular solves!).
    pub fn update_precomputed(
        &mut self,
        aq_mid: &SparseVec,
        btran_u_ep: &SparseVec,
        row_out: usize,
    ) -> Result<(), String> {
        if self.num_row == 0 {
            return Ok(());
        }
        let p_u32 = self.col_to_row[row_out];
        let p = p_u32 as usize;
        let p_logic = self.u_pivot_lookup[p] as usize;
        let u_pp = self.u_pivot_value[p_logic];

        // Since U^T y = e_p gives y_p = 1/u_pp and sum_{k>p} U_{k,j} (-u_pp y_k) = U_{p,j} = UR[p_logic]_j,
        // eta = -u_pp * (y - y_p e_p) is the exact FT row-ETA vector!
        let mut dot = 0.0;
        let scale = -u_pp;
        let eta_start = self.pf_index.len();
        self.pf_index.reserve(btran_u_ep.count);
        self.pf_value.reserve(btran_u_ep.count);
        for &i in &btran_u_ep.index[..btran_u_ep.count] {
            if i != p {
                let eta_i = scale * btran_u_ep.array[i];
                dot += eta_i * aq_mid.array[i];
                if eta_i != 0.0 {
                    self.pf_index.push(i as u32);
                    self.pf_value.push(eta_i);
                }
            }
        }
        let new_pivot = aq_mid.array[p] - dot;

        if !new_pivot.is_finite() || new_pivot.abs() < PIVOT_ABS_TOL {
            self.pf_index.truncate(eta_start);
            self.pf_value.truncate(eta_start);
            return Err(format!("Singular FT pivot: {:e}", new_pivot));
        }

        self.replace_u_column(p_u32, p_logic, new_pivot, aq_mid);
        self.finish_eta(p_u32);
        Ok(())
    }

    /// Forrest-Tomlin update replacing basis column `row_out` with the raw entering column `aq`.
    /// Note: `aq` is modified in-place (transformed to `T_{s-1} ... T_0 L^-1 a_q`).
    pub fn update(&mut self, aq: &mut SparseVec, row_out: usize) -> Result<(), String> {
        if self.num_row == 0 {
            return Ok(());
        }
        let p_u32 = self.col_to_row[row_out];
        let p = p_u32 as usize;
        let p_logic = self.u_pivot_lookup[p] as usize;

        if aq.count > 0 {
            let mode = self.choose_mode(aq.density(), 0.0);
            self.ftran_l_dispatch(aq, mode);
            self.ftran_ft(aq, mode != SolveMode::Dense);
            if mode == SolveMode::Dense {
                reindex(aq);
            } else if !self.pf_pivot_index.is_empty() {
                compact_support(aq);
            }
        }

        // 2. Compute FT row-ETA `r` satisfying `U^T r = UR[p_logic]`.
        let ur_s = self.ur_start[p_logic];
        let ur_e = self.ur_lastp[p_logic];
        let mut eta = std::mem::replace(&mut self.ft_eta, SparseVec::new(0));
        eta.clear();

        let new_pivot = if ur_e > ur_s {
            let mut cnt = 0usize;
            for t in ur_s..ur_e {
                let j = self.ur_index[t] as usize;
                let v = self.ur_value[t];
                if v != 0.0 {
                    eta.array[j] = v;
                    eta.index[cnt] = j;
                    cnt += 1;
                }
            }
            eta.count = cnt;

            if eta.count > 0 {
                match self.choose_mode(eta.density(), 0.0) {
                    SolveMode::HyperSparse => self.btran_u_hyper(&mut eta),
                    SolveMode::Sparse => self.btran_u_sparse(&mut eta),
                    SolveMode::Dense => {
                        self.btran_u_dense(&mut eta);
                        reindex(&mut eta);
                    }
                }
            }

            let mut dot = 0.0;
            for k in 0..eta.count {
                let i = eta.index[k];
                dot += eta.array[i] * aq.array[i];
            }
            aq.array[p] - dot
        } else {
            aq.array[p]
        };

        // 3. Guard against singular / unstable FT pivot before mutating factors.
        if !new_pivot.is_finite() || new_pivot.abs() < PIVOT_ABS_TOL {
            self.ft_eta = eta;
            return Err(format!("Singular FT pivot: {:e}", new_pivot));
        }

        self.replace_u_column(p_u32, p_logic, new_pivot, aq);

        for &row in &eta.index[..eta.count] {
            self.pf_index.push(row as u32);
            self.pf_value.push(eta.array[row]);
        }
        self.finish_eta(p_u32);
        self.ft_eta = eta;
        Ok(())
    }

    fn finish_eta(&mut self, pivot: u32) {
        let first = *self.pf_start.last().unwrap();
        let end = self.pf_index.len();
        if first == end {
            return;
        }
        self.pf_pivot_index.push(pivot);
        self.pf_start.push(end);
        // For short update chains the sequential kernels are cheaper.
        let count = self.pf_pivot_index.len();
        if count < 8 || end >= NONE_U32 as usize {
            return;
        }
        if self.eta_reach.previous_write.is_empty() {
            self.eta_reach.read_head.resize(self.num_row, NONE_U32);
            self.eta_reach.write_head.resize(self.num_row, NONE_U32);
            for (t, &p) in self.pf_pivot_index.iter().enumerate() {
                self.eta_reach
                    .append(p, &self.pf_index[self.pf_start[t]..self.pf_start[t + 1]]);
            }
        } else {
            self.eta_reach.append(pivot, &self.pf_index[first..end]);
        }
    }

    fn replace_u_column(&mut self, p_u32: u32, p_logic: usize, new_pivot: f64, spike: &SparseVec) {
        let p = p_u32 as usize;
        self.remove_u_pivot(p_u32, p_logic);

        // Append new column `p` at `new_logic = u_pivot_count`.
        let new_logic = self.u_pivot_count;
        self.u_pivot_index.push(p as i32);
        self.u_pivot_lookup[p] = new_logic as u32;
        if new_pivot != 1.0 {
            self.ur_nontrivial.insert(new_logic);
        }
        let new_inv = 1.0 / new_pivot;
        self.u_pivot_value.push(new_pivot);
        self.u_pivot_inv.push(new_inv);

        let new_u_start = self.u_index.len();
        self.u_start.push(new_u_start);
        self.u_index.reserve(spike.count);
        self.u_value.reserve(spike.count);
        for &i in &spike.index[..spike.count] {
            if i == p {
                continue;
            }
            let v = spike.array[i];
            if v != 0.0 {
                self.u_index.push(i as u32);
                self.u_value.push(v);
            }
        }
        let new_u_end = self.u_index.len();
        self.u_lastp.push(new_u_end);
        if new_u_end > new_u_start || new_pivot != 1.0 {
            self.u_col_nontrivial.push(new_logic as u32);
        }

        let new_ur_start = self.ur_index.len();
        self.ur_start.push(new_ur_start);
        self.ur_lastp.push(new_ur_start);
        self.ur_cap.push(new_ur_start);
        assert!(new_u_end <= u32::MAX as usize && new_ur_start <= u32::MAX as usize);
        self.u_meta.push(UPivMeta {
            pivot: p as i32,
            u_start: new_u_start as u32,
            u_end: new_u_end as u32,
            ur_start: new_ur_start as u32,
            ur_end: new_ur_start as u32,
            inv: new_inv,
        });

        for t in new_u_start..new_u_end {
            let i = self.u_index[t] as usize;
            let v = self.u_value[t];
            let k_i = self.u_pivot_lookup[i] as usize;
            self.ur_push(k_i, p_u32, v);
        }

        self.u_pivot_count += 1;
    }

    fn remove_u_pivot(&mut self, p_u32: u32, p_logic: usize) {
        // Delete row `p` entries from U columns listed in UR[p_logic].
        let (ur_s, ur_e) = (self.ur_start[p_logic], self.ur_lastp[p_logic]);
        for t in ur_s..ur_e {
            let k_j = self.u_pivot_lookup[self.ur_index[t] as usize] as usize;
            let us = self.u_start[k_j];
            if delete_u_entry(
                us,
                &mut self.u_lastp[k_j],
                &mut self.u_index,
                &mut self.u_value,
                p_u32,
            ) {
                let last = self.u_lastp[k_j];
                self.u_meta[k_j].u_end = last as u32;
                if last == us && self.u_pivot_value[k_j] == 1.0 {
                    self.u_col_stale += 1;
                }
            }
        }

        // Delete column `p` entries from UR rows listed in U[p_logic].
        let (u_s, u_e) = (self.u_start[p_logic], self.u_lastp[p_logic]);
        for t in u_s..u_e {
            let k_i = self.u_pivot_lookup[self.u_index[t] as usize] as usize;
            let rs = self.ur_start[k_i];
            if delete_u_entry(
                rs,
                &mut self.ur_lastp[k_i],
                &mut self.ur_index,
                &mut self.ur_value,
                p_u32,
            ) {
                let last = self.ur_lastp[k_i];
                self.u_meta[k_i].ur_end = last as u32;
                if last == rs && self.u_pivot_value[k_i] == 1.0 {
                    self.ur_nontrivial.remove(k_i);
                }
            }
        }

        if u_s < u_e || self.u_pivot_value[p_logic] != 1.0 {
            self.u_col_stale += 1;
        }
        self.ur_nontrivial.remove(p_logic);
        self.u_pivot_index[p_logic] = -1;
        self.u_lastp[p_logic] = u_s;
        self.ur_lastp[p_logic] = ur_s;
        self.u_meta[p_logic].pivot = -1;
        self.u_meta[p_logic].u_end = u_s as u32;
        self.u_meta[p_logic].ur_end = ur_s as u32;

        // Existing U columns can only lose entries between rebuilds. Compact
        // in batches so stale `-1` pivots stay below 25% of `u_col_nontrivial`.
        if self.u_col_stale >= 16 && self.u_col_stale * 4 >= self.u_col_nontrivial.len() {
            self.u_col_nontrivial.retain(|&step| {
                let k = step as usize;
                self.u_pivot_index[k] >= 0
                    && (self.u_start[k] < self.u_lastp[k] || self.u_pivot_value[k] != 1.0)
            });
            self.u_col_stale = 0;
        }
    }

    #[inline]
    fn ur_push(&mut self, row_logic: usize, col_idx: u32, val: f64) {
        let end = self.ur_lastp[row_logic];
        if end == self.ur_start[row_logic] {
            self.ur_nontrivial.insert(row_logic);
        }
        if end < self.ur_cap[row_logic] {
            self.ur_index[end] = col_idx;
            self.ur_value[end] = val;
            self.ur_lastp[row_logic] = end + 1;
            self.u_meta[row_logic].ur_end = (end + 1) as u32;
            return;
        }
        // Relocate row to the end of `ur_index`/`ur_value` with 2x growth.
        let old_start = self.ur_start[row_logic];
        let old_len = end - old_start;
        let new_cap_len = (old_len * 2).max(UR_EXTRA_SLACK) + 1;
        let new_start = self.ur_index.len();
        assert!(new_start + new_cap_len <= u32::MAX as usize);
        self.ur_index.resize(new_start + new_cap_len, 0);
        self.ur_value.resize(new_start + new_cap_len, 0.0);
        self.ur_index.copy_within(old_start..end, new_start);
        self.ur_value.copy_within(old_start..end, new_start);
        self.ur_index[new_start + old_len] = col_idx;
        self.ur_value[new_start + old_len] = val;
        self.ur_start[row_logic] = new_start;
        self.ur_lastp[row_logic] = new_start + old_len + 1;
        self.ur_cap[row_logic] = new_start + new_cap_len;
        self.u_meta[row_logic].ur_start = new_start as u32;
        self.u_meta[row_logic].ur_end = (new_start + old_len + 1) as u32;
    }

    #[inline]
    fn hyper_reach_limit(&self) -> usize {
        ((self.hyper_current_density * self.num_row as f64) as usize).max(8)
    }

    /// First-stage triangular solve (`ftran_l` / `btran_u`) matches HiGHS
    /// (`kHyperFtranL = kHyperBtranU = 0.15` vs `kHyperFtranU = kHyperBtranL = 0.10`),
    /// while still respecting `hyper_history_density == 0.0` when hyper-sparse is disabled.
    #[inline]
    fn choose_mode_first(&self, cur_density: f64, history_density: f64) -> SolveMode {
        let boosted_history = (self.hyper_history_density * 1.5).min(0.99);
        self.choose_mode_with_history(cur_density, history_density, boosted_history)
    }

    #[inline]
    fn choose_mode(&self, cur_density: f64, history_density: f64) -> SolveMode {
        self.choose_mode_with_history(cur_density, history_density, self.hyper_history_density)
    }

    #[inline]
    fn choose_mode_with_history(
        &self,
        cur_density: f64,
        history_density: f64,
        hyper_hist: f64,
    ) -> SolveMode {
        // Full primal/dual recomputations explicitly request dense arithmetic with 1.0.
        // A rolling history below that need not force a sparse large RHS into a dense scan.
        let dense_history = if self.num_row >= 10_000 {
            1.0
        } else {
            self.dense_vector_density
        };
        // A single sparse outlier can still use reach when the rolling
        // history is near the cutoff. The symbolic budget bounds a bad guess.
        let history_limit = if cur_density < self.hyper_current_density * 0.25 {
            hyper_hist * 1.25
        } else {
            hyper_hist
        };
        if cur_density < self.hyper_current_density
            && history_density < history_limit
            && history_density < 1.0
        {
            SolveMode::HyperSparse
        } else if cur_density < self.dense_vector_density && history_density < dense_history {
            SolveMode::Sparse
        } else {
            SolveMode::Dense
        }
    }

    // -------------------------------------------------------------------------
    // Column permutation helpers
    // -------------------------------------------------------------------------

    /// Apply `Q * rhs` (`forward = true`) or `Q^T * rhs` (`forward = false`).
    fn apply_perm(&mut self, rhs: &mut SparseVec, forward: bool) {
        let m = self.num_row;
        let perm = if forward {
            self.col_to_row.as_slice()
        } else {
            self.row_to_col.as_slice()
        };
        assert!(rhs.array.len() >= m && rhs.index.len() >= m);
        assert!(perm.len() >= m && self.perm_idx.len() >= m && self.perm_val.len() >= m);
        let arr = rhs.array.as_mut_slice();
        let idx = rhs.index.as_mut_slice();
        let perm_idx = self.perm_idx.as_mut_slice();
        let perm_val = self.perm_val.as_mut_slice();
        // SAFETY: All slices have length >= m, `perm` is a permutation of `0..m`, and `idx[0..cnt] < m`.
        unsafe {
            if rhs.count * 4 < m {
                let cnt = rhs.count;
                for k in 0..cnt {
                    let src = *idx.get_unchecked(k);
                    debug_assert!(src < m);
                    *perm_idx.get_unchecked_mut(k) = *perm.get_unchecked(src);
                    *perm_val.get_unchecked_mut(k) = *arr.get_unchecked(src);
                    *arr.get_unchecked_mut(src) = 0.0;
                }
                for k in 0..cnt {
                    let dst = *perm_idx.get_unchecked(k) as usize;
                    debug_assert!(dst < m);
                    *arr.get_unchecked_mut(dst) = *perm_val.get_unchecked(k);
                    *idx.get_unchecked_mut(k) = dst;
                }
            } else {
                perm_val[..m].copy_from_slice(&arr[..m]);
                for src in 0..m {
                    let dst = *perm.get_unchecked(src) as usize;
                    debug_assert!(dst < m);
                    *arr.get_unchecked_mut(dst) = *perm_val.get_unchecked(src);
                }
                for k in 0..rhs.count {
                    let src = *idx.get_unchecked(k);
                    debug_assert!(src < m);
                    *idx.get_unchecked_mut(k) = *perm.get_unchecked(src) as usize;
                }
            }
        }
    }

    /// Apply `x = Q^T * rhs` (`x[j] = rhs[col_to_row[j]]`) and rebuild `rhs.index`
    /// in a single sequential pass, avoiding a separate `reindex` + index-remap pass
    /// after `ftran_u_dense_values`.
    fn apply_perm_inv_and_reindex(&mut self, rhs: &mut SparseVec) {
        let m = self.num_row;
        assert!(rhs.array.len() >= m && rhs.index.len() >= m);
        assert!(self.col_to_row.len() >= m && self.perm_val.len() >= m);
        let arr = rhs.array.as_mut_slice();
        let idx = rhs.index.as_mut_slice();
        let col_to_row = self.col_to_row.as_slice();
        let perm_val = self.perm_val.as_mut_slice();
        perm_val[..m].copy_from_slice(&arr[..m]);
        let mut cnt = 0usize;
        // SAFETY: All slices have length >= m and `col_to_row` is a permutation of `0..m`.
        unsafe {
            for j in 0..m {
                let r = *col_to_row.get_unchecked(j) as usize;
                debug_assert!(r < m);
                let v = *perm_val.get_unchecked(r);
                *arr.get_unchecked_mut(j) = v;
                *idx.get_unchecked_mut(cnt) = j;
                cnt += usize::from(v != 0.0);
            }
        }
        rhs.count = cnt;
    }

    // -------------------------------------------------------------------------
    // FTRAN L: solve L y = rhs
    // -------------------------------------------------------------------------

    fn ftran_l_hyper(&mut self, rhs: &mut SparseVec) {
        let file = TriangularFile {
            lookup: &self.l_pivot_lookup,
            start: &self.l_start,
            end: &self.l_start[1..],
            index: &self.l_index,
            value: &self.l_value,
        };
        let limit = self.hyper_reach_limit();
        if !self.reach.solve::<true>(file, None, rhs, limit) {
            self.ftran_l_dense(rhs);
            reindex(rhs);
        }
    }

    fn ftran_l_sparse(&self, rhs: &mut SparseVec) {
        sparse_tri_unit(
            rhs,
            self.l_nonempty.iter().copied(),
            &self.l_index,
            &self.l_value,
        );
    }

    fn ftran_l_dense(&self, rhs: &mut SparseVec) {
        if self.l_nonempty.is_empty() {
            return;
        }
        assert!(rhs.array.len() >= self.num_row);
        assert_eq!(self.l_index.len(), self.l_value.len());
        let arr = rhs.array.as_mut_slice();
        // SAFETY: Every `span` satisfies `span.pivot < m`, `span.end <= l_index.len()`, distinct rows.
        unsafe {
            for &span in &self.l_nonempty {
                let val = *arr.get_unchecked(span.pivot as usize);
                if val != 0.0 {
                    scatter_sub_u4(
                        arr,
                        &self.l_index,
                        &self.l_value,
                        span.start as usize,
                        span.end as usize,
                        val,
                    );
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // FTRAN FT: apply T_{s-1} ... T_0
    // -------------------------------------------------------------------------

    fn ftran_ft(&mut self, rhs: &mut SparseVec, maintain_index: bool) {
        let num_ft = self.pf_pivot_index.len();
        if num_ft == 0 {
            return;
        }
        if maintain_index
            && num_ft >= 8
            && self.eta_reach.collect::<false>(
                rhs,
                &self.pf_pivot_index,
                &self.pf_start,
                &self.pf_index,
            )
        {
            if self.eta_reach.steps.is_empty() {
                return;
            }
            mark_support(rhs);
            for &step in &self.eta_reach.steps {
                let t = step as usize;
                let mut dot = 0.0;
                for k in self.pf_start[t]..self.pf_start[t + 1] {
                    dot += self.pf_value[k] * rhs.array[self.pf_index[k] as usize];
                }
                if dot != 0.0 {
                    scatter(rhs, self.pf_pivot_index[t] as usize, dot);
                }
            }
            compact_support(rhs);
            return;
        }
        if maintain_index {
            self.ftran_ft_scan::<true>(rhs);
        } else {
            self.ftran_ft_scan::<false>(rhs);
        }
    }

    fn ftran_ft_scan<const MAINTAIN_INDEX: bool>(&self, rhs: &mut SparseVec) {
        let num_ft = self.pf_pivot_index.len();
        let m = self.num_row;
        assert!(rhs.array.len() >= m && self.pf_start.len() > num_ft);
        assert_eq!(self.pf_index.len(), self.pf_value.len());
        if MAINTAIN_INDEX {
            assert!(rhs.index.len() >= m && rhs.marks.len() >= m);
        }
        let arr = rhs.array.as_mut_slice();
        let marks = rhs.marks.as_mut_slice();
        let idx = rhs.index.as_mut_slice();
        let mut cnt = rhs.count;
        // SAFETY: `pf_piv[t] < m`, `pf_index[k] < m`, `pf_start[t+1] <= pf_index.len()`.
        unsafe {
            if MAINTAIN_INDEX {
                for k in 0..cnt {
                    *marks.get_unchecked_mut(*idx.get_unchecked(k)) = 1;
                }
            }
            let mut start = *self.pf_start.get_unchecked(0);
            for t in 0..num_ft {
                let end = *self.pf_start.get_unchecked(t + 1);
                let dot = dot_gather_u4(arr, &self.pf_index, &self.pf_value, start, end);
                if dot != 0.0 {
                    let p = *self.pf_pivot_index.get_unchecked(t) as usize;
                    *arr.get_unchecked_mut(p) -= dot;
                    if MAINTAIN_INDEX && *marks.get_unchecked(p) == 0 {
                        *marks.get_unchecked_mut(p) = 1;
                        *idx.get_unchecked_mut(cnt) = p;
                        cnt += 1;
                    }
                }
                start = end;
            }
            if MAINTAIN_INDEX {
                for k in 0..cnt {
                    *marks.get_unchecked_mut(*idx.get_unchecked(k)) = 0;
                }
                rhs.count = cnt;
            }
        }
    }

    // -------------------------------------------------------------------------
    // FTRAN U: solve U z = rhs
    // -------------------------------------------------------------------------

    fn ftran_u_hyper(&mut self, rhs: &mut SparseVec) {
        let file = TriangularFile {
            lookup: &self.u_pivot_lookup,
            start: &self.u_start,
            end: &self.u_lastp,
            index: &self.u_index,
            value: &self.u_value,
        };
        let limit = self.hyper_reach_limit();
        if !self
            .reach
            .solve::<false>(file, Some(&self.u_pivot_inv), rhs, limit)
        {
            self.ftran_u_dense(rhs);
        }
    }

    fn ftran_u_sparse(&self, rhs: &mut SparseVec) {
        sparse_tri_u::<false>(
            self.num_row,
            rhs,
            self.u_col_nontrivial.iter().rev().map(|&s| s as usize),
            &self.u_meta,
            &self.u_index,
            &self.u_value,
        );
    }

    fn ftran_u_dense(&self, rhs: &mut SparseVec) {
        self.ftran_u_dense_values(rhs);
        reindex(rhs);
    }

    fn ftran_u_dense_values(&self, rhs: &mut SparseVec) {
        assert!(rhs.array.len() >= self.num_row && self.u_meta.len() >= self.u_pivot_count);
        assert_eq!(self.u_index.len(), self.u_value.len());
        let arr = rhs.array.as_mut_slice();
        // SAFETY: Valid `u_meta` indices and distinct row indices per column.
        unsafe {
            for &k_u32 in self.u_col_nontrivial.iter().rev() {
                let meta = *self.u_meta.get_unchecked(k_u32 as usize);
                if meta.pivot < 0 {
                    continue;
                }
                let p = meta.pivot as usize;
                let val = *arr.get_unchecked(p);
                if val != 0.0 {
                    let x = val * meta.inv;
                    *arr.get_unchecked_mut(p) = x;
                    scatter_sub_u4(
                        arr,
                        &self.u_index,
                        &self.u_value,
                        meta.u_start as usize,
                        meta.u_end as usize,
                        x,
                    );
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // BTRAN U: solve U^T w = rhs
    // -------------------------------------------------------------------------

    fn btran_u_hyper(&mut self, rhs: &mut SparseVec) {
        let file = TriangularFile {
            lookup: &self.u_pivot_lookup,
            start: &self.ur_start,
            end: &self.ur_lastp,
            index: &self.ur_index,
            value: &self.ur_value,
        };
        let limit = self.hyper_reach_limit();
        if !self
            .reach
            .solve::<true>(file, Some(&self.u_pivot_inv), rhs, limit)
        {
            self.btran_u_dense(rhs);
            reindex(rhs);
        }
    }

    fn btran_u_sparse(&self, rhs: &mut SparseVec) {
        sparse_tri_u::<true>(
            self.num_row,
            rhs,
            self.ur_nontrivial.iter(),
            &self.u_meta,
            &self.ur_index,
            &self.ur_value,
        );
    }

    fn btran_u_dense(&self, rhs: &mut SparseVec) {
        assert!(rhs.array.len() >= self.num_row && self.u_meta.len() >= self.u_pivot_count);
        assert_eq!(self.ur_index.len(), self.ur_value.len());
        let arr = rhs.array.as_mut_slice();
        let words = self.ur_nontrivial.words.as_slice();
        let summary = self.ur_nontrivial.summary.as_slice();
        // SAFETY: Every set bit in `summary`/`words` maps to a valid `k < u_pivot_count` with distinct col indices.
        unsafe {
            for (sblock, &sword_init) in summary.iter().enumerate() {
                let mut sword = sword_init;
                while sword != 0 {
                    let b = sword.trailing_zeros() as usize;
                    sword &= sword - 1;
                    let block = (sblock << 6) + b;
                    let mut word = *words.get_unchecked(block);
                    let base = block << 6;
                    while word != 0 {
                        let bit = word.trailing_zeros() as usize;
                        word &= word - 1;
                        let meta = *self.u_meta.get_unchecked(base + bit);
                        if meta.pivot < 0 {
                            continue;
                        }
                        let p = meta.pivot as usize;
                        let val = *arr.get_unchecked(p);
                        if val != 0.0 {
                            let x = val * meta.inv;
                            *arr.get_unchecked_mut(p) = x;
                            scatter_sub_u4(
                                arr,
                                &self.ur_index,
                                &self.ur_value,
                                meta.ur_start as usize,
                                meta.ur_end as usize,
                                x,
                            );
                        }
                    }
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // BTRAN FT: apply T_0^T ... T_{s-1}^T (reverse order of FT updates)
    // -------------------------------------------------------------------------

    fn btran_ft(&mut self, rhs: &mut SparseVec, maintain_index: bool) {
        let num_ft = self.pf_pivot_index.len();
        if num_ft == 0 {
            return;
        }
        if maintain_index
            && num_ft >= 8
            && self.eta_reach.collect::<true>(
                rhs,
                &self.pf_pivot_index,
                &self.pf_start,
                &self.pf_index,
            )
        {
            if self.eta_reach.steps.is_empty() {
                return;
            }
            mark_support(rhs);
            for &step in self.eta_reach.steps.iter().rev() {
                let t = step as usize;
                let x = rhs.array[self.pf_pivot_index[t] as usize];
                if x != 0.0 {
                    for k in self.pf_start[t]..self.pf_start[t + 1] {
                        scatter(rhs, self.pf_index[k] as usize, x * self.pf_value[k]);
                    }
                }
            }
            compact_support(rhs);
            return;
        }
        let m = self.num_row;
        assert!(rhs.array.len() >= m && self.pf_start.len() > num_ft);
        assert_eq!(self.pf_index.len(), self.pf_value.len());
        let arr = rhs.array.as_mut_slice();
        if !maintain_index {
            // SAFETY: `pf_piv[t] < m`, `pf_index[k] < m` with distinct entries per ETA.
            unsafe {
                let mut end = *self.pf_start.get_unchecked(num_ft);
                for t in (0..num_ft).rev() {
                    let start = *self.pf_start.get_unchecked(t);
                    let val = *arr.get_unchecked(*self.pf_pivot_index.get_unchecked(t) as usize);
                    if val != 0.0 {
                        scatter_sub_u4(arr, &self.pf_index, &self.pf_value, start, end, val);
                    }
                    end = start;
                }
            }
            return;
        }
        assert!(rhs.index.len() >= m && rhs.marks.len() >= m);
        let marks = rhs.marks.as_mut_slice();
        let idx = rhs.index.as_mut_slice();
        let mut cnt = rhs.count;
        // SAFETY: `idx[0..cnt] < m`, `marks.len() >= m`, each `j < m` added at most once.
        unsafe {
            for k in 0..cnt {
                *marks.get_unchecked_mut(*idx.get_unchecked(k)) = 1;
            }
            for t in (0..num_ft).rev() {
                let val = *arr.get_unchecked(*self.pf_pivot_index.get_unchecked(t) as usize);
                if val != 0.0 {
                    for k in *self.pf_start.get_unchecked(t)..*self.pf_start.get_unchecked(t + 1) {
                        let j = *self.pf_index.get_unchecked(k) as usize;
                        *arr.get_unchecked_mut(j) -= val * *self.pf_value.get_unchecked(k);
                        if *marks.get_unchecked(j) == 0 {
                            *marks.get_unchecked_mut(j) = 1;
                            *idx.get_unchecked_mut(cnt) = j;
                            cnt += 1;
                        }
                    }
                }
            }
            for k in 0..cnt {
                *marks.get_unchecked_mut(*idx.get_unchecked(k)) = 0;
            }
        }
        rhs.count = cnt;
    }

    // -------------------------------------------------------------------------
    // BTRAN L: solve L^T y = rhs
    // -------------------------------------------------------------------------

    fn btran_l_hyper(&mut self, rhs: &mut SparseVec) {
        let file = TriangularFile {
            lookup: &self.l_pivot_lookup,
            start: &self.lr_start,
            end: &self.lr_start[1..],
            index: &self.lr_index,
            value: &self.lr_value,
        };
        let limit = self.hyper_reach_limit();
        if !self.reach.solve::<false>(file, None, rhs, limit) {
            self.btran_l_dense(rhs);
        }
    }

    fn btran_l_sparse(&self, rhs: &mut SparseVec) {
        sparse_tri_unit(
            rhs,
            self.lr_nonempty.iter().rev().copied(),
            &self.lr_index,
            &self.lr_value,
        );
    }

    fn btran_l_dense(&self, rhs: &mut SparseVec) {
        assert!(rhs.array.len() >= self.num_row && rhs.index.len() >= self.num_row);
        assert_eq!(self.lr_index.len(), self.lr_value.len());
        let arr = rhs.array.as_mut_slice();
        // SAFETY: Every `span` satisfies `span.pivot < m`, `span.end <= lr_index.len()`, distinct cols.
        unsafe {
            for &span in self.lr_nonempty.iter().rev() {
                let val = *arr.get_unchecked(span.pivot as usize);
                if val != 0.0 {
                    scatter_sub_u4(
                        arr,
                        &self.lr_index,
                        &self.lr_value,
                        span.start as usize,
                        span.end as usize,
                        val,
                    );
                }
            }
        }
        reindex(rhs);
    }
}

#[inline(always)]
unsafe fn scatter_sub_u4(
    arr: &mut [f64],
    indices: &[u32],
    values: &[f64],
    start: usize,
    end: usize,
    scale: f64,
) {
    let mut t = start;
    unsafe {
        while t + 4 <= end {
            let r0 = *indices.get_unchecked(t) as usize;
            let r1 = *indices.get_unchecked(t + 1) as usize;
            let r2 = *indices.get_unchecked(t + 2) as usize;
            let r3 = *indices.get_unchecked(t + 3) as usize;
            debug_assert!(r0 != r1 && r0 != r2 && r0 != r3 && r1 != r2 && r1 != r3 && r2 != r3);
            let a0 = *arr.get_unchecked(r0) - scale * *values.get_unchecked(t);
            let a1 = *arr.get_unchecked(r1) - scale * *values.get_unchecked(t + 1);
            let a2 = *arr.get_unchecked(r2) - scale * *values.get_unchecked(t + 2);
            let a3 = *arr.get_unchecked(r3) - scale * *values.get_unchecked(t + 3);
            *arr.get_unchecked_mut(r0) = a0;
            *arr.get_unchecked_mut(r1) = a1;
            *arr.get_unchecked_mut(r2) = a2;
            *arr.get_unchecked_mut(r3) = a3;
            t += 4;
        }
        while t < end {
            let r = *indices.get_unchecked(t) as usize;
            *arr.get_unchecked_mut(r) -= scale * *values.get_unchecked(t);
            t += 1;
        }
    }
}

#[inline(always)]
unsafe fn dot_gather_u4(
    arr: &[f64],
    indices: &[u32],
    values: &[f64],
    start: usize,
    end: usize,
) -> f64 {
    let (mut d0, mut d1, mut d2, mut d3) = (0.0, 0.0, 0.0, 0.0);
    let mut k = start;
    unsafe {
        while k + 4 <= end {
            let r0 = *indices.get_unchecked(k) as usize;
            let r1 = *indices.get_unchecked(k + 1) as usize;
            let r2 = *indices.get_unchecked(k + 2) as usize;
            let r3 = *indices.get_unchecked(k + 3) as usize;
            d0 += *values.get_unchecked(k) * *arr.get_unchecked(r0);
            d1 += *values.get_unchecked(k + 1) * *arr.get_unchecked(r1);
            d2 += *values.get_unchecked(k + 2) * *arr.get_unchecked(r2);
            d3 += *values.get_unchecked(k + 3) * *arr.get_unchecked(r3);
            k += 4;
        }
        let mut dot = (d0 + d1) + (d2 + d3);
        while k < end {
            dot +=
                *values.get_unchecked(k) * *arr.get_unchecked(*indices.get_unchecked(k) as usize);
            k += 1;
        }
        dot
    }
}

fn sparse_tri_unit(
    rhs: &mut SparseVec,
    spans: impl Iterator<Item = TriangularSpan>,
    index: &[u32],
    value: &[f64],
) {
    mark_support(rhs);
    for span in spans {
        let x = rhs.array[span.pivot as usize];
        if x != 0.0 {
            for t in span.start as usize..span.end as usize {
                scatter(rhs, index[t] as usize, x * value[t]);
            }
        }
    }
    compact_support(rhs);
}

fn sparse_tri_u<const IS_UR: bool>(
    m: usize,
    rhs: &mut SparseVec,
    steps: impl Iterator<Item = usize>,
    u_meta: &[UPivMeta],
    index: &[u32],
    value: &[f64],
) {
    assert!(rhs.array.len() >= m && rhs.index.len() >= m && rhs.marks.len() >= m);
    assert_eq!(index.len(), value.len());
    mark_support(rhs);
    let arr = rhs.array.as_mut_slice();
    let idx = rhs.index.as_mut_slice();
    let marks = rhs.marks.as_mut_slice();
    let mut cnt = rhs.count;
    for step in steps {
        let meta = u_meta[step];
        if meta.pivot < 0 {
            continue;
        }
        let p = meta.pivot as usize;
        let val = arr[p];
        if val != 0.0 {
            let x = val * meta.inv;
            arr[p] = x;
            if x != 0.0 {
                let (start, end) = if IS_UR {
                    (meta.ur_start as usize, meta.ur_end as usize)
                } else {
                    (meta.u_start as usize, meta.u_end as usize)
                };
                for (&row_u32, &u_val) in index[start..end].iter().zip(&value[start..end]) {
                    let row = row_u32 as usize;
                    arr[row] -= x * u_val;
                    if marks[row] == 0 {
                        marks[row] = 1;
                        idx[cnt] = row;
                        cnt += 1;
                    }
                }
            }
        }
    }
    rhs.count = cnt;
    compact_support(rhs);
}

#[inline]
fn delete_u_entry(
    start: usize,
    lastp: &mut usize,
    index: &mut [u32],
    value: &mut [f64],
    target: u32,
) -> bool {
    let end = *lastp;
    let Some(rel) = find_u32(&index[start..end], target) else {
        return false;
    };
    let pos = start + rel;
    let last = end - 1;
    index[pos] = index[last];
    value[pos] = value[last];
    *lastp = last;
    true
}

#[inline]
fn update_row_degree(
    r_u32: u32,
    delta: isize,
    row_deg: &mut [u32],
    row_buckets: &mut DegreeBuckets,
    eligible_rows: &mut Option<EligibleRows>,
) {
    let r = r_u32 as usize;
    let old_d = row_deg[r] as usize;
    let new_d = (old_d as isize + delta) as usize;
    row_buckets.remove(r_u32, old_d);
    row_deg[r] = new_d as u32;
    row_buckets.insert(r_u32, new_d);
    if let Some(index) = eligible_rows {
        index.move_row(r_u32, old_d, new_d);
    }
}

/// Triangular solves may amplify any nonzero input, including values below
/// the pricing tolerance. Preserve them and their support without allocating.
#[inline]
pub fn copy_solve_rhs(dst: &mut SparseVec, src: &[f64]) {
    debug_assert_eq!(dst.size, src.len());
    let n = src.len();
    assert!(dst.array.len() >= n && dst.index.len() >= n);
    dst.packed = false;
    let dst_arr = dst.array.as_mut_slice();
    let dst_idx = dst.index.as_mut_slice();
    let mut count = 0usize;
    // SAFETY: `dst_arr.len() >= n`, `dst_idx.len() >= n`, `count <= row < n`.
    unsafe {
        for (row, &value) in src.iter().enumerate() {
            *dst_arr.get_unchecked_mut(row) = value;
            if value != 0.0 {
                *dst_idx.get_unchecked_mut(count) = row;
                count += 1;
            }
        }
    }
    dst.count = count;
}

#[inline]
fn find_u32(entries: &[u32], needle: u32) -> Option<usize> {
    let (chunks, tail) = entries.as_chunks::<16>();
    for (k, chunk) in chunks.iter().enumerate() {
        if chunk.contains(&needle) {
            return chunk.iter().position(|&v| v == needle).map(|j| 16 * k + j);
        }
    }
    tail.iter()
        .position(|&v| v == needle)
        .map(|j| 16 * chunks.len() + j)
}

#[inline]
fn reindex(rhs: &mut SparseVec) {
    let n = rhs.array.len();
    assert!(rhs.index.len() >= n);
    let arr = rhs.array.as_slice();
    let idx = rhs.index.as_mut_slice();
    let mut count = 0usize;
    // SAFETY: `idx.len() >= n` and `count <= row < n`.
    unsafe {
        for (row, &value) in arr.iter().enumerate() {
            *idx.get_unchecked_mut(count) = row;
            count += usize::from(value != 0.0);
        }
    }
    rhs.count = count;
}

/// Marks describe membership, even when several updates cancel a value to zero.
fn mark_support(rhs: &mut SparseVec) {
    for &row in &rhs.index[..rhs.count] {
        rhs.marks[row] = 1;
    }
}

#[inline]
fn scatter(rhs: &mut SparseVec, row: usize, delta: f64) {
    rhs.array[row] -= delta;
    if rhs.marks[row] == 0 {
        rhs.marks[row] = 1;
        rhs.index[rhs.count] = row;
        rhs.count += 1;
    }
}

fn compact_support(rhs: &mut SparseVec) {
    let mut count = 0;
    for k in 0..rhs.count {
        let row = rhs.index[k];
        rhs.marks[row] = 0;
        if rhs.array[row] != 0.0 {
            rhs.index[count] = row;
            count += 1;
        } else {
            rhs.array[row] = 0.0;
        }
    }
    rhs.count = count;
}

fn save_intermediate(rhs: &SparseVec, dst: &mut SparseVec, mode: SolveMode) {
    if mode == SolveMode::Dense {
        copy_solve_rhs(dst, &rhs.array);
    } else {
        dst.clear();
        for &row in &rhs.index[..rhs.count] {
            let value = rhs.array[row];
            if value != 0.0 {
                dst.array[row] = value;
                dst.index[dst.count] = row;
                dst.count += 1;
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Markowitz pivot selection & intrusive degree buckets
// -----------------------------------------------------------------------------

/// The common degrees fit in one machine word. Index occupied higher degrees
/// in a compact word-level bitset so `insert`, `remove`, and ordered scans are
/// O(1) bit operations with zero heap allocations or tree rotations.
#[derive(Clone, Debug, Default)]
struct DegreeBuckets {
    head: Vec<u32>,
    prev: Vec<u32>,
    next: Vec<u32>,
    low: u64,
    high_bits: Vec<u64>,
    high_summary: Vec<u64>,
    high_nonempty: usize,
}

impl DegreeBuckets {
    fn reset(&mut self, dimension: usize, remaining: usize) {
        self.head.resize(remaining + 1, NONE_U32);
        self.head.fill(NONE_U32);
        self.prev.resize(dimension, NONE_U32);
        self.next.resize(dimension, NONE_U32);
        self.low = 0;
        let high_words = (remaining + 1).div_ceil(64).saturating_sub(1);
        self.high_bits.resize(high_words, 0);
        self.high_bits[..high_words].fill(0);
        let sum_words = high_words.div_ceil(64);
        self.high_summary.resize(sum_words, 0);
        self.high_summary[..sum_words].fill(0);
        self.high_nonempty = 0;
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.low == 0 && self.high_nonempty == 0
    }

    #[inline]
    fn insert(&mut self, id: u32, degree: usize) {
        let old = self.head[degree];
        self.prev[id as usize] = NONE_U32;
        self.next[id as usize] = old;
        if old != NONE_U32 {
            self.prev[old as usize] = id;
        } else if degree < 64 {
            self.low |= 1u64 << degree;
        } else {
            let word = (degree >> 6) - 1;
            let bit = 1u64 << (degree & 63);
            let w = &mut self.high_bits[word];
            if *w == 0 {
                self.high_summary[word >> 6] |= 1u64 << (word & 63);
            }
            *w |= bit;
            self.high_nonempty += 1;
        }
        self.head[degree] = id;
    }

    #[inline]
    fn remove(&mut self, id: u32, degree: usize) {
        let prev = self.prev[id as usize];
        let next = self.next[id as usize];
        if prev != NONE_U32 {
            self.next[prev as usize] = next;
        } else {
            self.head[degree] = next;
            if next == NONE_U32 {
                if degree < 64 {
                    self.low &= !(1u64 << degree);
                } else {
                    let word = (degree >> 6) - 1;
                    let w = &mut self.high_bits[word];
                    *w &= !(1u64 << (degree & 63));
                    if *w == 0 {
                        self.high_summary[word >> 6] &= !(1u64 << (word & 63));
                    }
                    self.high_nonempty -= 1;
                }
            }
        }
        if next != NONE_U32 {
            self.prev[next as usize] = prev;
        }
    }

    fn search_degrees<'a>(&'a self, other: &'a Self) -> impl Iterator<Item = usize> + 'a {
        let mut low = (self.low | other.low) & !3;
        let max_sum = self.high_summary.len().max(other.high_summary.len());
        let mut s_idx = 0usize;
        let mut cur_sum = 0u64;
        let mut cur_word_idx = 0usize;
        let mut cur_bits = 0u64;
        std::iter::from_fn(move || {
            if low != 0 {
                let degree = low.trailing_zeros() as usize;
                low &= low - 1;
                return Some(degree);
            }
            loop {
                if cur_bits != 0 {
                    let b = cur_bits.trailing_zeros() as usize;
                    cur_bits &= cur_bits - 1;
                    return Some(((cur_word_idx + 1) << 6) + b);
                }
                while cur_sum == 0 {
                    if s_idx >= max_sum {
                        return None;
                    }
                    let a = self.high_summary.get(s_idx).copied().unwrap_or(0);
                    let b = other.high_summary.get(s_idx).copied().unwrap_or(0);
                    cur_sum = a | b;
                    s_idx += 1;
                }
                let sb = cur_sum.trailing_zeros() as usize;
                cur_sum &= cur_sum - 1;
                cur_word_idx = ((s_idx - 1) << 6) + sb;
                let a = self.high_bits.get(cur_word_idx).copied().unwrap_or(0);
                let b = other.high_bits.get(cur_word_idx).copied().unwrap_or(0);
                cur_bits = a | b;
            }
        })
    }
}

/// O(1) intrusive degree-bucket index of rows containing at least one
/// threshold-eligible pivot entry.
struct EligibleRows {
    counts: Vec<u32>,
    buckets: DegreeBuckets,
    abs_tol: f64,
    relative_tol: f64,
}

impl EligibleRows {
    #[allow(clippy::too_many_arguments)]
    fn new(
        buckets: &DegreeBuckets,
        degrees: &[u32],
        rows: &[Vec<u32>],
        values: &[Vec<f64>],
        maxima: &[f64],
        pivoted: &[u8],
        abs_tol: f64,
        relative_tol: f64,
        clock: &mut DeadlineClock,
    ) -> Result<Self, String> {
        let m = degrees.len();
        let max_deg = buckets.head.len().saturating_sub(1);
        let mut elig_buckets = DegreeBuckets::default();
        elig_buckets.reset(m, max_deg);
        let mut index = Self {
            counts: vec![0; m],
            buckets: elig_buckets,
            abs_tol,
            relative_tol,
        };
        for c in 0..m {
            clock.check()?;
            if pivoted[c] == 0 {
                index.column::<true>(&rows[c], &values[c], maxima[c], degrees);
            }
        }
        Ok(index)
    }

    #[inline]
    fn move_row(&mut self, id: u32, old: usize, new: usize) {
        let r = id as usize;
        if self.counts[r] > 0 {
            if old > 0 {
                self.buckets.remove(id, old);
            }
            if new > 0 {
                self.buckets.insert(id, new);
            }
        }
    }

    #[inline]
    fn column<const ADD: bool>(&mut self, rows: &[u32], values: &[f64], max: f64, degrees: &[u32]) {
        let threshold = self.abs_tol.max(self.relative_tol * max);
        for (&id, &v) in rows.iter().zip(values) {
            if v.abs() >= threshold {
                let r = id as usize;
                let deg = degrees[r] as usize;
                let count = &mut self.counts[r];
                if ADD {
                    *count += 1;
                    if *count == 1 && deg != 0 {
                        self.buckets.insert(id, deg);
                    }
                } else {
                    *count -= 1;
                    if *count == 0 && deg != 0 {
                        self.buckets.remove(id, deg);
                    }
                }
            }
        }
    }
}

fn candidate_rows<'a>(
    buckets: &'a DegreeBuckets,
    index: Option<&'a EligibleRows>,
    degree: usize,
) -> impl Iterator<Item = u32> + 'a {
    let active = match index {
        Some(idx) => &idx.buckets,
        None => buckets,
    };
    let mut row = active.head.get(degree).copied().unwrap_or(NONE_U32);
    std::iter::from_fn(move || {
        if row == NONE_U32 {
            return None;
        }
        let id = row;
        row = active.next[id as usize];
        Some(id)
    })
}

/// Maximum panel width for right-looking blocked dense Schur LU (`A22 -= L21 * U12`).
const DENSE_SCHUR_MAX_PANEL_WIDTH: usize = 64;
/// Smaller panel width for medium dense Schur blocks (`96 <= rem < 384`).
const DENSE_SCHUR_SMALL_PANEL_WIDTH: usize = 32;
/// Active Schur dimension above which the wider 64-column GEMM panel is used.
const DENSE_SCHUR_WIDE_PANEL_THRESHOLD: usize = 384;
/// Minimum active Schur dimension to dispatch trailing updates to Level-3 `gemm`.
const DENSE_SCHUR_GEMM_THRESHOLD: usize = 96;

/// Finish Phase C elimination on a dense `rem x rem` active Schur complement
/// using right-looking blocked column-major LU with partial pivoting, deferred
/// column-wise row swaps (`dlaswp`), triangular panel solve (`L11 * U12 = A12`),
/// and serial Level-3 BLAS-3 trailing updates (`A22 -= L21 * U12`) via `gemm::gemm`.
#[allow(clippy::too_many_arguments)]
fn factor_dense_schur(
    lu: &mut LuFactor,
    matrix: &SparseMatrix,
    base_index: &mut [usize],
    nonbase_index: &mut [usize],
    inverse_nonbase: &mut [i32],
    start_step: usize,
    rem: usize,
    col_rows: &mut [Vec<u32>],
    col_vals: &mut [Vec<f64>],
    u_col_rows: &mut [Vec<u32>],
    u_col_vals: &mut [Vec<f64>],
    row_pivoted: &[u8],
    col_pivoted: &[u8],
    work_pos: &mut [u32],
    dense_mat: &mut Vec<f64>,
    dense_rows: &mut Vec<u32>,
    dense_cols: &mut Vec<u32>,
    singular_replacements: &mut Vec<(usize, usize)>,
    clock: &mut DeadlineClock,
) -> Result<usize, String> {
    let m = lu.num_row;
    dense_rows.clear();
    dense_cols.clear();
    for r in 0..m {
        if row_pivoted[r] == 0 {
            work_pos[r] = dense_rows.len() as u32;
            dense_rows.push(r as u32);
        }
    }
    for c in 0..m {
        if col_pivoted[c] == 0 {
            dense_cols.push(c as u32);
        }
    }
    debug_assert_eq!(dense_rows.len(), rem);
    debug_assert_eq!(dense_cols.len(), rem);

    let total_len = rem * rem;
    if dense_mat.len() < total_len {
        dense_mat.resize(total_len, 0.0);
    }
    let mat = &mut dense_mat[..total_len];
    mat.fill(0.0);

    for (j, &c_u32) in dense_cols.iter().enumerate() {
        let c = c_u32 as usize;
        let col_slice = &mut mat[j * rem..(j + 1) * rem];
        for (&r_u32, &v) in col_rows[c].iter().zip(&col_vals[c]) {
            let local_r = work_pos[r_u32 as usize] as usize;
            col_slice[local_r] = v;
        }
        col_rows[c].clear();
        col_vals[c].clear();
    }
    for &r_u32 in dense_rows.iter() {
        work_pos[r_u32 as usize] = NONE_U32;
    }

    let abs_tol = lu.abs_pivot_tol;
    let mut active_cols = rem;
    let panel_width = if rem >= DENSE_SCHUR_WIDE_PANEL_THRESHOLD {
        DENSE_SCHUR_MAX_PANEL_WIDTH
    } else if rem >= DENSE_SCHUR_GEMM_THRESHOLD {
        DENSE_SCHUR_SMALL_PANEL_WIDTH
    } else {
        rem
    };
    let mut panel_swaps = [0usize; DENSE_SCHUR_MAX_PANEL_WIDTH];
    let mut p0 = 0usize;

    while p0 < active_cols {
        let mut p1 = (p0 + panel_width).min(active_cols);
        let use_deferred_swaps = p1 < active_cols;
        let mut n_swaps = 0usize;
        let mut k = p0;

        while k < p1 {
            clock.check()?;
            let col_k_base = k * rem;
            let mut piv_r = k;
            let mut max_abs = 0.0_f64;
            for i in k..rem {
                let a = mat[col_k_base + i].abs();
                if a > max_abs {
                    max_abs = a;
                    piv_r = i;
                }
            }
            if !max_abs.is_finite() || max_abs < abs_tol {
                active_cols -= 1;
                if k < active_cols {
                    dense_cols.swap(k, active_cols);
                    let dst_base = active_cols * rem;
                    for i in 0..rem {
                        mat.swap(col_k_base + i, dst_base + i);
                    }
                    if active_cols >= p1 {
                        // Incoming column came from the un-updated trailing block `p1..active_cols`.
                        // Bring it up to date with this panel's row swaps and eliminations `p0..k`.
                        if use_deferred_swaps {
                            let col_k = &mut mat[col_k_base..col_k_base + rem];
                            for (s, &pr) in panel_swaps[..n_swaps].iter().enumerate() {
                                let r = p0 + s;
                                if pr != r {
                                    col_k.swap(r, pr);
                                }
                            }
                        }
                        if k > p0 {
                            let (left, right) = mat.split_at_mut(col_k_base);
                            let col_k = &mut right[..rem];
                            for j in p0..k {
                                let u = col_k[j];
                                if u != 0.0 {
                                    let l_slice = &left[j * rem + (j + 1)..j * rem + rem];
                                    for (dst, &lv) in col_k[(j + 1)..rem].iter_mut().zip(l_slice) {
                                        *dst -= u * lv;
                                    }
                                }
                            }
                        }
                    } else {
                        // Incoming column came from inside `[k + 1..p1)` and already has
                        // panel swaps and eliminations `p0..k` applied.
                        p1 = active_cols;
                    }
                } else {
                    p1 = active_cols;
                }
                continue;
            }

            if use_deferred_swaps {
                panel_swaps[n_swaps] = piv_r;
                n_swaps += 1;
            }
            if piv_r != k {
                dense_rows.swap(k, piv_r);
                let swap_cols = if use_deferred_swaps {
                    p0..p1
                } else {
                    0..active_cols
                };
                for j in swap_cols {
                    let base = j * rem;
                    mat.swap(base + k, base + piv_r);
                }
            }

            let inv_piv = 1.0 / mat[col_k_base + k];
            let tail_start = k + 1;
            if tail_start < rem {
                for i in tail_start..rem {
                    mat[col_k_base + i] *= inv_piv;
                }
                if tail_start < p1 {
                    let (left, right) = mat.split_at_mut(tail_start * rem);
                    let l_col = &left[col_k_base + tail_start..col_k_base + rem];
                    let panel_cols = p1 - tail_start;
                    let (chunks4, rem_cols) =
                        right[..panel_cols * rem].split_at_mut((panel_cols / 4) * 4 * rem);
                    for group in chunks4.chunks_exact_mut(4 * rem) {
                        let (c0, rest) = group.split_at_mut(rem);
                        let (c1, rest) = rest.split_at_mut(rem);
                        let (c2, c3) = rest.split_at_mut(rem);
                        let (u0, u1, u2, u3) = (c0[k], c1[k], c2[k], c3[k]);
                        if (u0 != 0.0) | (u1 != 0.0) | (u2 != 0.0) | (u3 != 0.0) {
                            let s0 = &mut c0[tail_start..rem];
                            let s1 = &mut c1[tail_start..rem];
                            let s2 = &mut c2[tail_start..rem];
                            let s3 = &mut c3[tail_start..rem];
                            for (i, &lv) in l_col.iter().enumerate() {
                                s0[i] -= u0 * lv;
                                s1[i] -= u1 * lv;
                                s2[i] -= u2 * lv;
                                s3[i] -= u3 * lv;
                            }
                        }
                    }
                    for col_j in rem_cols.chunks_exact_mut(rem) {
                        let u = col_j[k];
                        if u != 0.0 {
                            for (dst, &lv) in col_j[tail_start..rem].iter_mut().zip(l_col) {
                                *dst -= u * lv;
                            }
                        }
                    }
                }
            }
            k += 1;
        }

        if use_deferred_swaps {
            // Apply deferred panel row swaps column-by-column (`dlaswp`) to avoid
            // power-of-two cache-set thrashing across columns outside `[p0..p1)`.
            let has_swap = panel_swaps[..n_swaps]
                .iter()
                .enumerate()
                .any(|(s, &pr)| pr != p0 + s);
            if has_swap {
                for j in (0..p0).chain(p1..active_cols) {
                    let col = &mut mat[j * rem..(j + 1) * rem];
                    for (s, &pr) in panel_swaps[..n_swaps].iter().enumerate() {
                        let r = p0 + s;
                        if pr != r {
                            col.swap(r, pr);
                        }
                    }
                }
            }

            // Finish trailing block updates:
            // 1. Unit lower-triangular solve `L11 * U12 = A12` for columns `p1..active_cols`.
            // 2. Level-3 BLAS-3 Schur complement `A22 -= L21 * U12` via serial `gemm::gemm`.
            let k_panel = p1 - p0;
            let n_trail = active_cols.saturating_sub(p1);
            if k_panel > 0 && n_trail > 0 {
                let (left, right) = mat.split_at_mut(p1 * rem);
                for c_rel in 0..n_trail {
                    let col_c = &mut right[c_rel * rem..(c_rel + 1) * rem];
                    for j in p0..p1 {
                        let u = col_c[j];
                        if u != 0.0 {
                            let l_slice = &left[j * rem + (j + 1)..j * rem + p1];
                            for (dst, &lv) in col_c[(j + 1)..p1].iter_mut().zip(l_slice) {
                                *dst -= u * lv;
                            }
                        }
                    }
                }

                let m_trail = rem - p1;
                if m_trail > 0 {
                    let m_ptr = mat.as_mut_ptr();
                    let cs = rem as isize;
                    // SAFETY: Within `mat[..rem * rem]`, the three submatrices
                    // `L21` (rows `p1..rem`, cols `p0..p1`),
                    // `U12` (rows `p0..p1`, cols `p1..active_cols`), and
                    // `A22` (rows `p1..rem`, cols `p1..active_cols`)
                    // are pairwise disjoint with `p0 < p1 < active_cols <= rem`.
                    unsafe {
                        gemm::gemm(
                            m_trail,
                            n_trail,
                            k_panel,
                            m_ptr.add(p1 * rem + p1),
                            cs,
                            1,
                            true,
                            m_ptr.add(p0 * rem + p1) as *const f64,
                            cs,
                            1,
                            m_ptr.add(p1 * rem + p0) as *const f64,
                            cs,
                            1,
                            1.0_f64,
                            -1.0_f64,
                            false,
                            false,
                            false,
                            gemm::Parallelism::None,
                        );
                    }
                }
            }
        }

        p0 = p1;
    }

    // Emit factored dense L and U columns for non-singular pivots `0..active_cols`.
    for j in 0..active_cols {
        let cur_step = start_step + j;
        let r_k = dense_rows[j] as usize;
        let c_k = dense_cols[j] as usize;
        let col = &mat[j * rem..(j + 1) * rem];
        lu.record_pivot(cur_step, r_k, c_k, col[j]);

        lu.u_start[cur_step] = lu.u_index.len();
        lu.u_index.extend_from_slice(&u_col_rows[c_k]);
        lu.u_value.extend_from_slice(&u_col_vals[c_k]);
        u_col_rows[c_k].clear();
        u_col_vals[c_k].clear();
        for i in 0..j {
            let v = col[i];
            if v != 0.0 {
                lu.u_index.push(dense_rows[i]);
                lu.u_value.push(v);
            }
        }
        lu.u_lastp[cur_step] = lu.u_index.len();

        for i in (j + 1)..rem {
            let v = col[i];
            if v != 0.0 {
                lu.l_index.push(dense_rows[i]);
                lu.l_value.push(v);
            }
        }
        lu.l_start[cur_step + 1] = lu.l_index.len();
    }

    // Replace trailing numerically singular columns with unit slacks.
    let mut singular_count = 0usize;
    for j in active_cols..rem {
        let cur_step = start_step + j;
        let r_k = dense_rows[j] as usize;
        let c_k = dense_cols[j] as usize;
        let slack_var = matrix.num_col + r_k;
        let old_var = base_index[c_k];
        base_index[c_k] = slack_var;
        if slack_var < inverse_nonbase.len() && inverse_nonbase[slack_var] >= 0 {
            let nb_pos = inverse_nonbase[slack_var] as usize;
            if nb_pos < nonbase_index.len() {
                singular_replacements.push((nb_pos, nonbase_index[nb_pos]));
                nonbase_index[nb_pos] = old_var;
            }
            inverse_nonbase[slack_var] = -1;
            if old_var < inverse_nonbase.len() {
                inverse_nonbase[old_var] = nb_pos as i32;
            }
        }
        u_col_rows[c_k].clear();
        u_col_vals[c_k].clear();
        singular_count += 1;
        lu.record_pivot(cur_step, r_k, c_k, 1.0);
        lu.u_start[cur_step] = lu.u_index.len();
        lu.u_lastp[cur_step] = lu.u_index.len();
        lu.l_start[cur_step + 1] = lu.l_index.len();
    }

    Ok(singular_count)
}

/// A dense front usually shares both support and row order across columns.
/// Keep a single pivot column in the same swap-remove order as its targets.
#[derive(Default)]
struct DensePivot {
    rows: Vec<u32>,
    multipliers: Vec<f64>,
    by_row: Vec<f64>,
}

impl DensePivot {
    fn pack(&mut self, rows: &[u32], values: &[f64], pivot: u32, inv: f64) {
        self.rows.clear();
        self.rows.extend_from_slice(rows);
        self.multipliers.clear();
        self.multipliers.extend(values.iter().map(|v| v * inv));
        let pos = find_u32(rows, pivot).expect("pivot in active column");
        self.rows.swap_remove(pos);
        self.multipliers.swap_remove(pos);
    }

    fn index_rows(&mut self, m: usize) {
        self.by_row.resize(m, 0.0);
        for (&r, &v) in self.rows.iter().zip(&self.multipliers) {
            self.by_row[r as usize] = v;
        }
    }

    fn update(&self, rows: &[u32], values: &mut [f64], u: f64, remaining: usize) -> Option<f64> {
        if rows == self.rows {
            for (v, &l) in values.iter_mut().zip(&self.multipliers) {
                *v += -l * u;
            }
        } else if self.rows.len() == remaining - 1 && rows.len() == remaining - 1 {
            // Both supports cover every surviving row, in different orders.
            for (v, &r) in values.iter_mut().zip(rows) {
                *v += -self.by_row[r as usize] * u;
            }
        } else {
            return None;
        }
        Some(column_max(values))
    }
}

fn column_max(values: &[f64]) -> f64 {
    // Independent lanes allow a vector maximum without reassociating any
    // arithmetic that contributes to a factor coefficient.
    let (blocks, tail) = values.as_chunks::<4>();
    let mut maxima = [0.0_f64; 4];
    for block in blocks {
        for i in 0..4 {
            maxima[i] = maxima[i].max(block[i].abs());
        }
    }
    maxima
        .into_iter()
        .chain(tail.iter().map(|v| v.abs()))
        .fold(0.0, f64::max)
}

enum PivotSearch {
    Found(usize, usize, f64),
    Singular,
    IndexRows,
    TimedOut,
}

#[allow(clippy::too_many_arguments)]
fn select_pivot(
    tighten_search: bool,
    abs_pivot_tol: f64,
    relative_pivot_tol: f64,
    col_rows: &[Vec<u32>],
    col_vals: &[Vec<f64>],
    maxima: &[f64],
    row_cols: &[Vec<u32>],
    col_deg: &[u32],
    row_deg: &[u32],
    col_buckets: &DegreeBuckets,
    row_buckets: &DegreeBuckets,
    eligible_rows: Option<&EligibleRows>,
    clock: &mut DeadlineClock,
) -> PivotSearch {
    // Only columns with an admissible maximum are linked. Their maximum
    // itself always satisfies the relative pivot threshold.
    if col_buckets.is_empty() {
        return PivotSearch::Singular;
    }
    let singleton = col_buckets.head[1];
    if singleton != NONE_U32 {
        let c = singleton as usize;
        return PivotSearch::Found(col_rows[c][0] as usize, c, col_vals[c][0]);
    }
    let mut rejected = 0;
    // Phase 2: Row singleton fast-path (zero fill, subject to column threshold).
    for r_u32 in candidate_rows(row_buckets, eligible_rows, 1) {
        if clock.check().is_err() {
            return PivotSearch::TimedOut;
        }
        let r = r_u32 as usize;
        if let Some(&c_id) = row_cols[r].first() {
            let c = c_id as usize;
            let cr = &col_rows[c];
            let cv = &col_vals[c];
            let col_max = maxima[c];
            let pos = find_u32(cr, r_u32).expect("active row in column");
            let target_val = cv[pos];
            if target_val.abs() >= abs_pivot_tol && target_val.abs() >= relative_pivot_tol * col_max
            {
                return PivotSearch::Found(r, c, target_val);
            }
        }
        rejected += 1;
        if rejected >= 32 && eligible_rows.is_none() {
            return PivotSearch::IndexRows;
        }
    }

    // Phase 3: Alternating column + row Markowitz minimum-degree search with threshold pivoting.
    let mut best_score = usize::MAX;
    let mut best_ratio = 0.0f64;
    let mut best_rc = PivotSearch::Singular;
    let mut searched = 0usize;

    let mut degrees = col_buckets.search_degrees(row_buckets).peekable();
    // A singleton that failed the absolute/relative checks still contributes
    // to structural Markowitz scores, so its degree must enter this bound.
    let min_degree = if col_buckets.head[1] != NONE_U32 || row_buckets.head[1] != NONE_U32 {
        1
    } else {
        degrees.peek().copied().unwrap_or(1)
    };
    // Once the minimum attainable fill score ties a unit ratio, no later
    // candidate can win. A subnormal reciprocal can round that ratio above
    // one; in that case the caller retains the original four-way search.
    let search_done = |searched, score, ratio, dm1| {
        searched >= MARKOWITZ_SEARCH_LIMIT
            || score == 0
            || (tighten_search && score == dm1 * (min_degree - 1) && ratio >= 1.0)
    };
    for d in degrees {
        let dm1 = d - 1;
        if best_score != usize::MAX && dm1 * dm1 >= best_score {
            break;
        }
        // Search columns of degree d.
        let mut c_u32 = col_buckets.head[d];
        while c_u32 != NONE_U32 {
            if clock.check().is_err() {
                return PivotSearch::TimedOut;
            }
            let c = c_u32 as usize;
            let cr = &col_rows[c];
            let cv = &col_vals[c];
            let col_max = maxima[c];
            let thresh = relative_pivot_tol * col_max;
            let inv_max = 1.0 / col_max;
            for idx in 0..cr.len() {
                let v = cv[idx];
                let av = v.abs();
                if av >= thresh {
                    let r = cr[idx] as usize;
                    let score = (row_deg[r] as usize - 1) * dm1;
                    if score < best_score || (score == best_score && av * inv_max > best_ratio) {
                        best_score = score;
                        best_ratio = av * inv_max;
                        best_rc = PivotSearch::Found(r, c, v);
                    }
                }
            }
            searched += 1;
            if search_done(searched, best_score, best_ratio, dm1) {
                return best_rc;
            }
            c_u32 = col_buckets.next[c];
        }

        if best_score != usize::MAX && dm1 * dm1 >= best_score {
            break;
        }
        // Search rows of degree d.
        for r_u32 in candidate_rows(row_buckets, eligible_rows, d) {
            if clock.check().is_err() {
                return PivotSearch::TimedOut;
            }
            let r = r_u32 as usize;
            let mut found_in_row = false;
            for &cc_u32 in &row_cols[r] {
                if clock.check().is_err() {
                    return PivotSearch::TimedOut;
                }
                let c = cc_u32 as usize;
                let score = dm1 * (col_deg[c] as usize - 1);
                if score > best_score {
                    continue;
                }
                let cr = &col_rows[c];
                let cv = &col_vals[c];
                let col_max = maxima[c];
                let pos = find_u32(cr, r_u32).expect("active row in column");
                let target_val = cv[pos];
                let av = target_val.abs();
                if av >= abs_pivot_tol && av >= relative_pivot_tol * col_max {
                    let ratio = av / col_max;
                    if score < best_score || (score == best_score && ratio > best_ratio) {
                        best_score = score;
                        best_ratio = ratio;
                        best_rc = PivotSearch::Found(r, c, target_val);
                    }
                    found_in_row = true;
                }
            }
            if found_in_row {
                searched += 1;
                if search_done(searched, best_score, best_ratio, dm1) {
                    return best_rc;
                }
            }
            if !found_in_row && eligible_rows.is_none() {
                rejected += 1;
                if rejected >= 32 {
                    return PivotSearch::IndexRows;
                }
            }
        }
    }

    best_rc
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build the exact supplied U without allowing Markowitz to permute away
    /// the cancellation that the triangular kernels must preserve.
    fn audit_upper_factor(diagonal: f64, off_diagonal: f64) -> LuFactor {
        let mut f = LuFactor::new(2);
        f.l_pivot_index = vec![0, 1];
        f.l_pivot_lookup = vec![0, 1];
        f.l_start = vec![0, 0, 0];
        f.u_pivot_index = vec![0, 1];
        f.u_pivot_lookup = vec![0, 1];
        f.u_pivot_count = 2;
        f.u_start = vec![0, 0];
        f.u_lastp = vec![0, 1];
        f.u_index = vec![0];
        f.u_value = vec![off_diagonal];
        f.u_pivot_value = vec![diagonal, 1.0];
        f.u_pivot_inv = vec![1.0 / diagonal, 1.0];
        f.u_col_nontrivial = vec![0, 1];
        f.build_lr();
        f.build_ur();
        f
    }

    #[test]
    fn audit_ftran_preserves_cancellation_before_diagonal_division() {
        let epsilon = 2.0_f64.powi(-48);
        for mode in [SolveMode::HyperSparse, SolveMode::Sparse, SolveMode::Dense] {
            let mut factor = audit_upper_factor(2.0_f64.powi(-32), 1.0);
            let mut rhs = SparseVec::new(2);
            rhs.copy_from_slice(&[1.0, 1.0 - epsilon]);
            match mode {
                SolveMode::HyperSparse => factor.ftran_u_hyper(&mut rhs),
                SolveMode::Sparse => factor.ftran_u_sparse(&mut rhs),
                SolveMode::Dense => factor.ftran_u_dense(&mut rhs),
            }
            assert_eq!(rhs.array, [2.0_f64.powi(-16), 1.0 - epsilon]);
            assert_eq!(rhs.count, 2);
            assert!(rhs.marks.iter().all(|&mark| mark == 0));
        }
    }

    #[test]
    fn audit_btran_preserves_tiny_multiplier_and_its_amplification() {
        for mode in [SolveMode::HyperSparse, SolveMode::Sparse, SolveMode::Dense] {
            let mut factor = audit_upper_factor(1e12, -1e12);
            let mut rhs = SparseVec::new(2);
            let mut saved = SparseVec::new(2);
            rhs.copy_from_slice(&[-0.01, 0.0]);
            match mode {
                SolveMode::HyperSparse => factor.btran_u_hyper(&mut rhs),
                SolveMode::Sparse => factor.btran_u_sparse(&mut rhs),
                SolveMode::Dense => factor.btran_u_dense(&mut rhs),
            }
            save_intermediate(&rhs, &mut saved, mode);
            match mode {
                SolveMode::HyperSparse => factor.btran_l_hyper(&mut rhs),
                SolveMode::Sparse => factor.btran_l_sparse(&mut rhs),
                SolveMode::Dense => factor.btran_l_dense(&mut rhs),
            }
            assert!((rhs.array[0] * 1e12 + 0.01).abs() < 1e-17);
            assert!((rhs.array[1] + 0.01).abs() < 1e-17);
            assert_eq!(saved.array, rhs.array);
            assert_eq!(rhs.count, 2);
        }
    }

    #[test]
    fn audit_l_solves_preserve_tiny_inputs_before_amplification() {
        for mode in [SolveMode::HyperSparse, SolveMode::Sparse, SolveMode::Dense] {
            let mut factor = audit_upper_factor(1.0, 0.0);
            factor.l_start = vec![0, 1, 1];
            factor.l_index = vec![1];
            factor.l_value = vec![1e12];
            factor.build_lr();
            let mut rhs = SparseVec::new(2);
            let mut saved = SparseVec::new(2);
            copy_solve_rhs(&mut rhs, &[1e-20, 0.0]);
            match mode {
                SolveMode::HyperSparse => factor.ftran_l_hyper(&mut rhs),
                SolveMode::Sparse => factor.ftran_l_sparse(&mut rhs),
                SolveMode::Dense => factor.ftran_l_dense(&mut rhs),
            }
            save_intermediate(&rhs, &mut saved, mode);
            assert_eq!(saved.array, [1e-20, -1e-8]);
            assert_eq!(saved.count, 2);
            copy_solve_rhs(&mut rhs, &[0.0, 1e-20]);
            match mode {
                SolveMode::HyperSparse => factor.btran_l_hyper(&mut rhs),
                SolveMode::Sparse => factor.btran_l_sparse(&mut rhs),
                SolveMode::Dense => factor.btran_l_dense(&mut rhs),
            }
            assert_eq!(rhs.array, [-1e-8, 1e-20]);
            assert_eq!(rhs.count, 2);
        }
    }

    #[test]
    fn audit_ft_update_scales_tiny_saved_multipliers_before_pricing() {
        for history in [0.0, 0.2, 1.0] {
            let mut factor = audit_upper_factor(1e12, 0.01);
            let mut rho = SparseVec::new(2);
            let mut saved = SparseVec::new(2);
            rho.set_unit(0);
            factor.btran_save_u(&mut rho, &mut saved, history);
            assert!((saved.array[1] * 1e12 + 0.01).abs() < 1e-17);
            let mut mid = SparseVec::new(2);
            copy_solve_rhs(&mut mid, &[2.0, 1.0]);
            factor.update_precomputed(&mid, &saved, 0).unwrap();
            assert_eq!(factor.pf_index, [1]);
            assert!((factor.pf_value[0] - 0.01).abs() < 1e-17);
            // Updated basis [[2, .01], [1, 1]] has solution [1, 0].
            copy_solve_rhs(&mut mid, &[2.0, 1.0]);
            factor.ftran(&mut mid, history);
            assert!((mid.array[0] - 1.0).abs() < 1e-15);
            assert!(mid.array[1].abs() < 1e-15);
        }
    }

    fn assert_same_solution(actual: &SparseVec, dense: &SparseVec) {
        for (row, (&x, &y)) in actual.array.iter().zip(&dense.array).enumerate() {
            assert!((x - y).abs() < 1e-12, "row {row}: {x} vs {y}");
        }
        let mut support = actual.index[..actual.count].to_vec();
        support.sort_unstable();
        assert!(
            support
                .into_iter()
                .eq((0..actual.size).filter(|&r| actual.array[r] != 0.0))
        );
        assert!(actual.marks.iter().all(|&mark| mark == 0));
    }

    #[test]
    fn eta_reach_obeys_update_time_and_repeated_pivots_in_both_directions() {
        let n = 512;
        let matrix = SparseMatrix::from_csc(n, 0, vec![0], vec![], vec![]);
        let mut f = LuFactor::new(n);
        f.build(&matrix, &mut (0..n).collect::<Vec<_>>(), &mut [], &mut [])
            .unwrap();

        // First two ETAs read row 0. Row 0 is written later, and row 1
        // is written twice. The other 40 ETAs form a disconnected chain.
        for (p, r, v) in [
            (1, 0, 0.5),
            (2, 0, 0.25),
            (0, 1, -2.0),
            (1, 2, -0.5),
            (3, 1, 0.125),
        ]
        .into_iter()
        .chain((10..50).map(|r| (r + 1, r, 0.5)))
        {
            f.pf_index.push(r);
            f.pf_value.push(v);
            f.finish_eta(p);
        }
        for (transpose, seed, expected_steps) in [
            (false, 0, &[0, 1, 2, 3, 4][..]),
            (true, 3, &[0, 1, 3, 4][..]),
            (false, 100, &[][..]),
            (true, 100, &[][..]),
        ] {
            let mut rhs = SparseVec::new(n);
            rhs.set_unit(seed);
            let mut dense = rhs.clone();
            let mut mid = SparseVec::new(n);
            let mut dense_mid = SparseVec::new(n);
            if transpose {
                f.btran_save_u(&mut rhs, &mut mid, 0.0);
                assert_eq!(f.eta_reach.steps, expected_steps);
                f.btran_save_u(&mut dense, &mut dense_mid, 1.0);
            } else {
                f.ftran_save_mid(&mut rhs, &mut mid, 0.0);
                assert_eq!(f.eta_reach.steps, expected_steps);
                f.ftran_save_mid(&mut dense, &mut dense_mid, 1.0);
            }
            assert_same_solution(&rhs, &dense);
            assert_same_solution(&mid, &dense_mid);
            assert!(
                rhs.array
                    .iter()
                    .zip(&dense.array)
                    .all(|(x, y)| x.to_bits() == y.to_bits())
            );
        }
    }

    #[test]
    fn updated_block_bases_match_dense_solves_and_original_equations() {
        let n = 256;
        let matrix = SparseMatrix::from_csc(n, 0, vec![0], vec![], vec![]);
        let mut f = LuFactor::new(n);
        f.build(&matrix, &mut (0..n).collect::<Vec<_>>(), &mut [], &mut [])
            .unwrap();
        let mut spike = SparseVec::new(n);
        let mut mid = SparseVec::new(n);
        let mut rho = SparseVec::new(n);
        let mut saved = SparseVec::new(n);
        for pair in 0..16 {
            let a = pair * 2;
            let b = a + 1;
            // Build [[1, .17], [-.31, 1]] using both update entry points.
            spike.set_unit(b);
            spike.array[a] = 0.17;
            spike.index[1] = a;
            spike.count = 2;
            f.update(&mut spike, b).unwrap();
            spike.set_unit(a);
            spike.array[b] = -0.31;
            spike.index[1] = b;
            spike.count = 2;
            f.ftran_save_mid(&mut spike, &mut mid, 0.0);
            rho.set_unit(a);
            f.btran_save_u(&mut rho, &mut saved, 0.0);
            f.update_precomputed(&mid, &saved, a).unwrap();
        }
        assert_eq!(f.pf_pivot_index.len(), 16);
        // A rejected spike must roll back the speculative numeric ETA entries.
        rho.set_unit(1);
        f.btran_save_u(&mut rho, &mut saved, 0.0);
        assert!(saved.count > 1);
        mid.clear();
        let nnz = f.pf_index.len();
        assert!(f.update_precomputed(&mid, &saved, 1).is_err());
        assert_eq!((f.pf_index.len(), f.pf_value.len()), (nnz, nnz));
        for seed in 0..32 {
            let a = seed & !1;
            let b = a + 1;
            for transpose in [false, true] {
                spike.set_unit(seed);
                let mut dense = spike.clone();
                if transpose {
                    f.btran(&mut spike, 0.0);
                    f.btran(&mut dense, 1.0);
                } else {
                    f.ftran(&mut spike, 0.0);
                    f.ftran(&mut dense, 1.0);
                }
                assert_same_solution(&spike, &dense);
                let (x, y) = (spike.array[a], spike.array[b]);
                let residual = if transpose {
                    [x - 0.31 * y, 0.17 * x + y]
                } else {
                    [x + 0.17 * y, y - 0.31 * x]
                };
                for (offset, value) in residual.into_iter().enumerate() {
                    assert!((value - f64::from(seed == a + offset)).abs() < 1e-12);
                }
            }
        }
    }

    #[test]
    fn row_peeling_allocates_only_the_core_and_preserves_the_basis() {
        let n = 128;
        let mut starts = vec![0];
        let mut rows = Vec::new();
        let mut values = Vec::new();
        for c in 0..n {
            // Row 2 peels first. Its large coefficients must not influence
            // subsequent row-singleton pivot thresholds.
            let entries = match c {
                0 => vec![(0, 4.0), (1, 1.0), (2, 64.0)],
                1 => vec![(0, 1.0), (1, 4.0)],
                2 => vec![(2, 2.0)],
                3 => vec![(0, 1.0), (3, 1.0 / 64.0)],
                _ => vec![(0, -0.5), (2, 64.0), (c, 2.0)],
            };
            for (r, v) in entries {
                rows.push(r);
                values.push(v);
            }
            starts.push(rows.len());
        }
        let matrix = SparseMatrix::from_csc(n, n, starts, rows, values);
        let mut basis: Vec<_> = (0..n).collect();
        let mut f = LuFactor::new(n);
        for rebuild in 0..2 {
            if rebuild == 1 {
                basis.swap(1, n - 1);
            }
            assert_eq!(f.build(&matrix, &mut basis, &mut [], &mut []).unwrap(), 0);
            assert_eq!(f.l_pivot_index[0], 2);
            assert!(
                f.l_pivot_index[1..n - 3]
                    .iter()
                    .copied()
                    .eq((4..n as u32).rev())
            );
            if rebuild == 0 {
                assert!(f.ws.col_rows[4..].iter().all(|v| v.capacity() == 0));
                assert!(f.ws.row_cols[4..].iter().all(|v| v.capacity() == 0));
            }
            for transpose in [false, true] {
                for seed in [0, 2, 3, n - 1] {
                    let mut rhs = SparseVec::new(n);
                    rhs.set_unit(seed);
                    let mut dense = rhs.clone();
                    let result = if transpose {
                        f.btran(&mut rhs, 0.0);
                        f.btran(&mut dense, 1.0);
                        matvec_bt(&matrix, &basis, &rhs.array)
                    } else {
                        f.ftran(&mut rhs, 0.0);
                        f.ftran(&mut dense, 1.0);
                        matvec_b(&matrix, &basis, &rhs.array)
                    };
                    assert_same_solution(&rhs, &dense);
                    for (r, v) in result.into_iter().enumerate() {
                        assert!((v - f64::from(r == seed)).abs() < 1e-12);
                    }
                }
            }
        }
    }

    #[test]
    fn eta_reach_crosses_word_boundaries_after_a_budget_fallback() {
        let n = 512;
        let matrix = SparseMatrix::from_csc(n, 0, vec![0], vec![], vec![]);
        let mut f = LuFactor::new(n);
        f.build(&matrix, &mut (0..n).collect::<Vec<_>>(), &mut [], &mut [])
            .unwrap();
        for t in 0..135 {
            let (pivot, row) = match t {
                1 => (30, 25),
                62 => (31, 30),
                63 => (32, 31),
                64 => (31, 32),
                65 => (40, 31),
                129 => (41, 40),
                _ if t % 2 == 0 => (200, 201),
                _ => (201, 200),
            };
            f.pf_index.push(row);
            f.pf_value.push(0.125);
            f.finish_eta(pivot);
        }
        for transpose in [false, true] {
            for seed in [200, if transpose { 41 } else { 25 }] {
                let mut rhs = SparseVec::new(n);
                rhs.set_unit(seed);
                let mut dense = rhs.clone();
                let reach = &mut f.eta_reach;
                let sparse = if transpose {
                    reach.collect::<true>(&rhs, &f.pf_pivot_index, &f.pf_start, &f.pf_index)
                } else {
                    reach.collect::<false>(&rhs, &f.pf_pivot_index, &f.pf_start, &f.pf_index)
                };
                assert_eq!(sparse, seed != 200);
                if sparse {
                    assert_eq!(reach.steps, [1, 62, 63, 64, 65, 129]);
                }
                if transpose {
                    f.btran(&mut rhs, 0.0);
                    f.btran(&mut dense, 1.0);
                } else {
                    f.ftran(&mut rhs, 0.0);
                    f.ftran(&mut dense, 1.0);
                }
                assert_same_solution(&rhs, &dense);
                assert!(
                    rhs.array
                        .iter()
                        .zip(&dense.array)
                        .all(|(x, y)| x.to_bits() == y.to_bits())
                );
            }
        }
    }

    #[test]
    fn singular_tail_replaces_all_and_only_missing_directions() {
        let n = 65;
        let starts = (0..=n).collect();
        let rows = (0..n).collect();
        let values = (0..n)
            .map(|i| if i % 3 == 0 { 2.0 } else { PIVOT_ABS_TOL / 2.0 })
            .collect();
        let matrix = SparseMatrix::from_csc(n, n, starts, rows, values);
        let mut basis: Vec<_> = (0..n).collect();
        let mut nonbasic: Vec<_> = (n..2 * n).collect();
        let mut inverse: Vec<_> = (0..2 * n)
            .map(|i| if i < n { -1 } else { (i - n) as i32 })
            .collect();
        let mut f = LuFactor::new(n);
        assert_eq!(
            f.build(&matrix, &mut basis, &mut nonbasic, &mut inverse)
                .unwrap(),
            43
        );
        for r in 0..n {
            if r % 3 == 0 {
                assert_eq!((basis[r], nonbasic[r]), (r, n + r));
            } else {
                assert_eq!((basis[r], nonbasic[r]), (n + r, r));
            }
            assert_eq!((inverse[basis[r]], inverse[nonbasic[r]]), (-1, r as i32));
        }
        verify_all_modes(&mut f, &matrix, &basis, &mut Rng(19), 1e-14);
    }

    #[test]
    fn converging_dfs_branches_match_dense_rounding_before_division() {
        let n = 128;
        let mut f = LuFactor::new(n);
        let matrix = SparseMatrix::from_csc(n, 0, vec![0], vec![], vec![]);
        f.build(&matrix, &mut (0..n).collect::<Vec<_>>(), &mut [], &mut [])
            .unwrap();
        for k in 0..n {
            f.u_pivot_lookup[k] = k as u32;
            f.u_pivot_index[k] = k as i32;
            f.u_start[k] = f.u_index.len();
            // U has fan-in at row 0, U^T has fan-in at row 7.
            match k {
                1..=3 => {
                    f.u_index.push(0);
                    f.u_value.push([1.0, -1e16, 1e16][k - 1]);
                }
                7 => {
                    f.u_index.extend([4, 5, 6]);
                    f.u_value.extend([1e16, -1e16, 1.0]);
                }
                _ => {}
            }
            f.u_lastp[k] = f.u_index.len();
        }
        for k in [0, 7] {
            f.u_pivot_value[k] = 2.0_f64.powi(-30);
            f.u_pivot_inv[k] = 2.0_f64.powi(30);
        }
        f.build_ur();
        for (transpose, seeds, target) in [(false, [3, 1, 2], 0), (true, [4, 6, 5], 7)] {
            let mut rhs = SparseVec::new(n);
            for seed in seeds {
                rhs.index[rhs.count] = seed;
                rhs.count += 1;
                rhs.array[seed] = 1.0;
            }
            let mut dense = rhs.clone();
            if transpose {
                f.btran(&mut rhs, 0.0);
                f.btran(&mut dense, 1.0);
            } else {
                f.ftran(&mut rhs, 0.0);
                f.ftran(&mut dense, 1.0);
            }
            assert_same_solution(&rhs, &dense);
            assert_eq!(rhs.array[target].to_bits(), (-2.0_f64.powi(30)).to_bits());
        }
    }

    #[test]
    fn wide_triangular_pivot_abandons_reach_before_visiting_children() {
        let n = 128;
        let lookup: Vec<_> = (0..n as u32).collect();
        let edges = &lookup[1..];
        let values = vec![0.25; edges.len()];
        let mut starts = vec![edges.len(); n + 1];
        starts[0] = 0;
        let file = || TriangularFile {
            lookup: &lookup,
            start: &starts,
            end: &starts[1..],
            index: edges,
            value: &values,
        };
        let mut reach = TriangularReach::default();
        let mut rhs = SparseVec::new(n);
        rhs.set_unit(0);
        assert!(!reach.solve::<true>(file(), None, &mut rhs, 8));
        assert!(reach.stack.is_empty() && reach.postorder.capacity() == 0);
        assert!(rhs.marks.iter().all(|&m| m == 0));
        assert_eq!(&rhs.index[..rhs.count], &[0]);
        assert_eq!(rhs.array[0], 1.0);
        assert!(rhs.array[1..].iter().all(|&x| x == 0.0));

        // A second solve on independent leaves needs no DFS scratch, even
        // when diagonal scaling underflows and removes a seed from support.
        rhs.clear();
        rhs.index[..3].copy_from_slice(&[2, 3, 4]);
        rhs.count = 3;
        rhs.array[2..5].copy_from_slice(&[1.0, f64::from_bits(1), -2.0]);
        assert!(reach.solve::<true>(file(), Some(&vec![0.5; n]), &mut rhs, 8));
        assert_eq!(&rhs.index[..rhs.count], &[4, 2]);
        assert_eq!(&rhs.array[2..5], &[0.5, 0.0, -1.0]);
        assert_eq!(reach.postorder.capacity(), 0);
    }

    #[test]
    fn singleton_rhs_switches_to_dense_inside_triangular_reach() {
        // A bidiagonal matrix and its transpose each expand a unit RHS to n entries.
        let n = 128;
        let mut rows = Vec::new();
        let mut values = Vec::new();
        let mut starts = vec![0];
        for c in 0..n {
            if c > 0 {
                rows.push(c - 1);
                values.push(-0.5);
            }
            rows.push(c);
            values.push(1.0);
            starts.push(rows.len());
        }
        let matrix = SparseMatrix::from_csc(n, n, starts, rows, values);
        let mut f = LuFactor::new(n);
        f.build(&matrix, &mut (0..n).collect::<Vec<_>>(), &mut [], &mut [])
            .unwrap();
        assert!(f.ws.col_rows.is_empty() && f.ws.row_cols.is_empty());
        for transpose in [false, true] {
            let mut rhs = SparseVec::new(n);
            rhs.set_unit(if transpose { 0 } else { n - 1 });
            let mut dense = rhs.clone();
            if transpose {
                f.btran(&mut rhs, 0.0);
                f.btran(&mut dense, 1.0);
            } else {
                f.ftran(&mut rhs, 0.0);
                f.ftran(&mut dense, 1.0);
            }
            assert_eq!(rhs.count, n);
            assert_same_solution(&rhs, &dense);
            for (i, &value) in rhs.array.iter().enumerate() {
                let distance = if transpose { i } else { n - 1 - i };
                assert_eq!(value.to_bits(), 0.5_f64.powi(distance as i32).to_bits());
            }
        }
    }

    #[test]
    fn singleton_peel_preserves_sub_tolerance_coefficients_before_division() {
        let d = 2.0_f64.powi(-30);
        let small = 2.0_f64.powi(-52);
        let matrix = SparseMatrix::from_csc(2, 2, vec![0, 1, 3], vec![0, 0, 1], vec![d, small, d]);
        let mut f = LuFactor::new(2);
        f.build(&matrix, &mut [0, 1], &mut [], &mut []).unwrap();
        f.hyper_current_density = 1.0;
        for history in [0.0, 1.0] {
            let mut rhs = SparseVec::new(2);
            rhs.set_unit(1);
            f.ftran(&mut rhs, history);
            assert_eq!(rhs.array, [-small / (d * d), 1.0 / d]);
            rhs.set_unit(0);
            f.btran(&mut rhs, history);
            assert_eq!(rhs.array, [1.0 / d, -small / (d * d)]);
        }
    }

    #[test]
    fn markowitz_keeps_a_tiny_multiplier_that_later_cancels_a_unit() {
        let tiny = 2.0_f64.powi(-50);
        let matrix = SparseMatrix::from_csc(
            2,
            2,
            vec![0, 2, 4],
            vec![0, 1, 0, 1],
            vec![1.0, 1.0, tiny, 1.0],
        );
        let mut f = LuFactor::new(2);
        f.build(&matrix, &mut [0, 1], &mut [], &mut []).unwrap();
        assert!(f.l_value.contains(&tiny));
        let mut rhs = SparseVec::new(2);
        copy_solve_rhs(&mut rhs, &[1.0, 1.0 / tiny]);
        f.ftran(&mut rhs, 1.0);
        assert_eq!(rhs.array, [0.0, 1.0 / tiny]);
    }

    struct Rng(u64);
    impl Rng {
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            x.wrapping_mul(0x2545F4914F6CDD1D)
        }
        fn next_f64(&mut self) -> f64 {
            ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
        }
        fn next_usize(&mut self, bound: usize) -> usize {
            (self.next_u64() as usize) % bound
        }
    }

    /// Compute `y = B * x` directly from `matrix` and `base_index`.
    fn matvec_b(matrix: &SparseMatrix, base_index: &[usize], x: &[f64]) -> Vec<f64> {
        let m = matrix.num_row;
        let mut y = vec![0.0; m];
        for (j, &col) in base_index.iter().enumerate() {
            matrix.axpy_col(col, x[j], &mut y);
        }
        y
    }

    /// Compute `y = B^T * x` directly from `matrix` and `base_index`.
    fn matvec_bt(matrix: &SparseMatrix, base_index: &[usize], x: &[f64]) -> Vec<f64> {
        let m = matrix.num_row;
        let mut y = vec![0.0; m];
        for (j, &col) in base_index.iter().enumerate() {
            if col < matrix.num_col {
                let mut dot = 0.0;
                for k in matrix.a_start[col]..matrix.a_start[col + 1] {
                    dot += matrix.a_value[k] * x[matrix.a_index[k] as usize];
                }
                y[j] = dot;
            } else {
                y[j] = x[col - matrix.num_col];
            }
        }
        y
    }

    fn verify_all_modes(
        factor: &mut LuFactor,
        matrix: &SparseMatrix,
        base_index: &[usize],
        rng: &mut Rng,
        tol: f64,
    ) {
        let m = matrix.num_row;
        // Test across all 3 dispatch modes:
        // 0.0 -> hyper-sparse (with 1-entry RHS), 0.2 -> sparse, 1.0 -> dense.
        let modes = [(0.0, true), (0.2, false), (1.0, false)];

        for &(hist_dens, single_entry) in &modes {
            // FTRAN check: B * ftran(b) == b
            let mut b = vec![0.0; m];
            if single_entry {
                let idx = rng.next_usize(m);
                b[idx] = 2.0 * rng.next_f64() - 1.0;
                if b[idx].abs() < 0.1 {
                    b[idx] = 1.0;
                }
            } else {
                for v in &mut b {
                    *v = 2.0 * rng.next_f64() - 1.0;
                }
            }
            let mut rhs = SparseVec::new(m);
            rhs.copy_from_slice(&b);
            factor.ftran(&mut rhs, hist_dens);

            // Check marks are clean and index matches nonzeros exactly.
            assert!(rhs.marks.iter().all(|&mk| mk == 0));
            let mut seen = vec![false; m];
            for k in 0..rhs.count {
                let idx = rhs.index[k];
                assert!(!seen[idx], "Duplicate index {} in FTRAN result", idx);
                seen[idx] = true;
                assert_ne!(rhs.array[idx], 0.0);
            }
            for i in 0..m {
                if !seen[i] {
                    assert_eq!(rhs.array[i], 0.0, "Unclean zero at {} in FTRAN", i);
                }
            }
            let bx = matvec_b(matrix, base_index, &rhs.array);
            let mut max_err = 0.0f64;
            for i in 0..m {
                max_err = max_err.max((bx[i] - b[i]).abs());
            }
            assert!(
                max_err < tol,
                "FTRAN residual {:e} >= {:e} (hist_dens={})",
                max_err,
                tol,
                hist_dens
            );

            // BTRAN check: B^T * btran(c) == c
            let mut c = vec![0.0; m];
            if single_entry {
                let idx = rng.next_usize(m);
                c[idx] = 2.0 * rng.next_f64() - 1.0;
                if c[idx].abs() < 0.1 {
                    c[idx] = 1.0;
                }
            } else {
                for v in &mut c {
                    *v = 2.0 * rng.next_f64() - 1.0;
                }
            }
            rhs.clear();
            rhs.copy_from_slice(&c);
            factor.btran(&mut rhs, hist_dens);

            assert!(rhs.marks.iter().all(|&mk| mk == 0));
            let mut seen = vec![false; m];
            for k in 0..rhs.count {
                let idx = rhs.index[k];
                assert!(!seen[idx], "Duplicate index {} in BTRAN result", idx);
                seen[idx] = true;
                assert_ne!(rhs.array[idx], 0.0);
            }
            for i in 0..m {
                if !seen[i] {
                    assert_eq!(rhs.array[i], 0.0, "Unclean zero at {} in BTRAN", i);
                }
            }
            let bty = matvec_bt(matrix, base_index, &rhs.array);
            let mut max_err_bt = 0.0f64;
            for i in 0..m {
                max_err_bt = max_err_bt.max((bty[i] - c[i]).abs());
            }
            assert!(
                max_err_bt < tol,
                "BTRAN residual {:e} >= {:e} (hist_dens={})",
                max_err_bt,
                tol,
                hist_dens
            );
        }
    }

    #[test]
    fn changed_column_maximum_restores_eligible_rows_in_bucket_order() {
        let mut buckets = DegreeBuckets::default();
        buckets.reset(4, 4);
        for row in [1, 3, 0, 2] {
            buckets.insert(row, 1);
        }
        let degrees = [1; 4];
        let rows = vec![vec![0, 1, 2, 3], vec![], vec![], vec![]];
        let values = vec![vec![1.0, 2.0, 64.0, 1.0], vec![], vec![], vec![]];
        let mut index = EligibleRows::new(
            &buckets,
            &degrees,
            &rows,
            &values,
            &[64.0, 0.0, 0.0, 0.0],
            &[0, 1, 1, 1],
            PIVOT_ABS_TOL,
            0.5,
            &mut DeadlineClock::new(None),
        )
        .unwrap();
        assert!(candidate_rows(&buckets, Some(&index), 1).eq([2]));
        index.column::<false>(&rows[0], &values[0], 64.0, &degrees);
        index.column::<true>(&rows[0], &[1.0, 2.0, 0.001, 1.0], 2.0, &degrees);
        let mut restored: Vec<u32> = candidate_rows(&buckets, Some(&index), 1).collect();
        restored.sort_unstable();
        assert_eq!(restored, [0, 1, 3]);
    }

    #[test]
    fn rejected_singletons_do_not_starve_a_large_nonsingular_core() {
        let n = 100_000;
        let valid = n / 2;
        let mut starts = vec![0];
        let mut rows = Vec::new();
        let mut values = Vec::new();
        for c in 0..n {
            if c < valid {
                rows.extend([c, c ^ 1]);
                values.extend([2.0, 1.0]);
            } else {
                rows.push(c);
                values.push(PIVOT_ABS_TOL / 2.0);
            }
            starts.push(rows.len());
        }
        let matrix = SparseMatrix::from_csc(n, n, starts, rows, values);
        let mut factor = LuFactor::new(n);
        let mut basis: Vec<_> = (0..n).collect();
        let mut nonbasis: Vec<_> = (n..2 * n).collect();
        let mut inverse: Vec<_> = (0..2 * n)
            .map(|i| if i < n { -1 } else { (i - n) as i32 })
            .collect();
        // Rechecking 50k rejected rows before each of the good pivots used
        // to require billions of probes. Allow ample margin for a loaded host.
        let end = Instant::now() + std::time::Duration::from_secs(10);
        assert_eq!(
            factor.build_with_deadline(&matrix, &mut basis, &mut nonbasis, &mut inverse, Some(end)),
            Ok(n - valid)
        );
        for (r, &var) in basis.iter().enumerate() {
            assert_eq!(var, if r < valid { r } else { n + r });
            assert_eq!((inverse[var], inverse[nonbasis[r]]), (-1, r as i32));
        }
        for transpose in [false, true] {
            let b: Vec<_> = (0..n).map(|i| if i < valid { 3.0 } else { 1.0 }).collect();
            let mut rhs = SparseVec::new(n);
            rhs.copy_from_slice(&b);
            if transpose {
                factor.btran(&mut rhs, 1.0);
            } else {
                factor.ftran(&mut rhs, 1.0);
            }
            assert!(rhs.array.iter().all(|&v| v.to_bits() == 1.0f64.to_bits()));
        }
    }

    #[test]
    fn dense_front_cancellation_marks_only_the_duplicate_column_singular() {
        let n = 96;
        let starts = (0..=n).map(|c| c * n).collect();
        let rows = (0..n).flat_map(|_| 0..n).collect();
        let values = (0..n)
            .flat_map(|c| (0..n).map(move |r| if r == c.max(1) { 2.0 } else { 1.0 / 1024.0 }))
            .collect();
        let matrix = SparseMatrix::from_csc(n, n, starts, rows, values);
        let mut basis: Vec<_> = (0..n).collect();
        let mut factor = LuFactor::new(n);
        factor.tighten_pivot_threshold();
        assert_eq!(factor.build(&matrix, &mut basis, &mut [], &mut []), Ok(1));
        assert_eq!(basis.iter().filter(|&&v| v >= n).count(), 1);
        assert!(basis[0] >= n || basis[1] >= n);
        verify_all_modes(&mut factor, &matrix, &basis, &mut Rng(7), 1e-12);
    }

    #[test]
    fn large_banded_basis_with_dense_schur_tail() {
        let n = 65_536usize;
        let tail = n - 256;
        let mut starts = vec![0];
        let mut rows = Vec::new();
        let mut values = Vec::new();
        for c in 0..n {
            // The band crosses the block boundary. Missing second diagonals
            // fill in during elimination and no singleton can peel initially.
            let first = tail.min(c.saturating_sub(3));
            let end = if c >= tail { n } else { (c + 4).min(n) };
            for r in first..end {
                if (c < tail || r < tail) && r.abs_diff(c) == 2 {
                    continue;
                }
                rows.push(r);
                values.push(if r == c {
                    4.0
                } else {
                    ((r + 3 * c) % 7 + 1) as f64 / 1024.0
                });
            }
            starts.push(rows.len());
        }
        let matrix = SparseMatrix::from_csc(n, n, starts, rows, values);
        let mut factor = LuFactor::new(n);
        let mut basis: Vec<_> = (0..n).collect();
        let start = Instant::now();
        let deadline = start + std::time::Duration::from_secs(10);
        assert_eq!(
            factor.build_with_deadline(&matrix, &mut basis, &mut [], &mut [], Some(deadline)),
            Ok(0)
        );
        eprintln!(
            "factor {:?}, input {}, L {}, U {}",
            start.elapsed(),
            matrix.a_value.len(),
            factor.l_value.len(),
            factor.u_value.len()
        );
        assert_eq!(
            (factor.l_index.len(), factor.u_index.len()),
            (228_479, 228_479)
        );
        let b: Vec<_> = (0..n).map(|i| (i % 31) as f64 / 16.0 - 1.0).collect();
        // Verify both FTRAN and BTRAN residuals and deterministic repeatability.
        let mut factor2 = LuFactor::new(n);
        let mut basis2: Vec<_> = (0..n).collect();
        assert_eq!(
            factor2.build_with_deadline(&matrix, &mut basis2, &mut [], &mut [], Some(deadline)),
            Ok(0)
        );
        for transpose in [false, true] {
            let mut rhs = SparseVec::new(n);
            rhs.copy_from_slice(&b);
            let mut rhs2 = SparseVec::new(n);
            rhs2.copy_from_slice(&b);
            let product = if transpose {
                factor.btran(&mut rhs, 1.0);
                factor2.btran(&mut rhs2, 1.0);
                matvec_bt(&matrix, &basis, &rhs.array)
            } else {
                factor.ftran(&mut rhs, 1.0);
                factor2.ftran(&mut rhs2, 1.0);
                matvec_b(&matrix, &basis, &rhs.array)
            };
            let residual = product
                .iter()
                .zip(&b)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f64, f64::max);
            assert!(product.iter().all(|v| v.is_finite()));
            assert_eq!(rhs.array, rhs2.array);
            assert!(residual < 1e-12);
        }
    }

    #[test]
    fn test_sparse_50x50_lu_and_20_ft_updates() {
        let m = 50usize;
        let n = 100usize; // 50 initial basic structural cols + 50 candidate entering cols
        let mut rng = Rng(0xDEADBEEF_CAFEBABE);

        // Build a random sparse m x n matrix where the first m columns are diagonally dominant
        // (with permuted rows to stress nontrivial Q permutation too!).
        let mut perm: Vec<usize> = (0..m).collect();
        for i in (1..m).rev() {
            let j = rng.next_usize(i + 1);
            perm.swap(i, j);
        }

        let mut a_start = Vec::with_capacity(n + 1);
        let mut a_index = Vec::new();
        let mut a_value = Vec::new();
        a_start.push(0);

        for c in 0..n {
            let mut entries: Vec<(usize, f64)> = Vec::new();
            let diag_row = perm[c % m];
            entries.push((diag_row, 5.0 + 3.0 * rng.next_f64()));
            // Add 3..6 random off-diagonal nonzeros.
            let extra = 3 + rng.next_usize(4);
            for _ in 0..extra {
                let r = rng.next_usize(m);
                if !entries.iter().any(|&(er, _)| er == r) {
                    let v = (2.0 * rng.next_f64() - 1.0) * 1.5;
                    if v.abs() > 0.05 {
                        entries.push((r, v));
                    }
                }
            }
            entries.sort_by_key(|&(r, _)| r);
            for (r, v) in entries {
                a_index.push(r);
                a_value.push(v);
            }
            a_start.push(a_index.len());
        }

        let matrix = SparseMatrix::from_csc(m, n, a_start, a_index, a_value);
        let mut base_index: Vec<usize> = (0..m).collect();
        let mut nonbase_index: Vec<usize> = (m..n).chain(n..(n + m)).collect();
        let mut inverse_nonbase = vec![-1i32; n + m];
        for (pos, &col) in nonbase_index.iter().enumerate() {
            inverse_nonbase[col] = pos as i32;
        }

        let mut factor = LuFactor::new(m);
        let sing = factor
            .build(
                &matrix,
                &mut base_index,
                &mut nonbase_index,
                &mut inverse_nonbase,
            )
            .expect("LU build should succeed");
        assert_eq!(sing, 0);

        // Verify initial LU factorization across all 3 dispatch modes to < 1e-11.
        verify_all_modes(&mut factor, &matrix, &base_index, &mut rng, 1e-11);

        // Perform 20 consecutive Forrest-Tomlin updates replacing random columns.
        let mut aq = SparseVec::new(m);
        let mut completed_updates = 0usize;
        let mut cand_idx = 0usize;
        while completed_updates < 20 {
            let entering_col = m + (cand_idx % (n - m));
            cand_idx += 1;
            let row_out = rng.next_usize(m);

            // Check that the entering column has a well-conditioned pivot in row_out.
            matrix.collect_col(entering_col, &mut aq);
            factor.ftran(&mut aq, 0.05);
            if aq.array[row_out].abs() < 0.1 {
                continue;
            }

            // Perform FT update with raw entering column.
            matrix.collect_col(entering_col, &mut aq);
            factor
                .update(&mut aq, row_out)
                .expect("FT update should succeed for non-singular pivot");
            base_index[row_out] = entering_col;
            completed_updates += 1;

            verify_all_modes(&mut factor, &matrix, &base_index, &mut rng, 1e-10);
        }
    }

    #[test]
    fn test_singular_basis_replacement() {
        // 4x4 matrix where col 2 == col 0 (rank 3).
        let m = 4;
        let n = 4;
        let a_start = vec![0, 2, 4, 6, 8];
        let a_index = vec![0, 1, 1, 2, 0, 1, 2, 3];
        let a_value = vec![2.0, 1.0, 3.0, 1.0, 2.0, 1.0, 1.0, 4.0];
        let matrix = SparseMatrix::from_csc(m, n, a_start, a_index, a_value);

        let mut base_index = vec![0, 1, 2, 3];
        let mut nonbase_index = vec![4, 5, 6, 7];
        let mut inverse_nonbase = vec![-1, -1, -1, -1, 0, 1, 2, 3];

        let mut factor = LuFactor::new(m);
        let sing = factor
            .build(
                &matrix,
                &mut base_index,
                &mut nonbase_index,
                &mut inverse_nonbase,
            )
            .expect("Singular build should repair basis");
        assert_eq!(sing, 1);

        let mut rng = Rng(12345);
        verify_all_modes(&mut factor, &matrix, &base_index, &mut rng, 1e-11);
    }

    #[test]
    fn dense_schur_handles_rank_deficient_core_and_exact_solves() {
        // 24x24 dense block (>= 16 triggers factor_dense_schur) with two
        // linearly dependent columns replaced cleanly by unit slacks.
        let m = 24usize;
        let mut a_start = vec![0usize];
        let mut a_index = Vec::new();
        let mut a_value = Vec::new();
        for c in 0..m {
            for r in 0..m {
                let v = if c == m - 2 {
                    if r == 0 { 10.0 } else { 1.0 / ((r + 2) as f64) }
                } else if c == m - 1 {
                    if r == 1 { 10.0 } else { 1.0 / ((r + 3) as f64) }
                } else if r == c {
                    10.0
                } else {
                    1.0 / ((r + c + 2) as f64)
                };
                a_index.push(r);
                a_value.push(v);
            }
            a_start.push(a_index.len());
        }
        let matrix = SparseMatrix::from_csc(m, m, a_start, a_index, a_value);
        let mut factor = LuFactor::new(m);
        let mut base_index: Vec<usize> = (0..m).collect();
        let mut nonbase_index: Vec<usize> = (m..2 * m).collect();
        let mut inverse_nonbase: Vec<i32> = (0..2 * m)
            .map(|j| if j < m { -1 } else { (j - m) as i32 })
            .collect();
        let singular = factor
            .build(
                &matrix,
                &mut base_index,
                &mut nonbase_index,
                &mut inverse_nonbase,
            )
            .expect("dense Schur LU must succeed on rank-deficient core");
        assert_eq!(singular, 2);
        assert_eq!(factor.singular_replacements().len(), 2);

        let b: Vec<f64> = (0..m).map(|i| (i as f64) * 0.25 - 2.0).collect();
        for transpose in [false, true] {
            let mut rhs = SparseVec::new(m);
            rhs.copy_from_slice(&b);
            let prod = if transpose {
                factor.btran(&mut rhs, 1.0);
                matvec_bt(&matrix, &base_index, &rhs.array)
            } else {
                factor.ftran(&mut rhs, 1.0);
                matvec_b(&matrix, &base_index, &rhs.array)
            };
            let err = prod
                .iter()
                .zip(&b)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0_f64, f64::max);
            assert!(err < 1e-11, "transpose={transpose} residual={err:e}");
        }
    }

    #[test]
    fn dense_schur_blocked_gemm_handles_rank_deficient_panels() {
        // 160x160 dense block (>= 96 triggers blocked GEMM with nb=32 across 5 panels)
        // with three linearly dependent columns in panel 0 (col 5 == col 0),
        // panel 2 (col 70 == col 10), and the trailing panel (col 155 == col 12).
        let m = 160usize;
        let mut a_start = vec![0usize];
        let mut a_index = Vec::new();
        let mut a_value = Vec::new();
        let entry = |r: usize, c: usize| -> f64 {
            if r == c {
                20.0 + (c as f64) * 0.01
            } else {
                1.0 / ((r + c + 2) as f64)
            }
        };
        for c in 0..m {
            let src_c = match c {
                5 => 0,
                70 => 10,
                155 => 12,
                _ => c,
            };
            for r in 0..m {
                a_index.push(r);
                a_value.push(entry(r, src_c));
            }
            a_start.push(a_index.len());
        }
        let matrix = SparseMatrix::from_csc(m, m, a_start, a_index, a_value);
        let mut factor = LuFactor::new(m);
        let mut base_index: Vec<usize> = (0..m).collect();
        let mut nonbase_index: Vec<usize> = (m..2 * m).collect();
        let mut inverse_nonbase: Vec<i32> = (0..2 * m)
            .map(|j| if j < m { -1 } else { (j - m) as i32 })
            .collect();
        let singular = factor
            .build(
                &matrix,
                &mut base_index,
                &mut nonbase_index,
                &mut inverse_nonbase,
            )
            .expect("blocked dense Schur LU must succeed on rank-deficient core");
        assert_eq!(singular, 3);
        assert_eq!(factor.singular_replacements().len(), 3);

        let b: Vec<f64> = (0..m).map(|i| ((i * 7) % 19) as f64 * 0.1 - 0.9).collect();
        for transpose in [false, true] {
            let mut rhs = SparseVec::new(m);
            rhs.copy_from_slice(&b);
            let prod = if transpose {
                factor.btran(&mut rhs, 1.0);
                matvec_bt(&matrix, &base_index, &rhs.array)
            } else {
                factor.ftran(&mut rhs, 1.0);
                matvec_b(&matrix, &base_index, &rhs.array)
            };
            let err = prod
                .iter()
                .zip(&b)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0_f64, f64::max);
            assert!(err < 1e-11, "transpose={transpose} residual={err:e}");
        }
    }

    #[test]
    #[ignore = "local kernel timing"]
    fn bench_dense_schur_lu() {
        for &(m, iters) in &[(64usize, 40usize), (128, 15), (256, 5), (512, 3), (1024, 2)] {
            let mut a_start = vec![0usize; m + 1];
            let mut a_index = Vec::with_capacity(m * m);
            let mut a_value = Vec::with_capacity(m * m);
            let mut rng = Rng(0x1234_5678_9abc_def0 ^ (m as u64));
            for c in 0..m {
                for r in 0..m {
                    a_index.push(r);
                    let v = if r == c {
                        (m as f64) * 0.5 + 1.0
                    } else {
                        rng.next_f64() - 0.5
                    };
                    a_value.push(v);
                }
                a_start[c + 1] = a_index.len();
            }
            let matrix = SparseMatrix::from_csc(m, m, a_start, a_index, a_value);
            let mut factor = LuFactor::new(m);
            let mut basis: Vec<usize> = (0..m).collect();
            // Warmup
            assert_eq!(factor.build(&matrix, &mut basis, &mut [], &mut []), Ok(0));
            let mut best_ms = f64::INFINITY;
            for _ in 0..iters {
                basis.iter_mut().enumerate().for_each(|(i, b)| *b = i);
                let t0 = Instant::now();
                assert_eq!(factor.build(&matrix, &mut basis, &mut [], &mut []), Ok(0));
                best_ms = best_ms.min(t0.elapsed().as_secs_f64() * 1e3);
            }
            eprintln!("dense_schur m={m:4}: best={best_ms:8.3} ms");
        }
    }
}

#[cfg(test)]
mod hypersparse_tests;
