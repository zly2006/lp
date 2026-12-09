//! Sparse Markowitz LU factorization with Forrest-Tomlin updates
//! and three-tier (hyper-sparse DFS / sparse / dense) FTRAN & BTRAN.

use std::collections::BTreeSet;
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

// During zero-fill column peeling the active entries still have their CSC values.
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
    // L column-wise (unit lower triangular, strictly below diagonal in pivot order)
    pub l_pivot_index: Vec<u32>,
    pub l_pivot_lookup: Vec<u32>,
    pub l_start: Vec<usize>,
    pub l_index: Vec<u32>,
    pub l_value: Vec<f64>,
    // LR row-wise (transpose of L, indexed by pivot step k = l_pivot_lookup[row])
    pub lr_start: Vec<usize>,
    pub lr_index: Vec<u32>,
    pub lr_value: Vec<f64>,
    // U column-wise & UR row-wise (strictly above diagonal in pivot order)
    pub u_pivot_index: Vec<i32>, // -1 if deleted by FT update
    pub u_pivot_lookup: Vec<u32>,
    pub u_pivot_value: Vec<f64>,
    u_pivot_inv: Vec<f64>,
    u_meta: Vec<UPivMeta>,
    l_nonempty: Vec<TriangularSpan>,
    lr_nonempty: Vec<TriangularSpan>,
    u_col_nontrivial: Vec<u32>,
    u_col_stale: usize,
    // FT can add an edge to any earlier UR row. Keep its traversal in pivot order.
    ur_nontrivial: PivotRows,
    pub u_start: Vec<usize>,
    pub u_lastp: Vec<usize>,
    pub u_index: Vec<u32>,
    pub u_value: Vec<f64>,
    pub ur_start: Vec<usize>,
    pub ur_lastp: Vec<usize>,
    pub ur_index: Vec<u32>,
    pub ur_value: Vec<f64>,
    // Forrest-Tomlin row-ETA updates: B = L * T_0^-1 ... T_{k-1}^-1 * U * Q
    pub pf_pivot_index: Vec<u32>,
    pub pf_start: Vec<usize>,
    pub pf_index: Vec<u32>,
    pub pf_value: Vec<f64>,
    eta_reach: EtaReach,
    relative_pivot_tol: f64,
    abs_pivot_tol: f64,
    // Dispatch thresholds
    pub hyper_current_density: f64,
    pub hyper_history_density: f64,
    pub dense_vector_density: f64,
    pub half_sparsity_density: f64,
    // Scratch for hyper-sparse DFS
    reach: TriangularReach,
    // Column permutation Q between basis slot j and pivot row r:
    // Q e_j = e_{col_to_row[j]}, Q^T e_r = e_{row_to_col[r]}
    col_to_row: Vec<u32>,
    row_to_col: Vec<u32>,
    has_col_perm: bool,
    // Exclusive end capacity per UR row for O(1) amortized in-place FT appends
    ur_cap: Vec<usize>,
    // Scratch buffers for permutations and FT updates
    perm_idx: Vec<u32>,
    perm_val: Vec<f64>,
    ft_eta: SparseVec,
    // Persistent reusable workspaces for Markowitz LU `build()`, `build_lr()`, `build_ur()`
    ws_col_rows: Vec<Vec<u32>>,
    ws_col_vals: Vec<Vec<f64>>,
    ws_row_cols: Vec<Vec<u32>>,
    ws_u_col_rows: Vec<Vec<u32>>,
    ws_u_col_vals: Vec<Vec<f64>>,
    ws_col_deg: Vec<u32>,
    ws_col_max: Vec<f64>,
    ws_row_deg: Vec<u32>,
    ws_col_buckets: DegreeBuckets,
    ws_row_buckets: DegreeBuckets,
    ws_row_pivoted: Vec<u8>,
    ws_col_pivoted: Vec<u8>,
    ws_work_pos: Vec<u32>,
    ws_sing_queue: Vec<u32>,
    ws_row_incidence: Vec<u32>,
    ws_piv_row: Vec<u32>,
    ws_counts: Vec<usize>,
    ws_pos: Vec<usize>,
    ws_singular_replacements: Vec<(usize, usize)>,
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

// FT appends and removals can toggle any UR row. Group 64 adjacent pivot
// steps in one word and 64 words in one summary word (4096 steps/u64) so
// dense sweeps stream bits in L1 cache with zero heap pointer chasing, while
// an almost-identity factor still visits only nonempty groups.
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
        // Independent branches commute until two updates meet at one row.
        // In that case use the dense pivot order to reproduce its rounding
        // even when large contributions cancel just before diagonal division.
        if cross_edge {
            let order = |pivot: &ReachPivot| {
                let step = pivot.step;
                if ASCENDING { !step } else { step }
            };
            if !self.postorder.is_sorted_by_key(order) {
                self.postorder.sort_unstable_by_key(order);
            }
        }
        let arr = rhs.array.as_mut_slice();
        let idx = rhs.index.as_mut_slice();
        let marks = rhs.marks.as_mut_slice();
        let f_value = file.value;
        let mut count = 0usize;
        // SAFETY: All pivot rows and edge targets are `< m`, `k < inv.len()`,
        // `pivot.end <= f_index.len() == f_value.len()`, and each row in `postorder` is distinct so `count <= m`.
        unsafe {
            if let Some(inv) = diagonal_inv {
                for pivot in self.postorder.iter().rev() {
                    let row = pivot.row as usize;
                    *marks.get_unchecked_mut(row) = 0;
                    let val = *arr.get_unchecked(row);
                    if val != 0.0 {
                        let k = pivot.step as usize;
                        let x = val * *inv.get_unchecked(k);
                        *arr.get_unchecked_mut(row) = x;
                        if x != 0.0 {
                            *idx.get_unchecked_mut(count) = row;
                            count += 1;
                            let start = pivot.start as usize;
                            let end = pivot.end as usize;
                            for t in start..end {
                                let target = *f_index.get_unchecked(t) as usize;
                                *arr.get_unchecked_mut(target) -= x * *f_value.get_unchecked(t);
                            }
                        }
                    }
                }
            } else {
                for pivot in self.postorder.iter().rev() {
                    let row = pivot.row as usize;
                    *marks.get_unchecked_mut(row) = 0;
                    let x = *arr.get_unchecked(row);
                    if x != 0.0 {
                        *idx.get_unchecked_mut(count) = row;
                        count += 1;
                        let start = pivot.start as usize;
                        let end = pivot.end as usize;
                        for t in start..end {
                            let target = *f_index.get_unchecked(t) as usize;
                            *arr.get_unchecked_mut(target) -= x * *f_value.get_unchecked(t);
                        }
                    }
                }
            }
        }
        rhs.count = count;
        true
    }
}

// In the time-ordered ETA graph, a nonzero on row r can activate later
// ETAs reading r (FTRAN), or earlier ETAs with pivot r (BTRAN). Incidence
// lists store only step numbers and links; the numeric files stay contiguous.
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

    // Follow only edges on the correct side of the originating ETA. A row
    // can be the pivot repeatedly, so visiting the physical row once would
    // miss dependencies. Each pending bit represents an ETA time instead.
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
                    63 - mask.leading_zeros()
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
            ws_col_rows: Vec::new(),
            ws_col_vals: Vec::new(),
            ws_row_cols: Vec::new(),
            ws_u_col_rows: Vec::new(),
            ws_u_col_vals: Vec::new(),
            ws_col_deg: vec![0; num_row],
            ws_col_max: Vec::new(),
            ws_row_deg: vec![0; num_row],
            ws_col_buckets: DegreeBuckets::default(),
            ws_row_buckets: DegreeBuckets::default(),
            ws_row_pivoted: vec![0; num_row],
            ws_col_pivoted: vec![0; num_row],
            ws_work_pos: vec![NONE_U32; num_row],
            ws_sing_queue: Vec::with_capacity(num_row),
            ws_row_incidence: Vec::new(),
            ws_piv_row: Vec::with_capacity(64),
            ws_counts: vec![0; num_row],
            ws_pos: vec![0; num_row],
            ws_singular_replacements: Vec::new(),
        }
    }

    pub(crate) fn singular_replacements(&self) -> &[(usize, usize)] {
        &self.ws_singular_replacements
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
        self.ws_singular_replacements.clear();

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

        // Borrow the workspaces so an interrupted build retains their allocations.
        let col_rows = &mut self.ws_col_rows;
        let col_vals = &mut self.ws_col_vals;
        let row_cols = &mut self.ws_row_cols;
        let u_col_rows = &mut self.ws_u_col_rows;
        let u_col_vals = &mut self.ws_u_col_vals;

        let col_deg = &mut self.ws_col_deg;
        let row_deg = &mut self.ws_row_deg;
        let col_buckets = &mut self.ws_col_buckets;
        let row_buckets = &mut self.ws_row_buckets;
        let row_pivoted = &mut self.ws_row_pivoted;
        let col_pivoted = &mut self.ws_col_pivoted;
        let work_pos = &mut self.ws_work_pos;
        let sing_queue = &mut self.ws_sing_queue;
        let piv_row = &mut self.ws_piv_row;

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
            self.ws_counts.resize(m + 1, 0);
            self.ws_counts[0] = 0;
            for r in 0..m {
                self.ws_counts[r + 1] = self.ws_counts[r] + row_deg[r] as usize;
            }
            let total_nnz = self.ws_counts[m];
            self.ws_pos.resize(m, 0);
            self.ws_pos.copy_from_slice(&self.ws_counts[..m]);
            if self.ws_row_incidence.len() < total_nnz {
                self.ws_row_incidence.resize(total_nnz, 0);
            }
            let ws_pos = self.ws_pos.as_mut_slice();
            let ws_inc = self.ws_row_incidence.as_mut_slice();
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

        // ---------------------------------------------------------------------
        // Phase A: Deferred-compaction column-singleton peeling (zero fill, no L entries).
        // Avoids O(nnz * m) linear scans on dense columns during triangular peeling!
        // ---------------------------------------------------------------------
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
                let Some((r_k, pivot_val)) = candidate.filter(|(_, v)| v.abs() >= self.abs_pivot_tol)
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
            let step_u32 = step as u32;

            self.l_pivot_index[step] = r_k;
            self.l_pivot_lookup[r_k_usize] = step_u32;
            self.u_pivot_index[step] = r_k as i32;
            self.u_pivot_lookup[r_k_usize] = step_u32;
            self.u_pivot_value[step] = pivot_val;
            self.u_pivot_inv[step] = 1.0 / pivot_val;
            self.col_to_row[c_k] = r_k;
            self.row_to_col[r_k_usize] = c_u32;
            if c_k != r_k_usize {
                self.has_col_perm = true;
            }

            self.u_start[step] = u_start;
            self.u_lastp[step] = self.u_index.len();

            // Empty L column.
            self.l_start[step + 1] = self.l_index.len();

            col_pivoted[c_k] = 1;
            row_pivoted[r_k_usize] = 1;
            col_deg[c_k] = 0;
            row_deg[r_k_usize] = 0;
            step += 1;

            // Decrement column degrees for active columns intersecting `r_k`.
            let incident = self.ws_counts[r_k_usize]..self.ws_counts[r_k_usize + 1];
            for &cc_u32 in &self.ws_row_incidence[incident] {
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

        // A peeled column has no entries in surviving rows. Their original
        // degrees and row incidence lists are therefore still valid here.
        let col_max = &mut self.ws_col_max;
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
                let incident = self.ws_counts[r]..self.ws_counts[r + 1];
                let &c_u32 = self.ws_row_incidence[incident]
                    .iter()
                    .find(|&&c| col_pivoted[c as usize] == 0)
                    .expect("singleton row has an active column");
                let c = c_u32 as usize;
                let column = BasisColumn::new(matrix, base_index[c]);
                let pivot = column.value_at(r_u32);
                if pivot.abs() < self.abs_pivot_tol {
                    continue;
                }
                // Removing a row singleton cannot change any other active
                // column, even if several candidates fail this threshold.
                if col_max[c] < 0.0 {
                    col_max[c] = column
                        .entries()
                        .filter(|&(i, _)| row_pivoted[i as usize] == 0)
                        .fold(0.0_f64, |largest, (_, v)| largest.max(v.abs()));
                }
                if pivot.abs() < self.relative_pivot_tol * col_max[c] {
                    continue;
                }

                self.l_pivot_index[step] = r_u32;
                self.l_pivot_lookup[r] = step as u32;
                self.u_pivot_index[step] = r_u32 as i32;
                self.u_pivot_lookup[r] = step as u32;
                self.u_pivot_value[step] = pivot;
                let inv = 1.0 / pivot;
                self.u_pivot_inv[step] = inv;
                self.col_to_row[c] = r_u32;
                self.row_to_col[r] = c_u32;
                self.has_col_perm |= c != r;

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
                // -------------------------------------------------------------
                // Phase C: Markowitz 2-core elimination with intrusive degree buckets.
                // -------------------------------------------------------------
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
                while step < m {
                    clock.check()?;
                    let remaining = m - step;
                    // 1. Choose pivot (r_k, c_k, pivot_val).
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
                            &mut clock,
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
                                &mut clock,
                            )?);
                            continue;
                        }
                        PivotSearch::Singular => {
                            // Rank deficiency: replace an unpivoted column with the slack of an unpivoted row.
                            // All entries are below the absolute threshold. Slack
                            // replacement can only delete entries from the core.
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
                                    self.ws_singular_replacements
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
                    let step_u32 = step as u32;

                    // 2. Record pivot metadata and permutation.
                    self.l_pivot_index[step] = r_k_u32;
                    self.l_pivot_lookup[r_k] = step_u32;
                    self.u_pivot_index[step] = r_k as i32;
                    self.u_pivot_lookup[r_k] = step_u32;
                    self.u_pivot_value[step] = pivot_val;
                    self.u_pivot_inv[step] = 1.0 / pivot_val;
                    self.col_to_row[c_k] = r_k_u32;
                    self.row_to_col[r_k] = c_k_u32;
                    if c_k != r_k {
                        self.has_col_perm = true;
                    }

                    // 3. Emit column `step` of U from `u_col_rows[c_k]`/`u_col_vals[c_k]`.
                    let u_s = self.u_index.len();
                    self.u_start[step] = u_s;
                    self.u_index.extend_from_slice(&u_col_rows[c_k]);
                    self.u_value.extend_from_slice(&u_col_vals[c_k]);
                    self.u_lastp[step] = self.u_index.len();
                    u_col_rows[c_k].clear();
                    u_col_vals[c_k].clear();

                    // 4. Remove c_k from column bucket and from row_cols of all its active rows.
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
                    let inv_piv = 1.0 / pivot_val;
                    {
                        let pcr = &col_rows[c_k];
                        let pcv = &col_vals[c_k];
                        for idx in 0..pcr.len() {
                            clock.check()?;
                            let i_u32 = pcr[idx];
                            let i = i_u32 as usize;
                            let val = pcv[idx];
                            // Remove c_k from row_cols[i].
                            if let Some(pos) = active_position(&row_cols[i], c_k_u32) {
                                row_cols[i].swap_remove(pos);
                                if i != r_k {
                                    let old_d = row_deg[i] as usize;
                                    row_buckets.remove(i_u32, old_d);
                                    let new_d = old_d - 1;
                                    row_deg[i] = new_d as u32;
                                    row_buckets.insert(i_u32, new_d);
                                    if let Some(index) = &mut eligible_rows {
                                        index.move_row(i_u32, old_d, new_d);
                                    }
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
                    }
                    let l_col_end = self.l_index.len();
                    // Pack once for a wide pivot front; smaller fronts stay sparse.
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

                    // 5. Remove r_k from row bucket and mark pivoted.
                    let r_deg = row_deg[r_k] as usize;
                    row_buckets.remove(r_k_u32, r_deg);
                    if let Some(index) = &mut eligible_rows {
                        index.move_row(r_k_u32, r_deg, 0);
                    }
                    row_deg[r_k] = 0;
                    row_pivoted[r_k] = 1;

                    // 6. Schur complement update on every remaining active column in row r_k.
                    // Swap instead of take+drop so `row_cols[r_k]` and `piv_row` keep their capacities!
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

                        // Extract and remove entry (r_k, u_val) from col_rows[c]/col_vals[c].
                        let mut u_val = 0.0;
                        if let Some(pos) = active_position(&col_rows[c], r_k_u32) {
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
                                            let old_rd = row_deg[i] as usize;
                                            row_buckets.remove(i_u32, old_rd);
                                            let new_rd = old_rd + 1;
                                            row_deg[i] = new_rd as u32;
                                            row_buckets.insert(i_u32, new_rd);
                                            if let Some(index) = &mut eligible_rows {
                                                index.move_row(i_u32, old_rd, new_rd);
                                            }
                                        }
                                    }

                                    for &r in cr.iter() {
                                        work_pos[r as usize] = NONE_U32;
                                    }
                                    col_max[c] = column_max(cv);
                                }

                                // Preserve swap-remove order on exact cancellations.
                                if cv.contains(&0.0) {
                                    let mut idx = 0usize;
                                    while idx < cr.len() {
                                        clock.check()?;
                                        let r_u32 = cr[idx];
                                        let r = r_u32 as usize;
                                        let v = cv[idx];
                                        if v == 0.0 {
                                            cr.swap_remove(idx);
                                            cv.swap_remove(idx);
                                            if let Some(rpos) = active_position(&row_cols[r], c_u32)
                                            {
                                                row_cols[r].swap_remove(rpos);
                                                let old_rd = row_deg[r] as usize;
                                                row_buckets.remove(r_u32, old_rd);
                                                let new_rd = old_rd - 1;
                                                row_deg[r] = new_rd as u32;
                                                row_buckets.insert(r_u32, new_rd);
                                                if let Some(index) = &mut eligible_rows {
                                                    index.move_row(r_u32, old_rd, new_rd);
                                                }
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
                        col_deg[c] = new_c_deg as u32;
                        if col_max[c] >= self.abs_pivot_tol {
                            col_buckets.insert(c_u32, new_c_deg);
                        }
                        if let Some(index) = &mut eligible_rows {
                            index.column::<true>(&col_rows[c], &col_vals[c], col_max[c], row_deg);
                        }
                    }

                    step += 1;
                }
            }
        }
        self.u_pivot_count = m;

        // 7. Build LR (row-wise transpose of L, indexed by pivot step k = l_pivot_lookup[row]).
        self.build_lr();

        // 8. Build UR (row-wise transpose of U, indexed by pivot step k = u_pivot_lookup[row])
        // with small extra slack per row for fast in-place FT updates.
        self.build_ur();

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

        self.ws_counts.resize(m, 0);
        self.ws_counts[..m].fill(0);
        let l_lookup = self.l_pivot_lookup.as_slice();
        let counts = self.ws_counts.as_mut_slice();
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
            let c = self.ws_counts[k];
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
        self.ws_pos.resize(m, 0);
        self.ws_pos[..m].copy_from_slice(&self.lr_start[..m]);

        let l_index = self.l_index.as_slice();
        let l_value = self.l_value.as_slice();
        let lr_index = self.lr_index.as_mut_slice();
        let lr_value = self.lr_value.as_mut_slice();
        let pos = self.ws_pos.as_mut_slice();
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
        self.ws_counts.resize(m, 0);
        self.ws_counts[..m].fill(0);
        let u_lookup = self.u_pivot_lookup.as_slice();
        let u_start = self.u_start.as_slice();
        let u_lastp = self.u_lastp.as_slice();
        let u_index = self.u_index.as_slice();
        let counts = self.ws_counts.as_mut_slice();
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
                let cnt = self.ws_counts[k];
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

    /// Solve `B x = rhs` in-place.
    pub fn ftran(&mut self, rhs: &mut SparseVec, history_density: f64) {
        if self.num_row == 0 || rhs.count == 0 {
            return;
        }
        let mode_l = self.choose_mode_first(rhs.density(), history_density);
        match mode_l {
            SolveMode::HyperSparse => self.ftran_l_hyper(rhs),
            SolveMode::Sparse => self.ftran_l_sparse(rhs),
            SolveMode::Dense => self.ftran_l_dense(rhs),
        }

        let maintain_index_in_ft = mode_l != SolveMode::Dense;
        self.ftran_ft(rhs, maintain_index_in_ft);

        let mode_u = if mode_l == SolveMode::Dense {
            SolveMode::Dense
        } else {
            self.choose_mode(rhs.density(), history_density)
        };
        match mode_u {
            SolveMode::HyperSparse => {
                self.ftran_u_hyper(rhs);
                if self.has_col_perm {
                    self.apply_perm_inv(rhs);
                }
            }
            SolveMode::Sparse => {
                self.ftran_u_sparse(rhs);
                if self.has_col_perm {
                    self.apply_perm_inv(rhs);
                }
            }
            SolveMode::Dense => {
                self.ftran_u_dense_values(rhs);
                if self.has_col_perm {
                    self.apply_perm_inv_and_reindex(rhs);
                } else {
                    reindex(rhs);
                }
            }
        }
    }

    /// Solve `B^T y = rhs` in-place.
    pub fn btran(&mut self, rhs: &mut SparseVec, history_density: f64) {
        if self.num_row == 0 || rhs.count == 0 {
            return;
        }
        if self.has_col_perm {
            self.apply_perm_fwd(rhs);
        }

        let mode_u = self.choose_mode_first(rhs.density(), history_density);
        match mode_u {
            SolveMode::HyperSparse => self.btran_u_hyper(rhs),
            SolveMode::Sparse => self.btran_u_sparse(rhs),
            SolveMode::Dense => self.btran_u_dense(rhs),
        }

        let maintain_index_in_ft = mode_u != SolveMode::Dense;
        self.btran_ft(rhs, maintain_index_in_ft);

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

    /// Solve `B x = rhs` in-place, also saving `mid = T_{s-1} ... T_0 L^-1 rhs`
    /// so a subsequent Forrest-Tomlin update can reuse it without repeating `ftran_l + ftran_ft`.
    pub fn ftran_save_mid(
        &mut self,
        rhs: &mut SparseVec,
        mid: &mut SparseVec,
        history_density: f64,
    ) {
        if self.num_row == 0 || rhs.count == 0 {
            mid.clear();
            return;
        }
        let mode_l = self.choose_mode_first(rhs.density(), history_density);
        match mode_l {
            SolveMode::HyperSparse => self.ftran_l_hyper(rhs),
            SolveMode::Sparse => self.ftran_l_sparse(rhs),
            SolveMode::Dense => self.ftran_l_dense(rhs),
        }

        let maintain_index_in_ft = mode_l != SolveMode::Dense;
        self.ftran_ft(rhs, maintain_index_in_ft);

        save_intermediate(rhs, mid, mode_l);

        let mode_u = if mode_l == SolveMode::Dense {
            SolveMode::Dense
        } else {
            self.choose_mode(rhs.density(), history_density)
        };
        match mode_u {
            SolveMode::HyperSparse => {
                self.ftran_u_hyper(rhs);
                if self.has_col_perm {
                    self.apply_perm_inv(rhs);
                }
            }
            SolveMode::Sparse => {
                self.ftran_u_sparse(rhs);
                if self.has_col_perm {
                    self.apply_perm_inv(rhs);
                }
            }
            SolveMode::Dense => {
                self.ftran_u_dense_values(rhs);
                if self.has_col_perm {
                    self.apply_perm_inv_and_reindex(rhs);
                } else {
                    reindex(rhs);
                }
            }
        }
    }

    /// Solve `B^T y = rhs` in-place, also saving `u_out = U^-T Q rhs`
    /// so a subsequent Forrest-Tomlin update can form the row-ETA directly without repeating `btran_u`.
    pub fn btran_save_u(
        &mut self,
        rhs: &mut SparseVec,
        u_out: &mut SparseVec,
        history_density: f64,
    ) {
        if self.num_row == 0 || rhs.count == 0 {
            u_out.clear();
            return;
        }
        if self.has_col_perm {
            self.apply_perm_fwd(rhs);
        }

        let mode_u = self.choose_mode_first(rhs.density(), history_density);
        match mode_u {
            SolveMode::HyperSparse => self.btran_u_hyper(rhs),
            SolveMode::Sparse => self.btran_u_sparse(rhs),
            SolveMode::Dense => self.btran_u_dense(rhs),
        }

        save_intermediate(rhs, u_out, mode_u);

        let maintain_index_in_ft = mode_u != SolveMode::Dense;
        self.btran_ft(rhs, maintain_index_in_ft);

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

        // 1. Transform raw entering column `a_q` -> `a_bar = T_{s-1} ... T_0 L^-1 a_q`.
        if aq.count > 0 {
            let mode = self.choose_mode(aq.density(), 0.0);
            match mode {
                SolveMode::HyperSparse => self.ftran_l_hyper(aq),
                SolveMode::Sparse => self.ftran_l_sparse(aq),
                SolveMode::Dense => self.ftran_l_dense(aq),
            }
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
        // Delete row `p` entries from columns of U listed in UR[p_logic].
        let ur_s = self.ur_start[p_logic];
        let ur_e = self.ur_lastp[p_logic];
        for t in ur_s..ur_e {
            let j = self.ur_index[t] as usize;
            let k_j = self.u_pivot_lookup[j] as usize;
            let us = self.u_start[k_j];
            let ue = self.u_lastp[k_j];
            if let Some(rel) = find_u32(&self.u_index[us..ue], p_u32) {
                let pos = us + rel;
                let last = ue - 1;
                self.u_index[pos] = self.u_index[last];
                self.u_value[pos] = self.u_value[last];
                self.u_lastp[k_j] = last;
                self.u_meta[k_j].u_end = last as u32;
                if last == us && self.u_pivot_value[k_j] == 1.0 {
                    self.u_col_stale += 1;
                }
            }
        }

        // Delete column `p` entries from rows of UR listed in U[p_logic].
        let u_s = self.u_start[p_logic];
        let u_e = self.u_lastp[p_logic];
        for t in u_s..u_e {
            let i = self.u_index[t] as usize;
            let k_i = self.u_pivot_lookup[i] as usize;
            let rs = self.ur_start[k_i];
            let re = self.ur_lastp[k_i];
            if let Some(rel) = find_u32(&self.ur_index[rs..re], p_u32) {
                let pos = rs + rel;
                let last = re - 1;
                self.ur_index[pos] = self.ur_index[last];
                self.ur_value[pos] = self.ur_value[last];
                self.ur_lastp[k_i] = last;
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

    /// Apply `v = Q * rhs` (`v[col_to_row[j]] = rhs[j]`).
    fn apply_perm_fwd(&mut self, rhs: &mut SparseVec) {
        let m = self.num_row;
        assert!(rhs.array.len() >= m && rhs.index.len() >= m);
        assert!(self.col_to_row.len() >= m && self.perm_idx.len() >= m && self.perm_val.len() >= m);
        let arr = rhs.array.as_mut_slice();
        let idx = rhs.index.as_mut_slice();
        let col_to_row = self.col_to_row.as_slice();
        let perm_idx = self.perm_idx.as_mut_slice();
        let perm_val = self.perm_val.as_mut_slice();
        // SAFETY: All slices have length >= m, `col_to_row` is a permutation of `0..m`, and `idx[0..cnt] < m`.
        unsafe {
            if rhs.count * 4 < m {
                let cnt = rhs.count;
                for k in 0..cnt {
                    let j = *idx.get_unchecked(k);
                    debug_assert!(j < m);
                    *perm_idx.get_unchecked_mut(k) = *col_to_row.get_unchecked(j);
                    *perm_val.get_unchecked_mut(k) = *arr.get_unchecked(j);
                    *arr.get_unchecked_mut(j) = 0.0;
                }
                for k in 0..cnt {
                    let r = *perm_idx.get_unchecked(k) as usize;
                    debug_assert!(r < m);
                    *arr.get_unchecked_mut(r) = *perm_val.get_unchecked(k);
                    *idx.get_unchecked_mut(k) = r;
                }
            } else {
                perm_val[..m].copy_from_slice(&arr[..m]);
                for j in 0..m {
                    let r = *col_to_row.get_unchecked(j) as usize;
                    debug_assert!(r < m);
                    *arr.get_unchecked_mut(r) = *perm_val.get_unchecked(j);
                }
                for k in 0..rhs.count {
                    let j = *idx.get_unchecked(k);
                    debug_assert!(j < m);
                    *idx.get_unchecked_mut(k) = *col_to_row.get_unchecked(j) as usize;
                }
            }
        }
    }

    /// Apply `x = Q^T * rhs` (`x[row_to_col[r]] = rhs[r]`).
    fn apply_perm_inv(&mut self, rhs: &mut SparseVec) {
        let m = self.num_row;
        assert!(rhs.array.len() >= m && rhs.index.len() >= m);
        assert!(self.row_to_col.len() >= m && self.perm_idx.len() >= m && self.perm_val.len() >= m);
        let arr = rhs.array.as_mut_slice();
        let idx = rhs.index.as_mut_slice();
        let row_to_col = self.row_to_col.as_slice();
        let perm_idx = self.perm_idx.as_mut_slice();
        let perm_val = self.perm_val.as_mut_slice();
        // SAFETY: All slices have length >= m, `row_to_col` is a permutation of `0..m`, and `idx[0..cnt] < m`.
        unsafe {
            if rhs.count * 4 < m {
                let cnt = rhs.count;
                for k in 0..cnt {
                    let r = *idx.get_unchecked(k);
                    debug_assert!(r < m);
                    *perm_idx.get_unchecked_mut(k) = *row_to_col.get_unchecked(r);
                    *perm_val.get_unchecked_mut(k) = *arr.get_unchecked(r);
                    *arr.get_unchecked_mut(r) = 0.0;
                }
                for k in 0..cnt {
                    let j = *perm_idx.get_unchecked(k) as usize;
                    debug_assert!(j < m);
                    *arr.get_unchecked_mut(j) = *perm_val.get_unchecked(k);
                    *idx.get_unchecked_mut(k) = j;
                }
            } else {
                perm_val[..m].copy_from_slice(&arr[..m]);
                for r in 0..m {
                    let j = *row_to_col.get_unchecked(r) as usize;
                    debug_assert!(j < m);
                    *arr.get_unchecked_mut(j) = *perm_val.get_unchecked(r);
                }
                for k in 0..rhs.count {
                    let r = *idx.get_unchecked(k);
                    debug_assert!(r < m);
                    *idx.get_unchecked_mut(k) = *row_to_col.get_unchecked(r) as usize;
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
        mark_support(rhs);
        for &span in &self.l_nonempty {
            let p = span.pivot as usize;
            let x = rhs.array[p];
            if x != 0.0 {
                for t in span.start as usize..span.end as usize {
                    scatter(rhs, self.l_index[t] as usize, x * self.l_value[t]);
                }
            }
        }
        compact_support(rhs);
    }

    fn ftran_l_dense(&self, rhs: &mut SparseVec) {
        if self.l_nonempty.is_empty() {
            return;
        }
        let m = self.num_row;
        assert!(rhs.array.len() >= m);
        assert_eq!(self.l_index.len(), self.l_value.len());

        let arr = rhs.array.as_mut_slice();
        let l_index = self.l_index.as_slice();
        let l_value = self.l_value.as_slice();

        // SAFETY: Every `span` in `l_nonempty` satisfies `span.pivot < m`,
        // `span.end <= l_index.len() == l_value.len()`, and `l_index[t] < m` with distinct rows per column.
        unsafe {
            for &span in &self.l_nonempty {
                let p = span.pivot as usize;
                debug_assert!(p < m);
                let val = *arr.get_unchecked(p);
                if val != 0.0 {
                    let mut t = span.start as usize;
                    let end = span.end as usize;
                    while t + 4 <= end {
                        let r0 = *l_index.get_unchecked(t) as usize;
                        let r1 = *l_index.get_unchecked(t + 1) as usize;
                        let r2 = *l_index.get_unchecked(t + 2) as usize;
                        let r3 = *l_index.get_unchecked(t + 3) as usize;
                        debug_assert!(
                            r0 != r1 && r0 != r2 && r0 != r3 && r1 != r2 && r1 != r3 && r2 != r3
                        );
                        let a0 = *arr.get_unchecked(r0) - val * *l_value.get_unchecked(t);
                        let a1 = *arr.get_unchecked(r1) - val * *l_value.get_unchecked(t + 1);
                        let a2 = *arr.get_unchecked(r2) - val * *l_value.get_unchecked(t + 2);
                        let a3 = *arr.get_unchecked(r3) - val * *l_value.get_unchecked(t + 3);
                        *arr.get_unchecked_mut(r0) = a0;
                        *arr.get_unchecked_mut(r1) = a1;
                        *arr.get_unchecked_mut(r2) = a2;
                        *arr.get_unchecked_mut(r3) = a3;
                        t += 4;
                    }
                    while t < end {
                        let row = *l_index.get_unchecked(t) as usize;
                        debug_assert!(row < m);
                        *arr.get_unchecked_mut(row) -= val * *l_value.get_unchecked(t);
                        t += 1;
                    }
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
        let m = self.num_row;
        assert!(rhs.array.len() >= m);
        assert!(self.pf_start.len() > num_ft);
        assert_eq!(self.pf_index.len(), self.pf_value.len());

        let arr = rhs.array.as_mut_slice();
        let pf_piv = self.pf_pivot_index.as_slice();
        let pf_start = self.pf_start.as_slice();
        let pf_index = self.pf_index.as_slice();
        let pf_value = self.pf_value.as_slice();

        if !maintain_index {
            // SAFETY: `pf_piv[t] < m`, `pf_index[k] < m`, `pf_start[t+1] <= pf_index.len()`.
            unsafe {
                let mut start = *pf_start.get_unchecked(0);
                for t in 0..num_ft {
                    let end = *pf_start.get_unchecked(t + 1);
                    let mut dot0 = 0.0;
                    let mut dot1 = 0.0;
                    let mut dot2 = 0.0;
                    let mut dot3 = 0.0;
                    let mut k = start;
                    while k + 4 <= end {
                        let r0 = *pf_index.get_unchecked(k) as usize;
                        let r1 = *pf_index.get_unchecked(k + 1) as usize;
                        let r2 = *pf_index.get_unchecked(k + 2) as usize;
                        let r3 = *pf_index.get_unchecked(k + 3) as usize;
                        dot0 += *pf_value.get_unchecked(k) * *arr.get_unchecked(r0);
                        dot1 += *pf_value.get_unchecked(k + 1) * *arr.get_unchecked(r1);
                        dot2 += *pf_value.get_unchecked(k + 2) * *arr.get_unchecked(r2);
                        dot3 += *pf_value.get_unchecked(k + 3) * *arr.get_unchecked(r3);
                        k += 4;
                    }
                    let mut dot = (dot0 + dot1) + (dot2 + dot3);
                    while k < end {
                        let row = *pf_index.get_unchecked(k) as usize;
                        dot += *pf_value.get_unchecked(k) * *arr.get_unchecked(row);
                        k += 1;
                    }
                    if dot != 0.0 {
                        let p = *pf_piv.get_unchecked(t) as usize;
                        *arr.get_unchecked_mut(p) -= dot;
                    }
                    start = end;
                }
            }
            return;
        }

        assert!(rhs.index.len() >= m && rhs.marks.len() >= m);
        let marks = rhs.marks.as_mut_slice();
        let idx = rhs.index.as_mut_slice();
        let mut cnt = rhs.count;
        // SAFETY: `idx[0..cnt] < m`, `marks.len() >= m`, each `p < m` added at most once (`cnt <= m`).
        unsafe {
            for k in 0..cnt {
                *marks.get_unchecked_mut(*idx.get_unchecked(k)) = 1;
            }
            let mut start = *pf_start.get_unchecked(0);
            for t in 0..num_ft {
                let end = *pf_start.get_unchecked(t + 1);
                let mut dot0 = 0.0;
                let mut dot1 = 0.0;
                let mut dot2 = 0.0;
                let mut dot3 = 0.0;
                let mut k = start;
                while k + 4 <= end {
                    let r0 = *pf_index.get_unchecked(k) as usize;
                    let r1 = *pf_index.get_unchecked(k + 1) as usize;
                    let r2 = *pf_index.get_unchecked(k + 2) as usize;
                    let r3 = *pf_index.get_unchecked(k + 3) as usize;
                    dot0 += *pf_value.get_unchecked(k) * *arr.get_unchecked(r0);
                    dot1 += *pf_value.get_unchecked(k + 1) * *arr.get_unchecked(r1);
                    dot2 += *pf_value.get_unchecked(k + 2) * *arr.get_unchecked(r2);
                    dot3 += *pf_value.get_unchecked(k + 3) * *arr.get_unchecked(r3);
                    k += 4;
                }
                let mut dot = (dot0 + dot1) + (dot2 + dot3);
                while k < end {
                    let row = *pf_index.get_unchecked(k) as usize;
                    dot += *pf_value.get_unchecked(k) * *arr.get_unchecked(row);
                    k += 1;
                }
                if dot != 0.0 {
                    let p = *pf_piv.get_unchecked(t) as usize;
                    *arr.get_unchecked_mut(p) -= dot;
                    if *marks.get_unchecked(p) == 0 {
                        *marks.get_unchecked_mut(p) = 1;
                        *idx.get_unchecked_mut(cnt) = p;
                        cnt += 1;
                    }
                }
                start = end;
            }
            for k in 0..cnt {
                *marks.get_unchecked_mut(*idx.get_unchecked(k)) = 0;
            }
        }
        rhs.count = cnt;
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
        let m = self.num_row;
        assert!(rhs.array.len() >= m && rhs.index.len() >= m && rhs.marks.len() >= m);
        assert_eq!(self.u_index.len(), self.u_value.len());
        mark_support(rhs);
        let arr = rhs.array.as_mut_slice();
        let idx = rhs.index.as_mut_slice();
        let marks = rhs.marks.as_mut_slice();
        let mut cnt = rhs.count;
        let u_meta = self.u_meta.as_slice();
        let u_index = self.u_index.as_slice();
        let u_value = self.u_value.as_slice();
        for &step in self.u_col_nontrivial.iter().rev() {
            let meta = u_meta[step as usize];
            if meta.pivot < 0 {
                continue;
            }
            let p = meta.pivot as usize;
            let val = arr[p];
            if val != 0.0 {
                let x = val * meta.inv;
                arr[p] = x;
                if x != 0.0 {
                    let start = meta.u_start as usize;
                    let end = meta.u_end as usize;
                    for (&row_u32, &u_val) in u_index[start..end].iter().zip(&u_value[start..end]) {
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

    fn ftran_u_dense(&self, rhs: &mut SparseVec) {
        self.ftran_u_dense_values(rhs);
        reindex(rhs);
    }

    fn ftran_u_dense_values(&self, rhs: &mut SparseVec) {
        let m = self.num_row;
        let upc = self.u_pivot_count;
        assert!(rhs.array.len() >= m);
        assert!(self.u_meta.len() >= upc);
        assert_eq!(self.u_index.len(), self.u_value.len());

        let arr = rhs.array.as_mut_slice();
        let u_meta = self.u_meta.as_slice();
        let u_index = self.u_index.as_slice();
        let u_value = self.u_value.as_slice();

        // SAFETY: Every `k` in `u_col_nontrivial` satisfies `k < upc`, non-negative `u_meta[k].pivot < m`,
        // `u_index[t] < m` with distinct row indices per column, `u_meta[k].u_end <= u_index.len()`.
        unsafe {
            for &k_u32 in self.u_col_nontrivial.iter().rev() {
                let meta = *u_meta.get_unchecked(k_u32 as usize);
                if meta.pivot < 0 {
                    continue;
                }
                let p = meta.pivot as usize;
                let val = *arr.get_unchecked(p);
                if val != 0.0 {
                    let x = val * meta.inv;
                    *arr.get_unchecked_mut(p) = x;
                    let mut t = meta.u_start as usize;
                    let end = meta.u_end as usize;
                    while t + 4 <= end {
                        let r0 = *u_index.get_unchecked(t) as usize;
                        let r1 = *u_index.get_unchecked(t + 1) as usize;
                        let r2 = *u_index.get_unchecked(t + 2) as usize;
                        let r3 = *u_index.get_unchecked(t + 3) as usize;
                        debug_assert!(
                            r0 != r1 && r0 != r2 && r0 != r3 && r1 != r2 && r1 != r3 && r2 != r3
                        );
                        let a0 = *arr.get_unchecked(r0) - x * *u_value.get_unchecked(t);
                        let a1 = *arr.get_unchecked(r1) - x * *u_value.get_unchecked(t + 1);
                        let a2 = *arr.get_unchecked(r2) - x * *u_value.get_unchecked(t + 2);
                        let a3 = *arr.get_unchecked(r3) - x * *u_value.get_unchecked(t + 3);
                        *arr.get_unchecked_mut(r0) = a0;
                        *arr.get_unchecked_mut(r1) = a1;
                        *arr.get_unchecked_mut(r2) = a2;
                        *arr.get_unchecked_mut(r3) = a3;
                        t += 4;
                    }
                    while t < end {
                        let row = *u_index.get_unchecked(t) as usize;
                        *arr.get_unchecked_mut(row) -= x * *u_value.get_unchecked(t);
                        t += 1;
                    }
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
        let m = self.num_row;
        assert!(rhs.array.len() >= m && rhs.index.len() >= m && rhs.marks.len() >= m);
        assert_eq!(self.ur_index.len(), self.ur_value.len());
        mark_support(rhs);
        let arr = rhs.array.as_mut_slice();
        let idx = rhs.index.as_mut_slice();
        let marks = rhs.marks.as_mut_slice();
        let mut cnt = rhs.count;
        let u_meta = self.u_meta.as_slice();
        let ur_index = self.ur_index.as_slice();
        let ur_value = self.ur_value.as_slice();
        for k in self.ur_nontrivial.iter() {
            let meta = u_meta[k];
            if meta.pivot < 0 {
                continue;
            }
            let p = meta.pivot as usize;
            let val = arr[p];
            if val != 0.0 {
                let x = val * meta.inv;
                arr[p] = x;
                if x != 0.0 {
                    let start = meta.ur_start as usize;
                    let end = meta.ur_end as usize;
                    for (&row_u32, &u_val) in ur_index[start..end].iter().zip(&ur_value[start..end])
                    {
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

    fn btran_u_dense(&self, rhs: &mut SparseVec) {
        let m = self.num_row;
        let upc = self.u_pivot_count;
        assert!(rhs.array.len() >= m);
        assert!(self.u_meta.len() >= upc);
        assert_eq!(self.ur_index.len(), self.ur_value.len());

        let arr = rhs.array.as_mut_slice();
        let u_meta = self.u_meta.as_slice();
        let ur_index = self.ur_index.as_slice();
        let ur_value = self.ur_value.as_slice();

        let words = self.ur_nontrivial.words.as_slice();
        let summary = self.ur_nontrivial.summary.as_slice();
        // SAFETY: Non-negative `u_meta[k].pivot < m`, `ur_index[t] < m` with distinct col indices per row,
        // `u_meta[k].ur_end <= ur_index.len()`, every set bit in `summary`/`words` maps to a valid `k < upc`.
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
                        let meta = *u_meta.get_unchecked(base + bit);
                        if meta.pivot < 0 {
                            continue;
                        }
                        let p = meta.pivot as usize;
                        let val = *arr.get_unchecked(p);
                        if val != 0.0 {
                            let x = val * meta.inv;
                            *arr.get_unchecked_mut(p) = x;
                            let mut t = meta.ur_start as usize;
                            let end = meta.ur_end as usize;
                            while t + 4 <= end {
                                let c0 = *ur_index.get_unchecked(t) as usize;
                                let c1 = *ur_index.get_unchecked(t + 1) as usize;
                                let c2 = *ur_index.get_unchecked(t + 2) as usize;
                                let c3 = *ur_index.get_unchecked(t + 3) as usize;
                                debug_assert!(
                                    c0 != c1
                                        && c0 != c2
                                        && c0 != c3
                                        && c1 != c2
                                        && c1 != c3
                                        && c2 != c3
                                );
                                let a0 = *arr.get_unchecked(c0) - x * *ur_value.get_unchecked(t);
                                let a1 =
                                    *arr.get_unchecked(c1) - x * *ur_value.get_unchecked(t + 1);
                                let a2 =
                                    *arr.get_unchecked(c2) - x * *ur_value.get_unchecked(t + 2);
                                let a3 =
                                    *arr.get_unchecked(c3) - x * *ur_value.get_unchecked(t + 3);
                                *arr.get_unchecked_mut(c0) = a0;
                                *arr.get_unchecked_mut(c1) = a1;
                                *arr.get_unchecked_mut(c2) = a2;
                                *arr.get_unchecked_mut(c3) = a3;
                                t += 4;
                            }
                            while t < end {
                                let col = *ur_index.get_unchecked(t) as usize;
                                *arr.get_unchecked_mut(col) -= x * *ur_value.get_unchecked(t);
                                t += 1;
                            }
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
        assert!(rhs.array.len() >= m);
        assert!(self.pf_start.len() > num_ft);
        assert_eq!(self.pf_index.len(), self.pf_value.len());

        let arr = rhs.array.as_mut_slice();
        let pf_piv = self.pf_pivot_index.as_slice();
        let pf_start = self.pf_start.as_slice();
        let pf_index = self.pf_index.as_slice();
        let pf_value = self.pf_value.as_slice();

        if !maintain_index {
            // SAFETY: `pf_piv[t] < m`, `pf_index[k] < m` with distinct entries per ETA, `pf_start[t+1] <= pf_index.len()`.
            unsafe {
                let mut end = *pf_start.get_unchecked(num_ft);
                for t in (0..num_ft).rev() {
                    let start = *pf_start.get_unchecked(t);
                    let p = *pf_piv.get_unchecked(t) as usize;
                    let val = *arr.get_unchecked(p);
                    if val != 0.0 {
                        let mut k = start;
                        while k + 4 <= end {
                            let j0 = *pf_index.get_unchecked(k) as usize;
                            let j1 = *pf_index.get_unchecked(k + 1) as usize;
                            let j2 = *pf_index.get_unchecked(k + 2) as usize;
                            let j3 = *pf_index.get_unchecked(k + 3) as usize;
                            debug_assert!(
                                j0 != j1
                                    && j0 != j2
                                    && j0 != j3
                                    && j1 != j2
                                    && j1 != j3
                                    && j2 != j3
                            );
                            let a0 = *arr.get_unchecked(j0) - val * *pf_value.get_unchecked(k);
                            let a1 = *arr.get_unchecked(j1) - val * *pf_value.get_unchecked(k + 1);
                            let a2 = *arr.get_unchecked(j2) - val * *pf_value.get_unchecked(k + 2);
                            let a3 = *arr.get_unchecked(j3) - val * *pf_value.get_unchecked(k + 3);
                            *arr.get_unchecked_mut(j0) = a0;
                            *arr.get_unchecked_mut(j1) = a1;
                            *arr.get_unchecked_mut(j2) = a2;
                            *arr.get_unchecked_mut(j3) = a3;
                            k += 4;
                        }
                        while k < end {
                            let j = *pf_index.get_unchecked(k) as usize;
                            *arr.get_unchecked_mut(j) -= val * *pf_value.get_unchecked(k);
                            k += 1;
                        }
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
        // SAFETY: `idx[0..cnt] < m`, `marks.len() >= m`, each `j < m` added at most once (`cnt <= m`).
        unsafe {
            for k in 0..cnt {
                *marks.get_unchecked_mut(*idx.get_unchecked(k)) = 1;
            }
            for t in (0..num_ft).rev() {
                let p = *pf_piv.get_unchecked(t) as usize;
                let val = *arr.get_unchecked(p);
                if val != 0.0 {
                    let start = *pf_start.get_unchecked(t);
                    let end = *pf_start.get_unchecked(t + 1);
                    for k in start..end {
                        let j = *pf_index.get_unchecked(k) as usize;
                        *arr.get_unchecked_mut(j) -= val * *pf_value.get_unchecked(k);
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
        mark_support(rhs);
        for &span in self.lr_nonempty.iter().rev() {
            let p = span.pivot as usize;
            let x = rhs.array[p];
            if x != 0.0 {
                for t in span.start as usize..span.end as usize {
                    scatter(rhs, self.lr_index[t] as usize, x * self.lr_value[t]);
                }
            }
        }
        compact_support(rhs);
    }

    fn btran_l_dense(&self, rhs: &mut SparseVec) {
        let m = self.num_row;
        assert!(rhs.array.len() >= m && rhs.index.len() >= m);
        assert_eq!(self.lr_index.len(), self.lr_value.len());

        let arr = rhs.array.as_mut_slice();
        let lr_index = self.lr_index.as_slice();
        let lr_value = self.lr_value.as_slice();

        // SAFETY: Every `span` in `lr_nonempty` satisfies `span.pivot < m`,
        // `span.end <= lr_index.len() == lr_value.len()`, and `lr_index[t] < m` with distinct cols per row.
        unsafe {
            for &span in self.lr_nonempty.iter().rev() {
                let p = span.pivot as usize;
                let val = *arr.get_unchecked(p);
                if val != 0.0 {
                    let mut t = span.start as usize;
                    let end = span.end as usize;
                    while t + 4 <= end {
                        let c0 = *lr_index.get_unchecked(t) as usize;
                        let c1 = *lr_index.get_unchecked(t + 1) as usize;
                        let c2 = *lr_index.get_unchecked(t + 2) as usize;
                        let c3 = *lr_index.get_unchecked(t + 3) as usize;
                        debug_assert!(
                            c0 != c1 && c0 != c2 && c0 != c3 && c1 != c2 && c1 != c3 && c2 != c3
                        );
                        let a0 = *arr.get_unchecked(c0) - val * *lr_value.get_unchecked(t);
                        let a1 = *arr.get_unchecked(c1) - val * *lr_value.get_unchecked(t + 1);
                        let a2 = *arr.get_unchecked(c2) - val * *lr_value.get_unchecked(t + 2);
                        let a3 = *arr.get_unchecked(c3) - val * *lr_value.get_unchecked(t + 3);
                        *arr.get_unchecked_mut(c0) = a0;
                        *arr.get_unchecked_mut(c1) = a1;
                        *arr.get_unchecked_mut(c2) = a2;
                        *arr.get_unchecked_mut(c3) = a3;
                        t += 4;
                    }
                    while t < end {
                        let col = *lr_index.get_unchecked(t) as usize;
                        *arr.get_unchecked_mut(col) -= val * *lr_value.get_unchecked(t);
                        t += 1;
                    }
                }
            }
        }
        reindex(rhs);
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
    let (chunks, tail) = entries.as_chunks::<8>();
    for (k, chunk) in chunks.iter().enumerate() {
        if chunk.contains(&needle) {
            for (j, &v) in chunk.iter().enumerate() {
                if v == needle {
                    return Some(8 * k + j);
                }
            }
        }
    }
    let base = 8 * chunks.len();
    for (j, &v) in tail.iter().enumerate() {
        if v == needle {
            return Some(base + j);
        }
    }
    None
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

// Marks describe membership, even when several updates cancel a value to zero.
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

// The common degrees fit in one machine word. Index only occupied higher
// degrees so a dense remainder never walks an empty prefix on each pivot.
#[derive(Clone, Debug, Default)]
struct DegreeBuckets {
    head: Vec<u32>,
    prev: Vec<u32>,
    next: Vec<u32>,
    low: u64,
    high: BTreeSet<usize>,
}

impl DegreeBuckets {
    fn reset(&mut self, dimension: usize, remaining: usize) {
        self.head.resize(remaining + 1, NONE_U32);
        self.head.fill(NONE_U32);
        self.prev.resize(dimension, NONE_U32);
        self.next.resize(dimension, NONE_U32);
        self.low = 0;
        self.high.clear();
    }

    fn insert(&mut self, id: u32, degree: usize) {
        let old = self.head[degree];
        self.prev[id as usize] = NONE_U32;
        self.next[id as usize] = old;
        if old != NONE_U32 {
            self.prev[old as usize] = id;
        } else if degree < 64 {
            self.low |= 1 << degree;
        } else {
            self.high.insert(degree);
        }
        self.head[degree] = id;
    }

    fn remove(&mut self, id: u32, degree: usize) {
        let prev = self.prev[id as usize];
        let next = self.next[id as usize];
        if prev != NONE_U32 {
            self.next[prev as usize] = next;
        } else {
            self.head[degree] = next;
            if next == NONE_U32 {
                if degree < 64 {
                    self.low &= !(1 << degree);
                } else {
                    self.high.remove(&degree);
                }
            }
        }
        if next != NONE_U32 {
            self.prev[next as usize] = prev;
        }
    }

    fn search_degrees<'a>(&'a self, other: &'a Self) -> impl Iterator<Item = usize> + 'a {
        let mut low = (self.low | other.low) & !3;
        std::iter::from_fn(move || {
            if low == 0 {
                return None;
            }
            let degree = low.trailing_zeros() as usize;
            low &= low - 1;
            Some(degree)
        })
        .chain(self.high.union(&other.high).copied())
    }
}

// Preserve the intrusive lists' newest-first tie order even when an unchanged
// row becomes eligible again because another entry in its column was removed.
struct EligibleRows {
    counts: Vec<u32>,
    order: Vec<u64>,
    clock: u64,
    by_degree: BTreeSet<(usize, u64, u32)>,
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
        let mut index = Self {
            counts: vec![0; m],
            order: vec![0; m],
            clock: m as u64,
            by_degree: BTreeSet::new(),
            abs_tol,
            relative_tol,
        };
        for &head in &buckets.head {
            let mut row = head;
            let mut rank = m as u64;
            while row != NONE_U32 {
                clock.check()?;
                index.order[row as usize] = rank;
                rank -= 1;
                row = buckets.next[row as usize];
            }
        }
        for c in 0..m {
            clock.check()?;
            if pivoted[c] == 0 {
                index.column::<true>(&rows[c], &values[c], maxima[c], degrees);
            }
        }
        Ok(index)
    }

    fn move_row(&mut self, id: u32, old: usize, new: usize) {
        let r = id as usize;
        if self.counts[r] > 0 && old > 0 {
            self.by_degree.remove(&(old, self.order[r], id));
        }
        self.clock += 1;
        self.order[r] = self.clock;
        if self.counts[r] > 0 && new > 0 {
            self.by_degree.insert((new, self.clock, id));
        }
    }

    fn column<const ADD: bool>(&mut self, rows: &[u32], values: &[f64], max: f64, degrees: &[u32]) {
        let threshold = self.abs_tol.max(self.relative_tol * max);
        for (&id, &v) in rows.iter().zip(values) {
            if v.abs() >= threshold {
                let r = id as usize;
                let count = &mut self.counts[r];
                let key = (degrees[r] as usize, self.order[r], id);
                if ADD {
                    *count += 1;
                    if *count == 1 && degrees[r] != 0 {
                        self.by_degree.insert(key);
                    }
                } else {
                    *count -= 1;
                    if *count == 0 && degrees[r] != 0 {
                        self.by_degree.remove(&key);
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
    let mut row = if index.is_none() {
        buckets.head[degree]
    } else {
        NONE_U32
    };
    let structural = std::iter::from_fn(move || {
        if row == NONE_U32 {
            return None;
        }
        let id = row;
        row = buckets.next[id as usize];
        Some(id)
    });
    structural.chain(index.into_iter().flat_map(move |i| {
        i.by_degree
            .range((degree, 0, 0)..=(degree, u64::MAX, u32::MAX))
            .rev()
            .map(|&(_, _, r)| r)
    }))
}

// Schur updates use swap_remove, so active lists are unordered. Test
// contiguous blocks before locating the first match in a long list.
#[inline]
fn active_position(entries: &[u32], target: u32) -> Option<usize> {
    let (blocks, tail) = entries.as_chunks::<16>();
    for (i, block) in blocks.iter().enumerate() {
        if block.contains(&target) {
            return block.iter().position(|&v| v == target).map(|j| 16 * i + j);
        }
    }
    tail.iter()
        .position(|&v| v == target)
        .map(|j| 16 * blocks.len() + j)
}

// A dense front usually shares both support and row order across columns.
// Keep a single pivot column in the same swap-remove order as its targets.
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
        let pos = active_position(rows, pivot).expect("pivot in active column");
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
    if col_buckets.low == 0 && col_buckets.high.is_empty() {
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
            let pos = active_position(cr, r_u32).expect("active row in column");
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
                let pos = active_position(cr, r_u32).expect("active row in column");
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

    // Build the exact supplied U without allowing Markowitz to permute away
    // the cancellation that the triangular kernels must preserve.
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
                assert!(f.ws_col_rows[4..].iter().all(|v| v.capacity() == 0));
                assert!(f.ws_row_cols[4..].iter().all(|v| v.capacity() == 0));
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
        assert!(f.ws_col_rows.is_empty() && f.ws_row_cols.is_empty());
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
        assert!(candidate_rows(&buckets, Some(&index), 1).eq([0, 3, 1]));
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
        // Recorded with the original scalar Schur updates and four-candidate search.
        for (transpose, expected_bits) in [(false, 0xe05c5fc66a045e5e), (true, 0xe0d0899d2f901b05)]
        {
            let mut rhs = SparseVec::new(n);
            rhs.copy_from_slice(&b);
            let product = if transpose {
                factor.btran(&mut rhs, 1.0);
                matvec_bt(&matrix, &basis, &rhs.array)
            } else {
                factor.ftran(&mut rhs, 1.0);
                matvec_b(&matrix, &basis, &rhs.array)
            };
            let fingerprint = rhs
                .array
                .iter()
                .fold(0u64, |h, v| h.rotate_left(7).wrapping_add(v.to_bits()));
            let residual = product
                .iter()
                .zip(&b)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f64, f64::max);
            assert!(product.iter().all(|v| v.is_finite()));
            assert_eq!(fingerprint, expected_bits);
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
}

#[cfg(test)]
mod hypersparse_tests;
