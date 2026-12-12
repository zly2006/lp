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

//! Dual steepest-edge and Devex RHS pricing and candidate management.

use crate::vector::{Bounds, SparseVec};
use fixedbitset::FixedBitSet;

const COMPLETE_LIST_MAX: usize = 1024;
const BLOCK_SHIFT: usize = 8; // 256 rows per block
const BLOCK_SIZE: usize = 1 << BLOCK_SHIFT;

/// Basic columns at the start of a Devex framework, indexed by variable ID.
pub(crate) struct DualDevex {
    /// Bitset marking variables in the current Devex reference framework.
    in_ref_set: FixedBitSet,
    /// Accepted pivots since the last reference-framework reset.
    pivots: usize,
}

impl DualDevex {
    pub(crate) fn new(basis: &[usize], rhs: &mut DualRhs) -> Self {
        let mut framework = Self {
            in_ref_set: FixedBitSet::with_capacity(rhs.num_col + rhs.num_row),
            pivots: 0,
        };
        framework.reset(basis, rhs);
        framework
    }

    pub(crate) fn reset(&mut self, basis: &[usize], rhs: &mut DualRhs) {
        self.in_ref_set.clear();
        for &col in basis {
            self.in_ref_set.insert(col);
        }
        self.pivots = 0;
        rhs.reset_weights();
    }

    /// Squared norm of rho^T [A I] restricted to the reference columns.
    /// The basic part is e_p. The priced nonbasic row already contains
    /// rho[r] for logical columns and rho^T A_j for structural columns.
    pub(crate) fn pivot_weight(&self, leaving: usize, nonbasic: &[usize], row: &SparseVec) -> f64 {
        let mut weight = f64::from(self.in_ref_set.contains(leaving));
        for &slot in &row.index[..row.count] {
            if self.in_ref_set.contains(nonbasic[slot]) {
                weight += row.array[slot].powi(2);
            }
        }
        weight
    }

    /// Called once per accepted pivot, with the basis after the exchange.
    pub(crate) fn update(
        &mut self,
        rhs: &mut DualRhs,
        basis: &[usize],
        aq: &SparseVec,
        row_out: usize,
        pivot_weight: f64,
    ) {
        let estimated = rhs.work_weight[row_out];
        let weight = pivot_weight.max(1.0);
        self.pivots += 1;
        if self.pivots >= 500 || estimated > 1e3 * weight || weight > 1e3 * estimated {
            self.reset(basis, rhs);
            return;
        }
        let inv_alpha = 1.0 / aq.array[row_out];
        for &r in &aq.index[..aq.count] {
            let ratio = aq.array[r] * inv_alpha;
            rhs.work_weight[r] = rhs.work_weight[r].max(ratio * ratio * weight);
        }
        rhs.work_weight[row_out] = (weight * inv_alpha * inv_alpha).max(1.0);
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ScanMethod {
    Dense,
    Hyper,
}

#[derive(Clone, Debug)]
pub struct DualRhs {
    pub num_row: usize,
    pub num_col: usize,
    pub primal_tol: f64,
    pub ratio_max_czr: f64,
    pub list_density: f64,
    pub scan_method: ScanMethod,
    pub work_infeas: Vec<f64>,
    pub work_weight: Vec<f64>,
    pub work_index: Vec<usize>,
    pub work_mark: Vec<u8>,
    pub work_count: usize,
    pub merit_thresh: f64,
    pub pos_final: Vec<usize>,
    pub best_index: Option<usize>,
    /// 2-level lazy block-max exact DSE structure for large LPs (num_row >= 1000).
    use_blocks: bool,
    block_max: Vec<f64>,
    block_best: Vec<u32>,
    block_dirty: Vec<u8>,
    dirty_blocks: Vec<u32>,
    complete_list: bool,
    rng_state: u64,
}

#[inline(always)]
fn row_infeas(value: f64, bounds: Bounds, eps: f64) -> f64 {
    bounds.infeas_sq(value, eps)
}

/// Scan in row order. Block pricing keeps the first maximum, while dense
/// circular pricing keeps the last. A clean quartet needs no weight loads.
#[inline]
fn scan_merits<const KEEP_LAST: bool>(
    infeas: &[f64],
    weights: &[f64],
    start: usize,
    eps2: f64,
    best: &mut (f64, Option<usize>),
) {
    let mut scan = |offset: usize, values: &[f64], weights: &[f64]| {
        for (i, (&inf, &weight)) in values.iter().zip(weights).enumerate() {
            if inf > eps2 && inf >= best.0 * (weight * (1.0 - 1e-14)) {
                let merit = inf / weight;
                if merit > best.0 || (KEEP_LAST && merit == best.0) {
                    *best = (merit, Some(start + offset + i));
                }
            }
        }
    };
    let (values, tail) = infeas.as_chunks::<4>();
    let (edges, edge_tail) = weights.as_chunks::<4>();
    for (i, (v, w)) in values.iter().zip(edges).enumerate() {
        if (v[0] > eps2) | (v[1] > eps2) | (v[2] > eps2) | (v[3] > eps2) {
            scan(4 * i, v, w);
        }
    }
    scan(4 * values.len(), tail, edge_tail);
}

impl DualRhs {
    pub fn new(num_row: usize, num_col: usize, seed: u64) -> Self {
        let num_blocks = num_row.div_ceil(BLOCK_SIZE);
        Self {
            num_row,
            num_col,
            primal_tol: 1e-7,
            ratio_max_czr: 0.9,
            list_density: 0.1,
            scan_method: ScanMethod::Dense,
            work_infeas: vec![0.0; num_row],
            work_weight: vec![1.0; num_row],
            work_index: Vec::with_capacity(num_row),
            work_mark: vec![0; num_row],
            work_count: 0,
            merit_thresh: 0.0,
            pos_final: Vec::with_capacity(num_row),
            best_index: None,
            use_blocks: false,
            block_max: vec![0.0; num_blocks],
            block_best: vec![u32::MAX; num_blocks],
            block_dirty: vec![0; num_blocks],
            dirty_blocks: Vec::with_capacity(num_blocks),
            complete_list: false,
            rng_state: seed.max(1),
        }
    }

    #[inline]
    pub fn mark_row_dirty(&mut self, r: usize) {
        if self.use_blocks {
            let b = r >> BLOCK_SHIFT;
            if self.block_dirty[b] == 0 {
                self.block_dirty[b] = 1;
                self.dirty_blocks.push(b as u32);
            }
        }
    }

    #[inline]
    pub fn reset_weights(&mut self) {
        self.work_weight.fill(1.0);
        if self.use_blocks {
            self.rebuild_all_blocks();
        }
    }

    fn rebuild_block(&mut self, b: usize) {
        let eps2 = self.primal_tol * self.primal_tol;
        let start = b << BLOCK_SHIFT;
        let end = (start + BLOCK_SIZE).min(self.num_row);
        let infeas = &self.work_infeas[start..end];
        let weights = &self.work_weight[start..end];
        let mut best = (0.0, None);
        scan_merits::<false>(infeas, weights, start, eps2, &mut best);
        self.block_max[b] = best.0;
        self.block_best[b] = best.1.map_or(u32::MAX, |r| r as u32);
        self.block_dirty[b] = 0;
    }

    fn rebuild_all_blocks(&mut self) {
        let num_blocks = self.block_max.len();
        self.dirty_blocks.clear();
        for b in 0..num_blocks {
            self.rebuild_block(b);
        }
    }

    #[inline]
    fn next_rand(&mut self) -> usize {
        (crate::simplex::xorshift64(&mut self.rng_state) >> 32) as usize
    }

    /// Recompute primal infeasibility squared for all rows.
    pub fn recompute_infeas(
        &mut self,
        basic_primal: &[f64],
        base_index: &[usize],
        work_bounds: &[Bounds],
    ) {
        let eps = self.primal_tol;
        let n = self.num_row;
        for ((dst, &v), &col) in self.work_infeas[..n]
            .iter_mut()
            .zip(&basic_primal[..n])
            .zip(&base_index[..n])
        {
            *dst = row_infeas(v, work_bounds[col], eps);
        }
    }

    /// Update primal infeasibility for rows touched by `changed`.
    pub fn update_infeas_sparse(
        &mut self,
        changed: &SparseVec,
        basic_primal: &[f64],
        base_index: &[usize],
        work_bounds: &[Bounds],
    ) {
        self.refresh_changed::<false>(changed, basic_primal, base_index, work_bounds);
    }

    pub(crate) fn update_infeas_and_list(
        &mut self,
        changed: &SparseVec,
        basic_primal: &[f64],
        base_index: &[usize],
        work_bounds: &[Bounds],
    ) {
        self.refresh_changed::<true>(changed, basic_primal, base_index, work_bounds);
    }

    fn refresh_changed<const UPDATE_LIST: bool>(
        &mut self,
        changed: &SparseVec,
        basic_primal: &[f64],
        base_index: &[usize],
        work_bounds: &[Bounds],
    ) {
        let rows = &changed.index[..changed.count];
        if rows.is_empty() {
            return;
        }
        let n = self.num_row;
        let eps = self.primal_tol;
        let eps2 = eps * eps;
        let basic_primal = &basic_primal[..n];
        let base_index = &base_index[..n];
        let work_infeas = &mut self.work_infeas[..n];

        if self.use_blocks {
            let num_blocks = n.div_ceil(BLOCK_SIZE);
            let block_dirty = &mut self.block_dirty[..num_blocks];
            let block_best = &mut self.block_best[..num_blocks];
            if rows.len() <= 16 {
                // With a tiny FTRAN, update the cached winner directly. Only
                // a declining winner needs a rescan to find its successor.
                let work_weight = &self.work_weight[..n];
                let block_max = &mut self.block_max[..num_blocks];
                for &r in rows {
                    let value = basic_primal[r];
                    let col = base_index[r];
                    let inf = row_infeas(value, work_bounds[col], eps);
                    work_infeas[r] = inf;
                    let b = r >> BLOCK_SHIFT;
                    if block_dirty[b] != 0 {
                        continue;
                    }
                    let r32 = r as u32;
                    let winner = block_best[b];
                    if inf > eps2 {
                        let best = block_max[b];
                        let w = work_weight[r];
                        if winner != r32 && inf < best * (w * (1.0 - 1e-14)) {
                            continue;
                        }
                        let merit = inf / w;
                        if merit > best || (merit == best && r32 <= winner) {
                            block_max[b] = merit;
                            block_best[b] = r32;
                            continue;
                        }
                        if winner != r32 {
                            continue;
                        }
                    } else if winner != r32 {
                        continue;
                    }
                    block_dirty[b] = 1;
                    self.dirty_blocks.push(b as u32);
                }
            } else if rows.len() * 2 >= n {
                for b in 0..num_blocks {
                    let start = b << BLOCK_SHIFT;
                    let end = (start + BLOCK_SIZE).min(n);
                    let mut dirty = false;
                    let winner = block_best[b];
                    let already_dirty = block_dirty[b] != 0;
                    for r in start..end {
                        let inf = row_infeas(basic_primal[r], work_bounds[base_index[r]], eps);
                        work_infeas[r] = inf;
                        if !already_dirty && (inf > eps2 || winner == r as u32) {
                            dirty = true;
                        }
                    }
                    if dirty {
                        block_dirty[b] = 1;
                        self.dirty_blocks.push(b as u32);
                    }
                }
            } else {
                for &r in rows {
                    let value = basic_primal[r];
                    let col = base_index[r];
                    let inf = row_infeas(value, work_bounds[col], eps);
                    work_infeas[r] = inf;
                    let b = r >> BLOCK_SHIFT;
                    if block_dirty[b] == 0 && (inf > eps2 || block_best[b] == r as u32) {
                        block_dirty[b] = 1;
                        self.dirty_blocks.push(b as u32);
                    }
                }
            }
        } else if UPDATE_LIST && self.scan_method == ScanMethod::Hyper {
            let work_mark = &mut self.work_mark[..n];
            for &r in rows {
                let value = basic_primal[r];
                let col = base_index[r];
                let inf = row_infeas(value, work_bounds[col], eps);
                work_infeas[r] = inf;
                if inf > eps2 && work_mark[r] == 0 {
                    work_mark[r] = 1;
                    self.work_index.push(r);
                }
            }
            self.work_count = self.work_index.len();
        } else {
            for &r in rows {
                let value = basic_primal[r];
                let col = base_index[r];
                work_infeas[r] = row_infeas(value, work_bounds[col], eps);
            }
        }
    }

    /// Rebuild candidate structure: exact complete list when few rows are infeasible,
    /// or 2-level lazy block-max exact DSE structure for large LPs (`num_row >= 1000`).
    pub fn set_infeas_list(&mut self, _history_density: f64) {
        self.complete_list = false;
        self.use_blocks = false;
        self.work_mark.fill(0);
        self.work_index.clear();
        self.merit_thresh = 0.0;

        let eps2 = self.primal_tol * self.primal_tol;

        if self.num_row < 1000 {
            self.scan_method = ScanMethod::Dense;
            for r in 0..self.num_row {
                if self.work_infeas[r] > eps2 {
                    self.work_index.push(r);
                    self.work_mark[r] = 1;
                }
            }
            self.work_count = self.work_index.len();
            return;
        }

        // For large LPs (num_row >= 1000):
        // - If infeasible count <= complete_cap, use an exact O(infeas) complete list.
        // - Otherwise, use the exact O(dirty_blocks * 256 + m/256) 2-level block-max index.
        let complete_cap = (self.num_row / 8).min(COMPLETE_LIST_MAX);
        let mut infeas_count = 0usize;
        for r in 0..self.num_row {
            if self.work_infeas[r] > eps2 {
                infeas_count += 1;
                if infeas_count <= complete_cap {
                    self.work_index.push(r);
                }
            }
        }

        if infeas_count <= complete_cap {
            for &r in &self.work_index {
                self.work_mark[r] = 1;
            }
            self.scan_method = ScanMethod::Hyper;
            self.complete_list = true;
            self.work_count = self.work_index.len();
            return;
        }

        self.work_index.clear();
        self.work_count = infeas_count;
        self.scan_method = ScanMethod::Hyper;
        self.use_blocks = true;
        self.rebuild_all_blocks();
    }

    /// The dense rebuild already collects every infeasible row. When only
    /// a few rows are infeasible, keep that list complete as the basis moves.
    pub(crate) fn use_complete_list_if_sparse(&mut self) {
        let cap = (self.num_row / 8).min(COMPLETE_LIST_MAX);
        if self.scan_method == ScanMethod::Dense
            && self.num_row >= 32
            && self.work_index.len() <= cap
        {
            self.scan_method = ScanMethod::Hyper;
            self.complete_list = true;
        }
    }

    /// Incrementally update candidate structure for rows touched by `changed`.
    pub fn update_list(&mut self, changed: &SparseVec) {
        let rows = &changed.index[..changed.count];
        if rows.is_empty() {
            return;
        }
        if self.use_blocks {
            let block_dirty = &mut self.block_dirty[..self.num_row.div_ceil(BLOCK_SIZE)];
            for &r in rows {
                let b = r >> BLOCK_SHIFT;
                if block_dirty[b] == 0 {
                    block_dirty[b] = 1;
                    self.dirty_blocks.push(b as u32);
                }
            }
            return;
        }
        if self.scan_method != ScanMethod::Hyper {
            return;
        }
        let eps2 = self.primal_tol * self.primal_tol;
        let n = self.num_row;
        let work_mark = &mut self.work_mark[..n];
        let work_infeas = &self.work_infeas[..n];
        for &r in rows {
            if work_mark[r] == 0 && work_infeas[r] > eps2 {
                work_mark[r] = 1;
                self.work_index.push(r);
            }
        }
        self.work_count = self.work_index.len();
    }

    /// Choose leaving row using exact DSE merit `infeas[r] / weight[r]`.
    pub fn choose_out(&mut self) -> Option<usize> {
        let eps2 = self.primal_tol * self.primal_tol;
        self.pos_final.clear();
        self.best_index = None;

        if self.use_blocks {
            let dirty_len = self.dirty_blocks.len();
            for i in 0..dirty_len {
                let b = self.dirty_blocks[i] as usize;
                self.rebuild_block(b);
            }
            self.dirty_blocks.clear();

            let num_blocks = self.block_max.len();
            if num_blocks == 0 {
                return None;
            }
            let start = self.next_rand() % num_blocks;
            let mut best_merit = 0.0f64;
            let mut best_row = u32::MAX;
            for range in [start..num_blocks, 0..start] {
                let first = range.start;
                for (chunk, merits) in self.block_max[range].chunks(8).enumerate() {
                    // Most blocks cannot improve the incumbent. Test eight
                    // contiguous merits together before loading any row IDs.
                    if let Some(group) = merits.first_chunk::<8>()
                        && !group.iter().fold(false, |any, &m| any | (m > best_merit))
                    {
                        continue;
                    }
                    for (offset, &m) in merits.iter().enumerate() {
                        if m > best_merit {
                            best_merit = m;
                            best_row = self.block_best[first + 8 * chunk + offset];
                        }
                    }
                }
            }
            if best_row != u32::MAX {
                let r = best_row as usize;
                self.best_index = Some(r);
                return Some(r);
            }
            return None;
        }

        if self.complete_list {
            // Preserve the dense scan's randomized circular order when merits tie.
            let rebuild_cap = (self.num_row / 4).min(COMPLETE_LIST_MAX * 2);
            if self.work_index.len() > rebuild_cap {
                if self.num_row >= 1000 {
                    self.complete_list = false;
                    self.work_index.clear();
                    self.work_mark.fill(0);
                    self.use_blocks = true;
                    self.rebuild_all_blocks();
                    return self.choose_out();
                } else {
                    self.complete_list = false;
                    self.scan_method = ScanMethod::Dense;
                }
            } else {
                let start = self.next_rand() % self.num_row;
                let mut best_merit = 0.0;
                let mut best_order = 0;
                // retain only starts moving entries after the first stale row.
                let work_infeas = &self.work_infeas[..self.num_row];
                let work_weight = &self.work_weight[..self.num_row];
                let work_mark = &mut self.work_mark[..self.num_row];
                let mut best_index = None;
                self.work_index.retain(|&r| {
                    let inf = work_infeas[r];
                    if inf > eps2 {
                        let w = work_weight[r];
                        if inf >= best_merit * (w * (1.0 - 1e-14)) {
                            let merit = inf / w;
                            // Unsigned wrap orders [start, n) before [0, start).
                            let rank = r.wrapping_sub(start);
                            if merit > best_merit || (merit == best_merit && rank >= best_order) {
                                best_merit = merit;
                                best_order = rank;
                                best_index = Some(r);
                            }
                        }
                        true
                    } else {
                        work_mark[r] = 0;
                        false
                    }
                });
                self.best_index = best_index;
                self.work_count = self.work_index.len();
                return self.best_index;
            }
        }

        let n = self.num_row;
        if n == 0 {
            return None;
        }
        let start = self.next_rand() % n;
        let infeas = self.work_infeas.as_slice();
        let weights = self.work_weight.as_slice();

        let mut best = (0.0, None);
        scan_merits::<true>(
            &infeas[start..n],
            &weights[start..n],
            start,
            eps2,
            &mut best,
        );
        scan_merits::<true>(&infeas[..start], &weights[..start], 0, eps2, &mut best);
        self.best_index = best.1;
        self.best_index
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "local kernel timing"]
    fn bench_warm_sparse_row_pricing() {
        use std::{hint::black_box, time::Instant};
        let n = 8192;
        let mut rhs = DualRhs::new(n, 0, 31);
        let basis: Vec<_> = (0..n).collect();
        let bounds = vec![Bounds::new(0.0, 1.0); n];
        let mut primal = vec![-1.0; n];
        rhs.recompute_infeas(&primal, &basis, &bounds);
        rhs.set_infeas_list(0.01);
        let mut touched = SparseVec::new(n);
        touched.count = 4;
        let start = Instant::now();
        for step in 0..80_000 {
            for (i, r) in touched.index[..4].iter_mut().enumerate() {
                *r = (step * 37 + i * 513) % n;
                primal[*r] = -((step % 17 + 1) as f64);
                rhs.work_weight[*r] = (1 + step % 3) as f64;
            }
            rhs.update_infeas_and_list(&touched, &primal, &basis, &bounds);
            black_box(rhs.choose_out());
        }
        eprintln!(
            "four-row update and selection: {:.1} ns",
            start.elapsed().as_nanos() as f64 / 80_000.0
        );
    }

    #[test]
    fn sparse_weight_changes_only_rescan_a_declining_block_winner() {
        let n = 1024;
        let mut rhs = DualRhs::new(n, 0, 9);
        let basis: Vec<_> = (0..n).collect();
        let primal = vec![-1.0; n];
        let bounds = vec![Bounds::new(0.0, 1.0); n];
        rhs.recompute_infeas(&primal, &basis, &bounds);
        rhs.set_infeas_list(0.0);
        let mut touched = SparseVec::new(n);
        for (r, w, winner) in [(61, 0.5, 61), (33, 0.5, 33), (75, 0.5, 33)] {
            touched.set_unit(r);
            rhs.work_weight[r] = w;
            rhs.update_infeas_and_list(&touched, &primal, &basis, &bounds);
            assert!(rhs.dirty_blocks.is_empty());
            assert_eq!(rhs.choose_out(), Some(winner));
        }
        touched.set_unit(33);
        rhs.work_weight[33] = 2.0;
        rhs.update_infeas_and_list(&touched, &primal, &basis, &bounds);
        assert_eq!(rhs.dirty_blocks, [0]);
        assert_eq!(rhs.choose_out(), Some(61));
    }

    #[test]
    fn leaving_row_matches_full_sort_after_sparse_primal_and_weight_updates() {
        // Exercise a dense scan, a changing complete list, and the block cache
        // (with a partial final block). Many equal merits force exact tie order.
        for (n, initially_active) in [(63, 35), (769, 8), (1219, 430), (4613, 2100)] {
            let mut rhs = DualRhs::new(n, 0, 2022);
            let basis: Vec<_> = (0..n).rev().collect();
            let bounds = vec![Bounds::new(0.0, 1.0); n];
            let mut primal = vec![0.5; n];
            primal[..initially_active].fill(-2.0);
            rhs.recompute_infeas(&primal, &basis, &bounds);
            rhs.set_infeas_list(0.0);
            rhs.use_complete_list_if_sparse();

            let mut changed = SparseVec::new(n);
            let mut random = 7_u64;
            for iteration in 0..96 {
                changed.count = 13;
                for r in &mut changed.index[..changed.count] {
                    random = random.wrapping_mul(6364136223846793005).wrapping_add(1);
                    *r = (random >> 32) as usize % n;
                    primal[*r] = match random % 8 {
                        0 => -2.0,
                        1 => 3.0,
                        2 => -rhs.primal_tol,
                        3 => -rhs.primal_tol.next_up(),
                        _ => 0.5,
                    };
                    rhs.work_weight[*r] = [1.0, 4.0, 4.0_f64.next_up()][iteration % 3];
                }
                rhs.update_infeas_and_list(&changed, &primal, &basis, &bounds);

                let blocks = rhs.use_blocks;
                // Peek at the same draw without advancing the production scan.
                let saved = rhs.rng_state;
                let start = rhs.next_rand() % if blocks { n.div_ceil(BLOCK_SIZE) } else { n };
                rhs.rng_state = saved;
                let eps = rhs.primal_tol;
                let mut ranked = Vec::new();
                for (r, &v) in primal.iter().enumerate() {
                    let diff = if v < -eps {
                        -v
                    } else if v > 1.0 + eps {
                        v - 1.0
                    } else {
                        0.0
                    };
                    if diff * diff > eps * eps {
                        let merit = (diff * diff) / rhs.work_weight[r];
                        // Blocks prefer the first block from start, then the
                        // first row within it. Dense and list prefer the last row.
                        let order = if blocks {
                            let block_rank = (r / BLOCK_SIZE).wrapping_sub(start);
                            (!block_rank, !r)
                        } else {
                            (r.wrapping_sub(start), 0)
                        };
                        ranked.push((merit, order, r));
                    }
                }
                ranked.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
                assert_eq!(
                    rhs.choose_out(),
                    ranked.last().map(|x| x.2),
                    "n={n}, iteration={iteration}"
                );
            }
        }
    }

    #[test]
    fn devex_prices_only_reference_columns_and_updates_touched_rows() {
        let mut rhs = DualRhs::new(3, 3, 1);
        let mut framework = DualDevex::new(&[0, 4, 5], &mut rhs);
        // Current basis [0, 1, 3] and nonbasics [5, 2, 4]. The leaving
        // basic contributes one. Column 2 is outside the framework.
        let mut row = SparseVec::new(3);
        row.copy_from_slice(&[2.0, 11.0, -3.0]);
        let weight = framework.pivot_weight(0, &[5, 2, 4], &row);
        assert_eq!(weight, 14.0);
        assert_eq!(framework.pivot_weight(1, &[5, 2, 4], &row), 13.0);
        // Structural column 0 can also leave the basis and contribute
        // through its priced coefficient instead of the unit basic entry.
        assert_eq!(framework.pivot_weight(1, &[0, 2, 4], &row), 13.0);

        let mut aq = SparseVec::new(3);
        aq.copy_from_slice(&[-2.0, 4.0, 0.0]);
        rhs.work_weight[2] = 8.0;
        framework.update(&mut rhs, &[5, 1, 3], &aq, 0, weight);
        assert_eq!(rhs.work_weight, [3.5, 56.0, 8.0]);
        assert_eq!(framework.pivot_weight(0, &[5, 2, 4], &row), weight);
    }

    #[test]
    fn devex_restarts_from_the_new_basis_on_drift_or_age() {
        for (estimated, exact, pivots) in [(2000.0, 1.0, 0), (1.0, 2000.0, 0), (1.0, 1.0, 499)] {
            let mut rhs = DualRhs::new(2, 2, 1);
            let mut framework = DualDevex::new(&[2, 3], &mut rhs);
            rhs.work_weight.copy_from_slice(&[estimated, 7.0]);
            framework.pivots = pivots;
            let mut aq = SparseVec::new(2);
            aq.set_unit(0);
            framework.update(&mut rhs, &[1, 3], &aq, 0, exact);
            assert_eq!(
                (0..4)
                    .map(|i| framework.in_ref_set.contains(i))
                    .collect::<Vec<_>>(),
                [false, true, false, true]
            );
            assert_eq!(framework.pivots, 0);
            assert_eq!(rhs.work_weight, [1.0; 2]);
        }
    }

    #[test]
    fn complete_sparse_scan_agrees_with_dense_after_infeasibility_changes() {
        let mut dense = DualRhs::new(64, 1, 2022);
        dense.work_infeas[2] = 4.0;
        dense.work_infeas[49] = 4.0;
        dense.set_infeas_list(0.05);
        let mut sparse = dense.clone();
        sparse.use_complete_list_if_sparse();
        assert!(sparse.complete_list);
        for _ in 0..16 {
            assert_eq!(sparse.choose_out(), dense.choose_out());
        }

        let mut changed = SparseVec::new(64);
        changed.index[..3].copy_from_slice(&[2, 32, 49]);
        changed.count = 3;
        for pricing in [&mut dense, &mut sparse] {
            pricing.work_infeas[2] = 0.0;
            pricing.work_infeas[32] = 1.0;
            pricing.work_infeas[49] = 0.0;
            pricing.update_list(&changed);
        }
        assert_eq!(sparse.choose_out(), Some(32));
        assert_eq!(sparse.best_index, dense.choose_out());
    }

    #[test]
    fn large_lp_uses_complete_list_when_few_rows_infeasible() {
        let mut rhs = DualRhs::new(10_000, 1, 2022);
        rhs.work_infeas[17] = 2.0;
        rhs.work_infeas[9_999] = 9.0;
        rhs.set_infeas_list(0.15);
        assert_eq!(rhs.scan_method, ScanMethod::Hyper);
        assert!(rhs.complete_list);
        assert_eq!(rhs.work_count, 2);
        assert_eq!(rhs.choose_out(), Some(9_999));

        rhs.work_infeas[9_999] = 0.0;
        assert_eq!(rhs.choose_out(), Some(17));
        rhs.work_infeas[17] = 0.0;
        assert_eq!(rhs.choose_out(), None);
    }

    #[test]
    fn large_lp_block_max_matches_exact_global_dse_merit() {
        let mut rhs = DualRhs::new(10_000, 1, 2022);
        for r in 0..3_000 {
            rhs.work_infeas[r] = (r + 1) as f64;
        }
        rhs.set_infeas_list(0.20);
        assert_eq!(rhs.scan_method, ScanMethod::Hyper);
        assert!(rhs.use_blocks);
        assert_eq!(rhs.choose_out(), Some(2_999));

        // Clear the top row and raise a distant row via sparse update.
        let mut changed = SparseVec::new(10_000);
        changed.index[0] = 2_999;
        changed.index[1] = 8_765;
        changed.count = 2;
        rhs.work_infeas[2_999] = 0.0;
        rhs.work_infeas[8_765] = 5_000.0;
        rhs.update_list(&changed);
        assert_eq!(rhs.choose_out(), Some(8_765));

        // Clear all rows and rebuild; choose_out must return None.
        rhs.work_infeas.fill(0.0);
        rhs.set_infeas_list(0.0);
        assert_eq!(rhs.choose_out(), None);
    }
}
