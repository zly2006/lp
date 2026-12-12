//! Bound-Flipping Ratio Test (BFRT) for Dual Simplex (replaces ZLPDualRow).

use crate::vector::SparseVec;

pub use zlp_io::INF;
/// `nonbasic_move` code for a free nonbasic variable (`-INF < x < +INF`),
/// which is eligible to enter the basis in either direction (`|alpha_move| > pivot_tol`).
pub const NONBASIC_MOVE_FREE: i8 = 2;

/// Relative tolerance absorbing cross-platform 1-ULP (FMA/SIMD) rounding
/// when comparing Harris pivot magnitudes (`|alpha_j|`).
const PIVOT_TIE_REL_TOL: f64 = 1e-9;

/// Relative tolerance absorbing 1-ULP rounding in Harris breakpoint
/// membership (`signed_dual <= theta * pivot_abs`).
const RATIO_TIE_REL_TOL: f64 = 1e-12;

/// Slightly padded Harris breakpoint threshold so 1-ULP differences in
/// `rho^T a_j` or near-zero reduced costs cannot eject a candidate from
/// its Harris group across CPU architectures.
#[inline]
fn harris_theta_bound(theta: f64, dual_tol: f64) -> f64 {
    theta * (1.0 + RATIO_TIE_REL_TOL) + 1e-7 * dual_tol
}

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub struct RatioCandidate {
    pub pivot_abs: f64,
    pub signed_dual: f64,
    pub index: u32,
}

#[derive(Clone, Debug)]
pub struct DualRow {
    pub ratio_max_drt: f64,
    pub dual_tol: f64,
    pub work_data: Vec<RatioCandidate>,
    /// Stage-1 survivors' bound ranges, computed lazily only for Stage-1 hits.
    pub work_stage1: Vec<f64>,
    pub work_count: usize,
    pub work_group: Vec<usize>,
    pub work_group_max: Vec<(f64, usize)>,
    pub flip_vars: Vec<usize>,
    pub work_delta: f64,
    pub work_theta: f64,
    pub move_dir: i8,
}

impl DualRow {
    pub fn new(num_col: usize) -> Self {
        Self {
            ratio_max_drt: 0.99,
            dual_tol: 1e-7,
            work_data: Vec::with_capacity(num_col),
            work_stage1: Vec::with_capacity(num_col),
            work_count: 0,
            work_group: Vec::with_capacity(num_col + 1),
            work_group_max: Vec::with_capacity(num_col),
            flip_vars: Vec::with_capacity(num_col),
            work_delta: 0.0,
            work_theta: 0.0,
            move_dir: 1,
        }
    }

    /// Collect candidate entering nonbasic columns from pivot row `alphar`.
    pub fn choose_possible(
        &mut self,
        alphar: &SparseVec,
        nonbasic_move: &[i8],
        work_dual: &[f64],
        pivot_tol: f64,
    ) {
        let mut theta = INF;
        let move_f = f64::from(self.move_dir);
        let td = self.dual_tol;

        let cnt = alphar.count;
        if cnt == 0 {
            self.work_count = 0;
            self.work_theta = theta;
            return;
        }
        let n_nb = nonbasic_move.len();
        let a_idx = &alphar.index[..cnt];
        let a_arr = &alphar.array[..n_nb];
        let work_dual = &work_dual[..n_nb];
        if self.work_data.len() < cnt {
            self.work_data.resize(cnt, RatioCandidate::default());
        }
        let out = &mut self.work_data[..cnt];
        let mut out_len = 0usize;
        let tol = pivot_tol.max(0.0);

        for &idx in a_idx {
            let nb_code = nonbasic_move[idx];
            let a_move = a_arr[idx] * move_f;
            let (pivot_abs, signed_dual) = if nb_code != NONBASIC_MOVE_FREE {
                let s = f64::from(nb_code); // -1.0, 0.0, or +1.0
                (a_move * s, work_dual[idx] * s)
            } else {
                // The signed step must satisfy both sides of |d - step * alpha| <= td.
                (a_move.abs(), work_dual[idx] * a_move.signum())
            };
            let keep = pivot_abs > tol;
            let relax = signed_dual + td;
            if keep && relax < theta * pivot_abs {
                theta = if relax <= 0.0 { 0.0 } else { relax / pivot_abs };
            }
            out[out_len] = RatioCandidate {
                pivot_abs,
                signed_dual,
                index: idx as u32,
            };
            out_len += usize::from(keep);
        }
        self.work_count = out_len;
        self.work_theta = theta;
    }

    /// BFRT two-stage partitioning and pivot selection.
    /// Returns `Some(entering_nonbasic_pos)` or `None` if dual unbounded (primal infeasible).
    #[allow(clippy::too_many_arguments)]
    pub fn choose_final(
        &mut self,
        alphar: &SparseVec,
        nonbasic_move: &[i8],
        nonbase_index: &[usize],
        work_dual: &[f64],
        work_lb: &[f64],
        work_ub: &[f64],
        tie_priority: &[u32],
    ) -> Option<usize> {
        let mut full_count = self.work_count;
        if full_count == 0 {
            self.flip_vars.clear();
            return None;
        }

        let data = &mut self.work_data[..full_count];
        let total_delta = self.work_delta;
        let td = self.dual_tol;

        self.flip_vars.clear();
        // A single Harris breakpoint has no preceding bounds to flip.
        let effective_ratio_max = self.ratio_max_drt * (1.0 - PIVOT_TIE_REL_TOL);
        if full_count == 1
            && self.work_theta < 1e18
            && data[0].signed_dual <= harris_theta_bound(self.work_theta, td) * data[0].pivot_abs
        {
            let slot = data[0].index as usize;
            self.work_count = 0;
            self.work_theta = signed_step(work_dual[slot], alphar.array[slot], self.move_dir);
            return Some(slot);
        }
        if self.work_theta < 1e18 {
            // The first fine group is a subsequence of the first coarse
            // partition, in original scan order. If it covers the leaving
            // row, no flips or subsequent Harris thresholds are needed.
            let theta_bound = harris_theta_bound(self.work_theta, td);
            let mut capacity = 1e-10;
            let mut strongest = None;
            let mut largest = 0.0;
            let mut largest_thresh = 0.0;
            let mut members = 0usize;
            self.work_group.clear();
            let mut visit_first_group = |pos: usize, cand: &RatioCandidate| {
                let nb = cand.index as usize;
                if cand.pivot_abs > largest {
                    largest = cand.pivot_abs;
                    largest_thresh = effective_ratio_max * largest;
                    strongest = Some(nb);
                    self.work_group.push(pos);
                } else if cand.pivot_abs >= largest_thresh {
                    self.work_group.push(pos);
                }
                members += 1;
                if capacity < total_delta {
                    let range = if nonbasic_move[nb] == NONBASIC_MOVE_FREE {
                        INF
                    } else {
                        let col = nonbase_index[nb];
                        (work_ub[col] - work_lb[col]).min(INF)
                    };
                    capacity += cand.pivot_abs * range;
                }
            };
            let (chunks, tail) = data.as_chunks::<4>();
            for (chunk_idx, chunk) in chunks.iter().enumerate() {
                let m0 = chunk[0].signed_dual <= theta_bound * chunk[0].pivot_abs;
                let m1 = chunk[1].signed_dual <= theta_bound * chunk[1].pivot_abs;
                let m2 = chunk[2].signed_dual <= theta_bound * chunk[2].pivot_abs;
                let m3 = chunk[3].signed_dual <= theta_bound * chunk[3].pivot_abs;
                if m0 | m1 | m2 | m3 {
                    let base = chunk_idx * 4;
                    if m0 {
                        visit_first_group(base, &chunk[0]);
                    }
                    if m1 {
                        visit_first_group(base + 1, &chunk[1]);
                    }
                    if m2 {
                        visit_first_group(base + 2, &chunk[2]);
                    }
                    if m3 {
                        visit_first_group(base + 3, &chunk[3]);
                    }
                }
            }
            let tail_base = chunks.len() * 4;
            for (offset, cand) in tail.iter().enumerate() {
                if cand.signed_dual <= theta_bound * cand.pivot_abs {
                    visit_first_group(tail_base + offset, cand);
                }
            }
            if let Some(mut nb) = strongest
                && (capacity >= total_delta || members == full_count)
            {
                if members > 1 {
                    let threshold = effective_ratio_max * largest;
                    let init_col = nonbase_index[nb];
                    let mut best_key = (tie_priority[init_col], init_col);
                    for &pos in &self.work_group {
                        let c = data[pos];
                        if c.pivot_abs >= threshold {
                            let slot = c.index as usize;
                            let col = nonbase_index[slot];
                            let key = (tie_priority[col], col);
                            if key < best_key {
                                nb = slot;
                                best_key = key;
                            }
                        }
                    }
                }
                self.work_count = 0;
                self.work_theta = signed_step(work_dual[nb], alphar.array[nb], self.move_dir);
                return Some(nb);
            }
        }

        // Stage 1: Coarse BFRT filter (10x theta expansion).
        // Defer bound-range gathers until a candidate passes Stage 1.
        let mut work_count = 0usize;
        let mut total_change = 0.0f64;
        let mut select_theta = 10.0 * self.work_theta + 1e-7;
        // The first Harris group was insufficient. Use the second order
        // statistic of a small sample to cover several more groups without
        // revisiting the whole row. This only changes the scan index.
        let mut index_bucket = full_count >= 256;
        let bucket_limit = if index_bucket {
            let stride = full_count / 32;
            let mut first = INF;
            let mut second = INF;
            for c in data[stride / 2..].iter().step_by(stride) {
                let r = (c.signed_dual / c.pivot_abs).max(0.0);
                second = second.min(first.max(r));
                first = first.min(r);
            }
            second.max(self.work_theta)
        } else {
            0.0
        };
        let mut outside_relaxed = 1e100_f64;
        self.work_stage1.clear();
        loop {
            let mut next_tight = f64::INFINITY;
            let scan_start = work_count;
            for i in scan_start..full_count {
                let cand = data[i];
                if cand.signed_dual <= select_theta * cand.pivot_abs {
                    let nb = cand.index as usize;
                    let range = if nonbasic_move[nb] == NONBASIC_MOVE_FREE {
                        INF
                    } else {
                        let orig = nonbase_index[nb];
                        (work_ub[orig] - work_lb[orig]).min(INF)
                    };
                    if work_count != i {
                        data.swap(work_count, i);
                    }
                    self.work_stage1.push(range);
                    if index_bucket {
                        if cand.signed_dual <= bucket_limit * cand.pivot_abs {
                            // Positions in the coarse partition, in scan order.
                            self.flip_vars.push(work_count);
                            index_bucket = self.flip_vars.len() <= full_count / 4;
                        } else {
                            let relax = cand.signed_dual + td;
                            if relax < outside_relaxed * cand.pivot_abs {
                                outside_relaxed = relax / cand.pivot_abs;
                            }
                        }
                    }
                    work_count += 1;
                    total_change += range * cand.pivot_abs;
                } else if cand.signed_dual < next_tight * cand.pivot_abs {
                    next_tight = (cand.signed_dual / cand.pivot_abs).max(0.0);
                }
            }
            if total_change >= total_delta || work_count == full_count {
                break;
            }
            if !next_tight.is_finite() || select_theta >= 1e18 {
                break;
            }
            // Use the same decade boundaries, skipping passes that admit nothing
            // and guaranteeing strict forward progress even when select_theta == 0
            // or (signed_dual / pivot_abs) * pivot_abs rounds down by 1 ULP.
            let min_admit = next_tight.next_up();
            select_theta = if select_theta <= 0.0 {
                min_admit.max(1e-12)
            } else {
                select_theta * 10.0
            };
            while select_theta < min_admit && select_theta < 1e18 {
                select_theta *= 10.0;
            }
            if select_theta < min_admit {
                select_theta = min_admit;
            }
        }
        index_bucket &= self.flip_vars.len() < work_count / 2;

        // Stage 2: Fine BFRT grouping, tracking per-group max pivot in one pass.
        full_count = work_count;
        work_count = 0;
        total_change = 1e-10;
        select_theta = self.work_theta;
        self.work_group.clear();
        self.work_group_max.clear();
        self.work_group.push(0);
        let mut final_compare = 0.0f64;
        let stage1 = self.work_stage1.as_mut_slice();

        while select_theta < 1e18 {
            let mut remain_theta = 1e100f64;
            let mut group_max = 0.0f64;
            let mut group_max_idx = 0usize;
            let prev_remain = remain_theta;
            let prev_count = work_count;
            let theta_bound = harris_theta_bound(select_theta, td);

            let use_bucket = index_bucket && theta_bound <= bucket_limit;
            if use_bucket {
                remain_theta = outside_relaxed;
            }
            let visit = |i: usize| {
                let cand = data[i];
                if cand.signed_dual <= theta_bound * cand.pivot_abs {
                    if cand.pivot_abs > group_max {
                        group_max = cand.pivot_abs;
                        group_max_idx = work_count;
                    }
                    let range = stage1[i];
                    if work_count != i {
                        data.swap(work_count, i);
                        stage1.swap(work_count, i);
                    }
                    work_count += 1;
                    total_change += cand.pivot_abs * range;
                } else {
                    let relax = cand.signed_dual + td;
                    if relax < remain_theta * cand.pivot_abs {
                        remain_theta = relax / cand.pivot_abs;
                    }
                }
            };

            if use_bucket {
                // A swap can only move a pending candidate to the visited
                // source slot. Thus every remaining early candidate still
                // occupies a listed slot, even after several Harris groups.
                let slots = &self.flip_vars;
                let first = slots.partition_point(|&i| i < prev_count);
                slots[first..].iter().copied().for_each(visit);
            } else {
                (prev_count..full_count).for_each(visit);
            }

            if prev_remain == remain_theta && prev_count == work_count {
                self.work_count = 0;
                self.flip_vars.clear();
                return None;
            }
            if work_count > prev_count {
                if group_max > final_compare {
                    final_compare = group_max;
                }
                self.work_group.push(work_count);
                self.work_group_max.push((group_max, group_max_idx));
                select_theta = remain_theta;
            } else {
                if !remain_theta.is_finite() || remain_theta >= 1e18 {
                    break;
                }
                // Guarantee strict monotonic progress when signed_dual + td == signed_dual
                // or (relax / pivot_abs) * pivot_abs rounds down by 1 ULP.
                select_theta = if remain_theta > select_theta {
                    remain_theta
                } else {
                    select_theta
                        .next_up()
                        .max(select_theta * (1.0 + 4.0 * f64::EPSILON))
                        .max(1e-15)
                };
            }
            if total_change >= total_delta || work_count == full_count {
                break;
            }
        }

        let num_groups = self.work_group.len().saturating_sub(1);
        if num_groups == 0 {
            self.work_count = 0;
            self.flip_vars.clear();
            return None;
        }

        final_compare = (0.1 * final_compare).min(1.0) * (1.0 - PIVOT_TIE_REL_TOL);
        let mut break_group = 0usize;
        let mut break_index = 0usize;
        let mut found = false;

        for g in (0..num_groups).rev() {
            let (this_compare, mut best_idx) = self.work_group_max[g];
            if this_compare < final_compare {
                continue;
            }
            let thresh = effective_ratio_max * this_compare;
            let start = self.work_group[g];
            let end = self.work_group[g + 1];
            let init_col = nonbase_index[data[best_idx].index as usize];
            let mut best_key = (tie_priority[init_col], init_col);
            for i in start..end {
                if data[i].pivot_abs >= thresh {
                    let col = nonbase_index[data[i].index as usize];
                    let key = (tie_priority[col], col);
                    if key < best_key {
                        best_key = key;
                        best_idx = i;
                    }
                }
            }
            break_index = best_idx;
            break_group = g;
            found = true;
            break;
        }

        if !found {
            self.work_count = 0;
            self.flip_vars.clear();
            return None;
        }

        let col_in = data[break_index].index as usize;
        let theta = signed_step(work_dual[col_in], alphar.array[col_in], self.move_dir);
        self.work_theta = theta;

        self.flip_vars.clear();
        if theta != 0.0 {
            let flip_end = self.work_group[break_group];
            self.flip_vars
                .extend(data[..flip_end].iter().map(|c| c.index as usize));
        }
        self.work_count = self.flip_vars.len();
        Some(col_in)
    }
}

#[inline]
fn signed_step(dual: f64, alpha: f64, direction: i8) -> f64 {
    let step = dual / alpha;
    if step * f64::from(direction) < 0.0 {
        0.0
    } else {
        step
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Sort every coarse survivor by its tight breakpoint. Suffix minima of
    /// relaxed breakpoints give the exact Harris thresholds independently of
    /// the production bucket. Replay swaps only for within-group visit order:
    /// it affects rounded sums, duplicate priorities and the ordered flip list.
    fn full_sort_reference(
        row: &DualRow,
        ranges: &[f64],
        priorities: &[u32],
        mapping: &[usize],
    ) -> (Option<usize>, Vec<usize>) {
        let mut entries = row.work_data[..row.work_count].to_vec();
        let mut count = 0;
        let mut capacity = 0.0;
        let mut limit = 10.0 * row.work_theta + 1e-7;
        loop {
            let scan_start = count;
            for i in scan_start..entries.len() {
                let c = entries[i];
                if c.signed_dual <= limit * c.pivot_abs {
                    capacity += c.pivot_abs * ranges[c.index as usize];
                    entries.swap(count, i);
                    count += 1;
                }
            }
            if capacity >= row.work_delta || count == entries.len() {
                break;
            }
            limit *= 10.0;
        }
        entries.truncate(count);
        let mut sorted = entries.clone();
        sorted.sort_by(|a, b| {
            let ra = (a.signed_dual / a.pivot_abs).max(0.0);
            let rb = (b.signed_dual / b.pivot_abs).max(0.0);
            ra.total_cmp(&rb)
        });
        let mut relaxed = vec![1e100_f64; count + 1];
        for (i, c) in sorted.iter().enumerate().rev() {
            relaxed[i] = relaxed[i + 1].min((c.signed_dual + row.dual_tol) / c.pivot_abs);
        }

        let mut start = 0;
        let mut groups = Vec::new();
        let mut largest = 0.0_f64;
        let mut change = 1e-10;
        let mut theta = row.work_theta;
        while start < count && theta < 1e18 {
            let bound = harris_theta_bound(theta, row.dual_tol);
            let end = sorted.partition_point(|c| c.signed_dual <= bound * c.pivot_abs);
            let mut write = start;
            for i in start..count {
                let c = entries[i];
                if c.signed_dual <= bound * c.pivot_abs {
                    change += c.pivot_abs * ranges[c.index as usize];
                    largest = largest.max(c.pivot_abs);
                    entries.swap(write, i);
                    write += 1;
                }
            }
            assert_eq!(write, end);
            groups.push(start..end);
            if change >= row.work_delta || end == count {
                break;
            }
            start = end;
            theta = relaxed[end];
        }

        let effective_ratio_max = row.ratio_max_drt * (1.0 - PIVOT_TIE_REL_TOL);
        let final_compare = (0.1 * largest).min(1.0) * (1.0 - PIVOT_TIE_REL_TOL);
        for group in groups.into_iter().rev() {
            let members = &entries[group.clone()];
            let Some(strongest) = members
                .iter()
                .rev()
                .max_by(|a, b| a.pivot_abs.total_cmp(&b.pivot_abs))
            else {
                continue;
            };
            if strongest.pivot_abs < final_compare {
                continue;
            }
            let thresh = effective_ratio_max * strongest.pivot_abs;
            let mut best = strongest;
            let mut best_key = (
                priorities[best.index as usize],
                mapping[best.index as usize],
            );
            for c in members {
                if c.pivot_abs >= thresh {
                    let key = (priorities[c.index as usize], mapping[c.index as usize]);
                    if key < best_key {
                        best = c;
                        best_key = key;
                    }
                }
            }
            let flips = entries[..group.start]
                .iter()
                .map(|c| c.index as usize)
                .collect();
            return (Some(best.index as usize), flips);
        }
        (None, Vec::new())
    }

    #[test]
    #[ignore = "local kernel timing"]
    fn bench_warm_bfrt() {
        use std::{hint::black_box, time::Instant};
        for (n, delta, reps) in [(1, 0.5, 400_000), (256, 0.5, 16_000), (256, 13.0, 16_000)] {
            let mut row = DualRow::new(n);
            row.work_delta = delta;
            let mut alpha = SparseVec::new(n);
            alpha.copy_from_slice(&vec![1.0; n]);
            let moves = vec![1; n];
            let dual: Vec<_> = (0..n).map(|i| 1.0 + ((i * 37) % n) as f64 * 0.01).collect();
            let mapping: Vec<_> = (0..n).collect();
            let priority: Vec<_> = (0..n as u32).collect();
            let lb = vec![0.0; n];
            let ub = vec![1.0; n];
            let start = Instant::now();
            for _ in 0..reps {
                row.choose_possible(black_box(&alpha), &moves, &dual, 1e-8);
                black_box(row.choose_final(&alpha, &moves, &mapping, &dual, &lb, &ub, &priority));
            }
            eprintln!(
                "BFRT {n} delta {delta}: {:.1} ns",
                start.elapsed().as_nanos() as f64 / reps as f64
            );
        }
    }

    #[test]
    fn single_breakpoint_preserves_step_sign_and_large_ratio_guard() {
        let mut row = DualRow::new(1);
        let mut alpha = SparseVec::new(1);
        alpha.copy_from_slice(&[-2.]);
        row.move_dir = -1;
        for (dual, expected) in [(4., Some(-2.0_f64)), (-0., Some(0.)), (2e18, None)] {
            row.flip_vars.push(0);
            row.choose_possible(&alpha, &[1], &[dual], 1e-8);
            let entrant = row.choose_final(&alpha, &[1], &[0], &[dual], &[0.], &[INF], &[3]);
            assert_eq!(entrant, expected.map(|_| 0));
            if let Some(step) = expected {
                assert_eq!(row.work_theta.to_bits(), step.to_bits());
            }
            assert!(row.flip_vars.is_empty());
        }
    }

    #[test]
    fn first_harris_group_reuses_scratch_after_flips_and_preserves_signed_zero() {
        let mut row = DualRow::new(3);
        let mut alpha = SparseVec::new(3);
        alpha.copy_from_slice(&[1.0, 1.0, 1.0]);
        let moves = [1; 3];
        let map = [0, 1, 2];
        let priority = [2, 1, 0];
        let lb = [0.0; 3];
        let ub = [1.0; 3];
        for (dual, delta, entering, flips) in [
            ([1.0, 2.0, 3.0], 2.5, 2, &[0, 1][..]),
            ([2.0, 1.0, 1.0], 0.5, 2, &[][..]),
            ([-0.0, 2.0, 3.0], 1.0, 0, &[][..]),
        ] {
            row.work_delta = delta;
            row.choose_possible(&alpha, &moves, &dual, 1e-8);
            assert_eq!(
                row.choose_final(&alpha, &moves, &map, &dual, &lb, &ub, &priority),
                Some(entering)
            );
            assert_eq!(row.work_theta.to_bits(), dual[entering].to_bits());
            assert_eq!(row.flip_vars, flips);
            assert_eq!(row.work_count, flips.len());
        }
    }

    #[test]
    fn bfrt_matches_full_sort_including_flip_order_and_step_bits() {
        let mut random = 97_u64;
        let mut draw = || {
            random ^= random << 13;
            random ^= random >> 7;
            random ^= random << 17;
            random as usize
        };
        for trial in 0..160 {
            let n = [0, 13, 256, 1025][trial % 4];
            let mut row = DualRow::new(n);
            row.move_dir = if trial & 4 == 0 { -1 } else { 1 };
            row.work_delta = [0.0, 2.0, 27.0, 1e8][(trial / 8) % 4];
            let mut alpha = SparseVec::new(n);
            let mut moves = vec![1; n];
            let mut dual = vec![0.0; n];
            let mut ranges = vec![0.0; n];
            let mut priorities = vec![0; n];
            let mapping: Vec<_> = (0..n).rev().collect();
            let lower = vec![0.0; n];
            let mut upper = vec![0.0; n];
            let mut priority_by_col = vec![0; n];
            for i in 0..n {
                let pivot = [0.125, 0.99, 1.0, 2.0, 4.0][draw() % 5];
                let sign = if draw() & 1 == 0 { -1 } else { 1 };
                moves[i] = match draw() % 37 {
                    0 => NONBASIC_MOVE_FREE,
                    1 => 0,
                    _ => sign,
                };
                let ratio = match (trial / 4) % 5 {
                    0 => 1.0 + (draw() % 4096) as f64 * 1e-6,
                    1 => 1.0 + (draw() % 5) as f64 * row.dual_tol,
                    2 => (draw() % 6) as f64 * row.dual_tol - 2e-7,
                    3 => 10_f64.powi((draw() % 20) as i32 - 12),
                    _ => {
                        if draw() & 1 == 0 {
                            1.0
                        } else {
                            1.0 + row.dual_tol
                        }
                    }
                };
                alpha.array[i] = f64::from(sign * row.move_dir) * pivot;
                alpha.index[i] = i;
                dual[i] = f64::from(sign) * ratio * pivot;
                ranges[i] = if moves[i] == NONBASIC_MOVE_FREE {
                    INF
                } else {
                    (draw() % 5) as f64 * 0.3
                };
                priorities[i] = (draw() % 7) as u32;
                upper[mapping[i]] = ranges[i];
                priority_by_col[mapping[i]] = priorities[i];
            }
            alpha.count = n;
            for i in (1..n).rev() {
                alpha.index.swap(i, draw() % (i + 1));
            }

            row.choose_possible(&alpha, &moves, &dual, 1e-8);
            let (expected, mut flips) = full_sort_reference(&row, &ranges, &priorities, &mapping);
            let expected_theta = expected.map(|i| {
                let step = dual[i] / alpha.array[i];
                if step * f64::from(row.move_dir) < 0.0 {
                    0.0
                } else {
                    step
                }
            });
            if expected_theta == Some(0.0) {
                flips.clear();
            }
            let actual = row.choose_final(
                &alpha,
                &moves,
                &mapping,
                &dual,
                &lower,
                &upper,
                &priority_by_col,
            );
            assert_eq!(actual, expected, "trial {trial}");
            assert_eq!(row.flip_vars, flips, "trial {trial}");
            assert_eq!(row.work_count, flips.len());
            if let Some(theta) = expected_theta {
                assert_eq!(row.work_theta.to_bits(), theta.to_bits(), "trial {trial}");
            }
        }
    }

    #[test]
    fn early_bucket_exhaustion_preserves_rounded_group_capacity() {
        // The sampled slots all have ratio 2. Most entries have ratio 4,
        // so crossing the 2-bucket switches back to the contiguous scan.
        let n = 512;
        let mut alpha = SparseVec::new(n);
        alpha.copy_from_slice(&vec![1.0; n]);
        let mut dual = vec![4.0; n];
        for i in (8..n).step_by(16) {
            dual[i] = 2.0;
        }
        dual[50] = 1.0;
        dual[6] = 3.0;
        let moves = vec![1; n];
        let mapping: Vec<_> = (0..n).collect();
        let priorities: Vec<_> = (0..n as u32).rev().collect();
        let lower = vec![0.0; n];
        let upper = vec![0.1; n];
        let mut row = DualRow::new(n);
        let mut capacity = 1e-10;
        for _ in 0..33 {
            capacity += 0.1;
        }
        for (delta, expected_flips) in [(capacity, 1), (f64::next_up(capacity), 33)] {
            row.work_delta = delta;
            row.choose_possible(&alpha, &moves, &dual, 1e-8);
            let (entering, flips) = full_sort_reference(&row, &upper, &priorities, &mapping);
            assert_eq!(flips.len(), expected_flips);
            assert_eq!(
                row.choose_final(&alpha, &moves, &mapping, &dual, &lower, &upper, &priorities),
                entering
            );
            assert_eq!(row.flip_vars, flips);
        }
    }

    #[test]
    fn free_variable_limits_the_signed_dual_step() {
        let mut row = DualRow::new(2);
        row.dual_tol = 1e-7;
        row.move_dir = 1;
        row.work_delta = 1.0;

        let mut alpha = SparseVec::new(2);
        alpha.copy_from_slice(&[1.0, 50.0]);
        let dual = [-0.9e-7, 2.5e-6];
        let nb_move = [NONBASIC_MOVE_FREE, 1];
        let nb_idx = [0, 1];
        let lb = [-INF, 0.0];
        let ub = [INF, INF];
        row.choose_possible(&alpha, &nb_move, &dual, 1e-8);

        assert_eq!(
            row.choose_final(&alpha, &nb_move, &nb_idx, &dual, &lb, &ub, &[0, 1]),
            Some(0)
        );
        assert_eq!(row.work_theta, 0.0);
    }

    #[test]
    fn harris_tie_breaking_is_invariant_under_one_ulp_perturbations() {
        // Test both the first-group fast path (delta = 0.5) and multi-group
        // Stage 2 path (delta = 2.5, requiring a preceding bound flip).
        for (delta, ratio_max_drt) in [(0.5, 0.99), (0.5, 1.0), (2.5, 0.99), (2.5, 1.0)] {
            let moves = [1_i8; 4];
            let mapping = [10, 20, 30, 40];
            let lb = vec![0.0; 41];
            let ub = vec![1.0; 41];
            // Give cols 20 and 30 identical tie_priority so column index must
            // break ties deterministically even if |alpha| shifts by 1-8 ULPs.
            let mut priorities = vec![100_u32; 41];
            priorities[10] = 50;
            priorities[20] = 7;
            priorities[30] = 7;
            priorities[40] = 12;

            let base_alpha = [1.0_f64, 1.0, 1.0, 0.99];
            let base_dual = if delta > 1.0 {
                // Slot 0 flips first; slots 1..3 share ratio 1.0 in the second Harris group.
                [0.0, 1.0, 1.0, 0.99]
            } else {
                // All four sit at a degenerate zero reduced cost.
                [0.0, 0.0, 0.0, 0.0]
            };

            let eval = |alpha_vals: [f64; 4], dual_vals: [f64; 4]| {
                let mut row = DualRow::new(4);
                row.ratio_max_drt = ratio_max_drt;
                row.work_delta = delta;
                let mut alpha = SparseVec::new(4);
                alpha.copy_from_slice(&alpha_vals);
                row.choose_possible(&alpha, &moves, &dual_vals, 1e-8);
                row.choose_final(&alpha, &moves, &mapping, &dual_vals, &lb, &ub, &priorities)
            };

            let baseline = eval(base_alpha, base_dual);
            assert_eq!(
                baseline,
                Some(1),
                "col 20 (slot 1) must win over col 30 (slot 2)"
            );

            // Perturb |alpha| and reduced costs by +/- several ULPs (simulating
            // FMA / SIMD divergence between Intel Xeon and AMD Zen 5).
            for &(da1, da2, dd1, dd2) in &[
                (0.0, 1e-15, 0.0, 0.0),
                (-1e-15, 1e-15, 1e-15, -1e-15),
                (1e-13, -1e-13, -1e-15, 1e-15),
                (-5e-12, 5e-12, 0.0, 0.0),
            ] {
                let mut a = base_alpha;
                let mut d = base_dual;
                a[1] += da1;
                a[2] += da2;
                d[1] += dd1;
                d[2] += dd2;
                assert_eq!(
                    eval(a, d),
                    baseline,
                    "1-ULP perturbation flipped pivot (delta={delta}, ratio_max={ratio_max_drt})"
                );
            }

            // Boundary check when ratio_max_drt == 0.99: col 40 has |alpha| = 0.99
            // and lowest priority; nudging col 20 up by +1e-13 must not drop col 40.
            if ratio_max_drt == 0.99 {
                let mut p_edge = priorities.clone();
                p_edge[40] = 1;
                let eval_edge = |bump: f64| {
                    let mut row = DualRow::new(4);
                    row.ratio_max_drt = 0.99;
                    row.work_delta = delta;
                    let mut alpha = SparseVec::new(4);
                    let mut a = base_alpha;
                    a[1] += bump;
                    alpha.copy_from_slice(&a);
                    row.choose_possible(&alpha, &moves, &base_dual, 1e-8);
                    row.choose_final(&alpha, &moves, &mapping, &base_dual, &lb, &ub, &p_edge)
                };
                assert_eq!(eval_edge(0.0), Some(3));
                assert_eq!(eval_edge(1e-13), Some(3));
                assert_eq!(eval_edge(-1e-13), Some(3));
            }
        }
    }

    #[test]
    fn harris_zero_theta_group_tolerates_one_ulp_dual_noise() {
        // One candidate has signed_dual = -2e-7 (< -dual_tol), forcing theta = 0.0.
        // Another degenerate candidate has signed_dual = +2e-16 (1-ULP FMA noise)
        // and a much larger pivot; it must remain in the first Harris group.
        let mut row = DualRow::new(2);
        row.dual_tol = 1e-7;
        row.work_delta = 1.0;
        let mut alpha = SparseVec::new(2);
        alpha.copy_from_slice(&[1.0, 10.0]);
        let moves = [1_i8, 1];
        let mapping = [0, 1];
        let lb = [0.0, 0.0];
        let ub = [INF, INF];
        let prio = [0_u32, 1];

        for noise in [-2e-16, 0.0, 2e-16] {
            let dual = [-2e-7, noise];
            row.choose_possible(&alpha, &moves, &dual, 1e-8);
            assert_eq!(row.work_theta, 0.0);
            assert_eq!(
                row.choose_final(&alpha, &moves, &mapping, &dual, &lb, &ub, &prio),
                Some(1),
                "noise={noise:e} must not eject degenerate candidate from theta=0 group"
            );
        }
    }
}
