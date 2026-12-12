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

//! Cross-platform cold-path sparse TLB/cache-line sampler and working-set accumulator.

use crate::{DEFAULT_SAMPLE_MASK, STLB_REF_ENTRIES};
use std::sync::{Mutex, OnceLock};

/// Bit shift for standard 4 KiB virtual memory pages (`1 << 12 = 4096`).
const PAGE_SHIFT: u32 = 12;
/// Bit shift for standard 64 B CPU cache lines (`1 << 6 = 64`).
const CACHE_LINE_SHIFT: u32 = 6;
/// Maximum indices sampled in a single [`LocalitySampler::sample_indices`] call.
const MAX_SAMPLE_INDICES: usize = 64;
/// Maximum parallel arrays sampled simultaneously in a single call.
const MAX_SAMPLE_ARRAYS: usize = 8;
/// Fixed stack buffer capacity (`MAX_SAMPLE_INDICES * MAX_SAMPLE_ARRAYS`).
const MAX_TOUCHES: usize = MAX_SAMPLE_INDICES * MAX_SAMPLE_ARRAYS;
/// Maximum spans merged on the stack when computing union working-set pages.
const MAX_WS_MERGE_SPANS: usize = 32;
/// Fixed non-zero deterministic seed for [`LocalitySampler::sample_random_stride`].
const DEFAULT_RNG_SEED: u64 = 0x9e37_79b9_7f4a_7c15;

/// Raw virtual-address span descriptor for a contiguous slice participating
/// in sparse indexed lookups or working-set accounting.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SliceSpan {
    /// Base virtual address of the first element (`0` when empty).
    pub base_addr: usize,
    /// Element stride in bytes (`std::mem::size_of::<T>()`).
    pub elem_bytes: usize,
    /// Number of addressable elements in the slice.
    pub len: usize,
}

impl SliceSpan {
    /// Construct a [`SliceSpan`] describing the address range of `slice`.
    #[inline(always)]
    pub fn of<T>(slice: &[T]) -> Self {
        Self {
            base_addr: if slice.is_empty() {
                0
            } else {
                slice.as_ptr() as usize
            },
            elem_bytes: std::mem::size_of::<T>(),
            len: slice.len(),
        }
    }

    /// Total byte length spanned by this slice.
    #[inline(always)]
    pub fn byte_len(&self) -> usize {
        self.len.saturating_mul(self.elem_bytes)
    }

    /// Inclusive `(first_page, last_page)` 4 KiB page range, or `None` if empty.
    #[inline(always)]
    fn page_range(&self) -> Option<(usize, usize)> {
        let bytes = self.byte_len();
        if bytes == 0 {
            return None;
        }
        let first = self.base_addr >> PAGE_SHIFT;
        let last = self.base_addr.saturating_add(bytes - 1) >> PAGE_SHIFT;
        Some((first, last))
    }

    /// Number of distinct 4 KiB virtual pages spanned by this slice.
    #[inline(always)]
    pub fn page_count(&self) -> usize {
        self.page_range()
            .map_or(0, |(first, last)| last.saturating_sub(first) + 1)
    }
}

/// Aggregated cold-path virtual-memory locality and working-set snapshot.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LocalitySnapshot {
    /// Total number of sampled lookup operations recorded.
    pub samples: u64,
    /// Average distinct 4 KiB pages touched per sampled lookup.
    pub pages_per_lookup: f64,
    /// Average distinct 64 B cache lines touched per sampled lookup.
    pub cl_per_lookup: f64,
    /// Peak estimated working set in 4 KiB pages across registered or sampled spans.
    pub ws_pages: usize,
}

impl LocalitySnapshot {
    /// Peak working-set footprint in MiB (`ws_pages * 4096 / 1024^2`).
    #[inline(always)]
    pub fn ws_mib(&self) -> f64 {
        (self.ws_pages as f64) * 4096.0 / (1024.0 * 1024.0)
    }

    /// Peak working-set pages normalized by reference STLB capacity (`1536` pages).
    #[inline(always)]
    pub fn stlb_pressure(&self) -> f64 {
        (self.ws_pages as f64) / STLB_REF_ENTRIES
    }

    /// Returns `true` when neither lookup samples nor working-set pages were recorded.
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.samples == 0 && self.ws_pages == 0
    }
}

/// Zero-allocation cold-path sparse TLB and cache-line locality sampler.
#[derive(Clone, Debug)]
pub struct LocalitySampler {
    /// Power-of-two bitmask controlling sampling cadence (`(step & mask) == 0`).
    sample_mask: u64,
    /// Inline SplitMix64 state for pseudo-random stride sampling.
    rng_state: u64,
    /// Total number of sampled lookup indices accumulated.
    samples: u64,
    /// Cumulative distinct 4 KiB pages touched across sampled batches.
    total_pages: u64,
    /// Cumulative distinct 64 B cache lines touched across sampled batches.
    total_cache_lines: u64,
    /// Peak working-set size in 4 KiB pages observed across registered/sampled spans.
    max_ws_pages: usize,
}

impl Default for LocalitySampler {
    fn default() -> Self {
        Self::new()
    }
}

impl LocalitySampler {
    /// Create a new sampler with the default 1-in-1024 cadence ([`DEFAULT_SAMPLE_MASK`]).
    #[inline]
    pub fn new() -> Self {
        Self::with_sample_mask(DEFAULT_SAMPLE_MASK)
    }

    /// Create a new sampler with a custom power-of-two bitmask (`0` samples every step).
    #[inline]
    pub fn with_sample_mask(sample_mask: u64) -> Self {
        Self {
            sample_mask,
            rng_state: DEFAULT_RNG_SEED,
            samples: 0,
            total_pages: 0,
            total_cache_lines: 0,
            max_ws_pages: 0,
        }
    }

    /// Fast-path cadence check: returns `true` when `step` falls on a sample boundary.
    #[inline(always)]
    pub fn should_sample(&self, step: u64) -> bool {
        (step & self.sample_mask) == 0
    }

    /// Update peak working-set footprint from `arrays` without sampling lookups.
    pub fn register_working_set(&mut self, arrays: &[SliceSpan]) {
        let ws = compute_working_set_pages(arrays);
        if ws > self.max_ws_pages {
            self.max_ws_pages = ws;
        }
    }

    /// Conditionally sample `indices` across `arrays` when `self.should_sample(step)`.
    #[inline(always)]
    pub fn maybe_sample(&mut self, step: u64, arrays: &[SliceSpan], indices: &[usize]) {
        if self.should_sample(step) {
            self.sample_indices(arrays, indices);
        }
    }

    /// Conditionally sample pseudo-random indices in `0..n_elems` when `self.should_sample(step)`.
    #[inline(always)]
    pub fn maybe_sample_random(&mut self, step: u64, arrays: &[SliceSpan], n_elems: usize) {
        if self.should_sample(step) {
            self.sample_random_stride(arrays, n_elems);
        }
    }

    /// Sample up to 64 evenly strided indices from `indices` across up to 8 parallel `arrays`,
    /// counting distinct 4 KiB pages and 64 B cache lines touched using stack-only buffers.
    pub fn sample_indices(&mut self, arrays: &[SliceSpan], indices: &[usize]) {
        self.register_working_set(arrays);
        if arrays.is_empty() || indices.is_empty() {
            return;
        }
        let active_arrays = &arrays[..arrays.len().min(MAX_SAMPLE_ARRAYS)];
        let n_pick = indices.len().min(MAX_SAMPLE_INDICES);

        let mut pages = [0usize; MAX_TOUCHES];
        let mut cls = [0usize; MAX_TOUCHES];
        let mut touch_count = 0usize;
        let mut valid_lookups = 0u64;

        for i in 0..n_pick {
            let pos = if indices.len() <= MAX_SAMPLE_INDICES {
                i
            } else {
                (i * indices.len()) / MAX_SAMPLE_INDICES
            };
            let idx = indices[pos];
            let before = touch_count;
            for span in active_arrays {
                if idx < span.len && span.elem_bytes > 0 {
                    let addr = span
                        .base_addr
                        .wrapping_add(idx.wrapping_mul(span.elem_bytes));
                    pages[touch_count] = addr >> PAGE_SHIFT;
                    cls[touch_count] = addr >> CACHE_LINE_SHIFT;
                    touch_count += 1;
                }
            }
            if touch_count > before {
                valid_lookups += 1;
            }
        }

        if valid_lookups == 0 || touch_count == 0 {
            return;
        }

        pages[..touch_count].sort_unstable();
        let distinct_pages = count_unique_sorted(&pages[..touch_count]);
        cls[..touch_count].sort_unstable();
        let distinct_cls = count_unique_sorted(&cls[..touch_count]);

        self.samples = self.samples.saturating_add(valid_lookups);
        self.total_pages = self.total_pages.saturating_add(distinct_pages as u64);
        self.total_cache_lines = self.total_cache_lines.saturating_add(distinct_cls as u64);
    }

    /// Draw up to 64 pseudo-random indices in `[0, n_elems)` using an inline SplitMix64 PRNG
    /// and sample them across `arrays`.
    pub fn sample_random_stride(&mut self, arrays: &[SliceSpan], n_elems: usize) {
        if n_elems == 0 || arrays.is_empty() {
            self.register_working_set(arrays);
            return;
        }
        let n_pick = n_elems.min(MAX_SAMPLE_INDICES);
        let mut idx_buf = [0usize; MAX_SAMPLE_INDICES];
        for slot in &mut idx_buf[..n_pick] {
            *slot = (self.next_u64() as usize) % n_elems;
        }
        self.sample_indices(arrays, &idx_buf[..n_pick]);
    }

    /// Snapshot accumulated locality metrics.
    pub fn snapshot(&self) -> LocalitySnapshot {
        let (pages_per_lookup, cl_per_lookup) = if self.samples > 0 {
            let denom = self.samples as f64;
            (
                self.total_pages as f64 / denom,
                self.total_cache_lines as f64 / denom,
            )
        } else {
            (0.0, 0.0)
        };
        LocalitySnapshot {
            samples: self.samples,
            pages_per_lookup,
            cl_per_lookup,
            ws_pages: self.max_ws_pages,
        }
    }

    /// Reset accumulated counters while preserving the configured sample mask.
    pub fn reset(&mut self) {
        self.samples = 0;
        self.total_pages = 0;
        self.total_cache_lines = 0;
        self.max_ws_pages = 0;
    }

    /// Advance the inline SplitMix64 generator.
    #[inline(always)]
    fn next_u64(&mut self) -> u64 {
        self.rng_state = self.rng_state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.rng_state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

/// Count distinct entries in a non-empty sorted slice.
#[inline]
fn count_unique_sorted(sorted: &[usize]) -> usize {
    if sorted.is_empty() {
        return 0;
    }
    let mut unique = 1usize;
    let mut prev = sorted[0];
    for &v in &sorted[1..] {
        if v != prev {
            unique += 1;
            prev = v;
        }
    }
    unique
}

/// Compute total 4 KiB pages spanned by `arrays`, merging overlapping intervals
/// on the stack for up to 32 spans (zero heap allocations).
fn compute_working_set_pages(arrays: &[SliceSpan]) -> usize {
    if arrays.is_empty() {
        return 0;
    }
    if arrays.len() > MAX_WS_MERGE_SPANS {
        return arrays
            .iter()
            .fold(0usize, |acc, s| acc.saturating_add(s.page_count()));
    }
    let mut ranges = [(0usize, 0usize); MAX_WS_MERGE_SPANS];
    let mut count = 0usize;
    for span in arrays {
        if let Some(r) = span.page_range() {
            ranges[count] = r;
            count += 1;
        }
    }
    if count == 0 {
        return 0;
    }
    ranges[..count].sort_unstable();
    let mut total = 0usize;
    let (mut cur_start, mut cur_end) = ranges[0];
    for &(start, end) in &ranges[1..count] {
        if start <= cur_end.saturating_add(1) {
            if end > cur_end {
                cur_end = end;
            }
        } else {
            total = total.saturating_add(cur_end.saturating_sub(cur_start) + 1);
            cur_start = start;
            cur_end = end;
        }
    }
    total.saturating_add(cur_end.saturating_sub(cur_start) + 1)
}

/// Thread-safe accumulator merging cold-path locality snapshots across solver phases.
#[derive(Default)]
struct LocalityAccumulator {
    /// Total sampled lookups merged across all callers.
    samples: u64,
    /// Weighted sum of pages touched (`pages_per_lookup * samples`).
    weighted_pages: f64,
    /// Weighted sum of cache lines touched (`cl_per_lookup * samples`).
    weighted_cls: f64,
    /// Peak working-set pages observed across all callers.
    max_ws_pages: usize,
}

/// Access the process-wide locality accumulator (compiled only under `mem-telemetry`).
fn global_accumulator() -> &'static Mutex<LocalityAccumulator> {
    static ACC: OnceLock<Mutex<LocalityAccumulator>> = OnceLock::new();
    ACC.get_or_init(|| Mutex::new(LocalityAccumulator::default()))
}

/// Clear the process-wide locality accumulator at the start of a solve.
pub fn reset_global_locality() {
    let mut guard = global_accumulator()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    *guard = LocalityAccumulator::default();
}

/// Merge a [`LocalitySnapshot`] into the process-wide locality accumulator.
pub fn record_locality(snap: LocalitySnapshot) {
    if snap.is_empty() {
        return;
    }
    let mut guard = global_accumulator()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if snap.samples > 0 {
        let n = snap.samples as f64;
        guard.samples = guard.samples.saturating_add(snap.samples);
        guard.weighted_pages += snap.pages_per_lookup * n;
        guard.weighted_cls += snap.cl_per_lookup * n;
    }
    if snap.ws_pages > guard.max_ws_pages {
        guard.max_ws_pages = snap.ws_pages;
    }
}

/// Register a set of slice spans into the process-wide working-set high-water mark.
pub fn record_working_set(arrays: &[SliceSpan]) {
    let ws_pages = compute_working_set_pages(arrays);
    if ws_pages == 0 {
        return;
    }
    let mut guard = global_accumulator()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if ws_pages > guard.max_ws_pages {
        guard.max_ws_pages = ws_pages;
    }
}

/// Read the current process-wide aggregated [`LocalitySnapshot`].
pub fn global_locality_snapshot() -> LocalitySnapshot {
    let guard = global_accumulator()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let (pages_per_lookup, cl_per_lookup) = if guard.samples > 0 {
        let denom = guard.samples as f64;
        (guard.weighted_pages / denom, guard.weighted_cls / denom)
    } else {
        (0.0, 0.0)
    };
    LocalitySnapshot {
        samples: guard.samples,
        pages_per_lookup,
        cl_per_lookup,
        ws_pages: guard.max_ws_pages,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_bounds_halves_tlb_and_cache_line_touches_vs_split_arrays() {
        const N: usize = 2_000_000;
        let packed: Vec<[f64; 2]> = vec![[0.0, 1.0]; N];
        let lower: Vec<f64> = vec![0.0; N];
        let upper: Vec<f64> = vec![1.0; N];

        let mut packed_sampler = LocalitySampler::with_sample_mask(0);
        let mut split_sampler = LocalitySampler::with_sample_mask(0);

        let packed_spans = [SliceSpan::of(&packed)];
        let split_spans = [SliceSpan::of(&lower), SliceSpan::of(&upper)];

        for _ in 0..32 {
            packed_sampler.sample_random_stride(&packed_spans, N);
            split_sampler.sample_random_stride(&split_spans, N);
        }

        let packed_snap = packed_sampler.snapshot();
        let split_snap = split_sampler.snapshot();

        assert_eq!(packed_snap.samples, 32 * 64);
        assert_eq!(split_snap.samples, 32 * 64);

        // Packed [f64; 2] touches ~1 page and ~1 cache line per random lookup.
        assert!(
            (0.90..=1.05).contains(&packed_snap.pages_per_lookup),
            "expected packed pages_per_lookup ~1.0, got {}",
            packed_snap.pages_per_lookup
        );
        assert!(
            (0.95..=1.05).contains(&packed_snap.cl_per_lookup),
            "expected packed cl_per_lookup ~1.0, got {}",
            packed_snap.cl_per_lookup
        );

        // Split lower+upper touches ~2 pages and ~2 cache lines per random lookup.
        assert!(
            (1.85..=2.05).contains(&split_snap.pages_per_lookup),
            "expected split pages_per_lookup ~2.0, got {}",
            split_snap.pages_per_lookup
        );
        assert!(
            (1.90..=2.05).contains(&split_snap.cl_per_lookup),
            "expected split cl_per_lookup ~2.0, got {}",
            split_snap.cl_per_lookup
        );

        // Clear ~2x reduction in both TLB page and cache-line pressure.
        assert!(split_snap.pages_per_lookup / packed_snap.pages_per_lookup > 1.85);
        assert!(split_snap.cl_per_lookup / packed_snap.cl_per_lookup > 1.90);

        // Working set for 2M * 16B = 32 MiB (~8192 pages, stlb pressure ~5.33x).
        assert!(packed_snap.ws_mib() >= 30.0 && packed_snap.ws_mib() <= 33.0);
        assert!(packed_snap.stlb_pressure() > 5.0);
    }
}
