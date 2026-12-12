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

//! Zero-sized no-op stubs compiled when the `mem-telemetry` feature is disabled.

/// Zero-sized stub for `SliceSpan` when `mem-telemetry` is disabled.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SliceSpan;

impl SliceSpan {
    /// Zero-cost no-op span constructor.
    #[inline(always)]
    pub fn of<T>(_slice: &[T]) -> Self {
        Self
    }

    /// Zero-cost stub returning `0`.
    #[inline(always)]
    pub fn byte_len(&self) -> usize {
        0
    }

    /// Zero-cost stub returning `0`.
    #[inline(always)]
    pub fn page_count(&self) -> usize {
        0
    }
}

/// Zero-sized stub for `HwPmuSnapshot` when `mem-telemetry` is disabled.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HwPmuSnapshot;

impl HwPmuSnapshot {
    /// Zero-cost stub returning `None`.
    #[inline(always)]
    pub fn dtlb_mpki(&self) -> Option<f64> {
        None
    }

    /// Zero-cost stub returning `None`.
    #[inline(always)]
    pub fn llc_mpki(&self) -> Option<f64> {
        None
    }

    /// Zero-cost stub returning `None`.
    #[inline(always)]
    pub fn ipc(&self) -> Option<f64> {
        None
    }

    /// Zero-cost stub returning `true`.
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        true
    }
}

/// Zero-sized stub for `HwPmuGuard` when `mem-telemetry` is disabled.
#[derive(Debug, Default)]
pub struct HwPmuGuard;

impl HwPmuGuard {
    /// Zero-cost no-op PMU start.
    #[inline(always)]
    pub fn start() -> Self {
        Self
    }

    /// Zero-cost no-op PMU finish returning `None`.
    #[inline(always)]
    pub fn finish(self) -> Option<HwPmuSnapshot> {
        None
    }
}

/// Zero-sized stub for `LocalitySnapshot` when `mem-telemetry` is disabled.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LocalitySnapshot;

impl LocalitySnapshot {
    /// Zero-cost stub returning `0.0`.
    #[inline(always)]
    pub fn ws_mib(&self) -> f64 {
        0.0
    }

    /// Zero-cost stub returning `0.0`.
    #[inline(always)]
    pub fn stlb_pressure(&self) -> f64 {
        0.0
    }

    /// Zero-cost stub returning `true`.
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        true
    }
}

/// Zero-sized stub for `LocalitySampler` when `mem-telemetry` is disabled.
#[derive(Clone, Copy, Debug, Default)]
pub struct LocalitySampler;

impl LocalitySampler {
    /// Zero-cost no-op constructor.
    #[inline(always)]
    pub fn new() -> Self {
        Self
    }

    /// Zero-cost no-op constructor with custom mask.
    #[inline(always)]
    pub fn with_sample_mask(_sample_mask: u64) -> Self {
        Self
    }

    /// Zero-cost stub always returning `false`.
    #[inline(always)]
    pub fn should_sample(&self, _step: u64) -> bool {
        false
    }

    /// Zero-cost no-op working-set registration.
    #[inline(always)]
    pub fn register_working_set(&mut self, _arrays: &[SliceSpan]) {}

    /// Zero-cost no-op conditional sampling.
    #[inline(always)]
    pub fn maybe_sample(&mut self, _step: u64, _arrays: &[SliceSpan], _indices: &[usize]) {}

    /// Zero-cost no-op conditional random-stride sampling.
    #[inline(always)]
    pub fn maybe_sample_random(&mut self, _step: u64, _arrays: &[SliceSpan], _n_elems: usize) {}

    /// Zero-cost no-op explicit index sampling.
    #[inline(always)]
    pub fn sample_indices(&mut self, _arrays: &[SliceSpan], _indices: &[usize]) {}

    /// Zero-cost no-op random-stride sampling.
    #[inline(always)]
    pub fn sample_random_stride(&mut self, _arrays: &[SliceSpan], _n_elems: usize) {}

    /// Zero-cost stub returning an empty [`LocalitySnapshot`].
    #[inline(always)]
    pub fn snapshot(&self) -> LocalitySnapshot {
        LocalitySnapshot
    }

    /// Zero-cost no-op reset.
    #[inline(always)]
    pub fn reset(&mut self) {}
}

/// Zero-sized stub for `MemoryTelemetry` when `mem-telemetry` is disabled.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MemoryTelemetry;

impl MemoryTelemetry {
    /// Zero-cost stub returning `None`.
    #[inline(always)]
    pub fn format_summary(&self) -> Option<String> {
        None
    }
}

/// Zero-cost no-op global accumulator reset.
#[inline(always)]
pub fn reset_global_locality() {}

/// Zero-cost no-op global locality recording.
#[inline(always)]
pub fn record_locality(_snap: LocalitySnapshot) {}

/// Zero-cost no-op global working-set registration.
#[inline(always)]
pub fn record_working_set(_arrays: &[SliceSpan]) {}

/// Zero-cost stub returning an empty [`LocalitySnapshot`].
#[inline(always)]
pub fn global_locality_snapshot() -> LocalitySnapshot {
    LocalitySnapshot
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disabled_feature_types_are_zero_sized_noops() {
        assert_eq!(std::mem::size_of::<LocalitySampler>(), 0);
        assert_eq!(std::mem::size_of::<HwPmuGuard>(), 0);
        assert_eq!(std::mem::size_of::<HwPmuSnapshot>(), 0);
        assert_eq!(std::mem::size_of::<LocalitySnapshot>(), 0);
        assert_eq!(std::mem::size_of::<SliceSpan>(), 0);
        assert_eq!(std::mem::size_of::<MemoryTelemetry>(), 0);

        let data = vec![1.0_f64; 128];
        let span = SliceSpan::of(&data);
        let mut sampler = LocalitySampler::new();
        assert!(!sampler.should_sample(0));
        sampler.maybe_sample(0, &[span], &[0, 1, 2]);
        sampler.sample_random_stride(&[span], data.len());
        assert!(sampler.snapshot().is_empty());

        let guard = HwPmuGuard::start();
        assert!(guard.finish().is_none());
        assert!(MemoryTelemetry.format_summary().is_none());
    }
}
