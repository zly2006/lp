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

/// Zero-sized stub for `HwPmuSnapshot` when `mem-telemetry` is disabled.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HwPmuSnapshot;

impl HwPmuSnapshot {
    /// Zero-cost stub returning `None`.
    #[inline(always)]
    pub fn ipc(&self) -> Option<f64> {
        None
    }

    /// Zero-cost stub returning `None`.
    #[inline(always)]
    pub fn l1d_mpki(&self) -> Option<f64> {
        None
    }

    /// Zero-cost stub returning `None`.
    #[inline(always)]
    pub fn llc_mpki(&self) -> Option<f64> {
        None
    }

    /// Zero-cost stub returning `None`.
    #[inline(always)]
    pub fn dtlb_mpki(&self) -> Option<f64> {
        None
    }

    /// Zero-cost stub returning `None`.
    #[inline(always)]
    pub fn branch_mpki(&self) -> Option<f64> {
        None
    }

    /// Zero-cost stub returning `true`.
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        true
    }

    /// Zero-cost stub returning `None`.
    #[inline(always)]
    pub fn format_summary(&self) -> Option<String> {
        None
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disabled_feature_types_are_zero_sized_noops() {
        assert_eq!(std::mem::size_of::<HwPmuGuard>(), 0);
        assert_eq!(std::mem::size_of::<HwPmuSnapshot>(), 0);
        assert!(HwPmuGuard::start().finish().is_none());
        assert!(HwPmuSnapshot.format_summary().is_none());
    }
}
