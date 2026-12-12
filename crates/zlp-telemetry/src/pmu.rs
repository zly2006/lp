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

//! Cross-platform hardware PMU counter capture (`perf-event2` on Linux, `kperf` on macOS).

use std::fmt::Write as _;

/// Aggregated hardware PMU counter deltas over a profiled region.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HwPmuSnapshot {
    /// Retired user-space instructions, if supported and readable.
    pub instructions: Option<u64>,
    /// Unhalted user-space CPU cycles, if supported and readable.
    pub cycles: Option<u64>,
    /// L1 data-cache read misses, if supported and readable.
    pub l1d_load_misses: Option<u64>,
    /// Last-level cache load misses (with hardware cache-miss fallback), if readable.
    pub llc_load_misses: Option<u64>,
    /// Data TLB load misses, if supported and readable.
    pub dtlb_load_misses: Option<u64>,
    /// Branch mispredictions, if supported and readable.
    pub branch_misses: Option<u64>,
}

impl HwPmuSnapshot {
    #[inline]
    fn mpki(&self, misses: Option<u64>) -> Option<f64> {
        let insns = self.instructions.filter(|&v| v > 0)?;
        Some((misses? as f64) * 1000.0 / (insns as f64))
    }

    /// Retired instructions per unhalted CPU cycle (IPC).
    pub fn ipc(&self) -> Option<f64> {
        let insns = self.instructions?;
        let cycles = self.cycles.filter(|&v| v > 0)?;
        Some((insns as f64) / (cycles as f64))
    }

    /// L1 data-cache load misses per thousand retired instructions (MPKI).
    pub fn l1d_mpki(&self) -> Option<f64> {
        self.mpki(self.l1d_load_misses)
    }

    /// Last-level cache misses per thousand retired instructions (MPKI).
    pub fn llc_mpki(&self) -> Option<f64> {
        self.mpki(self.llc_load_misses)
    }

    /// Data TLB load misses per thousand retired instructions (MPKI).
    pub fn dtlb_mpki(&self) -> Option<f64> {
        self.mpki(self.dtlb_load_misses)
    }

    /// Branch mispredictions per thousand retired instructions (MPKI).
    pub fn branch_mpki(&self) -> Option<f64> {
        self.mpki(self.branch_misses)
    }

    /// Returns `true` when no hardware counters produced a valid reading.
    pub fn is_empty(&self) -> bool {
        self.instructions.is_none()
            && self.cycles.is_none()
            && self.l1d_load_misses.is_none()
            && self.llc_load_misses.is_none()
            && self.dtlb_load_misses.is_none()
            && self.branch_misses.is_none()
    }

    /// Format a concise single-line CLI summary, or `None` if no ratios are available.
    pub fn format_summary(&self) -> Option<String> {
        let mut out = String::new();
        let fields = [
            ("IPC", self.ipc()),
            ("L1d_MPKI", self.l1d_mpki()),
            ("LLC_MPKI", self.llc_mpki()),
            ("dTLB_MPKI", self.dtlb_mpki()),
            ("br_MPKI", self.branch_mpki()),
        ];
        for (label, val) in fields {
            if let Some(v) = val {
                if out.is_empty() {
                    out.push_str("PMU: ");
                } else {
                    out.push(' ');
                }
                let _ = write!(out, "{label}={v:.2}");
            }
        }
        if out.is_empty() { None } else { Some(out) }
    }
}

#[cfg(target_os = "linux")]
#[path = "pmu_linux.rs"]
mod platform;

#[cfg(target_os = "macos")]
#[path = "pmu_macos.rs"]
mod platform;

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
mod platform {
    use super::HwPmuSnapshot;

    /// No-op PMU guard on platforms without a configured hardware PMU backend.
    #[derive(Debug)]
    pub struct HwPmuGuard;

    impl HwPmuGuard {
        /// Start hardware PMU counting (no-op on unsupported platforms).
        #[inline(always)]
        pub fn start() -> Self {
            Self
        }

        /// Finish hardware PMU counting (returns `None` on unsupported platforms).
        #[inline(always)]
        pub fn finish(self) -> Option<HwPmuSnapshot> {
            None
        }
    }
}

pub use platform::HwPmuGuard;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hw_pmu_guard_graceful_on_all_platforms() {
        let guard = HwPmuGuard::start();
        let mut acc = 0u64;
        for i in 0..10_000u64 {
            acc = acc.wrapping_add(i.wrapping_mul(3));
        }
        std::hint::black_box(acc);
        if let Some(snap) = guard.finish() {
            for v in [
                snap.ipc(),
                snap.l1d_mpki(),
                snap.llc_mpki(),
                snap.dtlb_mpki(),
                snap.branch_mpki(),
            ]
            .into_iter()
            .flatten()
            {
                assert!(v >= 0.0 && v.is_finite());
            }
        }
    }

    #[test]
    fn pmu_summary_formats_available_fields_only() {
        let snap = HwPmuSnapshot {
            instructions: Some(1_000_000),
            cycles: Some(500_000),
            l1d_load_misses: Some(12_500),
            llc_load_misses: None,
            dtlb_load_misses: Some(420),
            branch_misses: Some(3_100),
        };
        assert_eq!(
            snap.format_summary().as_deref(),
            Some("PMU: IPC=2.00 L1d_MPKI=12.50 dTLB_MPKI=0.42 br_MPKI=3.10")
        );
        assert!(HwPmuSnapshot::default().format_summary().is_none());
    }
}
