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

//! Safe hardware PMU counter capture backed by `perf-event2` on Linux.

/// Aggregated hardware PMU counter deltas over a profiled region.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HwPmuSnapshot {
    /// Retired user-space instructions, if supported and readable.
    pub instructions: Option<u64>,
    /// Unhalted user-space CPU cycles, if supported and readable.
    pub cycles: Option<u64>,
    /// Data TLB load misses, if supported and readable.
    pub dtlb_load_misses: Option<u64>,
    /// Last-level cache load misses (with hardware cache-miss fallback), if readable.
    pub llc_load_misses: Option<u64>,
}

impl HwPmuSnapshot {
    /// Data TLB load misses per thousand retired instructions (MPKI).
    pub fn dtlb_mpki(&self) -> Option<f64> {
        let insns = self.instructions.filter(|&v| v > 0)?;
        let misses = self.dtlb_load_misses?;
        Some((misses as f64) * 1000.0 / (insns as f64))
    }

    /// Last-level cache misses per thousand retired instructions (MPKI).
    pub fn llc_mpki(&self) -> Option<f64> {
        let insns = self.instructions.filter(|&v| v > 0)?;
        let misses = self.llc_load_misses?;
        Some((misses as f64) * 1000.0 / (insns as f64))
    }

    /// Retired instructions per unhalted CPU cycle (IPC).
    pub fn ipc(&self) -> Option<f64> {
        let insns = self.instructions?;
        let cycles = self.cycles.filter(|&v| v > 0)?;
        Some((insns as f64) / (cycles as f64))
    }

    /// Returns `true` when no hardware counters produced a valid reading.
    pub fn is_empty(&self) -> bool {
        self.instructions.is_none()
            && self.cycles.is_none()
            && self.dtlb_load_misses.is_none()
            && self.llc_load_misses.is_none()
    }
}

#[cfg(target_os = "linux")]
mod platform {
    use super::HwPmuSnapshot;
    use perf_event::events::{Cache, CacheId, CacheOp, CacheResult, Event, Hardware};
    use perf_event::{Builder, Counter};

    /// Open a single inherited user-space perf counter and enable it immediately.
    fn open_counter(event: impl Event) -> Option<Counter> {
        Builder::new(event)
            .inherit(true)
            .exclude_kernel(true)
            .exclude_hv(true)
            .enabled(true)
            .build()
            .ok()
    }

    /// RAII guard owning open Linux `perf_event` counters across a profiled scope.
    ///
    /// Counters are opened with `inherit = true` and user-space filtering
    /// (`exclude_kernel = true`, `exclude_hv = true`), capturing child threads
    /// created after [`HwPmuGuard::start`] even under `perf_event_paranoid = 2`.
    #[derive(Debug)]
    pub struct HwPmuGuard {
        /// Retired instructions counter.
        instructions: Option<Counter>,
        /// Unhalted CPU cycles counter.
        cycles: Option<Counter>,
        /// Data TLB read-miss counter.
        dtlb_load_misses: Option<Counter>,
        /// Last-level cache read-miss counter (falling back to generic cache misses).
        llc_load_misses: Option<Counter>,
    }

    impl HwPmuGuard {
        /// Start hardware PMU counting for the current thread and future child threads.
        pub fn start() -> Self {
            let dtlb = Cache {
                which: CacheId::DTLB,
                operation: CacheOp::READ,
                result: CacheResult::MISS,
            };
            let llc = Cache {
                which: CacheId::LL,
                operation: CacheOp::READ,
                result: CacheResult::MISS,
            };
            Self {
                instructions: open_counter(Hardware::INSTRUCTIONS),
                cycles: open_counter(Hardware::CPU_CYCLES),
                dtlb_load_misses: open_counter(dtlb),
                // Some CPUs (e.g. AMD Zen 5) return ENOENT for HW_CACHE_LL;
                // fall back to generic hardware cache misses.
                llc_load_misses: open_counter(llc).or_else(|| open_counter(Hardware::CACHE_MISSES)),
            }
        }

        /// Read all active counters and return a snapshot if any counter succeeded.
        pub fn finish(mut self) -> Option<HwPmuSnapshot> {
            let snap = HwPmuSnapshot {
                instructions: self.instructions.as_mut().and_then(|c| c.read().ok()),
                cycles: self.cycles.as_mut().and_then(|c| c.read().ok()),
                dtlb_load_misses: self.dtlb_load_misses.as_mut().and_then(|c| c.read().ok()),
                llc_load_misses: self.llc_load_misses.as_mut().and_then(|c| c.read().ok()),
            };
            if snap.is_empty() { None } else { Some(snap) }
        }
    }
}

#[cfg(not(target_os = "linux"))]
mod platform {
    use super::HwPmuSnapshot;

    /// No-op PMU guard on non-Linux platforms where `perf_event_open` is unavailable.
    #[derive(Debug)]
    pub struct HwPmuGuard;

    impl HwPmuGuard {
        /// Start hardware PMU counting (no-op on non-Linux platforms).
        #[inline(always)]
        pub fn start() -> Self {
            Self
        }

        /// Finish hardware PMU counting (returns `None` on non-Linux platforms).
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
            if let Some(mpki) = snap.dtlb_mpki() {
                assert!(mpki >= 0.0 && mpki.is_finite());
            }
            if let Some(mpki) = snap.llc_mpki() {
                assert!(mpki >= 0.0 && mpki.is_finite());
            }
            if let Some(ipc) = snap.ipc() {
                assert!(ipc >= 0.0 && ipc.is_finite());
            }
        }
    }
}
