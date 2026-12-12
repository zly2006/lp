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

//! Safe Linux `perf_event_open` hardware PMU backend via `perf-event2`.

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
    /// L1 data-cache read-miss counter.
    l1d_load_misses: Option<Counter>,
    /// Last-level cache read-miss counter (falling back to generic cache misses).
    llc_load_misses: Option<Counter>,
    /// Data TLB read-miss counter.
    dtlb_load_misses: Option<Counter>,
    /// Branch misprediction counter.
    branch_misses: Option<Counter>,
}

impl HwPmuGuard {
    /// Start hardware PMU counting for the current thread and future child threads.
    pub fn start() -> Self {
        let l1d = Cache {
            which: CacheId::L1D,
            operation: CacheOp::READ,
            result: CacheResult::MISS,
        };
        let llc = Cache {
            which: CacheId::LL,
            operation: CacheOp::READ,
            result: CacheResult::MISS,
        };
        let dtlb = Cache {
            which: CacheId::DTLB,
            operation: CacheOp::READ,
            result: CacheResult::MISS,
        };
        Self {
            instructions: open_counter(Hardware::INSTRUCTIONS),
            cycles: open_counter(Hardware::CPU_CYCLES),
            l1d_load_misses: open_counter(l1d),
            // Some CPUs (e.g. AMD Zen 5) return ENOENT for HW_CACHE_LL;
            // fall back to generic hardware cache misses.
            llc_load_misses: open_counter(llc).or_else(|| open_counter(Hardware::CACHE_MISSES)),
            dtlb_load_misses: open_counter(dtlb),
            branch_misses: open_counter(Hardware::BRANCH_MISSES),
        }
    }

    /// Read all active counters and return a snapshot if any counter succeeded.
    pub fn finish(mut self) -> Option<HwPmuSnapshot> {
        let snap = HwPmuSnapshot {
            instructions: self.instructions.as_mut().and_then(|c| c.read().ok()),
            cycles: self.cycles.as_mut().and_then(|c| c.read().ok()),
            l1d_load_misses: self.l1d_load_misses.as_mut().and_then(|c| c.read().ok()),
            llc_load_misses: self.llc_load_misses.as_mut().and_then(|c| c.read().ok()),
            dtlb_load_misses: self.dtlb_load_misses.as_mut().and_then(|c| c.read().ok()),
            branch_misses: self.branch_misses.as_mut().and_then(|c| c.read().ok()),
        };
        if snap.is_empty() { None } else { Some(snap) }
    }
}
