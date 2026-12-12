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

//! Opt-in developer memory-locality, TLB, and hardware PMU telemetry (`mem-telemetry`).
//!
//! When the `mem-telemetry` Cargo feature is disabled (the default for all
//! production and benchmark builds), every public type compiles to a zero-sized
//! stub (`size_of == 0`) whose methods are empty `#[inline(always)]` no-ops,
//! adding zero runtime instructions, zero memory footprint, and zero extra
//! dependencies.
//!
//! When `mem-telemetry` is enabled, two complementary layers are active:
//! 1. **Linux Hardware PMU** ([`HwPmuGuard`]): Safe `perf-event2` user-space
//!    counters with `inherit = true` so child threads (e.g. Rayon pools spawned
//!    after [`HwPmuGuard::start`]) are automatically captured.
//! 2. **Cross-Platform Cold-Path Locality Sampler** ([`LocalitySampler`]):
//!    Stack-only sparse TLB/cache-line sampler at a power-of-two cadence
//!    (default 1-in-1024) plus peak working-set and STLB pressure accounting.

/// Default power-of-two bitmask for 1-in-1024 cold-path locality sampling.
pub const DEFAULT_SAMPLE_MASK: u64 = 1023;

/// Reference L2/STLB 4 KiB page capacity used to compute normalized STLB pressure.
pub const STLB_REF_ENTRIES: f64 = 1536.0;

#[cfg(feature = "mem-telemetry")]
mod locality;
#[cfg(feature = "mem-telemetry")]
mod pmu;
#[cfg(not(feature = "mem-telemetry"))]
mod stub;

#[cfg(feature = "mem-telemetry")]
pub use locality::{
    LocalitySampler, LocalitySnapshot, SliceSpan, global_locality_snapshot, record_locality,
    record_working_set, reset_global_locality,
};
#[cfg(feature = "mem-telemetry")]
pub use pmu::{HwPmuGuard, HwPmuSnapshot};

#[cfg(not(feature = "mem-telemetry"))]
pub use stub::{
    HwPmuGuard, HwPmuSnapshot, LocalitySampler, LocalitySnapshot, MemoryTelemetry, SliceSpan,
    global_locality_snapshot, record_locality, record_working_set, reset_global_locality,
};

#[cfg(feature = "mem-telemetry")]
mod report {
    use super::{HwPmuSnapshot, LocalitySnapshot};
    use std::fmt::Write as _;

    /// Combined cold-path locality and hardware PMU telemetry report for a solve.
    #[derive(Clone, Copy, Debug, Default, PartialEq)]
    pub struct MemoryTelemetry {
        /// Cold-path virtual-memory locality and working-set snapshot.
        pub locality: LocalitySnapshot,
        /// Optional Linux hardware PMU snapshot (`None` if unsupported or denied).
        pub pmu: Option<HwPmuSnapshot>,
    }

    impl MemoryTelemetry {
        /// Format a concise single-line summary for CLI reporting, or `None` when empty.
        pub fn format_summary(&self) -> Option<String> {
            let has_ws = self.locality.ws_pages > 0;
            let has_samples = self.locality.samples > 0;

            let mut pmu_buf = String::new();
            if let Some(pmu) = self.pmu {
                if let Some(dtlb) = pmu.dtlb_mpki() {
                    let _ = write!(pmu_buf, "dTLB_MPKI={dtlb:.2}");
                }
                if let Some(llc) = pmu.llc_mpki() {
                    if !pmu_buf.is_empty() {
                        pmu_buf.push(' ');
                    }
                    let _ = write!(pmu_buf, "LLC_MPKI={llc:.2}");
                }
                if let Some(ipc) = pmu.ipc() {
                    if !pmu_buf.is_empty() {
                        pmu_buf.push(' ');
                    }
                    let _ = write!(pmu_buf, "IPC={ipc:.2}");
                }
            }
            let has_pmu = !pmu_buf.is_empty();

            if !has_ws && !has_samples && !has_pmu {
                return None;
            }

            let mut out = String::from("Memory:");
            if has_ws {
                let _ = write!(
                    out,
                    " ws={:.1}MiB ({}pg, stlb={:.2}x)",
                    self.locality.ws_mib(),
                    self.locality.ws_pages,
                    self.locality.stlb_pressure()
                );
            }
            if has_samples {
                let _ = write!(
                    out,
                    " sample={:.2}pg/op {:.2}cl/op",
                    self.locality.pages_per_lookup, self.locality.cl_per_lookup
                );
            }
            if has_pmu {
                if has_ws || has_samples {
                    out.push_str(" | PMU: ");
                } else {
                    out.push_str(" PMU: ");
                }
                out.push_str(&pmu_buf);
            }
            Some(out)
        }
    }
}

#[cfg(feature = "mem-telemetry")]
pub use report::MemoryTelemetry;

#[cfg(all(test, feature = "mem-telemetry"))]
mod tests {
    use super::*;

    #[test]
    fn memory_telemetry_format_omits_absent_sections() {
        let ws_only = MemoryTelemetry {
            locality: LocalitySnapshot {
                samples: 0,
                pages_per_lookup: 0.0,
                cl_per_lookup: 0.0,
                ws_pages: 3640,
            },
            pmu: None,
        };
        let s = ws_only.format_summary().expect("ws_only should format");
        assert!(s.starts_with("Memory: ws=14.2MiB (3640pg, stlb=2.37x)"));
        assert!(!s.contains("sample="));
        assert!(!s.contains("PMU:"));

        let full = MemoryTelemetry {
            locality: LocalitySnapshot {
                samples: 1024,
                pages_per_lookup: 1.18,
                cl_per_lookup: 1.21,
                ws_pages: 3640,
            },
            pmu: Some(HwPmuSnapshot {
                instructions: Some(1_000_000),
                cycles: Some(543_478),
                dtlb_load_misses: Some(3_420),
                llc_load_misses: None,
            }),
        };
        let s_full = full.format_summary().expect("full should format");
        assert!(s_full.contains("sample=1.18pg/op 1.21cl/op"));
        assert!(s_full.contains("| PMU: dTLB_MPKI=3.42 IPC=1.84"));
        assert!(!s_full.contains("LLC_MPKI="));
    }
}
