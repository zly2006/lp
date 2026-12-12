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

//! Opt-in developer hardware PMU performance telemetry (`mem-telemetry`).
//!
//! When the `mem-telemetry` Cargo feature is disabled (the default for all
//! production and benchmark builds), every public type compiles to a zero-sized
//! stub (`size_of == 0`) with empty `#[inline(always)]` no-ops, adding zero
//! runtime instructions, zero memory footprint, and zero extra dependencies.
//!
//! When `mem-telemetry` is enabled:
//! - On **Linux**, [`HwPmuGuard`] opens safe `perf-event2` user-space hardware
//!   counters with `inherit = true` so child threads spawned after
//!   [`HwPmuGuard::start`] (such as Rayon worker pools) are captured
//!   automatically with zero hot-loop instrumentation.
//! - On **macOS**, [`HwPmuGuard`] dynamically loads `kperf.framework` and
//!   `kperfdata.framework` (`kpc` / `kpep`) to read thread-level Apple Silicon
//!   or Intel Mac hardware counters when run with root privileges (see
//!   `docs/macos-pmu-profiling.md`), and degrades silently to a no-op when
//!   unprivileged.

#[cfg(feature = "mem-telemetry")]
mod pmu;
#[cfg(not(feature = "mem-telemetry"))]
mod stub;

#[cfg(feature = "mem-telemetry")]
pub use pmu::{HwPmuGuard, HwPmuSnapshot};

#[cfg(not(feature = "mem-telemetry"))]
pub use stub::{HwPmuGuard, HwPmuSnapshot};
