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

//! Cooperative cancellation tokens, execution control, host memory budgeting,
//! and solver feasibility/optimality tolerances.

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

/// Default single-worker memory budget floor (16 GiB).
pub const DEFAULT_MEMORY_BUDGET_BYTES: usize = 16usize * 1024 * 1024 * 1024;
/// Upper bound for automatic host-RAM scaling (64 GiB) when no env override is set.
const MAX_AUTO_MEMORY_BUDGET_BYTES: usize = 64usize * 1024 * 1024 * 1024;

/// Compute the default per-worker memory budget from detected host RAM.
///
/// Scales at `total_ram / 16` clamped to `[16 GiB, 64 GiB]`, so a 16-32 GiB
/// laptop stays safely at 16 GiB while a 767 GiB HPC node grants ~48 GiB per
/// worker (safe even with 16 parallel workers).
pub fn default_budget_for_host_ram(total_ram_bytes: Option<usize>) -> usize {
    match total_ram_bytes {
        Some(total) => {
            (total / 16).clamp(DEFAULT_MEMORY_BUDGET_BYTES, MAX_AUTO_MEMORY_BUDGET_BYTES)
        }
        None => DEFAULT_MEMORY_BUDGET_BYTES,
    }
}

/// Parse an explicit memory-budget override from environment values.
///
/// `ZLP_MEMORY_BUDGET_BYTES` takes precedence over `ZLP_MEMORY_LIMIT_MB`.
/// Invalid or zero values are ignored so callers fall back cleanly.
pub fn parse_memory_budget_override(
    bytes_env: Option<&str>,
    mb_env: Option<&str>,
) -> Option<usize> {
    if let Some(raw) = bytes_env
        && let Ok(bytes) = raw.trim().parse::<usize>()
        && bytes > 0
    {
        return Some(bytes);
    }
    if let Some(raw) = mb_env
        && let Ok(mb) = raw.trim().parse::<usize>()
        && mb > 0
    {
        return Some(mb.saturating_mul(1024 * 1024));
    }
    None
}

#[cfg(target_os = "linux")]
fn parse_linux_meminfo_bytes(meminfo: &str) -> Option<usize> {
    for line in meminfo.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            let kb = rest.split_whitespace().next()?.parse::<u64>().ok()?;
            return usize::try_from(kb.saturating_mul(1024)).ok();
        }
    }
    None
}

#[cfg(target_os = "linux")]
fn parse_cgroup_limit_bytes(raw: &str) -> Option<usize> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed == "max" {
        return None;
    }
    let bytes = trimmed.parse::<u64>().ok()?;
    // Ignore sentinel "unlimited" values near i64::MAX / u64::MAX.
    if bytes == 0 || bytes >= (1u64 << 60) {
        return None;
    }
    usize::try_from(bytes).ok()
}

fn detect_host_ram_bytes() -> Option<usize> {
    #[cfg(target_os = "linux")]
    {
        let host = std::fs::read_to_string("/proc/meminfo")
            .ok()
            .and_then(|text| parse_linux_meminfo_bytes(&text));
        let cgroup = std::fs::read_to_string("/sys/fs/cgroup/memory.max")
            .or_else(|_| std::fs::read_to_string("/sys/fs/cgroup/memory/memory.limit_in_bytes"))
            .ok()
            .and_then(|text| parse_cgroup_limit_bytes(&text));
        match (host, cgroup) {
            (Some(h), Some(c)) => Some(h.min(c)),
            (Some(h), None) => Some(h),
            (None, Some(c)) => Some(c),
            (None, None) => None,
        }
    }
    #[cfg(target_os = "macos")]
    {
        let output = std::process::Command::new("sysctl")
            .args(["-n", "hw.memsize"])
            .output()
            .ok()?;
        if !output.status.success() {
            return None;
        }
        let text = std::str::from_utf8(&output.stdout).ok()?;
        let bytes = text.trim().parse::<u64>().ok()?;
        usize::try_from(bytes).ok()
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        None
    }
}

/// Resolve the host-aware memory budget, honoring `ZLP_MEMORY_BUDGET_BYTES`
/// and `ZLP_MEMORY_LIMIT_MB` environment overrides when set.
pub fn host_memory_budget_bytes() -> usize {
    let bytes_env = std::env::var("ZLP_MEMORY_BUDGET_BYTES").ok();
    let mb_env = std::env::var("ZLP_MEMORY_LIMIT_MB").ok();
    if let Some(override_bytes) =
        parse_memory_budget_override(bytes_env.as_deref(), mb_env.as_deref())
    {
        return override_bytes;
    }
    static DETECTED_RAM: std::sync::LazyLock<Option<usize>> =
        std::sync::LazyLock::new(detect_host_ram_bytes);
    let total_ram = *DETECTED_RAM;
    default_budget_for_host_ram(total_ram)
}

/// Zero-allocation, `Copy` cooperative cancellation token supporting
/// arbitrary parent-child nesting without mutating any ancestor flag.
#[derive(Clone, Copy, Debug, Default)]
pub struct Cancel<'a> {
    flag: Option<&'a AtomicBool>,
    parent: Option<&'a Cancel<'a>>,
}

impl<'a> Cancel<'a> {
    /// Uncancellable token.
    pub const NONE: Self = Self {
        flag: None,
        parent: None,
    };

    /// Create a cancellation token backed by a single `AtomicBool`.
    #[inline]
    pub const fn new(flag: &'a AtomicBool) -> Self {
        Self {
            flag: Some(flag),
            parent: None,
        }
    }

    /// Create a cancellation token from an optional `AtomicBool`.
    #[inline]
    pub const fn from_option(flag: Option<&'a AtomicBool>) -> Self {
        Self { flag, parent: None }
    }

    /// Derive a child cancellation token that triggers when either `self` or
    /// `flag` becomes `true`, without mutating any parent flag.
    #[inline]
    pub const fn child<'b>(&'b self, flag: &'b AtomicBool) -> Cancel<'b> {
        Cancel {
            flag: Some(flag),
            parent: Some(self),
        }
    }

    /// Returns `true` if this token or any ancestor carries a cancel flag.
    #[inline]
    pub const fn is_some(&self) -> bool {
        self.flag.is_some() || self.parent.is_some()
    }

    /// Returns `true` if neither this token nor any ancestor carries a flag.
    #[inline]
    pub const fn is_none(&self) -> bool {
        !self.is_some()
    }

    /// Returns `true` if this token or any ancestor has been cancelled.
    #[inline]
    pub fn is_cancelled(&self) -> bool {
        let mut cur = Some(self);
        while let Some(node) = cur {
            if node.flag.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
                return true;
            }
            cur = node.parent;
        }
        false
    }
}

impl<'a> From<&'a AtomicBool> for Cancel<'a> {
    #[inline]
    fn from(flag: &'a AtomicBool) -> Self {
        Self::new(flag)
    }
}

impl<'a> From<Option<&'a AtomicBool>> for Cancel<'a> {
    #[inline]
    fn from(flag: Option<&'a AtomicBool>) -> Self {
        Self::from_option(flag)
    }
}

/// Cooperative cancellation, deadline, thread grant, and memory budget control.
#[derive(Clone, Copy)]
pub struct Control<'a> {
    pub deadline: Option<Instant>,
    pub cancel: Cancel<'a>,
    pub threads: usize,
    pub max_bytes: usize,
}

impl<'a> Default for Control<'a> {
    fn default() -> Self {
        Self {
            deadline: None,
            cancel: Cancel::NONE,
            threads: 1,
            max_bytes: DEFAULT_MEMORY_BUDGET_BYTES,
        }
    }
}

impl<'a> Control<'a> {
    /// Construct a `Control` sized for the current host RAM (or env override).
    pub fn default_for_host() -> Self {
        Self {
            max_bytes: host_memory_budget_bytes(),
            ..Self::default()
        }
    }

    /// Derive a child `Control` whose cancellation stops when either `self` or
    /// `flag` is triggered, preserving deadline, thread grant, and memory budget.
    #[inline]
    pub const fn with_cancel<'b>(&'b self, flag: &'b AtomicBool) -> Control<'b> {
        Control {
            deadline: self.deadline,
            cancel: self.cancel.child(flag),
            threads: self.threads,
            max_bytes: self.max_bytes,
        }
    }

    /// Returns `true` if this control's cancellation token (or any parent) fired.
    #[inline]
    pub fn is_cancelled(&self) -> bool {
        self.cancel.is_cancelled()
    }

    #[inline]
    pub fn is_stopped(&self) -> bool {
        if self.cancel.is_cancelled() {
            return true;
        }
        self.deadline.is_some_and(|dl| Instant::now() >= dl)
    }
}

#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub struct Tolerances {
    pub primal_tol: f64,
    pub dual_tol: f64,
    pub gap_tol: f64,
}

impl Default for Tolerances {
    fn default() -> Self {
        Self {
            primal_tol: 1e-7,
            dual_tol: 1e-7,
            gap_tol: 1e-7,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nested_cancel_scope_isolates_child_and_propagates_parent() {
        let outer = AtomicBool::new(false);
        let inner = AtomicBool::new(false);
        let parent_ctl = Control {
            cancel: Cancel::new(&outer),
            ..Control::default()
        };
        let child_ctl = parent_ctl.with_cancel(&inner);
        assert!(parent_ctl.cancel.is_some());
        assert!(child_ctl.cancel.is_some());
        assert!(!parent_ctl.is_stopped());
        assert!(!child_ctl.is_stopped());

        // Cancelling the child scope stops only the child, never mutating outer.
        inner.store(true, Ordering::Relaxed);
        assert!(child_ctl.is_stopped());
        assert!(!parent_ctl.is_stopped());
        assert!(!outer.load(Ordering::Relaxed));

        // Resetting inner and triggering outer stops both parent and child.
        inner.store(false, Ordering::Relaxed);
        assert!(!child_ctl.is_stopped());
        outer.store(true, Ordering::Relaxed);
        assert!(parent_ctl.is_stopped());
        assert!(child_ctl.is_stopped());
    }
}
