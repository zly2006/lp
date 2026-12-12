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

//! Shared mathematical contracts and data structures for `zlp::ipm`.
//!
//! Interior-point method public API: form, options, KKT controls, and report types.
//! so `form`, `kkt`, `barrier`, `crossover`, and `portfolio` can be developed
//! and tested independently in parallel worktrees with zero merge conflicts.

use crate::incremental::BasisSnapshot;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

/// Borrowed canonical CSC matrix view (`m x n`).
#[derive(Clone, Copy, Debug)]
pub struct Csc<'a> {
    pub rows: usize,
    pub cols: usize,
    pub start: &'a [usize],
    pub row: &'a [u32],
    pub value: &'a [f64],
}

/// Prepared minimization form for barrier iterations:
/// `min c^T v + offset` s.t. `E v = b`, `lower <= v <= upper`.
///
/// Variables `0..structural.cols` are structural; variables
/// `structural.cols..structural.cols + logical_row.len()` are implicit `+e[logical_row[k]]`
/// logicals (ranged/one-sided slacks).
#[derive(Clone, Copy, Debug)]
pub struct Form<'a> {
    pub structural: Csc<'a>,
    pub logical_row: &'a [u32],
    pub b: &'a [f64],
    pub c: &'a [f64],
    pub lower: &'a [f64],
    pub upper: &'a [f64],
    pub offset: f64,
}

impl<'a> Form<'a> {
    #[inline]
    pub fn num_rows(&self) -> usize {
        self.structural.rows
    }

    #[inline]
    pub fn num_vars(&self) -> usize {
        self.structural.cols + self.logical_row.len()
    }
}

/// Interior-point primal-dual iterate in barrier coordinates.
#[derive(Clone, Debug)]
pub struct Interior {
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    /// Packed primal slacks `x_j - l_j` for finite-lower variables (in ascending var index).
    pub sl: Vec<f64>,
    /// Packed dual multipliers `z_l` for finite-lower variables.
    pub zl: Vec<f64>,
    /// Packed primal slacks `u_j - x_j` for finite-upper variables (in ascending var index).
    pub su: Vec<f64>,
    /// Packed dual multipliers `z_u` for finite-upper variables.
    pub zu: Vec<f64>,
}

/// Primal and dual regularization parameters `(r_p, r_d)`.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Reg {
    pub primal: f64,
    pub dual: f64,
}

impl Default for Reg {
    fn default() -> Self {
        Self {
            primal: 1e-12,
            dual: 1e-10,
        }
    }
}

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

#[derive(Clone, Copy, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct FactorStats {
    pub nnz_l: usize,
    pub pivot_perturbations: usize,
    pub used_woodbury: bool,
    pub used_augmented: bool,
}

#[derive(Clone, Copy, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct SolveStats {
    pub refinement_steps: usize,
    pub max_residual: f64,
}

/// Errors returned by sparse KKT factorization or linear solve routines.
#[derive(Clone, Debug, PartialEq, thiserror::Error, serde::Serialize, serde::Deserialize)]
pub enum KktError {
    /// Estimated factor or workspace memory exceeds the configured limit.
    #[error("memory budget exceeded ({required_bytes} > {limit_bytes} bytes)")]
    MemoryBudget {
        required_bytes: usize,
        limit_bytes: usize,
    },
    /// Symbolic Cholesky/LDL^T fill exceeds the configured threshold.
    #[error("excessive symbolic fill ({predicted_nnz} nnz)")]
    ExcessiveFill { predicted_nnz: usize },
    /// Numerical or structural KKT factorization failure.
    #[error("factorization failed: {0}")]
    FactorFailed(String),
    /// Post-refinement KKT residual exceeds tolerance.
    #[error("inaccurate KKT solve (residual={residual:.3e})")]
    InaccurateSolve { residual: f64 },
    /// Cooperative cancellation or deadline reached.
    #[error("interrupted")]
    Interrupted,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum KktFormulation {
    Auto,
    NormalEquations,
    Augmented,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct KktOptions {
    pub formulation: KktFormulation,
    pub enable_woodbury: bool,
    pub max_refinement_steps: usize,
    pub refinement_tol: f64,
    /// Measured wall-time cost multiplier of indefinite Augmented LDL^T
    /// relative to SPD Normal Equations LL^T (defaults to 1.0; CLI passes
    /// host-calibrated `omega_aug` from `zlp --calibrate`).
    pub augmented_cost_multiplier: f64,
}

impl Default for KktOptions {
    fn default() -> Self {
        Self {
            formulation: KktFormulation::Auto,
            enable_woodbury: true,
            max_refinement_steps: 3,
            refinement_tol: 1e-12,
            augmented_cost_multiplier: 1.0,
        }
    }
}

/// Direct Newton linear-system backend for the signed saddle-point KKT system:
/// `[-diag(h + r_p)   E^T ] [dx] = [rx]`
/// `[ E               r_d I] [dy]   [ry]`
pub trait NewtonSystem {
    fn refactor(&mut self, h: &[f64], reg: Reg, ctl: &Control<'_>)
    -> Result<FactorStats, KktError>;

    fn solve(
        &mut self,
        rx: &[f64],
        ry: &[f64],
        dx: &mut [f64],
        dy: &mut [f64],
        ctl: &Control<'_>,
    ) -> Result<SolveStats, KktError>;

    /// Single direct KKT solve without internal 2-block residual/refinement.
    /// Used by the barrier's outer 6-block iterative refinement loop to avoid
    /// redundant SpMVs and nested refinement passes.
    fn solve_direct(
        &mut self,
        rx: &[f64],
        ry: &[f64],
        dx: &mut [f64],
        dy: &mut [f64],
        ctl: &Control<'_>,
    ) -> Result<(), KktError> {
        self.solve(rx, ry, dx, dy, ctl).map(|_| ())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum BarrierStatus {
    OptimalInterior,
    PrimalInfeasible,
    DualInfeasible,
    Stalled,
    MaxIterations,
    TimeLimit,
    Cancelled,
    NumericalError,
}

#[derive(Clone, Debug)]
pub struct BarrierExit {
    pub status: BarrierStatus,
    pub iterate: Interior,
    pub iterations: usize,
    pub primal_obj: f64,
    pub dual_obj: f64,
    pub primal_residual: f64,
    pub dual_residual: f64,
    pub rel_gap: f64,
    pub mu: f64,
    /// Final barrier scaling `h_j = z_l/s_l + z_u/s_u` for crossover column ranking.
    pub barrier_diag: Vec<f64>,
}

/// Unscaled reduced-simplex crossover seed produced from a barrier iterate.
#[derive(Clone, Debug)]
pub struct CrossoverSeed {
    /// Structural + logical primal values (`num_col + num_row`).
    pub primal: Vec<f64>,
    /// Row dual multipliers (`num_row`).
    pub row_dual: Vec<f64>,
    /// Signed reduced costs (`num_col + num_row`).
    pub reduced_cost: Vec<f64>,
    /// Crossover ranking weights (`1 / sqrt(h_j)`).
    pub col_weight: Vec<f64>,
}

/// Candidate basic solution (in either reduced or original coordinates).
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct BasicSolution {
    pub col_value: Vec<f64>,
    pub row_activity: Vec<f64>,
    pub row_dual: Vec<f64>,
    pub col_dual: Vec<f64>,
    pub basis: BasisSnapshot,
    pub objective: f64,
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

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct IpmOptions {
    pub max_iter: usize,
    pub max_correctors: usize,
    pub run_crossover: bool,
    pub kkt: KktOptions,
    pub tol: Tolerances,
}

impl Default for IpmOptions {
    fn default() -> Self {
        Self {
            max_iter: 200,
            max_correctors: 4,
            run_crossover: true,
            kkt: KktOptions::default(),
            tol: Tolerances::default(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum IpmStatus {
    OptimalBasic,
    OptimalInterior,
    Infeasible,
    Unbounded,
    TimeLimit,
    MaxIterations,
    NumericalError,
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
