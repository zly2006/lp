// Copyright (c) 2026 Liyan Zhao <i@zly2006.me>
// SPDX-License-Identifier: MIT

pub mod calibrate;
pub mod portfolio;
pub mod solver;

/// Crate semantic version from `Cargo.toml`.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
/// Short Git commit hash injected at build time (with `-dirty` suffix if modified).
pub const GIT_SHA: &str = env!("ZLP_GIT_SHA");
/// Full 40-character Git commit hash injected at build time (`"unknown"` outside Git).
pub const GIT_FULL_SHA: &str = env!("ZLP_GIT_FULL_SHA");
/// Target triple injected at build time.
pub const BUILD_TARGET: &str = env!("ZLP_BUILD_TARGET");
/// Formatted one-line version banner printed by `zlp --version` and `zlp --help`.
pub const VERSION_LINE: &str = concat!(
    "zlp ",
    env!("CARGO_PKG_VERSION"),
    " (",
    env!("ZLP_GIT_SHA"),
    ", ",
    env!("ZLP_BUILD_TARGET"),
    ")"
);

pub use calibrate::{
    CpuInfo, CpuVendor, HardwareProfile, active_hw_profile, set_active_hw_profile,
};
pub use portfolio::{AdaptivePortfolio, LpArm, PortfolioConfig, run_in_cached_pool};
pub use solver::{
    AutoPlan, BarrierOnlyOptions, BarrierOnlyOutcome, Method, SolveOptions, SolveOutcome,
    certified_weak_dual_bound, estimate_ipm_price_secs, estimate_simplex_price_secs,
    solve_barrier_only, solve_model, solve_model_with_method, solve_model_with_method_and_threads,
};
pub use zlp_io::mps;
pub use zlp_ipm as ipm;
pub use zlp_ipm::{
    Control, IpmOptions, IpmReport, LpSolution, solve_ipm_lp, solve_ipm_lp_with_report,
};
pub use zlp_simplex::{
    dual_rhs, dual_row, dualize, factor, incremental, matrix, presolve, primal, scaling, simplex,
    vector,
};
