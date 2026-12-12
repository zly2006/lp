// Copyright (c) 2026 Liyan Zhao <i@zly2006.me>
// SPDX-License-Identifier: MIT

//! LP model representation and MPS I/O (`.mps`, `.mps.gz`).

/// Canonical infinity bound used across MPS LP model I/O.
pub const INF: f64 = 1e200;

pub mod mps;

pub use mps::{LpModel, canonicalize_csc};
