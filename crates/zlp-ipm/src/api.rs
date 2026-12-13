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

//! Public contracts and data structures for the interior-point barrier, KKT
//! factorization, and crossover engines.

use zlp_core::BasisSnapshot;
pub use zlp_core::control::{
    Cancel, Control, DEFAULT_MEMORY_BUDGET_BYTES, Tolerances, default_budget_for_host_ram,
    host_memory_budget_bytes, parse_memory_budget_override,
};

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

#[derive(Clone, Copy, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct FactorStats {
    pub nnz_l: usize,
    pub factor_flops: f64,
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

fn default_true() -> bool {
    true
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct KktOptions {
    pub formulation: KktFormulation,
    pub enable_woodbury: bool,
    /// Allow Multilevel Nested Dissection (MLND) ordering alongside AMD on
    /// large high-FLOP KKT graphs (defaults to `true`).
    #[serde(default = "default_true")]
    pub enable_mlnd: bool,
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
            enable_mlnd: true,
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
