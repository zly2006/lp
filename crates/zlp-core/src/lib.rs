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

//! Shared LP foundation types: model representation, cache-aligned bounds,
//! cooperative cancellation/control, equilibration scaling, and original-space
//! primal-dual certificate verification.

pub mod cert;
pub mod control;
pub mod model;
pub mod scaling;

pub use cert::{
    CERTIFICATE_REL_TOL, CERTIFICATE_TOL, OriginalKkt, ProductSum, bound_violation,
    feasible_ray_origin, original_activities, original_objective, original_primal_certificate,
    original_reduced_costs, reduced_cost_sum, repair_basis_dual_support, repair_dual_support,
    scaled_certificate_tol, supported_price, verify_primal_dual,
};
pub use control::{
    Cancel, Control, DEFAULT_MEMORY_BUDGET_BYTES, Tolerances, default_budget_for_host_ram,
    host_memory_budget_bytes, parse_memory_budget_override,
};
pub use model::{
    BasisSnapshot, Bounds, INF, LpModel, NONBASIC_MOVE_FREE, canonicalize_csc, validate_model,
};
pub use scaling::Scaling;
