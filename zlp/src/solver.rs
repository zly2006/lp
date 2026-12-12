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

//! Reusable top-level LP solver orchestration: Step-0 Roofline v2 routing,
//! unified dualization probing, multi-thread portfolio racing, presolve/postsolve
//! verification, and original-space recovery.

use crate::calibrate::active_hw_profile;
use crate::portfolio::{AdaptivePortfolio, LpArm, global_lp_portfolio, run_in_cached_pool};
use std::env;
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
    mpsc,
};
use std::thread;
use std::time::{Duration, Instant};
use zlp_io::mps::LpModel;
use zlp_ipm::{
    Control, IpmOptions, IpmReport,
    api::{BarrierStatus, KktError, KktFormulation, Tolerances},
    estimate_simplex_bytes,
    form::{PreparedForm, ProductSum, verify_primal_dual},
    kkt::{KktProbeSummary, ProbedKkt, probe_kkt_plan},
    solve_ipm_with_probed, solve_ipm_with_simplex_budget, solve_simplex_with_dual,
    solve_simplex_with_stall_policy,
};
use zlp_simplex::dualize::DualizedLp;
use zlp_simplex::presolve::{
    PresolveResult, PresolveStats, PresolveStatus, presolve_with_deadline,
};
use zlp_simplex::simplex::{
    DualSimplexOptions, LpStatus, SimplexMethod, SolveResult, StallBailoutOptions, with_cancel_flag,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    Auto,
    Simplex,
    Ipm,
    Concurrent,
}

/// High-level options for library callers (`cmip-rs`, CLI, external Rust crates).
#[derive(Clone, Debug)]
pub struct SolveOptions {
    pub method: Method,
    pub simplex: DualSimplexOptions,
    pub enable_presolve: bool,
    pub threads: usize,
    /// Optional cooperative cancellation flag shared with an enclosing solver (e.g. MIP/LNS).
    pub cancel: Option<Arc<AtomicBool>>,
    /// Optional hard memory budget in bytes (defaults to host-aware RAM admission).
    pub max_bytes: Option<usize>,
}

impl Default for SolveOptions {
    fn default() -> Self {
        Self {
            method: Method::Auto,
            simplex: DualSimplexOptions {
                method: SimplexMethod::Auto,
                ..Default::default()
            },
            enable_presolve: true,
            threads: 1,
            cancel: None,
            max_bytes: None,
        }
    }
}

/// Structured output returned by [`solve_model`].
#[derive(Debug)]
pub struct SolveOutcome {
    pub result: SolveResult,
    /// Unscaled original-space row dual multipliers when available.
    pub row_dual: Option<Vec<f64>>,
    /// Rigorous weak-duality certified lower bound in original objective units when available.
    pub certified_dual_bound: Option<f64>,
    pub presolve_stats: Option<PresolveStats>,
    pub presolve_secs: f64,
    pub postsolve_secs: f64,
}

/// Rigorous weak-duality lower bound for `min c^T x + obj_offset` subject to
/// `row_lb <= A x <= row_ub`, `col_lb <= x <= col_ub`. Valid for ANY finite
/// approximate `raw_row_dual` once unsupported one-sided row signs are clamped.
pub fn certified_weak_dual_bound(lp: &LpModel, raw_row_dual: &[f64]) -> f64 {
    if raw_row_dual.len() != lp.num_row {
        return f64::NEG_INFINITY;
    }
    let big = zlp_simplex::dual_row::INF * 0.5;
    let mut y = vec![0.0f64; lp.num_row];
    let mut dual_val = lp.obj_offset;
    for r in 0..lp.num_row {
        let mut yr = raw_row_dual[r];
        if !yr.is_finite() {
            return f64::NEG_INFINITY;
        }
        if yr > 0.0 {
            if lp.row_lb[r] <= -big {
                yr = 0.0;
            } else {
                dual_val += yr * lp.row_lb[r];
            }
        } else if yr < 0.0 {
            if lp.row_ub[r] >= big {
                yr = 0.0;
            } else {
                dual_val += yr * lp.row_ub[r];
            }
        }
        y[r] = yr;
    }
    for j in 0..lp.num_col {
        let mut aty = 0.0f64;
        for k in lp.a_start[j]..lp.a_start[j + 1] {
            aty += lp.a_value[k] * y[lp.a_index[k]];
        }
        let rc = lp.col_cost[j] - aty;
        if rc > 0.0 {
            if lp.col_lb[j] <= -big {
                return f64::NEG_INFINITY;
            }
            dual_val += rc * lp.col_lb[j];
        } else if rc < 0.0 {
            if lp.col_ub[j] >= big {
                return f64::NEG_INFINITY;
            }
            dual_val += rc * lp.col_ub[j];
        }
    }
    if dual_val.is_finite() {
        dual_val
    } else {
        f64::NEG_INFINITY
    }
}

/// Options for [`solve_barrier_only`]: multi-threaded Barrier IPM without crossover,
/// designed for MIP root relaxations, LNS/dive LPs, and weak-duality bound certification.
#[derive(Clone, Debug)]
pub struct BarrierOnlyOptions {
    pub ipm: IpmOptions,
    pub enable_presolve: bool,
    pub enable_scaling: bool,
    pub threads: usize,
    pub deadline: Option<Instant>,
    pub cancel: Option<Arc<AtomicBool>>,
    pub max_bytes: Option<usize>,
}

impl Default for BarrierOnlyOptions {
    fn default() -> Self {
        Self {
            ipm: IpmOptions {
                run_crossover: false,
                ..Default::default()
            },
            enable_presolve: true,
            enable_scaling: true,
            threads: 1,
            deadline: None,
            cancel: None,
            max_bytes: None,
        }
    }
}

/// Structured output returned by [`solve_barrier_only`].
#[derive(Debug)]
pub struct BarrierOnlyOutcome {
    pub status: BarrierStatus,
    pub col_value: Vec<f64>,
    pub row_dual: Vec<f64>,
    pub primal_obj: f64,
    pub certified_dual_bound: f64,
    pub primal_residual: f64,
    pub dual_residual: f64,
    pub rel_gap: f64,
    pub iterations: usize,
}

/// Run multi-threaded Barrier IPM without crossover (with optional presolve,
/// automatic `NormalEquations -> Augmented` fallback, postsolve primal/dual recovery,
/// and rigorous weak-duality lower bound certification).
pub fn solve_barrier_only(orig: &LpModel, opts: &BarrierOnlyOptions) -> Option<BarrierOnlyOutcome> {
    let now = Instant::now();
    if opts.deadline.is_some_and(|dl| now >= dl)
        || opts
            .cancel
            .as_ref()
            .is_some_and(|f| f.load(Ordering::Relaxed))
    {
        return None;
    }
    let pre = if opts.enable_presolve {
        presolve_with_deadline(orig, Some(presolve_deadline(opts.deadline, now)))
    } else {
        None
    };
    let (red, postsolve) = match &pre {
        Some(p) => match p.status {
            PresolveStatus::Infeasible | PresolveStatus::Unbounded => return None,
            PresolveStatus::EmptyOptimal => {
                let x = p.postsolve.recover_primal(&[]);
                let primal_obj = orig.obj_offset
                    + orig
                        .col_cost
                        .iter()
                        .zip(&x)
                        .map(|(&c, &v)| c * v)
                        .sum::<f64>();
                let y = vec![0.0; orig.num_row];
                let cert = p.reduced_model.obj_offset;
                return Some(BarrierOnlyOutcome {
                    status: BarrierStatus::OptimalInterior,
                    col_value: x,
                    row_dual: y,
                    primal_obj,
                    certified_dual_bound: cert,
                    primal_residual: 0.0,
                    dual_residual: 0.0,
                    rel_gap: 0.0,
                    iterations: 0,
                });
            }
            PresolveStatus::Reduced => (&p.reduced_model, Some(&p.postsolve)),
        },
        None => (orig, None),
    };

    let host_ctl = Control::default_for_host();
    let threads = opts.threads.max(1);
    let ctl = Control {
        deadline: opts.deadline,
        cancel: opts.cancel.as_deref(),
        threads,
        max_bytes: opts.max_bytes.unwrap_or(host_ctl.max_bytes),
    };
    let mut ipm_opts = opts.ipm.clone();
    ipm_opts.run_crossover = false;

    let (prepared, exit) = run_in_cached_pool(threads, || {
        let prepared = PreparedForm::prepare(red, opts.enable_scaling, &ctl).ok()?;
        let probed = match probe_kkt_plan(prepared.form(), &ipm_opts.kkt, &ctl) {
            Ok(p) => p,
            Err(_) if ipm_opts.kkt.formulation == KktFormulation::NormalEquations => {
                ipm_opts.kkt.formulation = KktFormulation::Auto;
                probe_kkt_plan(prepared.form(), &ipm_opts.kkt, &ctl).ok()?
            }
            Err(_) => return None,
        };
        let was_aug = probed.summary.selected_augmented;
        let mut exit = {
            let mut solver =
                zlp_ipm::kkt::materialize_kkt(prepared.form(), &ipm_opts.kkt, &ctl, probed).ok()?;
            zlp_ipm::barrier::run_barrier(prepared.form(), &mut *solver, &ipm_opts, &ctl)
        };
        if exit.status == BarrierStatus::NumericalError
            && !ctl.is_stopped()
            && !was_aug
            && (exit.primal_residual > 1e-4 || exit.dual_residual > 1e-4 || exit.rel_gap > 1e-3)
        {
            let mut aug_opts = ipm_opts.clone();
            aug_opts.kkt.formulation = KktFormulation::Augmented;
            if let Ok(aug_probed) = probe_kkt_plan(prepared.form(), &aug_opts.kkt, &ctl)
                && let Ok(mut aug_solver) =
                    zlp_ipm::kkt::materialize_kkt(prepared.form(), &aug_opts.kkt, &ctl, aug_probed)
            {
                exit = zlp_ipm::barrier::run_barrier(
                    prepared.form(),
                    &mut *aug_solver,
                    &aug_opts,
                    &ctl,
                );
            }
        }
        Some((prepared, exit))
    })?;

    let seed = prepared.crossover_seed(&exit);
    let x_red = &seed.primal[..red.num_col];
    let y_red = &seed.row_dual;
    let cert_red = certified_weak_dual_bound(red, y_red);
    let (col_value, row_dual, certified_dual_bound) = match postsolve {
        Some(ps) => {
            let x = ps.recover_primal(x_red);
            let (y, _) = ps.recover_dual(red, x_red, y_red);
            let cert_orig = certified_weak_dual_bound(orig, &y);
            (x, y, cert_orig.max(cert_red))
        }
        None => (x_red.to_vec(), y_red.to_vec(), cert_red),
    };
    let primal_obj = orig.obj_offset
        + orig
            .col_cost
            .iter()
            .zip(&col_value)
            .map(|(&c, &v)| c * v)
            .sum::<f64>();
    Some(BarrierOnlyOutcome {
        status: exit.status,
        col_value,
        row_dual,
        primal_obj,
        certified_dual_bound,
        primal_residual: exit.primal_residual,
        dual_residual: exit.dual_residual,
        rel_gap: exit.rel_gap,
        iterations: exit.iterations,
    })
}

/// High-level entry point for solving an [`LpModel`] using the full `zlp`
/// pipeline (presolve, Step-0 Roofline routing, parallel portfolio, postsolve).
pub fn solve_model(orig: &LpModel, opts: &SolveOptions) -> SolveOutcome {
    let run = || {
        solve_model_controlled(
            orig,
            &opts.simplex,
            opts.enable_presolve,
            opts.method,
            opts.threads,
            opts.cancel.as_deref(),
            opts.max_bytes,
        )
    };
    if opts.cancel.is_some() {
        with_cancel_flag(opts.cancel.clone(), run)
    } else {
        run()
    }
}

/// Preflight model-shape & memory admission plan (zero matrix copy).
pub struct AutoPlan {
    pub simplex: SimplexMethod,
    pub stall_policy: StallBailoutOptions,
    pub expected_pivots: usize,
    pub use_ipm: bool,
    pub ipm_admitted: bool,
    pub ipm_bytes: usize,
    pub simplex_bytes: usize,
    pub reserve_bytes: usize,
}

impl AutoPlan {
    pub fn select(
        rows: usize,
        cols: usize,
        nnz: usize,
        mut degrees: impl Iterator<Item = usize>,
        budget: usize,
    ) -> Self {
        let dim = rows.saturating_add(cols);
        let simplex_bytes = estimate_simplex_bytes(rows, cols, nnz);
        let reserve_bytes = dim
            .saturating_add(1)
            .saturating_mul(768)
            .saturating_add(nnz.saturating_mul(32));
        let prepare_bytes = dim
            .saturating_add(1)
            .saturating_mul(256)
            .saturating_add(nnz.saturating_mul(32));
        let crossover_bytes = dim
            .saturating_mul(240)
            .saturating_add(nnz.saturating_mul(64));
        let ipm_bytes = reserve_bytes.saturating_add(prepare_bytes.max(crossover_bytes));
        let ipm_admitted = ipm_bytes != usize::MAX && ipm_bytes <= budget;
        let simplex = if rows != 0 && cols >= 2_000 && cols >= rows.saturating_mul(4) {
            SimplexMethod::Primal
        } else {
            SimplexMethod::Dual
        };
        let substantial = rows >= 1_500 || nnz >= 15_000;
        let small = rows.min(cols) < 256 && rows.max(cols) < 1_024;
        let sparse_degree = if cols >= rows.saturating_mul(32) {
            3
        } else {
            2
        };
        let huge_sparse_network =
            rows >= 300_000 && cols >= rows.saturating_mul(2) && nnz <= cols.saturating_mul(3);
        let tall_narrow_sparse = cols > 0
            && ((cols <= 1_000 && rows >= cols.saturating_mul(4))
                || (cols <= 2_048 && rows >= cols.saturating_mul(8)))
            && nnz <= rows.saturating_mul(16);
        let use_ipm = ipm_admitted
            && (simplex_bytes > budget
                || (substantial
                    && !small
                    && !huge_sparse_network
                    && !tall_narrow_sparse
                    && nnz > rows.max(cols)
                    && degrees.any(|d| d > sparse_degree)));
        Self {
            simplex,
            stall_policy: StallBailoutOptions {
                min_secs: 20.0,
                min_pivots: 1,
                min_refactor_fraction: 0.0,
                ..Default::default()
            },
            expected_pivots: rows.min(cols),
            use_ipm,
            ipm_admitted,
            ipm_bytes,
            simplex_bytes,
            reserve_bytes,
        }
    }

    pub fn observation_pivots(
        &self,
        opts: &DualSimplexOptions,
        ctl: &Control<'_>,
    ) -> Option<usize> {
        let cap = self.expected_pivots.clamp(256, 25_000);
        (self.ipm_admitted
            && opts.deadline.is_none()
            && ctl.deadline.is_none()
            && cap < opts.max_iter)
            .then_some(cap)
    }
}

fn simplex_label(method: SimplexMethod) -> &'static str {
    match method {
        SimplexMethod::Dual => "Simplex-Dual",
        SimplexMethod::Primal => "Simplex-Primal",
        SimplexMethod::Auto => unreachable!("AutoPlan selects a concrete simplex method"),
    }
}

fn alternate(method: SimplexMethod) -> SimplexMethod {
    match method {
        SimplexMethod::Dual => SimplexMethod::Primal,
        SimplexMethod::Primal => SimplexMethod::Dual,
        SimplexMethod::Auto => unreachable!("auto selects a concrete orientation"),
    }
}

struct SolveAttempt {
    result: SolveResult,
    dual: Option<Vec<f64>>,
    ipm_memory_limit: bool,
}

impl SolveAttempt {
    fn without_ipm((result, dual): (SolveResult, Option<Vec<f64>>)) -> Self {
        Self {
            result,
            dual,
            ipm_memory_limit: false,
        }
    }

    fn from_ipm(result: SolveResult, report: IpmReport) -> Self {
        Self {
            result,
            dual: report
                .basic_solution
                .map(|b| b.row_dual)
                .or(report.fallback_row_dual),
            ipm_memory_limit: report.memory_limit,
        }
    }

    fn original_retry(&self, method: Method) -> Option<Method> {
        match (self.ipm_memory_limit, method) {
            (true, Method::Ipm) => None,
            (true, Method::Auto) => Some(Method::Simplex),
            (_, Method::Auto) if self.result.status == LpStatus::Unbounded => Some(Method::Simplex),
            _ => Some(method),
        }
    }
}

fn log_ipm_report(report: &IpmReport) {
    eprintln!(
        "IPM: barrier={:.6}s crossover={:.6}s fallback={:.6}s fallback_runs={}{}",
        report.barrier_time.as_secs_f64(),
        report.crossover_time.as_secs_f64(),
        report.fallback_time.unwrap_or_default().as_secs_f64(),
        usize::from(report.fallback_time.is_some()),
        report
            .fallback_reason
            .as_ref()
            .map_or(String::new(), |r| format!(" ({r})"))
    );
}

fn solve_once(
    lp: &LpModel,
    opts: &DualSimplexOptions,
    method: Method,
    ctl: &Control<'_>,
    model_space: &str,
) -> SolveAttempt {
    match method {
        Method::Auto => {
            if ctl.is_stopped() {
                return SolveAttempt::without_ipm((terminal_result(LpStatus::TimeLimit), None));
            }
            let plan = AutoPlan::select(
                lp.num_row,
                lp.num_col,
                lp.a_value.len(),
                lp.a_start.windows(2).map(|w| w[1] - w[0]),
                ctl.max_bytes,
            );
            println!(
                "Auto: route={} model={model_space} rows={} cols={} nnz={} ipm_admission={} ipm_estimate_bytes={} budget_bytes={} simplex_admission={}",
                if plan.use_ipm {
                    "IPM+Crossover"
                } else {
                    simplex_label(plan.simplex)
                },
                lp.num_row,
                lp.num_col,
                lp.a_value.len(),
                if plan.ipm_admitted {
                    "admitted"
                } else {
                    "denied"
                },
                plan.ipm_bytes,
                ctl.max_bytes,
                if plan.simplex_bytes <= ctl.max_bytes {
                    "admitted"
                } else {
                    "denied"
                },
            );
            // Guarantee MT never slows down tiny/fast LPs: only enter parallel
            // portfolio on substantial models where concurrent racing pays off.
            let substantial_for_parallel =
                plan.use_ipm || lp.num_row >= 20_000 || lp.a_value.len() >= 100_000;
            if ctl.threads >= 4 && substantial_for_parallel && plan.ipm_admitted {
                solve_auto_parallel(lp, opts, ctl, &plan)
            } else if (2..=3).contains(&ctl.threads) && substantial_for_parallel {
                run_in_cached_pool(ctl.threads, || solve_auto(lp, opts, ctl, &plan))
            } else if ctl.threads > 1 {
                let seq_ctl = Control { threads: 1, ..*ctl };
                solve_auto(lp, opts, &seq_ctl, &plan)
            } else {
                solve_auto(lp, opts, ctl, &plan)
            }
        }
        Method::Ipm => {
            let (res, report) = if ctl.threads > 1 {
                run_in_cached_pool(ctl.threads, || solve_ipm(lp, opts, ctl, false))
            } else {
                solve_ipm(lp, opts, ctl, false)
            };
            SolveAttempt::from_ipm(res, report)
        }
        Method::Simplex => SolveAttempt::without_ipm(solve_simplex_with_dual(lp, opts, ctl)),
        Method::Concurrent => unreachable!("concurrent is dispatched before solving"),
    }
}

/// Fast deterministic check (`O(min(nnz, 65_536))`) for severe matrix or cost
/// dynamic range (`>= 1e7`) where an unscaled Dual Simplex worker (`DualAlt`)
/// provides real diversification value alongside equilibrated Dual Simplex.
fn is_badly_scaled_lp(lp: &LpModel) -> bool {
    let nnz = lp.a_value.len();
    if nnz > 0 {
        let step = (nnz / 65_536).max(1);
        let (mut min_a, mut max_a) = (f64::INFINITY, 0.0_f64);
        let mut k = 0;
        while k < nnz {
            let v = lp.a_value[k].abs();
            if v > 0.0 && v.is_finite() {
                min_a = min_a.min(v);
                max_a = max_a.max(v);
            }
            k += step;
        }
        if min_a.is_finite() && max_a / min_a >= 1.0e7 {
            return true;
        }
    }
    let n = lp.col_cost.len();
    if n > 0 {
        let step = (n / 32_768).max(1);
        let (mut min_c, mut max_c) = (f64::INFINITY, 0.0_f64);
        let mut j = 0;
        while j < n {
            let v = lp.col_cost[j].abs();
            if v > 0.0 && v.is_finite() {
                min_c = min_c.min(v);
                max_c = max_c.max(v);
            }
            j += step;
        }
        if min_c.is_finite() && max_c / min_c >= 1.0e7 {
            return true;
        }
    }
    false
}

/// Concrete worker split and memory partition for [`solve_auto_parallel`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ParallelPortfolioPlan {
    round: usize,
    use_dual: bool,
    use_primal: bool,
    use_dual_alt: bool,
    ipm_threads: usize,
    simplex_budget: usize,
    ipm_budget: usize,
}

fn plan_parallel_portfolio(
    portfolio: &AdaptivePortfolio<{ LpArm::COUNT }>,
    threads: usize,
    max_bytes: usize,
    num_row: usize,
    plan: &AutoPlan,
    ill_scaled: bool,
) -> ParallelPortfolioPlan {
    let round = portfolio.next_round();
    let simplex_budget = plan.simplex_bytes.max(max_bytes / 4).min(max_bytes / 2);
    let can_primal = threads >= 8
        && plan.simplex_bytes <= max_bytes / 4
        && max_bytes.saturating_sub(simplex_budget.saturating_mul(2)) >= plan.ipm_bytes;
    let dual_alt_mem_ok = can_primal
        && num_row <= 250_000
        && max_bytes.saturating_sub(simplex_budget.saturating_mul(3)) >= plan.ipm_bytes;

    // On repeated solves (e.g. MIP/LNS node LP streams), let DualAlt enter at
    // 14-17T if Simplex arms have been outperforming ParallelIpm in history.
    let rewards = portfolio.rewards();
    let simplex_reward = rewards[LpArm::DualSimplex as usize]
        + rewards[LpArm::PrimalSimplex as usize]
        + rewards[LpArm::DualSimplexAlt as usize];
    let ipm_reward = rewards[LpArm::ParallelIpm as usize];
    let portfolio_boosts_dual_alt =
        round > 1 && (rewards[LpArm::DualSimplexAlt as usize] > 0.0 || simplex_reward > ipm_reward);

    // At 16T, spawning unscaled DualAlt on well-scaled LPs steals a core and
    // L3/DRAM bandwidth from Parallel IPM (13T vs 14T) with minimal win rate.
    // Restrict DualAlt to >=18T, badly scaled models, or Simplex-favored streams.
    let can_dual_alt = dual_alt_mem_ok
        && (threads >= 18 || (threads >= 14 && (ill_scaled || portfolio_boosts_dual_alt)));

    let mut mins = [0usize; LpArm::COUNT];
    let mut caps = [0usize; LpArm::COUNT];
    let mut boosts = [0.0_f64; LpArm::COUNT];

    mins[LpArm::DualSimplex as usize] = 1;
    caps[LpArm::DualSimplex as usize] = 1;

    if can_primal {
        // Single-shot CLI guarantees Primal at >=8T; repeated solves allow the
        // adaptive portfolio to reclaim Primal's core for IPM when IPM dominates.
        mins[LpArm::PrimalSimplex as usize] = usize::from(round == 1);
        caps[LpArm::PrimalSimplex as usize] = 1;
    }

    mins[LpArm::ParallelIpm as usize] = 1;
    caps[LpArm::ParallelIpm as usize] = threads.saturating_sub(1).max(1);
    if plan.use_ipm {
        boosts[LpArm::ParallelIpm as usize] += 0.25;
    }

    if can_dual_alt {
        caps[LpArm::DualSimplexAlt as usize] = 1;
        if ill_scaled {
            boosts[LpArm::DualSimplexAlt as usize] += 0.30;
        }
    }

    let slots = portfolio.allocate(round, threads, &mins, &caps, &boosts);
    let use_dual = slots[LpArm::DualSimplex as usize] > 0;
    let use_primal = slots[LpArm::PrimalSimplex as usize] > 0;
    let use_dual_alt = slots[LpArm::DualSimplexAlt as usize] > 0;
    let simplex_workers =
        usize::from(use_dual) + usize::from(use_primal) + usize::from(use_dual_alt);
    let ipm_threads = slots[LpArm::ParallelIpm as usize]
        .max(threads.saturating_sub(simplex_workers))
        .max(1);
    let ipm_budget = max_bytes.saturating_sub(simplex_budget.saturating_mul(simplex_workers));

    ParallelPortfolioPlan {
        round,
        use_dual,
        use_primal,
        use_dual_alt,
        ipm_threads,
        simplex_budget,
        ipm_budget,
    }
}

fn solve_auto_parallel(
    lp: &LpModel,
    opts: &DualSimplexOptions,
    ctl: &Control<'_>,
    plan: &AutoPlan,
) -> SolveAttempt {
    let start = Instant::now();
    let threads = ctl.threads;
    let deadline = opts.deadline.into_iter().chain(ctl.deadline).min();
    if ctl.is_stopped() {
        return SolveAttempt::without_ipm((terminal_result(LpStatus::TimeLimit), None));
    }
    let ill_scaled = is_badly_scaled_lp(lp);
    let par_plan = {
        let guard = global_lp_portfolio()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        plan_parallel_portfolio(&guard, threads, ctl.max_bytes, lp.num_row, plan, ill_scaled)
    };
    let simplex_budget = par_plan.simplex_budget;
    let ipm_budget = par_plan.ipm_budget;
    let cancel = Arc::new(AtomicBool::new(false));

    enum Worker {
        Dual,
        Primal,
        DualAlt,
        Ipm(usize),
    }

    let mut workers = Vec::with_capacity(LpArm::COUNT);
    if par_plan.use_dual {
        workers.push(Worker::Dual);
    }
    if par_plan.use_primal {
        workers.push(Worker::Primal);
    }
    if par_plan.use_dual_alt {
        workers.push(Worker::DualAlt);
    }
    workers.push(Worker::Ipm(par_plan.ipm_threads));
    let launched_arms: Vec<usize> = workers
        .iter()
        .map(|w| match w {
            Worker::Dual => LpArm::DualSimplex as usize,
            Worker::Primal => LpArm::PrimalSimplex as usize,
            Worker::DualAlt => LpArm::DualSimplexAlt as usize,
            Worker::Ipm(_) => LpArm::ParallelIpm as usize,
        })
        .collect();

    let (outcome, win_arm) = thread::scope(|scope| {
        let (sender, receiver) = mpsc::channel::<(usize, String, SolveAttempt)>();
        for worker in workers {
            let sender = sender.clone();
            let flag = Arc::clone(&cancel);
            scope.spawn(move || {
                let (arm, label, attempt) =
                    with_cancel_flag(Some(Arc::clone(&flag)), || match worker {
                        Worker::Dual | Worker::Primal | Worker::DualAlt => {
                            let (arm, label, method, enable_scaling) = match worker {
                                Worker::Dual => (
                                    LpArm::DualSimplex as usize,
                                    "Simplex-Dual(1T)".to_owned(),
                                    SimplexMethod::Dual,
                                    opts.enable_scaling,
                                ),
                                Worker::Primal => (
                                    LpArm::PrimalSimplex as usize,
                                    "Simplex-Primal(1T)".to_owned(),
                                    SimplexMethod::Primal,
                                    opts.enable_scaling,
                                ),
                                Worker::DualAlt => (
                                    LpArm::DualSimplexAlt as usize,
                                    "Simplex-DualAlt(1T)".to_owned(),
                                    SimplexMethod::Dual,
                                    !opts.enable_scaling,
                                ),
                                Worker::Ipm(_) => unreachable!(),
                            };
                            let local = DualSimplexOptions {
                                method,
                                enable_scaling,
                                deadline,
                                ..*opts
                            };
                            let wctl = Control {
                                deadline,
                                cancel: Some(&flag),
                                threads: 1,
                                max_bytes: simplex_budget,
                            };
                            (
                                arm,
                                label,
                                SolveAttempt::without_ipm(solve_simplex_with_dual(
                                    lp, &local, &wctl,
                                )),
                            )
                        }
                        Worker::Ipm(n_threads) => {
                            let wctl = Control {
                                deadline,
                                cancel: Some(&flag),
                                threads: n_threads,
                                max_bytes: ipm_budget,
                            };
                            if wctl.is_stopped() {
                                return (
                                    LpArm::ParallelIpm as usize,
                                    format!("IPM({n_threads}T)"),
                                    SolveAttempt::from_ipm(
                                        terminal_result(LpStatus::TimeLimit),
                                        IpmReport::default(),
                                    ),
                                );
                            }
                            let ipm_opts = IpmOptions {
                                max_iter: opts.max_iter.min(200),
                                tol: tolerances(opts),
                                ..Default::default()
                            };
                            let (res, report) = run_in_cached_pool(n_threads, || {
                                solve_parallel_ipm_maybe_dualize(
                                    lp,
                                    &ipm_opts,
                                    &wctl,
                                    opts.enable_scaling,
                                )
                            });
                            log_ipm_report(&report);
                            (
                                LpArm::ParallelIpm as usize,
                                format!("IPM({n_threads}T)"),
                                SolveAttempt::from_ipm(res, report),
                            )
                        }
                    });
                let _ = sender.send((arm, label, attempt));
            });
        }
        drop(sender);

        let mut winner: Option<(usize, SolveAttempt)> = None;
        let mut fallback: Option<SolveAttempt> = None;
        let mut any_ipm_memory_limit = false;
        loop {
            let msg = if let Some(ext) = ctl.cancel {
                if ext.load(Ordering::Relaxed) {
                    cancel.store(true, Ordering::Release);
                    break;
                }
                match receiver.recv_timeout(Duration::from_millis(2)) {
                    Ok(item) => Some(item),
                    Err(mpsc::RecvTimeoutError::Timeout) => continue,
                    Err(mpsc::RecvTimeoutError::Disconnected) => None,
                }
            } else {
                receiver.recv().ok()
            };
            let Some((arm, label, mut attempt)) = msg else {
                break;
            };
            any_ipm_memory_limit |= attempt.ipm_memory_limit;
            if winner.is_none() && is_terminal(&attempt.result) {
                cancel.store(true, Ordering::Release);
                println!("Auto-Parallel({threads}T): winner={label}");
                attempt.result.profile.total_secs = start.elapsed().as_secs_f64();
                winner = Some((arm, attempt));
                break;
            }
            if fallback
                .as_ref()
                .is_none_or(|old| old.result.status == LpStatus::NumericalError)
            {
                fallback = Some(attempt);
            }
        }
        if let Some((arm, win)) = winner {
            (win, Some(arm))
        } else {
            let mut out = fallback.unwrap_or_else(|| {
                SolveAttempt::without_ipm((terminal_result(LpStatus::NumericalError), None))
            });
            out.ipm_memory_limit |= any_ipm_memory_limit;
            out.result.profile.total_secs = start.elapsed().as_secs_f64();
            (out, None)
        }
    });

    {
        let mut guard = global_lp_portfolio()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        guard.record_round(
            par_plan.round,
            &launched_arms,
            &[],
            win_arm.map(|a| (a, 1.0)),
        );
    }

    if outcome.result.status == LpStatus::NumericalError
        && !ctl.is_stopped()
        && plan.simplex_bytes > simplex_budget
        && plan.simplex_bytes <= ctl.max_bytes
    {
        let local = DualSimplexOptions {
            method: plan.simplex,
            deadline,
            ..*opts
        };
        let (mut res, dual) = solve_simplex_with_dual(lp, &local, ctl);
        res.profile.total_secs = start.elapsed().as_secs_f64();
        return SolveAttempt {
            result: res,
            dual,
            ipm_memory_limit: outcome.ipm_memory_limit,
        };
    }
    outcome
}

fn solve_auto(
    lp: &LpModel,
    opts: &DualSimplexOptions,
    ctl: &Control<'_>,
    plan: &AutoPlan,
) -> SolveAttempt {
    let start = Instant::now();
    let mut used = 0;
    let mut local = DualSimplexOptions {
        method: plan.simplex,
        ..*opts
    };
    let mut run_ipm = plan.use_ipm;
    let mut ipm_memory_limit = false;
    if !plan.use_ipm {
        let pivot_limit = plan.observation_pivots(opts, ctl);
        local.max_iter = pivot_limit.unwrap_or(opts.max_iter);
        if let Some(cap) = pivot_limit {
            println!(
                "Auto: observe={} pivot_limit={cap}",
                simplex_label(local.method)
            );
        }
        let deadline = opts.deadline.into_iter().chain(ctl.deadline).min();
        let watch_stall = deadline.map_or(pivot_limit.is_some(), |end| {
            plan.ipm_admitted
                && end.saturating_duration_since(Instant::now()).as_secs_f64()
                    > plan.stall_policy.min_secs
        });
        let policy =
            (watch_stall && local.method == SimplexMethod::Dual).then_some(plan.stall_policy);
        let (res, dual) = solve_simplex_with_stall_policy(lp, &local, ctl, policy);
        used = res.iterations;
        if ctl.is_stopped() || used >= opts.max_iter || plan.simplex_bytes > ctl.max_bytes {
            return SolveAttempt::without_ipm((res, dual));
        }
        run_ipm = res.status == LpStatus::MaxIterations
            && (res.profile.stall_bailout || pivot_limit.is_some_and(|cap| used >= cap));
        if run_ipm {
            let reason = if res.profile.stall_bailout {
                "simplex-stall"
            } else {
                "simplex-observation-window"
            };
            println!("Auto: bailout=IPM+Crossover reason={reason} pivots={used}");
        } else if res.status == LpStatus::NumericalError {
            println!(
                "Auto: fallback={} reason=simplex-numerical",
                simplex_label(alternate(local.method))
            );
        } else {
            return SolveAttempt::without_ipm((res, dual));
        }
        local.method = alternate(local.method);
        local.max_iter = opts.max_iter - used;
    }
    if run_ipm {
        let ipm_ctl = Control {
            max_bytes: ctl.max_bytes.saturating_sub(plan.reserve_bytes),
            deadline: opts.deadline.into_iter().chain(ctl.deadline).min(),
            ..*ctl
        };
        let (mut res, report) = solve_ipm(lp, &local, &ipm_ctl, true);
        ipm_memory_limit = report.memory_limit;
        used = used.saturating_add(res.iterations);
        if res.status == LpStatus::NumericalError
            && used >= opts.max_iter
            && report.barrier_status == Some(BarrierStatus::MaxIterations)
        {
            res.status = LpStatus::MaxIterations;
        }
        if res.status != LpStatus::NumericalError
            || ctl.is_stopped()
            || (used >= opts.max_iter && report.barrier_status.is_some())
        {
            res.iterations = used;
            res.profile.total_secs = start.elapsed().as_secs_f64();
            let mut att = SolveAttempt::from_ipm(res, report);
            att.ipm_memory_limit = ipm_memory_limit;
            return att;
        }
        println!(
            "Auto: bailout={} reason={} barrier_iterations={}",
            simplex_label(local.method),
            if report.memory_limit {
                "ipm-memory"
            } else {
                report.fallback_reason.as_deref().unwrap_or("ipm-numerical")
            },
            report.barrier_iterations
        );
        local.max_iter = opts.max_iter - used;
    }
    let (mut res, mut dual) = solve_simplex_with_dual(lp, &local, ctl);
    if plan.use_ipm
        && res.status == LpStatus::NumericalError
        && !ctl.is_stopped()
        && res.iterations < local.max_iter
        && plan.simplex_bytes <= ctl.max_bytes
    {
        used = used.saturating_add(res.iterations);
        local.max_iter -= res.iterations;
        local.method = alternate(local.method);
        println!(
            "Auto: fallback={} reason=simplex-numerical",
            simplex_label(local.method)
        );
        drop((res, dual));
        (res, dual) = solve_simplex_with_dual(lp, &local, ctl);
    }
    res.iterations = res.iterations.saturating_add(used);
    res.profile.total_secs = start.elapsed().as_secs_f64();
    SolveAttempt {
        result: res,
        dual,
        ipm_memory_limit,
    }
}

fn solve_ipm(
    lp: &LpModel,
    opts: &DualSimplexOptions,
    ctl: &Control<'_>,
    auto: bool,
) -> (SolveResult, IpmReport) {
    let ipm_opts = IpmOptions {
        max_iter: opts.max_iter.min(200),
        tol: tolerances(opts),
        ..Default::default()
    };
    let (res, report) = if auto {
        try_auto_barrier(lp, opts, ipm_opts, ctl, opts.enable_scaling)
    } else {
        solve_ipm_with_simplex_budget(lp, &ipm_opts, ctl, opts.enable_scaling, opts.max_iter)
    };
    log_ipm_report(&report);
    (res, report)
}

fn barrier_work_fits(
    cost: &KktProbeSummary,
    max_iter: usize,
    threads: usize,
    remaining: Option<Duration>,
) -> bool {
    let allowance = remaining.map_or(600.0, |time| time.as_secs_f64() * 0.65);
    cost.estimated_factor_seconds_for_threads(threads) * max_iter.min(30) as f64 <= allowance
}

/// Strict Roofline v2 physical estimate of IPM+Crossover wall time (seconds).
pub fn estimate_ipm_price_secs(
    rows: usize,
    cols: usize,
    nnz: usize,
    cost: &KktProbeSummary,
    threads: usize,
) -> f64 {
    let hw = active_hw_profile();
    let (r, c, nz) = (rows.max(1) as f64, cols.max(1) as f64, nnz.max(1) as f64);
    let (fl, fnnz) = (cost.estimated_flops.max(1.0), cost.nnz_factor.max(1) as f64);
    let i_front = fl / (8.0 * fnnz);
    let n_it = (10.0 + 5.0 * r.max(c).max(10.0).log10()).clamp(20.0, 48.0);
    let use_v1 = env::var_os("ZLP_ROOFLINE_V1").is_some_and(|v| v != "0");
    let eff_kappa_chol = if use_v1 {
        hw.kappa_chol
    } else {
        hw.kappa_chol + (hw.kappa_chol_peak - hw.kappa_chol) * (i_front / (i_front + 150.0))
    };
    let eff_kappa_mem = if use_v1 {
        hw.kappa_mem
    } else {
        hw.kappa_mem_rand + (hw.kappa_mem - hw.kappa_mem_rand) * (i_front / (i_front + 30.0))
    };
    let eff_gamma = if use_v1 {
        hw.parallel_gamma
    } else {
        hw.parallel_gamma * (i_front / (i_front + 80.0))
    };
    let parallel_scale = (threads.max(1) as f64).powf(eff_gamma);
    let aug_mult = if cost.selected_augmented {
        hw.omega_aug
    } else {
        1.0
    };
    let k = cost.dense_cols as f64;
    let border_iter = if k > 0.0 {
        (k * fnnz) / eff_kappa_mem
            + (k * k * k / 3.0 + k * k * r) / (eff_kappa_chol * parallel_scale)
    } else {
        0.0
    };
    let chol_iter =
        aug_mult * (fl / (eff_kappa_chol * parallel_scale) + fnnz / eff_kappa_mem) + border_iter;
    n_it * (chol_iter + nz / hw.kappa_asm) + (r + c + nz) / hw.kappa_xo
}

/// Physical estimate of Dual Simplex wall time (seconds).
pub fn estimate_simplex_price_secs(rows: usize, cols: usize, nnz: usize) -> f64 {
    let hw = active_hw_profile();
    let k = rows.min(cols) as f64;
    let m = rows.max(cols).max(1) as f64;
    let nz = nnz as f64;
    hw.simplex_beta1 * k.powf(1.2) * (1.0 + nz / m).sqrt() + hw.simplex_beta2 * nz
}

fn simplex_trial_budget_from_prices(
    rows: usize,
    cols: usize,
    nnz: usize,
    ipm_price: f64,
    selected_augmented: bool,
    remaining: Option<Duration>,
) -> (f64, f64, f64) {
    let simplex_price = estimate_simplex_price_secs(rows, cols, nnz);
    if env::var_os("ZLP_NO_TRIAL").is_some_and(|v| v != "0") || simplex_price >= 0.90 * ipm_price {
        return (ipm_price, simplex_price, 0.0);
    }
    let avg_deg = (nnz as f64) / (rows.max(cols).max(1) as f64);
    let max_cap = if selected_augmented { 10.0 } else { 6.0 };
    let rem_cap = remaining.map_or(max_cap, |d| (d.as_secs_f64() * 0.25).min(max_cap));
    let mut budget = (1.5 * simplex_price).min(0.35 * ipm_price).min(rem_cap);
    if avg_deg <= 4.0 && ipm_price >= 1.8 {
        budget = budget.max(2.5f64.min(rem_cap));
    }
    (ipm_price, simplex_price, budget)
}

fn dualize_eligible(lp: &LpModel) -> bool {
    let min_ratio = env::var("ZLP_DUALIZE_RATIO")
        .ok()
        .and_then(|s| s.parse::<f64>().ok())
        .unwrap_or(2.0);
    min_ratio > 0.0
        && lp.num_row >= 2_000
        && lp.num_col > 0
        && (lp.num_row as f64) >= min_ratio * (lp.num_col as f64)
}

fn effective_kkt_flops(s: &KktProbeSummary) -> f64 {
    let k = s.dense_cols as f64;
    s.estimated_flops + 4.0 * k * (s.nnz_factor as f64) + k * k * k / 3.0
}

fn bounded_probe_ctl<'a>(ctl: &Control<'a>, min_secs: u64, max_secs: u64) -> Control<'a> {
    let now = Instant::now();
    let cap = ctl
        .deadline
        .map(|end| end.saturating_duration_since(now) / 5)
        .map_or(Duration::from_secs(max_secs), |share| {
            share.clamp(Duration::from_secs(min_secs), Duration::from_secs(max_secs))
        });
    Control {
        deadline: Some(ctl.deadline.map_or(now + cap, |d| d.min(now + cap))),
        ..*ctl
    }
}

struct DualizedPlan {
    dualized: DualizedLp,
    prepared: PreparedForm,
    probed: ProbedKkt,
    price: f64,
}

/// Unified dualize probe used by both parallel IPM and sequential Step-0 auto-barrier.
fn probe_dualize_candidate(
    lp: &LpModel,
    primal_cost: Option<(&KktProbeSummary, f64)>,
    ipm_opts: &IpmOptions,
    ctl: &Control<'_>,
    scaling: bool,
    cap_bounds: (u64, u64),
    log_prefix: &str,
) -> Option<DualizedPlan> {
    if !dualize_eligible(lp) || ctl.is_stopped() {
        return None;
    }
    let dualized = DualizedLp::build_with_cancel(lp, ctl.cancel)?;
    if ctl.is_stopped() {
        return None;
    }
    let d_ctl = bounded_probe_ctl(ctl, cap_bounds.0, cap_bounds.1);
    if d_ctl.is_stopped() {
        return None;
    }
    let (prepared, probed) = PreparedForm::prepare(&dualized.dual_model, scaling, &d_ctl)
        .and_then(|prep| {
            if d_ctl.is_stopped() {
                return Err(KktError::Interrupted);
            }
            probe_kkt_plan(prep.form(), &ipm_opts.kkt, &d_ctl).map(|p| (prep, p))
        })
        .ok()?;
    if ctl.is_stopped() {
        return None;
    }
    let d_sum = probed.summary;
    let d_price = estimate_ipm_price_secs(
        dualized.dual_model.num_row,
        dualized.dual_model.num_col,
        dualized.dual_model.a_value.len(),
        &d_sum,
        ctl.threads,
    );
    let admit = match primal_cost {
        Some((p_sum, p_price)) => {
            let (d_eff, p_eff) = (effective_kkt_flops(&d_sum), effective_kkt_flops(p_sum));
            let ok = (d_eff <= p_eff && d_price <= 0.85 * p_price)
                || (d_eff < 1.0e9 && d_price < 1.15 * p_price);
            println!(
                "{log_prefix}: primal=({}x{}, flops={:.2}G, price={:.1}s) vs dual=({}x{}, flops={:.2}G, price={:.1}s) -> {}",
                lp.num_row,
                lp.num_col,
                p_eff / 1e9,
                p_price,
                dualized.dual_model.num_row,
                dualized.dual_model.num_col,
                d_eff / 1e9,
                d_price,
                if ok { "ADMITTED" } else { "REJECTED" },
            );
            ok
        }
        None => {
            println!(
                "{log_prefix}: primal_probe_timeout -> dual=({}x{}, flops={:.2}G) -> ADMITTED",
                dualized.dual_model.num_row,
                dualized.dual_model.num_col,
                d_sum.estimated_flops / 1e9,
            );
            true
        }
    };
    admit.then_some(DualizedPlan {
        dualized,
        prepared,
        probed,
        price: d_price,
    })
}

fn solve_probed_dualized(
    plan: DualizedPlan,
    ipm_opts: &IpmOptions,
    ctl: &Control<'_>,
    scaling: bool,
    probe_time: Duration,
    reason_prefix: &str,
) -> (SolveResult, IpmReport) {
    if ctl.is_stopped() {
        return (
            terminal_result(LpStatus::TimeLimit),
            IpmReport {
                barrier_time: probe_time,
                ..Default::default()
            },
        );
    }
    let mut d_opts = ipm_opts.clone();
    d_opts.kkt.formulation = if plan.probed.summary.selected_augmented {
        KktFormulation::Augmented
    } else {
        KktFormulation::NormalEquations
    };
    let (mut res, mut report) = solve_ipm_with_probed(
        &plan.dualized.dual_model,
        plan.prepared,
        plan.probed,
        &d_opts,
        ctl,
        scaling,
        0,
    );
    report.barrier_time += probe_time;
    if res.status == LpStatus::Optimal
        && let Some(pi_d) = report
            .basic_solution
            .take()
            .map(|b| b.row_dual)
            .or_else(|| report.fallback_row_dual.take())
        && let Some((x, y, obj)) =
            plan.dualized
                .recover_primal_dual(&res.col_value, &pi_d, res.objective)
    {
        res.col_value = x;
        res.objective = obj;
        report.fallback_row_dual = Some(y);
        return (res, report);
    }
    if res.status == LpStatus::TimeLimit || ctl.is_stopped() {
        return (res, report);
    }
    let orig_status = res.status;
    res.status = LpStatus::NumericalError;
    report.basic_solution = None;
    report.fallback_row_dual = None;
    report.fallback_reason = Some(format!("{reason_prefix}-{orig_status:?}"));
    (res, report)
}

fn solve_parallel_ipm_maybe_dualize(
    lp: &LpModel,
    ipm_opts: &IpmOptions,
    ctl: &Control<'_>,
    scaling: bool,
) -> (SolveResult, IpmReport) {
    if ctl.is_stopped() {
        return (terminal_result(LpStatus::TimeLimit), IpmReport::default());
    }
    if dualize_eligible(lp) {
        let start = Instant::now();
        // When a model is overwhelmingly tall-and-skinny (rows >= 4 * cols,
        // e.g. sorrell3 169k x 1k), skip the expensive primal symbolic probe
        // on the huge row count and probe the tiny dualized system first.
        if lp.num_row >= 4 * lp.num_col.max(1)
            && let Some(d_plan) = probe_dualize_candidate(
                lp,
                None,
                ipm_opts,
                ctl,
                scaling,
                (5, 15),
                "Dualize(parallel-fast)",
            )
        {
            return solve_probed_dualized(
                d_plan,
                ipm_opts,
                ctl,
                scaling,
                start.elapsed(),
                "dualized-parallel-ipm-status",
            );
        }
        if ctl.is_stopped() {
            return (
                terminal_result(LpStatus::TimeLimit),
                IpmReport {
                    barrier_time: start.elapsed(),
                    ..Default::default()
                },
            );
        }
        let probe_ctl = bounded_probe_ctl(ctl, 5, 15);
        let primal_probe = PreparedForm::prepare(lp, scaling, &probe_ctl).and_then(|prep| {
            if probe_ctl.is_stopped() {
                return Err(KktError::Interrupted);
            }
            probe_kkt_plan(prep.form(), &ipm_opts.kkt, &probe_ctl).map(|p| (prep, p))
        });
        if ctl.is_stopped() {
            return (
                terminal_result(LpStatus::TimeLimit),
                IpmReport {
                    barrier_time: start.elapsed(),
                    ..Default::default()
                },
            );
        }
        match primal_probe {
            Ok((prepared, probed)) => {
                let cost = probed.summary;
                let price = estimate_ipm_price_secs(
                    lp.num_row,
                    lp.num_col,
                    lp.a_value.len(),
                    &cost,
                    ctl.threads,
                );
                if let Some(d_plan) = probe_dualize_candidate(
                    lp,
                    Some((&cost, price)),
                    ipm_opts,
                    ctl,
                    scaling,
                    (5, 15),
                    "Dualize(parallel)",
                ) {
                    drop((prepared, probed));
                    return solve_probed_dualized(
                        d_plan,
                        ipm_opts,
                        ctl,
                        scaling,
                        start.elapsed(),
                        "dualized-parallel-ipm-status",
                    );
                }
                if ctl.is_stopped() {
                    return (
                        terminal_result(LpStatus::TimeLimit),
                        IpmReport {
                            barrier_time: start.elapsed(),
                            ..Default::default()
                        },
                    );
                }
                let mut p_opts = ipm_opts.clone();
                p_opts.kkt.formulation = if cost.selected_augmented {
                    KktFormulation::Augmented
                } else {
                    KktFormulation::NormalEquations
                };
                let probe_time = start.elapsed();
                let (res, mut report) =
                    solve_ipm_with_probed(lp, prepared, probed, &p_opts, ctl, scaling, 0);
                report.barrier_time += probe_time;
                return (res, report);
            }
            Err(_) => {
                if let Some(d_plan) = probe_dualize_candidate(
                    lp,
                    None,
                    ipm_opts,
                    ctl,
                    scaling,
                    (5, 15),
                    "Dualize(parallel)",
                ) {
                    return solve_probed_dualized(
                        d_plan,
                        ipm_opts,
                        ctl,
                        scaling,
                        start.elapsed(),
                        "dualized-parallel-ipm-status",
                    );
                }
                if ctl.is_stopped() {
                    return (
                        terminal_result(LpStatus::TimeLimit),
                        IpmReport {
                            barrier_time: start.elapsed(),
                            ..Default::default()
                        },
                    );
                }
            }
        }
    }
    if ctl.is_stopped() {
        return (terminal_result(LpStatus::TimeLimit), IpmReport::default());
    }
    solve_ipm_with_simplex_budget(lp, ipm_opts, ctl, scaling, 0)
}

fn try_auto_barrier(
    lp: &LpModel,
    simplex_opts: &DualSimplexOptions,
    mut opts: IpmOptions,
    ctl: &Control<'_>,
    scaling: bool,
) -> (SolveResult, IpmReport) {
    let start = Instant::now();
    if ctl.is_stopped() {
        return (terminal_result(LpStatus::TimeLimit), IpmReport::default());
    }
    let remaining = ctl
        .deadline
        .map(|end| end.saturating_duration_since(Instant::now()));

    // Fast-path dualization for overwhelmingly tall-and-skinny LPs (e.g. support10 105k x 9k):
    // probing the huge primal KKT first wastes seconds and often trips `barrier_work_fits`
    // before the tiny dualized system is ever considered.
    let mut preprobed_dual: Option<DualizedPlan> = None;
    if dualize_eligible(lp)
        && lp.num_row >= 4 * lp.num_col.max(1)
        && let Some(d_plan) =
            probe_dualize_candidate(lp, None, &opts, ctl, scaling, (3, 10), "Dualize(fast)")
        && barrier_work_fits(
            &d_plan.probed.summary,
            opts.max_iter,
            ctl.threads,
            remaining,
        )
    {
        preprobed_dual = Some(d_plan);
    }
    if ctl.is_stopped() {
        return (
            terminal_result(LpStatus::TimeLimit),
            IpmReport {
                barrier_time: start.elapsed(),
                ..Default::default()
            },
        );
    }

    let probe = if preprobed_dual.is_some() {
        Err(("dualize-fast", KktError::Interrupted))
    } else {
        PreparedForm::prepare(lp, scaling, ctl)
            .map_err(|e| ("preparation", e))
            .and_then(|prepared| {
                if ctl.is_stopped() {
                    return Err(("KKT analysis", KktError::Interrupted));
                }
                probe_kkt_plan(prepared.form(), &opts.kkt, ctl)
                    .map(|probed| (prepared, probed))
                    .map_err(|e| ("KKT analysis", e))
            })
    };
    let remaining = ctl
        .deadline
        .map(|end| end.saturating_duration_since(Instant::now()));

    // Even when the primal KKT exceeds `barrier_work_fits` (or fails), still try
    // dualization on eligible tall models before bailing out to Simplex.
    if preprobed_dual.is_none()
        && dualize_eligible(lp)
        && !matches!(
            &probe,
            Ok((_, p)) if barrier_work_fits(&p.summary, opts.max_iter, ctl.threads, remaining)
        )
        && let Some(d_plan) =
            probe_dualize_candidate(lp, None, &opts, ctl, scaling, (3, 10), "Dualize(fallback)")
        && barrier_work_fits(
            &d_plan.probed.summary,
            opts.max_iter,
            ctl.threads,
            remaining,
        )
    {
        preprobed_dual = Some(d_plan);
    }

    let admitted = if let Some(dp) = preprobed_dual {
        let eff_price = dp.price;
        let eff_aug = dp.probed.summary.selected_augmented;
        Ok((None, Some(dp), eff_price, eff_aug))
    } else {
        match probe {
            Ok((prepared, probed))
                if barrier_work_fits(&probed.summary, opts.max_iter, ctl.threads, remaining) =>
            {
                let cost = probed.summary;
                let primal_price = estimate_ipm_price_secs(
                    lp.num_row,
                    lp.num_col,
                    lp.a_value.len(),
                    &cost,
                    ctl.threads,
                );
                let dual_plan = probe_dualize_candidate(
                    lp,
                    Some((&cost, primal_price)),
                    &opts,
                    ctl,
                    scaling,
                    (3, 10),
                    "Dualize",
                );
                if ctl.is_stopped() {
                    return (
                        terminal_result(LpStatus::TimeLimit),
                        IpmReport {
                            barrier_time: start.elapsed(),
                            ..Default::default()
                        },
                    );
                }
                let primal_plan = dual_plan.is_none().then_some((prepared, probed));
                let (eff_price, eff_aug) = match &dual_plan {
                    Some(dp) => (dp.price, dp.probed.summary.selected_augmented),
                    None => (primal_price, cost.selected_augmented),
                };
                Ok((primal_plan, dual_plan, eff_price, eff_aug))
            }
            Ok((_, probed)) => Err((
                format!(
                    "ipm-symbolic-factor-work flops_per_factor={:.0}",
                    probed.summary.estimated_flops
                ),
                false,
            )),
            Err((phase, err)) => Err((
                format!("{phase}: {err:?}"),
                matches!(err, KktError::MemoryBudget { .. }),
            )),
        }
    };

    let (reason, memory_limit) = match admitted {
        Ok((primal_plan, dual_plan, eff_price, eff_aug)) => {
            let rem_now = ctl
                .deadline
                .map(|end| end.saturating_duration_since(Instant::now()));
            let (ipm_price, simplex_price, trial_budget) = simplex_trial_budget_from_prices(
                lp.num_row,
                lp.num_col,
                lp.a_value.len(),
                eff_price,
                eff_aug,
                rem_now,
            );
            if trial_budget >= 0.25 && !ctl.is_stopped() {
                println!(
                    "Auto: step_zero=simplex_trial ipm_price={ipm_price:.2}s simplex_price={simplex_price:.2}s budget={trial_budget:.2}s"
                );
                let trial_start = Instant::now();
                let trial_dl = trial_start + Duration::from_secs_f64(trial_budget);
                let eff_dl = ctl.deadline.map_or(trial_dl, |end| end.min(trial_dl));
                let trial_opts = DualSimplexOptions {
                    method: SimplexMethod::Dual,
                    deadline: Some(eff_dl),
                    ..*simplex_opts
                };
                let trial_ctl = Control {
                    deadline: Some(eff_dl),
                    ..*ctl
                };
                let k_core = lp.num_row.min(lp.num_col) as f64;
                let avg_deg =
                    (lp.a_value.len() as f64) / (lp.num_row.max(lp.num_col).max(1) as f64);
                let trial_stall = StallBailoutOptions {
                    min_pivots: 1500,
                    min_secs: 1.5,
                    relative_objective_tol: 1e-8,
                    min_refactor_fraction: 0.35,
                    online_ipm_price_secs: ipm_price,
                    online_est_pivots: k_core * (0.45 + 0.12 * avg_deg.sqrt()).min(1.8),
                };
                let (trial_res, trial_dual) =
                    solve_simplex_with_stall_policy(lp, &trial_opts, &trial_ctl, Some(trial_stall));
                if is_terminal(&trial_res) {
                    println!(
                        "Auto: step_zero=simplex_trial_solved elapsed={:.2}s online_simplex={:.2}s btran_dens={:.4} iters={}",
                        trial_start.elapsed().as_secs_f64(),
                        trial_res.profile.online_calibrated_secs,
                        trial_res.profile.observed_btran_density,
                        trial_res.iterations,
                    );
                    return (
                        trial_res,
                        IpmReport {
                            barrier_time: start.elapsed(),
                            fallback_row_dual: trial_dual,
                            ..Default::default()
                        },
                    );
                }
                println!(
                    "Auto: step_zero=simplex_trial_handoff status={:?} elapsed={:.2}s online_simplex={:.2}s btran_dens={:.4} iters={}",
                    trial_res.status,
                    trial_start.elapsed().as_secs_f64(),
                    trial_res.profile.online_calibrated_secs,
                    trial_res.profile.observed_btran_density,
                    trial_res.iterations,
                );
                if ctl.is_stopped() {
                    return (
                        terminal_result(LpStatus::TimeLimit),
                        IpmReport {
                            barrier_time: start.elapsed(),
                            ..Default::default()
                        },
                    );
                }
            }
            if let Some(d_plan) = dual_plan {
                let d_sum = d_plan.probed.summary;
                let form = if d_sum.selected_augmented {
                    KktFormulation::Augmented
                } else {
                    KktFormulation::NormalEquations
                };
                println!(
                    "Auto: step_zero=admitted formulation={form:?} factor_nnz={} estimated_bytes={} flops_per_factor={:.0}",
                    d_sum.nnz_factor, d_sum.estimated_bytes, d_sum.estimated_flops
                );
                return solve_probed_dualized(
                    d_plan,
                    &opts,
                    ctl,
                    scaling,
                    start.elapsed(),
                    "dualized-ipm-status",
                );
            }
            let (prepared, probed) = primal_plan.expect("primal plan retained");
            let cost = probed.summary;
            opts.kkt.formulation = if cost.selected_augmented {
                KktFormulation::Augmented
            } else {
                KktFormulation::NormalEquations
            };
            println!(
                "Auto: step_zero=admitted formulation={:?} factor_nnz={} estimated_bytes={} flops_per_factor={:.0}",
                opts.kkt.formulation, cost.nnz_factor, cost.estimated_bytes, cost.estimated_flops
            );
            let probe_time = start.elapsed();
            let (mut result, mut report) =
                solve_ipm_with_probed(lp, prepared, probed, &opts, ctl, scaling, 0);
            report.barrier_time += probe_time;
            if result.status == LpStatus::MaxIterations {
                result.status = LpStatus::NumericalError;
            }
            return (result, report);
        }
        Err(err) => err,
    };
    let status = if ctl.is_stopped() {
        LpStatus::TimeLimit
    } else {
        LpStatus::NumericalError
    };
    (
        terminal_result(status),
        IpmReport {
            barrier_time: start.elapsed(),
            fallback_reason: Some(reason),
            memory_limit,
            ..Default::default()
        },
    )
}

fn tolerances(opts: &DualSimplexOptions) -> Tolerances {
    Tolerances {
        primal_tol: opts.primal_tol,
        dual_tol: opts.dual_tol,
        gap_tol: opts.dual_tol,
    }
}

pub type WorkResult = (SolveResult, f64);

pub fn is_terminal(res: &SolveResult) -> bool {
    matches!(
        res.status,
        LpStatus::Optimal | LpStatus::Infeasible | LpStatus::Unbounded
    )
}

pub fn dispatch(
    method: Method,
    deadline: Option<Instant>,
    work: impl Fn(Method, &Control<'_>) -> WorkResult + Sync,
) -> WorkResult {
    dispatch_with_threads(method, deadline, 1, work)
}

pub fn dispatch_with_threads(
    method: Method,
    deadline: Option<Instant>,
    threads: usize,
    work: impl Fn(Method, &Control<'_>) -> WorkResult + Sync,
) -> WorkResult {
    dispatch_controlled(method, deadline, threads, None, None, |m, c| {
        (work(m, c), ())
    })
    .0
}

fn dispatch_controlled<T: Send>(
    method: Method,
    deadline: Option<Instant>,
    threads: usize,
    external_cancel: Option<&AtomicBool>,
    max_bytes_override: Option<usize>,
    work: impl Fn(Method, &Control<'_>) -> (WorkResult, T) + Sync,
) -> (WorkResult, T) {
    let threads = threads.max(1);
    let host_ctl = Control::default_for_host();
    let max_bytes = max_bytes_override.unwrap_or(host_ctl.max_bytes);
    if method != Method::Concurrent {
        return work(
            method,
            &Control {
                deadline,
                cancel: external_cancel,
                threads,
                max_bytes,
            },
        );
    }
    let cancel = Arc::new(AtomicBool::new(
        external_cancel.is_some_and(|f| f.load(Ordering::Relaxed)),
    ));
    let worker_budget = max_bytes / 2;
    let ipm_threads = if threads > 1 { threads - 1 } else { 1 };
    thread::scope(|scope| {
        let (sender, receiver) = mpsc::channel();
        for worker_method in [Method::Ipm, Method::Simplex] {
            let sender = sender.clone();
            let flag = Arc::clone(&cancel);
            let work = &work;
            let worker_threads = if worker_method == Method::Ipm {
                ipm_threads
            } else {
                1
            };
            scope.spawn(move || {
                let ctl = Control {
                    deadline,
                    cancel: Some(&flag),
                    threads: worker_threads,
                    max_bytes: worker_budget,
                };
                let _ = sender.send(work(worker_method, &ctl));
            });
        }
        drop(sender);
        let mut failure: Option<(WorkResult, T)> = None;
        for result in receiver {
            if is_terminal(&result.0.0) {
                cancel.store(true, Ordering::Release);
                return result;
            }
            if failure
                .as_ref()
                .is_none_or(|old| old.0.0.status == LpStatus::NumericalError)
            {
                failure = Some(result);
            }
        }
        failure.expect("at least one concurrent worker returns")
    })
}

pub fn parse_threads(value: Option<&str>) -> Result<usize, &'static str> {
    let threads: usize = value
        .ok_or("--threads requires a positive integer")?
        .parse()
        .map_err(|_| "--threads requires a positive integer")?;
    (threads > 0)
        .then_some(threads)
        .ok_or("--threads must be at least 1")
}

pub fn parse_deadline(value: Option<&str>, now: Instant) -> Result<Instant, &'static str> {
    let secs: f64 = value
        .ok_or("--time-limit requires a value in seconds")?
        .parse()
        .map_err(|_| "invalid --time-limit value")?;
    let duration = Duration::try_from_secs_f64(secs)
        .map_err(|_| "--time-limit requires a finite, nonnegative duration")?;
    now.checked_add(duration).ok_or("--time-limit is too large")
}

pub fn iteration_limit(explicit: Option<usize>, time_limit: Option<Duration>) -> usize {
    explicit.unwrap_or_else(|| {
        if time_limit.is_some() {
            usize::MAX
        } else {
            DualSimplexOptions::default().max_iter
        }
    })
}

pub fn presolve_deadline(deadline: Option<Instant>, now: Instant) -> Instant {
    let cap = deadline.map_or(Duration::from_secs(20), |dl| {
        dl.saturating_duration_since(now)
            .mul_f64(0.15)
            .min(Duration::from_secs(20))
    });
    now + cap
}

pub fn terminal_result(status: LpStatus) -> SolveResult {
    SolveResult {
        status,
        objective: f64::NAN,
        iterations: 0,
        primal_residual: f64::NAN,
        dual_residual: f64::NAN,
        col_value: Vec::new(),
        profile: Default::default(),
    }
}

fn rejected_residuals(
    lp: &LpModel,
    x: &[f64],
    y: &[f64],
    z: &[f64],
    reported: f64,
    primal_tol: f64,
) -> String {
    let mut rows = vec![ProductSum::default(); lp.num_row];
    let mut obj = ProductSum::default();
    obj.add_product(1.0, lp.obj_offset);
    let (mut primal, mut dual) = (0.0_f64, 0.0_f64);
    let mut unsupported = None;
    let mut support_err = |kind: &str, idx: usize, price: f64, side: f64, dist: f64| {
        if unsupported.is_none() && side.abs() >= zlp_simplex::dual_row::INF * 0.5 {
            unsupported = Some(format!(" unsupported_{kind}={idx} price={price:e}"));
        }
        if !price.is_finite() || dist.is_nan() {
            f64::INFINITY
        } else if dist > primal_tol {
            price.abs()
        } else {
            0.0
        }
    };
    for (c, &v) in x.iter().enumerate() {
        obj.add_product(lp.col_cost[c], v);
        primal = primal.max(lp.col_lb[c] - v).max(v - lp.col_ub[c]);
        let mut rc = ProductSum::default();
        rc.add_product(1.0, lp.col_cost[c]);
        for k in lp.a_start[c]..lp.a_start[c + 1] {
            let r = lp.a_index[k];
            rows[r].add_product(lp.a_value[k], v);
            rc.add_product(-lp.a_value[k], y[r]);
        }
        let price = rc.value();
        let side = if price > 0.0 {
            lp.col_lb[c]
        } else {
            lp.col_ub[c]
        };
        if !v.is_finite() {
            primal = f64::INFINITY;
        }
        dual = if z[c].is_finite() && price.is_finite() {
            dual.max((z[c] - price).abs())
        } else {
            f64::INFINITY
        };
        if price != 0.0 {
            dual = dual.max(support_err("col", c, price, side, (v - side).abs()));
        }
    }
    for (r, row) in rows.iter().enumerate() {
        primal = primal.max(row.bound_violation(lp.row_lb[r], lp.row_ub[r]));
        let side = if y[r] > 0.0 {
            lp.row_lb[r]
        } else {
            lp.row_ub[r]
        };
        if y[r] != 0.0 {
            dual = dual.max(support_err(
                "row",
                r,
                y[r],
                side,
                row.bound_violation(side, side),
            ));
        }
    }
    format!(
        "primal_err={primal:e} dual_err={dual:e} obj_err={:e}{}",
        (obj.value() - reported).abs(),
        unsupported.unwrap_or_default()
    )
}

fn finish_postsolve_controlled(
    orig: &LpModel,
    pre: &PresolveResult,
    attempt: SolveAttempt,
    opts: &DualSimplexOptions,
    method: Method,
    ctl: &Control<'_>,
) -> (WorkResult, Option<Vec<f64>>) {
    let original_retry = attempt.original_retry(method);
    let mut res = attempt.result;
    let post = Instant::now();
    if ctl.is_stopped() {
        let mut timed = terminal_result(LpStatus::TimeLimit);
        timed.iterations = res.iterations;
        timed.profile = res.profile;
        return ((timed, 0.0), None);
    }
    let diagnostic = if res.status != LpStatus::Optimal {
        "primal_err=NA dual_err=NA obj_err=NA reason=no reduced optimal certificate".to_owned()
    } else if let Some(y) = attempt.dual
        && y.len() == pre.reduced_model.num_row
        && res.col_value.len() == pre.reduced_model.num_col
    {
        let x = pre.postsolve.recover_primal(&res.col_value);
        let (y, z) = pre
            .postsolve
            .recover_dual(&pre.reduced_model, &res.col_value, &y);
        match verify_primal_dual(orig, &x, &y, &z, res.objective, &tolerances(opts)) {
            Ok((obj, primal, dual)) => {
                res.col_value = x;
                res.objective = obj;
                res.primal_residual = primal;
                res.dual_residual = dual;
                return ((res, post.elapsed().as_secs_f64()), Some(y));
            }
            Err(reason) => {
                let errors = rejected_residuals(orig, &x, &y, &z, res.objective, opts.primal_tol);
                format!("{errors} reason={reason}")
            }
        }
    } else {
        "primal_err=NA dual_err=NA obj_err=NA reason=missing or invalid reduced witness".to_owned()
    };
    if is_terminal(&res) || res.status == LpStatus::NumericalError {
        let Some(method) = original_retry else {
            res.status = LpStatus::NumericalError;
            return ((res, post.elapsed().as_secs_f64()), None);
        };
        let post_secs = post.elapsed().as_secs_f64();
        let start = Instant::now();
        let remaining = DualSimplexOptions {
            max_iter: opts.max_iter.saturating_sub(res.iterations),
            ..*opts
        };
        eprintln!("Postsolve: retrying original model method={method:?} {diagnostic}");
        let mut fallback = solve_once(orig, &remaining, method, ctl, "original");
        eprintln!(
            "Postsolve: original_model_fallback={:.6}s method={method:?} reduced_status={:?} {diagnostic}",
            start.elapsed().as_secs_f64(),
            res.status
        );
        fallback.result.iterations = fallback.result.iterations.saturating_add(res.iterations);
        fallback.result.profile.total_secs += res.profile.total_secs;
        return ((fallback.result, post_secs), fallback.dual);
    }
    ((res, post.elapsed().as_secs_f64()), None)
}

pub fn solve_model_with_method(
    orig: &LpModel,
    opts: &DualSimplexOptions,
    enable_presolve: bool,
    method: Method,
) -> (SolveResult, Option<PresolveStats>, f64, f64) {
    solve_model_with_method_and_threads(orig, opts, enable_presolve, method, 1)
}

pub fn solve_model_with_method_and_threads(
    orig: &LpModel,
    opts: &DualSimplexOptions,
    enable_presolve: bool,
    method: Method,
    threads: usize,
) -> (SolveResult, Option<PresolveStats>, f64, f64) {
    let out = solve_model_controlled(orig, opts, enable_presolve, method, threads, None, None);
    (
        out.result,
        out.presolve_stats,
        out.presolve_secs,
        out.postsolve_secs,
    )
}

fn solve_model_controlled(
    orig: &LpModel,
    opts: &DualSimplexOptions,
    enable_presolve: bool,
    method: Method,
    threads: usize,
    cancel: Option<&AtomicBool>,
    max_bytes: Option<usize>,
) -> SolveOutcome {
    zlp_telemetry::record_working_set(&[
        zlp_telemetry::SliceSpan::of(&orig.a_start),
        zlp_telemetry::SliceSpan::of(&orig.a_index),
        zlp_telemetry::SliceSpan::of(&orig.a_value),
        zlp_telemetry::SliceSpan::of(&orig.col_lb),
        zlp_telemetry::SliceSpan::of(&orig.col_ub),
        zlp_telemetry::SliceSpan::of(&orig.col_cost),
        zlp_telemetry::SliceSpan::of(&orig.row_lb),
        zlp_telemetry::SliceSpan::of(&orig.row_ub),
    ]);
    let build_outcome = |result: SolveResult,
                         row_dual: Option<Vec<f64>>,
                         presolve_stats,
                         presolve_secs,
                         postsolve_secs| {
        let certified_dual_bound = row_dual
            .as_deref()
            .map(|y| certified_weak_dual_bound(orig, y))
            .filter(|b| b.is_finite());
        SolveOutcome {
            result,
            row_dual,
            certified_dual_bound,
            presolve_stats,
            presolve_secs,
            postsolve_secs,
        }
    };
    if !enable_presolve {
        let ((res, _), dual) = dispatch_controlled(
            method,
            opts.deadline,
            threads,
            cancel,
            max_bytes,
            |w, ctl| {
                let att = solve_once(orig, opts, w, ctl, "original");
                ((att.result, 0.0), att.dual)
            },
        );
        return build_outcome(res, dual, None, 0.0, 0.0);
    }
    let start = Instant::now();
    let pre = presolve_with_deadline(orig, Some(presolve_deadline(opts.deadline, start)));
    let pre_secs = start.elapsed().as_secs_f64();
    let Some(pre) = pre else {
        let ((res, _), dual) = dispatch_controlled(
            method,
            opts.deadline,
            threads,
            cancel,
            max_bytes,
            |w, ctl| {
                let att = solve_once(orig, opts, w, ctl, "original");
                ((att.result, 0.0), att.dual)
            },
        );
        return build_outcome(res, dual, None, pre_secs, 0.0);
    };
    let ((res, post_secs), dual) = match pre.status {
        PresolveStatus::Infeasible | PresolveStatus::Unbounded => dispatch_controlled(
            method,
            opts.deadline,
            threads,
            cancel,
            max_bytes,
            |w, ctl| {
                let fallback = Instant::now();
                let att = solve_once(orig, opts, w, ctl, "original");
                eprintln!(
                    "Presolve: original_model_fallback={:.6}s method={w:?} presolve_status={:?}",
                    fallback.elapsed().as_secs_f64(),
                    pre.status
                );
                ((att.result, 0.0), att.dual)
            },
        ),
        PresolveStatus::EmptyOptimal | PresolveStatus::Reduced => dispatch_controlled(
            method,
            opts.deadline,
            threads,
            cancel,
            max_bytes,
            |w, ctl| {
                let attempt = if pre.status == PresolveStatus::EmptyOptimal {
                    if w == Method::Auto {
                        println!("Auto: route=Presolve ipm_admission=unneeded");
                    }
                    let mut res = terminal_result(LpStatus::Optimal);
                    res.objective = pre.reduced_model.obj_offset;
                    SolveAttempt::without_ipm((res, Some(vec![0.0; pre.reduced_model.num_row])))
                } else {
                    solve_once(&pre.reduced_model, opts, w, ctl, "reduced")
                };
                finish_postsolve_controlled(orig, &pre, attempt, opts, w, ctl)
            },
        ),
    };
    build_outcome(res, dual, Some(pre.stats), pre_secs, post_secs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ipm::api::{default_budget_for_host_ram, parse_memory_budget_override};

    const MAX_BOX: &str = "NAME MAXBOX\nOBJSENSE\n MAXIMIZE\nROWS\n N OBJ\nCOLUMNS\n X OBJ 1\nRHS\n RHS1 OBJ -3\nBOUNDS\n UP B X 7\nENDATA\n";

    /// A valid synthetic CSC degree distribution with the supplied dimensions.
    /// These are selector fixtures, so even the largest case needs no matrix.
    fn plan_for_shape(rows: usize, cols: usize, nnz: usize, budget: usize) -> AutoPlan {
        let degrees = (0..cols).map(|j| nnz / cols + usize::from(j < nnz % cols));
        AutoPlan::select(rows, cols, nnz, degrees, budget)
    }

    #[test]
    fn auto_selects_simplex_for_small_wide_and_weakly_coupled_models() {
        let grant = Control::default().max_bytes;
        for (rows, cols, nnz, expected) in [
            (12, 20, 96, SimplexMethod::Dual),
            (1_000, 50_000, 150_000, SimplexMethod::Primal),
            (100_000, 100_000, 100_000, SimplexMethod::Dual),
            (128, 512, 65_536, SimplexMethod::Dual), // small dense LP
        ] {
            let plan = plan_for_shape(rows, cols, nnz, grant);
            assert!(!plan.use_ipm);
            assert_eq!(plan.simplex, expected);
        }
    }

    #[test]
    fn coupled_mittelmann_shapes_probe_ipm_first_with_room_for_preparation() {
        for (rows, cols, nnz) in [
            (69_609, 17_680, 1_179_680),   // ex10
            (6_331, 22_275, 110_700),      // qap15
            (14_734, 364_417, 2_127_672),  // s100
            (14_552, 364_258, 1_413_844),  // s100 after presolve
            (512_209, 6_624, 1_542_816),   // neos3
            (165_685, 14_770, 551_152),    // support10
            (105_209, 8_955, 361_283),     // support10 after presolve
            (19_728, 20_448, 139_008),     // nug08-3rd
            (479_120, 36_786, 1_084_461),  // neos
            (358_395, 42_438, 879_732),    // rmine15
            (32_768, 16_587, 1_712_128),   // ns1688926
            (376_500, 250_998, 1_500_003), // bdry2
            (986_069, 428_032, 4_280_320), // L1_sixm
        ] {
            let plan = plan_for_shape(rows, cols, nnz, Control::default().max_bytes);
            assert!(plan.use_ipm, "{rows}x{cols}");
            assert!(plan_for_shape(rows, cols, nnz, plan.ipm_bytes).use_ipm);
            assert!(!plan_for_shape(rows, cols, nnz, plan.ipm_bytes - 1).use_ipm);
        }
    }

    #[test]
    fn network_columns_favor_simplex_but_coupling_reaches_step_zero() {
        let grant = Control::default().max_bytes;
        let network = plan_for_shape(3_000, 18_000, 36_000, grant);
        assert!(!network.use_ipm);
        let degrees = (0..18_000).map(|j| if j % 2 == 0 { 3 } else { 1 });
        assert!(AutoPlan::select(3_000, 18_000, 36_000, degrees, grant).use_ipm);
        // Either size threshold is sufficient on a coupled pattern.
        assert!(plan_for_shape(2_000, 2_000, 6_000, grant).use_ipm);
        assert!(plan_for_shape(1_000, 5_000, 25_000, grant).use_ipm);
        // Tall ultra-narrow sparse LPs (e.g. folded neos3: 31931 x 446, nnz=95890)
        // route directly to Dual Simplex, while dense wide/medium LPs stay on IPM.
        assert!(!plan_for_shape(31_931, 446, 95_890, grant).use_ipm);
        assert!(plan_for_shape(2_121, 5_970, 25_800, grant).use_ipm);
        // Regression guard for qap15 after sparse-LU linearly dependent equality
        // elimination (commit 82ee230):
        //
        // Previously, presolve reduced qap15 (orig 6330 x 22275, 94950 nnz) to
        // 2121 x 5970 (25800 nnz), which sat just above the old `substantial`
        // cliff (`rows >= 2_000 || nnz >= 25_000`) and routed to IPM+Crossover
        // (21 iterations, 2.33s total, 7x faster than CPLEX 20.1's 17.1s).
        //
        // Once `run_dependent_equations` legitimately eliminated 290 redundant
        // equality rows in only ~0.20s, qap15 shrank to 1831 x 5970 (21763 nnz),
        // dropping below BOTH sides of the old 2000/25000 cliff. Auto then
        // misrouted this highly coupled QAP (avg row degree ~11.9, avg col
        // degree ~3.65) to Dual Simplex, which needed 44,976 pivots / 33.27s
        // (~14x slower).
        //
        // Crucially, `run_dependent_equations` itself was fast and deterministic
        // (bounded by deterministic size/nnz caps, never a short wall-clock
        // cutoff that would break solver determinism). The real fix is keeping
        // coupled ~1.8k-row / ~22k-nnz models above `substantial` (1500 / 15000)
        // so stronger presolve never kicks IPM-friendly LPs back into Simplex.
        assert!(plan_for_shape(1_831, 5_970, 21_763, grant).use_ipm);
        assert!(plan_for_shape(15_750, 3_967, 257_167, grant).use_ipm);
    }

    #[test]
    fn auto_rejects_giant_workspaces_before_scanning_or_allocating_factors() {
        let grant = Control::default().max_bytes;
        for (rows, cols, nnz, simplex_exceeds_16g) in [
            (30_000_600, 33_050_602, 93_001_800, true), // Dual2_5000
            (7_132_926, 38_868_107, 78_091_589, true),  // dlr2
            (6_366_377, 8_609_262, 27_802_878, false),  // thk_48 (~7.2 GB simplex, >16 GiB IPM)
            (usize::MAX, usize::MAX, usize::MAX, true),
        ] {
            let degrees = std::iter::from_fn(|| panic!("unnecessary column scan"));
            let plan = AutoPlan::select(rows, cols, nnz, degrees, grant);
            assert!(!plan.use_ipm);
            assert!(plan.ipm_bytes > grant);
            assert_eq!(plan.simplex_bytes > grant, simplex_exceeds_16g);
        }
    }

    #[test]
    fn host_ram_budget_scales_safely_and_admits_giant_simplex_on_hpc_nodes() {
        const GIB: usize = 1024 * 1024 * 1024;
        // Laptops and workstations stay safely clamped at 16 GiB.
        assert_eq!(default_budget_for_host_ram(None), 16 * GIB);
        assert_eq!(default_budget_for_host_ram(Some(16 * GIB)), 16 * GIB);
        assert_eq!(default_budget_for_host_ram(Some(32 * GIB)), 16 * GIB);
        assert_eq!(default_budget_for_host_ram(Some(256 * GIB)), 16 * GIB);
        // High-RAM cluster nodes scale at total_ram / 16 up to 64 GiB per worker.
        assert_eq!(default_budget_for_host_ram(Some(512 * GIB)), 32 * GIB);
        let hpc_budget = default_budget_for_host_ram(Some(768 * GIB));
        assert_eq!(hpc_budget, 48 * GIB);
        assert_eq!(default_budget_for_host_ram(Some(2048 * GIB)), 64 * GIB);

        // Env overrides: ZLP_MEMORY_BUDGET_BYTES wins over ZLP_MEMORY_LIMIT_MB.
        assert_eq!(
            parse_memory_budget_override(Some("42949672960"), Some("1024")),
            Some(40 * GIB)
        );
        assert_eq!(
            parse_memory_budget_override(None, Some("32768")),
            Some(32 * GIB)
        );
        assert_eq!(
            parse_memory_budget_override(Some("0"), Some("invalid")),
            None
        );

        // On a 768 GiB HPC node (48 GiB/worker), Dual2_5000 / dlr2 / thk_48 are
        // all admitted to Simplex instead of failing immediately with NumericalError.
        for (rows, cols, nnz) in [
            (30_000_600, 33_050_602, 93_001_800), // Dual2_5000
            (7_132_926, 38_868_107, 78_091_589),  // dlr2
            (6_366_377, 8_609_262, 27_802_878),   // thk_48
        ] {
            let simplex_bytes = estimate_simplex_bytes(rows, cols, nnz);
            assert!(
                simplex_bytes <= hpc_budget,
                "shape {rows}x{cols} nnz={nnz} needed {simplex_bytes} > {hpc_budget}"
            );
        }
    }

    #[test]
    fn simplex_observation_respects_time_iteration_and_memory_budgets() {
        let ctl = Control::default();
        let opts = DualSimplexOptions::default();
        let strong = plan_for_shape(1_000, 1_000, 1_000, ctl.max_bytes);
        let cap = strong.observation_pivots(&opts, &ctl).unwrap();
        assert_eq!(cap, 1_000);
        assert!((15.0..=25.0).contains(&strong.stall_policy.min_secs));
        assert_eq!(strong.stall_policy.min_pivots, 1);
        assert_eq!(strong.stall_policy.min_refactor_fraction, 0.0);
        assert_eq!(
            strong.observation_pivots(
                &DualSimplexOptions {
                    max_iter: cap,
                    ..opts
                },
                &ctl
            ),
            None
        );
        let short_ctl = Control {
            deadline: Some(Instant::now() + Duration::from_secs(19)),
            ..ctl
        };
        assert_eq!(strong.observation_pivots(&opts, &short_ctl), None);
        let denied = plan_for_shape(1_000, 1_000, 1_000, strong.ipm_bytes - 1);
        assert!(!denied.ipm_admitted);
        assert_eq!(denied.observation_pivots(&opts, &ctl), None);
    }

    /// Periodic stencils couple the rows without constructing a dense input.
    fn coupled_lp(rows: usize, cols: usize, nnz: usize, offsets: &[usize]) -> LpModel {
        let mut starts = vec![0];
        let mut indices = Vec::with_capacity(nnz);
        for j in 0..cols {
            let degree = nnz / cols + usize::from(j < nnz % cols);
            indices.extend(offsets[..degree].iter().map(|offset| (j + offset) % rows));
            indices[starts[j]..].sort_unstable();
            starts.push(indices.len());
        }
        LpModel {
            name: "coupled-stencil".into(),
            num_row: rows,
            num_col: cols,
            obj_offset: 0.0,
            col_cost: vec![1.0; cols],
            col_lb: vec![0.0; cols],
            col_ub: vec![crate::dual_row::INF; cols],
            col_is_int: vec![false; cols],
            row_lb: vec![1.0; rows],
            row_ub: vec![crate::dual_row::INF; rows],
            a_start: starts,
            a_index: indices,
            a_value: vec![1.0; nnz],
        }
    }

    #[test]
    fn fome13_scale_coupled_lp_reaches_barrier_after_symbolic_probe() {
        let lp = coupled_lp(3_800, 9_513, 30_638, &[0, 1, 31, 97]);
        let opts = IpmOptions {
            max_iter: 1,
            run_crossover: false,
            ..Default::default()
        };
        let ctl = Control {
            deadline: Some(Instant::now() + Duration::from_secs(120)),
            ..Default::default()
        };
        let plan = AutoPlan::select(
            lp.num_row,
            lp.num_col,
            lp.a_value.len(),
            lp.a_start.windows(2).map(|w| w[1] - w[0]),
            ctl.max_bytes,
        );
        assert!(plan.use_ipm);
        let ctl = Control {
            max_bytes: ctl.max_bytes - plan.reserve_bytes,
            ..ctl
        };
        let (_, report) = try_auto_barrier(&lp, &DualSimplexOptions::default(), opts, &ctl, true);
        assert_eq!(
            report.barrier_status,
            Some(BarrierStatus::MaxIterations),
            "{report:?}"
        );
        assert_eq!(report.barrier_iterations, 1);
    }

    #[test]
    fn support10_ordered_factor_fits_the_benchmark_time_limit() {
        // Measured on the reduced supportcase10 matrix. The former flat
        // 2 GFLOP/s estimate charged 761 s against a 750 s allowance.
        let probe = KktProbeSummary {
            selected_augmented: true,
            nnz_factor: 13_480_653,
            estimated_flops: 38_058_304_367.0,
            estimated_bytes: 663_594_579,
            dense_cols: 0,
        };
        assert!(barrier_work_fits(
            &probe,
            200,
            1,
            Some(Duration::from_secs(1500))
        ));
        assert!(barrier_work_fits(
            &probe,
            200,
            1,
            Some(Duration::from_secs(120))
        ));
        assert!(!barrier_work_fits(
            &probe,
            200,
            1,
            Some(Duration::from_secs(60))
        ));
        assert!(barrier_work_fits(
            &probe,
            1,
            1,
            Some(Duration::from_secs(120))
        ));
        // With 4 threads, supernodal throughput scales up so supportcase10 fits in 120s.
        assert!(barrier_work_fits(
            &probe,
            200,
            4,
            Some(Duration::from_secs(120))
        ));
    }

    #[test]
    fn symbolic_probe_rejects_excessive_work_or_memory_before_the_barrier() {
        let n = 8192;
        let lp = coupled_lp(n, n, 7 * n, &[0, 1, 31, 97, 257, 499, 1013]);
        let opts = IpmOptions::default();
        let ctl = Control {
            deadline: Some(Instant::now() + Duration::from_secs(30)),
            ..Default::default()
        };
        for (grant, reason) in [
            (ctl.max_bytes, "ipm-symbolic-factor-work"),
            (32 << 20, "KKT analysis: MemoryBudget"),
        ] {
            let ctl = Control {
                max_bytes: grant,
                ..ctl
            };
            let (res, report) = try_auto_barrier(
                &lp,
                &DualSimplexOptions::default(),
                opts.clone(),
                &ctl,
                true,
            );
            assert_eq!((res.status, res.iterations), (LpStatus::NumericalError, 0));
            assert!(
                report
                    .fallback_reason
                    .as_deref()
                    .unwrap()
                    .starts_with(reason),
                "{report:?}"
            );
            assert_eq!(report.memory_limit, reason.contains("MemoryBudget"));
            assert!(report.barrier_status.is_none() && !report.crossover_attempted);
            assert!(report.fallback_time.is_none());
        }
    }

    #[test]
    fn l1_sixm_style_symbolic_memory_rejection_recovers_with_simplex() {
        // Shape alone admits the full benchmark (tested above). Exercise the
        // actual fill gate on a smaller coupled graph with a proportionate grant.
        let n = 8192;
        let mut lp = coupled_lp(n, n, 7 * n, &[0, 1, 31, 97, 257, 499, 1013]);
        lp.row_lb.fill(0.0);
        let ctl = Control {
            max_bytes: 32 << 20,
            ..Default::default()
        };
        let plan = plan_for_shape(n, n, lp.a_value.len(), ctl.max_bytes);
        assert!(plan.use_ipm && plan.simplex_bytes <= ctl.max_bytes);
        let attempt = solve_auto(&lp, &DualSimplexOptions::default(), &ctl, &plan);
        assert!(attempt.ipm_memory_limit);
        assert_eq!(attempt.original_retry(Method::Auto), Some(Method::Simplex));
        assert_eq!(attempt.result.status, LpStatus::Optimal);
        assert_eq!(attempt.result.objective, 0.0);
        assert!(attempt.dual.is_some());
    }

    #[test]
    fn a_stalled_simplex_hands_off_once_and_preserves_the_iteration_budget() {
        // Each diagonal row requires a dual pivot. Underestimate its pivot
        // count so this small deterministic LP reaches a real observation cap.
        let n = 300;
        let lp = LpModel {
            name: "observed-diagonal".into(),
            num_row: n,
            num_col: n,
            obj_offset: 0.0,
            col_cost: vec![1.0; n],
            col_lb: vec![0.0; n],
            col_ub: vec![crate::dual_row::INF; n],
            col_is_int: vec![false; n],
            row_lb: vec![1.0; n],
            row_ub: vec![crate::dual_row::INF; n],
            a_start: (0..=n).collect(),
            a_index: (0..n).collect(),
            a_value: vec![1.0; n],
        };
        let ctl = Control::default();
        let mut plan = plan_for_shape(n, n, n, ctl.max_bytes);
        plan.expected_pivots = 64;
        let opts = DualSimplexOptions::default();
        let cap = plan.observation_pivots(&opts, &ctl).unwrap();
        let limited = DualSimplexOptions {
            max_iter: cap,
            ..opts
        };
        let SolveAttempt { result: first, .. } = solve_auto(&lp, &limited, &ctl, &plan);
        assert_eq!(
            (first.status, first.iterations),
            (LpStatus::MaxIterations, cap)
        );

        let SolveAttempt {
            result: sol, dual, ..
        } = solve_auto(&lp, &opts, &ctl, &plan);
        assert_eq!(sol.status, LpStatus::Optimal);
        assert_eq!(sol.objective, n as f64);
        assert!(dual.is_some());
        // Cold simplex needs n pivots; a crossover from the interior uses
        // only a few additional barrier iterations after the handoff.
        assert!((cap + 1..n).contains(&sol.iterations), "{}", sol.iterations);

        // Force a preparation refusal. Only the opposite simplex orientation
        // gets the remaining allowance; compare against that exact attempt.
        let small_grant = Control {
            max_bytes: plan.simplex_bytes,
            ..ctl
        };
        plan.reserve_bytes = small_grant.max_bytes;
        let alternate_opts = DualSimplexOptions {
            method: SimplexMethod::Primal,
            max_iter: opts.max_iter - cap,
            ..opts
        };
        let (expected, _) = solve_simplex_with_dual(&lp, &alternate_opts, &small_grant);
        assert_eq!(
            expected.iterations, 0,
            "primal crash should solve these diagonal rows"
        );
        let SolveAttempt {
            result: res, dual, ..
        } = solve_auto(&lp, &opts, &small_grant, &plan);
        assert_eq!(res.status, LpStatus::Optimal);
        assert_eq!(res.iterations, cap + expected.iterations);
        assert_eq!(res.objective, expected.objective);
        assert!(dual.is_some());

        // Start primal simplex at a feasible, nonoptimal lower bound.
        // Each upper row now requires a pricing pivot instead of crash.
        let mut lp = lp;
        lp.col_cost.fill(-1.0);
        lp.row_lb.fill(-crate::dual_row::INF);
        lp.row_ub.fill(1.0);
        plan.simplex = SimplexMethod::Primal;
        plan.reserve_bytes = plan_for_shape(n, n, n, ctl.max_bytes).reserve_bytes;
        let SolveAttempt { result: first, .. } = solve_auto(&lp, &limited, &ctl, &plan);
        assert_eq!(
            (first.status, first.iterations),
            (LpStatus::MaxIterations, cap)
        );
        let SolveAttempt {
            result: sol, dual, ..
        } = solve_auto(&lp, &opts, &ctl, &plan);
        assert_eq!(sol.status, LpStatus::Optimal);
        assert_eq!(sol.objective, -(n as f64));
        assert!((cap + 1..n).contains(&sol.iterations), "{}", sol.iterations);
        assert!(dual.is_some());
    }

    #[test]
    fn auto_recovers_verified_simplex_solution_after_runtime_ipm_memory_refusal() {
        let lp = LpModel::from_mps_reader(MAX_BOX.as_bytes()).unwrap();
        let opts = DualSimplexOptions::default();
        let mut plan = plan_for_shape(lp.num_row, lp.num_col, 0, Control::default().max_bytes);
        plan.use_ipm = true;
        // Force the IPM driver's real preparation gate while leaving sufficient
        // memory for simplex once the reservation is released.
        let ctl = Control {
            max_bytes: plan.reserve_bytes + 1,
            ..Default::default()
        };
        assert!(ctl.max_bytes >= plan.simplex_bytes);
        let SolveAttempt {
            result: res, dual, ..
        } = solve_auto(&lp, &opts, &ctl, &plan);
        assert_eq!(res.status, LpStatus::Optimal);
        assert_eq!(res.objective, -10.0);
        assert!(dual.is_some());
        let ctl = Control {
            max_bytes: 1,
            ..ctl
        };
        let SolveAttempt {
            result: res, dual, ..
        } = solve_once(&lp, &opts, Method::Auto, &ctl, "original");
        assert_eq!(res.status, LpStatus::NumericalError);
        assert_eq!(res.iterations, 0);
        assert!(dual.is_none());
    }

    #[test]
    fn reduced_memory_refusal_stops_explicit_ipm_and_routes_auto_to_simplex() {
        // Presolve removes the fixed column and leaves a nonempty triangle.
        let mps = b"ROWS\n N OBJ\n L A\n L B\n L C\nCOLUMNS\n X OBJ 1\n U OBJ -1 A 1\n U C 1\n V OBJ -1 A 1\n V B 1\n W OBJ -1 B 1\n W C 1\nRHS\n R A 1.5 B 1.5\n R C 1.5\nBOUNDS\n FX B X 2\n UP B U 1\n UP B V 1\n UP B W 1\nENDATA\n";
        let lp = LpModel::from_mps_reader(mps.as_slice()).unwrap();
        let pre = crate::presolve::presolve(&lp);
        assert_eq!(pre.status, PresolveStatus::Reduced);
        assert!(pre.reduced_model.num_col < lp.num_col);
        let opts = DualSimplexOptions::default();
        let refuse = Control {
            max_bytes: 1,
            ..Default::default()
        };
        let reduced = || solve_once(&pre.reduced_model, &opts, Method::Ipm, &refuse, "reduced");
        let failure = reduced();
        assert_eq!(failure.original_retry(Method::Ipm), None);
        assert_eq!(failure.original_retry(Method::Auto), Some(Method::Simplex));
        // Use a fresh grant for postsolve. An accidental original IPM retry
        // would solve this LP and incorrectly turn this failure into Optimal.
        let ctl = Control::default();
        let ((res, _), _) =
            finish_postsolve_controlled(&lp, &pre, failure, &opts, Method::Ipm, &ctl);
        assert_eq!((res.status, res.iterations), (LpStatus::NumericalError, 0));
        let ((res, _), _) =
            finish_postsolve_controlled(&lp, &pre, reduced(), &opts, Method::Auto, &ctl);
        assert_eq!((res.status, res.objective), (LpStatus::Optimal, -0.25));
    }

    #[test]
    fn timed_iteration_default_is_uncapped_and_explicit_limits_win() {
        let tl = Some(Duration::from_secs(1500));
        assert_eq!(iteration_limit(None, tl), usize::MAX);
        assert_eq!(
            iteration_limit(None, None),
            DualSimplexOptions::default().max_iter
        );
        for limit in [0, 7, 300_000] {
            assert_eq!(iteration_limit(Some(limit), tl), limit);
            assert_eq!(iteration_limit(Some(limit), None), limit);
        }
    }

    #[test]
    fn timed_auto_hands_off_only_on_measured_dual_stall() {
        let n = 300;
        let mut lp = LpModel {
            name: "dual-stall-chain".into(),
            num_row: n,
            num_col: n,
            obj_offset: 0.0,
            col_cost: vec![0.0; n],
            col_lb: vec![0.0; n],
            col_ub: vec![crate::dual_row::INF; n],
            col_is_int: vec![false; n],
            row_lb: vec![0.0; n],
            row_ub: vec![crate::dual_row::INF; n],
            a_start: vec![0],
            a_index: vec![],
            a_value: vec![],
        };
        lp.row_lb[0] = 1.0;
        for j in 0..n {
            lp.a_index.push(j);
            lp.a_value.push(1.0);
            if j + 1 < n {
                lp.a_index.push(j + 1);
                lp.a_value.push(-1.0);
            }
            lp.a_start.push(lp.a_value.len());
        }
        let ctl = Control {
            deadline: Some(Instant::now() + Duration::from_secs(1500)),
            ..Default::default()
        };
        let opts = DualSimplexOptions {
            refactor_freq: 1,
            ..Default::default()
        };
        let mut plan = plan_for_shape(n, n, lp.a_value.len(), ctl.max_bytes);
        plan.expected_pivots = 64;
        // A symbolic/preparation refusal fingerprints entry into IPM without
        // depending on convergence or elapsed time in the barrier.
        plan.reserve_bytes = ctl.max_bytes;
        plan.stall_policy = StallBailoutOptions {
            min_pivots: 4,
            min_secs: 0.0,
            min_refactor_fraction: 0.0,
            ..Default::default()
        };
        assert!(plan.observation_pivots(&opts, &ctl).is_none());
        let untimed_cap = plan.observation_pivots(&opts, &Control::default()).unwrap();
        let stalled = solve_auto(&lp, &opts, &ctl, &plan);
        assert!(stalled.ipm_memory_limit);
        assert_eq!(stalled.original_retry(Method::Auto), Some(Method::Simplex));
        assert_eq!(stalled.result.status, LpStatus::Optimal);
        assert!(stalled.dual.is_some());

        lp.col_cost.fill(1.0);
        let progressing = solve_auto(&lp, &opts, &ctl, &plan);
        assert!(!progressing.ipm_memory_limit);
        assert_eq!(progressing.result.status, LpStatus::Optimal);
        assert!(progressing.result.iterations > untimed_cap);
        assert!(progressing.dual.is_some());
    }

    #[test]
    fn max_box_mps_solves_to_ten_with_and_without_presolve() {
        let (model, sign) = LpModel::from_mps_reader_with_sense(MAX_BOX.as_bytes()).unwrap();
        for (orig, obj_sign) in [(&model, sign)] {
            for enable_presolve in [false, true] {
                for method in [
                    Method::Auto,
                    Method::Simplex,
                    Method::Ipm,
                    Method::Concurrent,
                ] {
                    let (res, _, _, _) = solve_model_with_method(
                        orig,
                        &DualSimplexOptions::default(),
                        enable_presolve,
                        method,
                    );
                    assert_eq!(res.status, LpStatus::Optimal, "{method:?} {res:?}");
                    assert_eq!(obj_sign * res.objective, 10.0);
                    assert_eq!(res.col_value, [7.0]);
                    assert_eq!(res.primal_residual, 0.0);
                }
            }
        }
    }

    #[test]
    fn max_objective_is_restored_after_reduced_postsolve() {
        let input = b"OBJSENSE MAX\nROWS\n N OBJ\n L A\n L B\n L C\nCOLUMNS\n X OBJ 1 A 1\n X C 1\n Y OBJ 1 A 1\n Y B 1\n Z OBJ 1 B 1\n Z C 1\nRHS\n R OBJ -3 A 1.5\n R B 1.5 C 1.5\nBOUNDS\n UP B X 1\n UP B Y 1\n UP B Z 1\nENDATA\n";
        let (model, sign) = LpModel::from_mps_reader_with_sense(input.as_slice()).unwrap();
        assert_eq!(
            crate::presolve::presolve(&model).status,
            PresolveStatus::Reduced
        );
        for enabled in [false, true] {
            for method in [
                Method::Auto,
                Method::Simplex,
                Method::Ipm,
                Method::Concurrent,
            ] {
                let (result, _, _, _) = solve_model_with_method(
                    &model,
                    &DualSimplexOptions::default(),
                    enabled,
                    method,
                );
                assert_eq!(result.status, LpStatus::Optimal, "{method:?} {result:?}");
                assert_eq!(sign * result.objective, 5.25);
                assert!(result.primal_residual <= 1e-7);
                assert!(result.dual_residual <= 1e-7);
            }
        }
    }

    #[test]
    fn original_certificates_across_cli_methods_scaling_and_presolve() {
        let ray = "ROWS\n N OBJ\n E A\n E B\nCOLUMNS\n X OBJ -1 A -1e8\n X B -2e8\n Y A -2 B -2\n Z A 3 B 4\nRHS\n R A -1e8 B -2e8\nENDATA\n";
        let forcing = "ROWS\n N OBJ\n L A\nCOLUMNS\n X OBJ -1e11 A 1\n Y OBJ -1e11 A 1\nRHS\n R A 1e-10\nENDATA\n";
        // This tighter RHS also exercises forcing at the current FIX_TOL.
        let tiny_forcing = forcing.replace("-1e11", "-1e14").replace("1e-10", "1e-13");
        for (input, expected) in [
            (ray, LpStatus::Unbounded),
            (forcing, LpStatus::Optimal),
            (tiny_forcing.as_str(), LpStatus::Optimal),
        ] {
            let lp = LpModel::from_mps_reader(input.as_bytes()).unwrap();
            for (method, simplex) in [
                (Method::Auto, SimplexMethod::Auto),
                (Method::Ipm, SimplexMethod::Auto),
                (Method::Concurrent, SimplexMethod::Auto),
                (Method::Simplex, SimplexMethod::Dual),
                (Method::Simplex, SimplexMethod::Auto),
            ] {
                for enable_scaling in [false, true] {
                    let opts = DualSimplexOptions {
                        method: simplex,
                        enable_scaling,
                        ..Default::default()
                    };
                    for presolve in [false, true] {
                        let (res, _, _, _) = solve_model_with_method(&lp, &opts, presolve, method);
                        assert_eq!(
                            res.status, expected,
                            "{method:?}/{simplex:?} scale={enable_scaling} pre={presolve}: {res:?}"
                        );
                        if expected == LpStatus::Optimal {
                            assert!((res.objective + 10.0).abs() < 1e-9, "{res:?}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn rejection_reports_measured_errors_and_the_unsupported_side() {
        let lp = LpModel::from_mps_reader(
            b"ROWS\n N OBJ\n L R\nCOLUMNS\n X OBJ 2 R 1\nRHS\n B R 1\nENDATA\n".as_slice(),
        )
        .unwrap();
        let details = rejected_residuals(&lp, &[2.], &[1.], &[4.], 0., 1e-8);
        assert_eq!(
            details,
            "primal_err=1e0 dual_err=3e0 obj_err=4e0 unsupported_row=0 price=1e0"
        );
    }

    #[test]
    fn folded_ipm_and_simplex_lift_a_parallel_column_and_implied_free_pivot_without_retry() {
        // S = U - 2T, P = 4 - 2S - V. The three active upper sides give
        // S = V = W = 3/4 and objective 4 - S - V - W per component.
        let copies = 1251;
        let mut lp = LpModel {
            name: "folded ranged triangles".into(),
            num_row: 4 * copies,
            num_col: 5 * copies,
            obj_offset: 7.0,
            col_cost: [1., 0., -1., 1., -2.].repeat(copies),
            col_lb: [0., 0., 0., -10., -0.25].repeat(copies),
            col_ub: [1., 1., 1., 10., 0.].repeat(copies),
            col_is_int: vec![false; 5 * copies],
            row_lb: [0.5, 0., 0.25, 4.].repeat(copies),
            row_ub: [1.5, 1.5, 1.5, 4.].repeat(copies),
            a_start: vec![0],
            a_index: vec![],
            a_value: vec![],
        };
        for block in 0..copies {
            for column in [
                &[(0, 1.), (2, 1.), (3, 2.)][..],
                &[(0, 1.), (1, 1.), (3, 1.)],
                &[(1, 1.), (2, 1.)],
                &[(3, 1.)],
                &[(0, -2.), (2, -2.), (3, -4.)],
            ] {
                for &(r, a) in column {
                    lp.a_index.push(4 * block + r);
                    lp.a_value.push(a);
                }
                lp.a_start.push(lp.a_index.len());
            }
        }
        let pre = crate::presolve::presolve(&lp);
        assert_eq!(pre.status, PresolveStatus::Reduced);
        assert_eq!((pre.stats.red_rows, pre.stats.red_cols), (3, 3));
        assert_eq!((pre.stats.parallel_cols, pre.stats.aggregations), (1, 1));
        for enable_scaling in [true, false] {
            let opts = DualSimplexOptions {
                enable_scaling,
                primal_tol: 1e-8,
                dual_tol: 1e-8,
                ..Default::default()
            };
            for method in [Method::Ipm, Method::Simplex] {
                let ctl = Control::default();
                let attempt = if method == Method::Ipm {
                    let (res, report) = solve_ipm(&pre.reduced_model, &opts, &ctl, false);
                    assert!(
                        report.fallback_time.is_none(),
                        "{:?}",
                        report.fallback_reason
                    );
                    SolveAttempt::without_ipm((res, Some(report.basic_solution.unwrap().row_dual)))
                } else {
                    solve_once(&pre.reduced_model, &opts, method, &ctl, "reduced")
                };
                assert_eq!(attempt.result.status, LpStatus::Optimal);
                // A one-byte grant makes any original solve fail. Postsolve
                // can only return Optimal by verifying this reduced witness.
                let ((sol, _), _) = finish_postsolve_controlled(
                    &lp,
                    &pre,
                    attempt,
                    &opts,
                    method,
                    &Control {
                        max_bytes: 1,
                        ..ctl
                    },
                );
                assert_eq!(sol.status, LpStatus::Optimal);
                assert!((sol.objective - (7. + 1.75 * copies as f64)).abs() <= 1e-8);
                assert!(sol.primal_residual <= 1e-8 && sol.dual_residual <= 1e-8);
            }
        }
    }

    #[test]
    fn reduced_postsolve_rechecks_eliminated_forcing_row_objective() {
        // The independent triangle survives presolve. Its valid multipliers
        // alone cannot certify the ten units lost in the eliminated block.
        let mps = b"ROWS\n N OBJ\n L TINY\n L A\n L B\n L C\nCOLUMNS\n X OBJ -1e14 TINY 1\n Y OBJ -1e14 TINY 1\n U OBJ -1 A 1\n U C 1\n V OBJ -1 A 1\n V B 1\n W OBJ -1 B 1\n W C 1\nRHS\n R TINY 1e-13 A 1.5\n R B 1.5 C 1.5\nBOUNDS\n UP B U 1\n UP B V 1\n UP B W 1\nENDATA\n";
        let lp = LpModel::from_mps_reader(mps.as_slice()).unwrap();
        assert_eq!(
            crate::presolve::presolve(&lp).status,
            PresolveStatus::Reduced
        );
        for method in [
            Method::Auto,
            Method::Ipm,
            Method::Simplex,
            Method::Concurrent,
        ] {
            let (res, _, _, _) =
                solve_model_with_method(&lp, &DualSimplexOptions::default(), true, method);
            assert_eq!(res.status, LpStatus::Optimal, "{method:?}: {res:?}");
            assert!((res.objective + 12.25).abs() < 1e-8, "{method:?}: {res:?}");
        }
    }

    fn incompatible_scaled_bounds(extra_rows: bool) -> LpModel {
        let extra = if extra_rows { " L A\n L B\n L C\n" } else { "" };
        let columns = if extra_rows {
            " Y OBJ -1 A 1\n Y C 1\n Z OBJ -1 A 1\n Z B 1\n W OBJ -1 B 1\n W C 1\n"
        } else {
            ""
        };
        let rhs = if extra_rows {
            " R A 1.5 B 1.5\n R C 1.5\n"
        } else {
            ""
        };
        let bounds = if extra_rows {
            " UP B Y 1\n UP B Z 1\n UP B W 1\n"
        } else {
            ""
        };
        let input = format!(
            "ROWS\n N OBJ\n G BAD\n{extra}COLUMNS\n X OBJ 1 BAD 1e10\n{columns}RHS\n R BAD 10000000500\n{rhs}BOUNDS\n UP B X 1\n{bounds}ENDATA\n"
        );
        LpModel::from_mps_reader(input.as_bytes()).unwrap()
    }

    #[test]
    fn both_empty_and_reduced_postsolve_paths_reject_large_original_residuals() {
        for extra_rows in [false, true] {
            let model = incompatible_scaled_bounds(extra_rows);
            let pre = crate::presolve::presolve(&model);
            assert_eq!(
                pre.status,
                if extra_rows {
                    PresolveStatus::Reduced
                } else {
                    PresolveStatus::EmptyOptimal
                }
            );
            for method in [
                Method::Auto,
                Method::Simplex,
                Method::Ipm,
                Method::Concurrent,
            ] {
                let (res, _, _, _) =
                    solve_model_with_method(&model, &DualSimplexOptions::default(), true, method);
                assert_ne!(res.status, LpStatus::Optimal, "{method:?}: {res:?}");
            }
        }
    }

    #[test]
    fn invalid_postsolve_objective_or_missing_witness_triggers_original_solve() {
        let (model, _) = LpModel::from_mps_reader_with_sense(MAX_BOX.as_bytes()).unwrap();
        let pre = crate::presolve::presolve(&model);
        for (obj, dual) in [(f64::NAN, Some(vec![])), (-10.0, None), (0.0, Some(vec![]))] {
            let mut res = terminal_result(LpStatus::Optimal);
            res.objective = obj;
            let ((result, _), _) = finish_postsolve_controlled(
                &model,
                &pre,
                SolveAttempt::without_ipm((res, dual)),
                &DualSimplexOptions::default(),
                Method::Simplex,
                &Control::default(),
            );
            assert_eq!(result.status, LpStatus::Optimal);
            assert_eq!(result.objective, -10.0);
            assert_eq!(result.col_value, [7.0]);
        }
    }

    #[test]
    fn concurrent_joins_cancelled_loser_and_shares_the_deadline() {
        let ready = std::sync::Barrier::new(2);
        let loser_stopped = AtomicBool::new(false);
        let deadline = Some(Instant::now() + Duration::from_secs(5));
        for winner in [Method::Ipm, Method::Simplex] {
            loser_stopped.store(false, Ordering::Relaxed);
            let (res, _) = dispatch(Method::Concurrent, deadline, |worker, ctl| {
                assert_eq!(ctl.deadline, deadline);
                assert_eq!(ctl.threads, 1);
                assert!(ctl.cancel.is_some());
                ready.wait();
                if worker == winner {
                    (terminal_result(LpStatus::Optimal), 0.0)
                } else {
                    while !ctl.is_stopped() {
                        thread::yield_now();
                    }
                    loser_stopped.store(true, Ordering::Release);
                    (terminal_result(LpStatus::TimeLimit), 0.0)
                }
            });
            assert_eq!(res.status, LpStatus::Optimal);
            assert!(
                loser_stopped.load(Ordering::Acquire),
                "loser must be joined before returning"
            );
        }
    }

    #[test]
    fn concurrent_waits_past_a_worker_failure_and_handles_two_failures() {
        let (res, _) = dispatch(Method::Concurrent, None, |worker, _| {
            (
                terminal_result(if worker == Method::Ipm {
                    LpStatus::NumericalError
                } else {
                    LpStatus::Optimal
                }),
                0.0,
            )
        });
        assert_eq!(res.status, LpStatus::Optimal);
        let (res, _) = dispatch(Method::Concurrent, None, |_, _| {
            (terminal_result(LpStatus::NumericalError), 0.0)
        });
        assert_eq!(res.status, LpStatus::NumericalError);
    }

    #[test]
    fn new_methods_respect_immediate_deadline_with_and_without_presolve() {
        let (model, _) = LpModel::from_mps_reader_with_sense(MAX_BOX.as_bytes()).unwrap();
        for method in [Method::Auto, Method::Ipm, Method::Concurrent] {
            for enable_presolve in [false, true] {
                let opts = DualSimplexOptions {
                    deadline: Some(Instant::now()),
                    ..Default::default()
                };
                let (res, _, _, _) =
                    solve_model_with_method(&model, &opts, enable_presolve, method);
                assert_eq!(res.status, LpStatus::TimeLimit);
            }
        }
    }

    #[test]
    fn presolve_budget_is_fifteen_percent_without_a_floor() {
        let now = Instant::now();
        for (remaining, expected) in [
            (0.0, 0.0),
            (0.01, 0.0015),
            (1.0, 0.15),
            (3.0, 0.45),
            (100.0, 15.0),
            (1000.0, 20.0),
        ] {
            let dl = now + Duration::from_secs_f64(remaining);
            assert_eq!(
                presolve_deadline(Some(dl), now),
                now + Duration::from_secs_f64(expected)
            );
            assert!(presolve_deadline(Some(dl), now) <= dl);
        }
        assert_eq!(
            presolve_deadline(Some(now - Duration::from_secs(1)), now),
            now
        );
        assert_eq!(presolve_deadline(None, now), now + Duration::from_secs(20));
    }

    #[test]
    fn parses_fractional_and_immediate_deadlines() {
        let now = Instant::now();
        assert_eq!(parse_deadline(Some("0"), now), Ok(now));
        assert_eq!(
            parse_deadline(Some("0.125"), now),
            Ok(now + Duration::from_millis(125))
        );
        for value in [
            None,
            Some("-1"),
            Some("NaN"),
            Some("inf"),
            Some("1e100"),
            Some("abc"),
        ] {
            assert!(parse_deadline(value, now).is_err(), "{value:?}");
        }
    }

    #[test]
    fn parses_valid_thread_counts_and_rejects_zero_or_invalid() {
        assert_eq!(parse_threads(Some("1")), Ok(1));
        assert_eq!(parse_threads(Some("4")), Ok(4));
        assert_eq!(parse_threads(Some("12")), Ok(12));
        for invalid in [None, Some("0"), Some("-4"), Some("abc"), Some("4.5")] {
            assert!(parse_threads(invalid).is_err(), "{invalid:?}");
        }
    }

    #[test]
    fn auto_parallel_4t_solves_ipm_and_simplex_friendly_lps_and_cancels_loser() {
        // 1. IPM-friendly coupled LP (rows >= 1500, degree 4 > sparse_degree 2).
        let ipm_lp = coupled_lp(1_600, 3_200, 12_800, &[0, 1, 31, 97]);
        let opts = DualSimplexOptions::default();
        let (seq_res, _, _, _) =
            solve_model_with_method_and_threads(&ipm_lp, &opts, false, Method::Auto, 1);
        assert_eq!(seq_res.status, LpStatus::Optimal);
        let (par_res, _, _, _) =
            solve_model_with_method_and_threads(&ipm_lp, &opts, false, Method::Auto, 4);
        assert_eq!(par_res.status, LpStatus::Optimal);
        assert!(
            (par_res.objective - seq_res.objective).abs() <= 1e-6 * (1.0 + seq_res.objective.abs()),
            "seq={} par={}",
            seq_res.objective,
            par_res.objective
        );
        assert!(par_res.primal_residual <= 1e-6);
        assert!(par_res.dual_residual <= 1e-6);

        // 2. Simplex-friendly large LP (rows = 20_000, nnz = 20_000 -> triggers
        //    Auto-Parallel(4T) where Dual Simplex finishes fast and cancels IPM).
        let n = 20_000;
        let simplex_lp = LpModel {
            name: "large-diagonal".into(),
            num_row: n,
            num_col: n,
            obj_offset: 0.0,
            col_cost: vec![1.0; n],
            col_lb: vec![0.0; n],
            col_ub: vec![crate::dual_row::INF; n],
            col_is_int: vec![false; n],
            row_lb: vec![1.0; n],
            row_ub: vec![crate::dual_row::INF; n],
            a_start: (0..=n).collect(),
            a_index: (0..n).collect(),
            a_value: vec![1.0; n],
        };
        let (par_simplex, _, _, _) =
            solve_model_with_method_and_threads(&simplex_lp, &opts, false, Method::Auto, 4);
        assert_eq!(par_simplex.status, LpStatus::Optimal);
        assert!(
            (par_simplex.objective - n as f64).abs() <= 1e-6,
            "obj={}",
            par_simplex.objective
        );
        assert!(par_simplex.primal_residual <= 1e-6);
        assert!(par_simplex.dual_residual <= 1e-6);
    }

    #[test]
    fn parallel_portfolio_plan_optimizes_16t_and_20t_splits_and_adapts_across_rounds() {
        let grant = Control::default().max_bytes;
        let medium = plan_for_shape(20_000, 30_000, 180_000, grant);
        let giant = plan_for_shape(400_000, 400_000, 1_600_000, grant);
        let fresh = AdaptivePortfolio::<{ LpArm::COUNT }>::default();

        // Single-shot 4T / 8T splits.
        let p4 = plan_parallel_portfolio(&fresh, 4, grant, 20_000, &medium, false);
        assert_eq!(
            (p4.use_dual, p4.use_primal, p4.use_dual_alt, p4.ipm_threads),
            (true, false, false, 3)
        );
        let p8 = plan_parallel_portfolio(&fresh, 8, grant, 20_000, &medium, false);
        assert_eq!(
            (p8.use_dual, p8.use_primal, p8.use_dual_alt, p8.ipm_threads),
            (true, true, false, 6)
        );

        // 16T well-scaled single-shot gives IPM 14T (no wasted DualAlt).
        let p16 = plan_parallel_portfolio(&fresh, 16, grant, 20_000, &medium, false);
        assert_eq!(
            (
                p16.use_dual,
                p16.use_primal,
                p16.use_dual_alt,
                p16.ipm_threads
            ),
            (true, true, false, 14)
        );

        // 16T badly scaled single-shot enables DualAlt (13T for IPM).
        let p16_bad = plan_parallel_portfolio(&fresh, 16, grant, 20_000, &medium, true);
        assert_eq!(
            (
                p16_bad.use_dual,
                p16_bad.use_primal,
                p16_bad.use_dual_alt,
                p16_bad.ipm_threads
            ),
            (true, true, true, 13)
        );

        // 20T normal single-shot enables DualAlt (17T for IPM); giant >250k rows gives IPM 18T.
        let p20 = plan_parallel_portfolio(&fresh, 20, grant, 20_000, &medium, false);
        assert_eq!(
            (
                p20.use_dual,
                p20.use_primal,
                p20.use_dual_alt,
                p20.ipm_threads
            ),
            (true, true, true, 17)
        );
        let p20_giant = plan_parallel_portfolio(&fresh, 20, grant, 400_000, &giant, false);
        assert_eq!(
            (
                p20_giant.use_dual,
                p20_giant.use_primal,
                p20_giant.use_dual_alt,
                p20_giant.ipm_threads
            ),
            (true, true, false, 18)
        );

        // Repeated IPM wins at 20T cause AdaptivePortfolio to shift slots away from losing Simplex arms.
        let mut ipm_stream = AdaptivePortfolio::<{ LpArm::COUNT }>::default();
        let all_arms = [
            LpArm::DualSimplex as usize,
            LpArm::PrimalSimplex as usize,
            LpArm::ParallelIpm as usize,
            LpArm::DualSimplexAlt as usize,
        ];
        for r in 1..=4 {
            ipm_stream.record_round(r, &all_arms, &[], Some((LpArm::ParallelIpm as usize, 1.0)));
        }
        let p20_adapted = plan_parallel_portfolio(&ipm_stream, 20, grant, 20_000, &medium, false);
        assert!(
            p20_adapted.ipm_threads >= 18,
            "repeated IPM wins should expand IPM threads at 20T: {p20_adapted:?}"
        );

        // Repeated Dual Simplex wins at 16T activate DualAlt for diversification.
        let mut simplex_stream = AdaptivePortfolio::<{ LpArm::COUNT }>::default();
        for r in 1..=3 {
            simplex_stream.record_round(
                r,
                &[
                    LpArm::DualSimplex as usize,
                    LpArm::PrimalSimplex as usize,
                    LpArm::ParallelIpm as usize,
                ],
                &[],
                Some((LpArm::DualSimplex as usize, 1.0)),
            );
        }
        let p16_simplex =
            plan_parallel_portfolio(&simplex_stream, 16, grant, 20_000, &medium, false);
        assert!(
            p16_simplex.use_dual_alt && p16_simplex.ipm_threads == 13,
            "Simplex-favored stream at 16T should enable DualAlt: {p16_simplex:?}"
        );
    }

    #[test]
    fn cancelled_dualize_probe_exits_immediately() {
        let lp = coupled_lp(4_000, 1_000, 4_000, &[0, 1, 31, 97]);
        assert!(dualize_eligible(&lp));
        let cancel = AtomicBool::new(true);
        let ctl = Control {
            cancel: Some(&cancel),
            ..Default::default()
        };
        let ipm_opts = IpmOptions::default();
        assert!(
            probe_dualize_candidate(&lp, None, &ipm_opts, &ctl, true, (5, 15), "Test").is_none()
        );
        let (res, report) = solve_parallel_ipm_maybe_dualize(&lp, &ipm_opts, &ctl, true);
        assert_eq!(res.status, LpStatus::TimeLimit);
        assert_eq!(report.barrier_iterations, 0);
    }

    #[test]
    fn badly_scaled_lp_detector_flags_large_dynamic_range() {
        let mut lp = coupled_lp(100, 100, 300, &[0, 1, 7]);
        assert!(!is_badly_scaled_lp(&lp));
        lp.a_value[0] = 1.0e8;
        assert!(is_badly_scaled_lp(&lp));
        lp.a_value[0] = 1.0;
        lp.col_cost[0] = 1.0e-8;
        assert!(is_badly_scaled_lp(&lp));
    }

    #[test]
    fn version_metadata_and_cmip_library_apis_work_end_to_end() {
        assert!(crate::VERSION_LINE.starts_with("zlp "));
        assert!(!crate::GIT_SHA.is_empty());
        let (lp, _) = LpModel::from_mps_reader_with_sense(MAX_BOX.as_bytes()).unwrap();

        let opts = SolveOptions {
            method: Method::Auto,
            enable_presolve: true,
            threads: 2,
            max_bytes: Some(512 << 20),
            ..Default::default()
        };
        let out = solve_model(&lp, &opts);
        assert_eq!(out.result.status, LpStatus::Optimal);
        assert!((out.result.objective - (-10.0)).abs() < 1e-8);
        assert!(out.row_dual.is_some());
        let cert = out.certified_dual_bound.expect("certified dual bound");
        assert!(cert <= out.result.objective + 1e-8 && cert >= out.result.objective - 1e-6);

        // Weak-duality lower bound clamps unsupported signs safely.
        assert!(certified_weak_dual_bound(&lp, &[]).is_finite());

        // Barrier-only API without crossover returns primal, dual, and certified bound.
        let b_out = solve_barrier_only(&lp, &BarrierOnlyOptions::default()).expect("barrier solve");
        assert_eq!(b_out.status, BarrierStatus::OptimalInterior);
        assert!((b_out.primal_obj - (-10.0)).abs() < 1e-6);
        assert!(b_out.certified_dual_bound <= b_out.primal_obj + 1e-6);

        // Pre-set cancellation flag aborts immediately.
        let cancel = Arc::new(AtomicBool::new(true));
        assert!(
            solve_barrier_only(
                &lp,
                &BarrierOnlyOptions {
                    cancel: Some(Arc::clone(&cancel)),
                    ..Default::default()
                }
            )
            .is_none()
        );
    }
}
