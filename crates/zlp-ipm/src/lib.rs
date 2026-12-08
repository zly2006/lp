//! Interior-point LP driver with original-unit verification and simplex recovery.

pub use zlp_simplex::ipm_api as api;
pub mod barrier;
pub mod crossover;
pub use zlp_simplex::ipm_form as form;
pub mod kkt;

use zlp_simplex::mps::LpModel;
use zlp_simplex::primal::solve_primal_with_dual;
use zlp_simplex::simplex::{
    self, DualSimplexOptions, LpStatus, SimplexMethod, SolveResult, StallBailoutOptions,
};
use api::{BarrierStatus, BasicSolution, KktError, Tolerances};
pub use api::{Control, IpmOptions};
use std::time::{Duration, Instant};

/// The IPM entry point preserves the existing LP result contract.
pub type LpSolution = SolveResult;

/// Diagnostics distinguish a verified crossover from a cold simplex recovery.
/// `MemoryLimit` has no legacy `LpStatus` equivalent: it maps to NumericalError
/// and is retained here rather than being misreported as a mathematical status.
#[derive(Default, Debug, serde::Serialize, serde::Deserialize)]
pub struct IpmReport {
    /// Wall times of attempted phases, including unsuccessful attempts.
    pub barrier_time: Duration,
    pub crossover_time: Duration,
    pub fallback_time: Option<Duration>,
    pub fallback_row_dual: Option<Vec<f64>>,
    pub barrier_status: Option<BarrierStatus>,
    pub barrier_iterations: usize,
    pub crossover_attempted: bool,
    pub basic_solution: Option<BasicSolution>,
    pub fallback_reason: Option<String>,
    pub memory_limit: bool,
    pub complementarity: Option<f64>,
}

impl IpmReport {
    fn analysis_failure(&mut self, phase: &str, error: KktError, ctl: &Control<'_>) {
        self.memory_limit = matches!(error, KktError::MemoryBudget { .. });
        self.fallback_reason = Some(if error == KktError::Interrupted && !ctl.is_stopped() {
            "ipm-analysis-deadline".into()
        } else {
            format!("{phase}: {error:?}")
        });
    }
}

fn stopped_result(status: LpStatus, iterations: usize) -> LpSolution {
    LpSolution {
        status,
        objective: f64::NAN,
        iterations,
        primal_residual: f64::INFINITY,
        dual_residual: f64::INFINITY,
        col_value: Vec::new(),
        profile: Default::default(),
    }
}

fn valid_tolerances(tol: &Tolerances) -> bool {
    [tol.primal_tol, tol.dual_tol, tol.gap_tol]
        .iter()
        .all(|t| t.is_finite() && *t > 0.0)
}

/// Solve a minimization LP, returning Optimal only after original-unit checks.
/// Even when `run_crossover` is false, an interior point alone is not certified;
/// the driver uses simplex recovery to satisfy this basic-solution contract.
pub fn solve_ipm_lp(lp: &LpModel, opts: &IpmOptions, ctl: &Control<'_>) -> LpSolution {
    solve_ipm_lp_with_report(lp, opts, ctl).0
}

pub fn solve_ipm_lp_with_report(
    lp: &LpModel,
    opts: &IpmOptions,
    ctl: &Control<'_>,
) -> (LpSolution, IpmReport) {
    solve_ipm_lp_with_scaling(lp, opts, ctl, true)
}

/// As above, with explicit control over both barrier and recovery equilibration.
pub fn solve_ipm_lp_with_scaling(
    lp: &LpModel,
    opts: &IpmOptions,
    ctl: &Control<'_>,
    enable_scaling: bool,
) -> (LpSolution, IpmReport) {
    solve_ipm_driver(lp, opts, ctl, enable_scaling, None, None, None)
}

/// Share the CLI iteration allowance between the barrier and cold simplex recovery.
pub fn solve_ipm_with_simplex_budget(
    lp: &LpModel,
    opts: &IpmOptions,
    ctl: &Control<'_>,
    enable_scaling: bool,
    max_iter: usize,
) -> (LpSolution, IpmReport) {
    solve_ipm_driver(lp, opts, ctl, enable_scaling, None, Some(max_iter), None)
}

/// Solve an LP with IPM+Crossover reusing a `PreparedForm` and `ProbedKkt`
/// already constructed during Step-0 routing, avoiding duplicate preparation,
/// AMD ordering, and symbolic factorization.
pub fn solve_ipm_with_probed(
    lp: &LpModel,
    prepared: form::PreparedForm,
    probed: kkt::ProbedKkt,
    opts: &IpmOptions,
    ctl: &Control<'_>,
    enable_scaling: bool,
    max_iter: usize,
) -> (LpSolution, IpmReport) {
    solve_ipm_driver(
        lp,
        opts,
        ctl,
        enable_scaling,
        None,
        Some(max_iter),
        Some((prepared, probed)),
    )
}

// Typical number of numeric factorizations for the auto router's forecast.
const EXPECTED_IPM_ITERATIONS: f64 = 40.0;

/// The router compares unordered CSC estimates in sparse-entry visits before
/// requesting a single barrier+crossover attempt. It owns simplex recovery.
pub struct AutoIpmAdmission {
    pub factor_work_per_iteration: f64,
    pub simplex_work: f64,
    pub analysis_deadline: Option<Instant>,
}

impl AutoIpmAdmission {
    pub fn favors_ipm(&self) -> bool {
        EXPECTED_IPM_ITERATIONS * self.factor_work_per_iteration < self.simplex_work
    }
}

fn symbolic_factor_work_fits(
    cost: &kkt::KktProbeSummary,
    threads: usize,
    remaining: Option<Duration>,
) -> bool {
    let factor_seconds = EXPECTED_IPM_ITERATIONS * cost.estimated_factor_seconds_for_threads(threads);
    // Leave half the remaining solve time for crossover or simplex recovery.
    // Without a deadline, allow up to a minute of predicted factorization.
    let budget_seconds = remaining.map_or(60.0, |time| time.as_secs_f64() * 0.5);
    factor_seconds <= budget_seconds
}

/// Try one admitted IPM solve. Return to the router after refusal or failed
/// crossover, with all prepared matrices and factors released.
pub fn try_auto_ipm(
    lp: &LpModel,
    opts: &IpmOptions,
    ctl: &Control<'_>,
    enable_scaling: bool,
    admission: AutoIpmAdmission,
) -> (LpSolution, IpmReport) {
    solve_ipm_driver(lp, opts, ctl, enable_scaling, Some(admission), None, None)
}

fn solve_ipm_driver(
    lp: &LpModel,
    opts: &IpmOptions,
    ctl: &Control<'_>,
    enable_scaling: bool,
    auto: Option<AutoIpmAdmission>,
    simplex_budget: Option<usize>,
    precomputed: Option<(form::PreparedForm, kkt::ProbedKkt)>,
) -> (LpSolution, IpmReport) {
    let start = Instant::now();
    let mut report = IpmReport::default();
    let finish = |mut res: LpSolution, report| {
        res.profile.total_secs = start.elapsed().as_secs_f64();
        (res, report)
    };
    if ctl.is_stopped() {
        return finish(stopped_result(LpStatus::TimeLimit, 0), report);
    }
    if !valid_tolerances(&opts.tol) {
        return finish(stopped_result(LpStatus::NumericalError, 0), report);
    }
    if auto
        .as_ref()
        .is_some_and(|admission| !admission.favors_ipm())
    {
        report.fallback_reason = Some("ipm-factor-work".into());
        return finish(stopped_result(LpStatus::NumericalError, 0), report);
    }
    let analysis_ctl = Control {
        deadline: auto
            .as_ref()
            .and_then(|a| a.analysis_deadline)
            .into_iter()
            .chain(ctl.deadline)
            .min(),
        ..*ctl
    };
    // Preparation owns the reversible canonicalization and equilibration maps.
    let barrier_start = Instant::now();
    let (prepared, pre_probed) = match precomputed {
        Some((prepared, probed)) => (prepared, Some(probed)),
        None => match form::PreparedForm::prepare(lp, enable_scaling, &analysis_ctl) {
            Ok(prepared) => (prepared, None),
            Err(error) => {
                report.barrier_time = barrier_start.elapsed();
                report.analysis_failure("preparation", error, ctl);
                let status = if ctl.is_stopped() {
                    LpStatus::TimeLimit
                } else {
                    LpStatus::NumericalError
                };
                return finish(stopped_result(status, 0), report);
            }
        },
    };
    if auto.is_some() && pre_probed.is_none() {
        // Probe the actual ordered pattern before allocating any numeric factors.
        match kkt::probe_kkt_cost(prepared.form(), &opts.kkt, &analysis_ctl) {
            Ok(cost) => {
                let remaining = ctl
                    .deadline
                    .map(|end| end.saturating_duration_since(Instant::now()));
                if !symbolic_factor_work_fits(&cost, ctl.threads, remaining) {
                    report.fallback_reason = Some("ipm-symbolic-factor-work".into());
                }
            }
            Err(error) => report.analysis_failure("KKT analysis", error, ctl),
        }
        if report.fallback_reason.is_some() {
            report.barrier_time = barrier_start.elapsed();
            let status = if ctl.is_stopped() {
                LpStatus::TimeLimit
            } else {
                LpStatus::NumericalError
            };
            return finish(stopped_result(status, 0), report);
        }
    }
    let used_normal_equations = match &pre_probed {
        Some(probed) => !probed.summary.selected_augmented,
        None => opts.kkt.formulation != api::KktFormulation::Augmented,
    };
    let mut exit = match match pre_probed {
        Some(probed) => kkt::materialize_kkt(prepared.form(), &opts.kkt, &analysis_ctl, probed),
        None => kkt::analyze_kkt(prepared.form(), &opts.kkt, &analysis_ctl),
    } {
        Ok(_) if analysis_ctl.is_stopped() => {
            report.fallback_reason = Some("ipm-analysis-deadline".into());
            None
        }
        Ok(mut kkt) => Some(barrier::run_barrier(prepared.form(), &mut *kkt, opts, ctl)),
        Err(error) => {
            report.analysis_failure("KKT analysis", error, ctl);
            None
        }
    }; // Drop Newton factors before allocating the crossover matrix and LU.
    // If NormalEquations aborted early with NumericalError at an unconverged
    // iterate (kappa(A D A^T) = kappa(A)^2 ill-conditioning), retry once with
    // Augmented KKT (which avoids squaring kappa) before handing an unconverged
    // iterate to crossover.
    if used_normal_equations
        && !ctl.is_stopped()
        && let Some(ref first_exit) = exit
        && first_exit.status == BarrierStatus::NumericalError
        && (first_exit.primal_residual > 1e-4
            || first_exit.dual_residual > 1e-4
            || first_exit.rel_gap > 1e-3)
    {
        let mut aug_kkt_opts = opts.kkt.clone();
        aug_kkt_opts.formulation = api::KktFormulation::Augmented;
        if let Ok(aug_probed) = kkt::probe_kkt_plan(prepared.form(), &aug_kkt_opts, &analysis_ctl) {
            let remaining = ctl
                .deadline
                .map(|end| end.saturating_duration_since(Instant::now()));
            if !analysis_ctl.is_stopped()
                && symbolic_factor_work_fits(&aug_probed.summary, ctl.threads, remaining)
                && let Ok(mut aug_kkt) =
                    kkt::materialize_kkt(prepared.form(), &aug_kkt_opts, &analysis_ctl, aug_probed)
            {
                let aug_exit = barrier::run_barrier(prepared.form(), &mut *aug_kkt, opts, ctl);
                if aug_exit.status == BarrierStatus::OptimalInterior
                    || aug_exit.iterations > first_exit.iterations
                {
                    exit = Some(aug_exit);
                }
            }
        }
    }
    report.barrier_time = barrier_start.elapsed();
    if let Some(exit) = exit {
        report.barrier_status = Some(exit.status);
        report.barrier_iterations = exit.iterations;
        if !ctl.is_stopped()
            && opts.run_crossover
            && matches!(
                exit.status,
                BarrierStatus::OptimalInterior
                    | BarrierStatus::Stalled
                    | BarrierStatus::MaxIterations
                    | BarrierStatus::NumericalError
            )
            && exit
                .iterate
                .x
                .iter()
                .chain(&exit.iterate.y)
                .all(|v| v.is_finite())
        {
            // A finite best iterate after a Newton failure is still a warm-start
            // hint. Crossover and the independent verifier carry the entire proof.
            report.crossover_attempted = true;
            let crossover_start = Instant::now();
            let seed = prepared.crossover_seed(&exit);
            let barrier_iterations = exit.iterations;
            drop(exit);
            drop(prepared);
            let crossed = verified_crossover(lp, &seed, &opts.tol, ctl, enable_scaling);
            report.crossover_time = crossover_start.elapsed();
            match crossed {
                Ok((basic, (primal, dual, complementarity))) if !ctl.is_stopped() => {
                    report.complementarity = Some(complementarity);
                    let res = LpSolution {
                        status: LpStatus::Optimal,
                        objective: basic.objective,
                        iterations: barrier_iterations,
                        primal_residual: primal,
                        dual_residual: dual,
                        col_value: basic.col_value.clone(),
                        profile: Default::default(),
                    };
                    report.basic_solution = Some(basic);
                    return finish(res, report);
                }
                Ok(_) => {}
                Err(error) => {
                    report.fallback_reason = Some(format!("crossover/verification: {error}"))
                }
            }
        } else {
            report.fallback_reason = Some(format!(
                "barrier {:?}; crossover enabled={}",
                exit.status, opts.run_crossover
            ));
            drop(prepared);
        }
    } else {
        drop(prepared);
    }
    if ctl.is_stopped() {
        return finish(
            stopped_result(LpStatus::TimeLimit, report.barrier_iterations),
            report,
        );
    }
    if auto.is_some() || report.memory_limit {
        return finish(
            stopped_result(LpStatus::NumericalError, report.barrier_iterations),
            report,
        );
    }
    // Barrier infeasibility/recession indications are hints, never public certificates.
    let mut simplex_opts = DualSimplexOptions {
        method: SimplexMethod::Auto,
        primal_tol: opts.tol.primal_tol,
        dual_tol: opts.tol.dual_tol.min(opts.tol.gap_tol),
        deadline: ctl.deadline,
        enable_scaling,
        ..Default::default()
    };
    if let Some(limit) = simplex_budget {
        simplex_opts.max_iter = limit.saturating_sub(report.barrier_iterations);
        if simplex_opts.max_iter == 0 {
            return finish(
                stopped_result(LpStatus::MaxIterations, report.barrier_iterations),
                report,
            );
        }
    }
    let fallback_start = Instant::now();
    let (mut res, dual) = solve_simplex_with_dual(lp, &simplex_opts, ctl);
    report.fallback_time = Some(fallback_start.elapsed());
    report.fallback_row_dual = dual;
    res.iterations = res.iterations.saturating_add(report.barrier_iterations);
    finish(res, report)
}

fn verify_ipm_basic(
    lp: &LpModel,
    basic: &BasicSolution,
    tol: &Tolerances,
) -> Result<(f64, f64, f64), String> {
    form::verify_basic(lp, basic, tol).map(|(p, d, _, comp)| (p, d, comp))
}

fn verified_crossover(
    lp: &LpModel,
    seed: &api::CrossoverSeed,
    tol: &Tolerances,
    ctl: &Control<'_>,
    enable_scaling: bool,
) -> Result<(BasicSolution, (f64, f64, f64)), String> {
    let mut basic = crossover::run_crossover_with_scaling(lp, seed, tol, ctl, enable_scaling)?;
    basic.objective = form::original_objective(lp, &basic.col_value);
    basic.row_activity = form::original_activities(lp, &basic.col_value);
    let quality = verify_ipm_basic(lp, &basic, tol).or_else(|error| {
        if !form::repair_dual_support(lp, &mut basic.row_dual, ctl) {
            return Err(error);
        }
        // Export the repaired multipliers in both row and column coordinates.
        basic.col_dual = reduced_costs(lp, &basic.row_dual);
        verify_ipm_basic(lp, &basic, tol)
    })?;
    Ok((basic, quality))
}

fn reduced_costs(lp: &LpModel, row_dual: &[f64]) -> Vec<f64> {
    let mut z = lp.col_cost.clone();
    for (j, cost) in z.iter_mut().enumerate() {
        for k in lp.a_start[j]..lp.a_start[j + 1] {
            *cost -= lp.a_value[k] * row_dual[lp.a_index[k]];
        }
    }
    z
}

/// Verify native prices before exporting them. Keep the existing recovery
/// path when the solver has no prices or its certificate fails verification.
fn checked_simplex(
    lp: &LpModel,
    mut res: SolveResult,
    opts: &DualSimplexOptions,
    ctl: &Control<'_>,
    row_dual: &mut Option<Vec<f64>>,
) -> SolveResult {
    let native_dual = row_dual.take();
    if res.status == LpStatus::Optimal {
        let tol = Tolerances {
            primal_tol: opts.primal_tol,
            dual_tol: opts.dual_tol,
            gap_tol: opts.dual_tol,
        };
        let objective = form::original_objective(lp, &res.col_value);
        if let Some(y) = native_dual
            && y.len() == lp.num_row
            && let Ok((obj, p, d)) = form::verify_primal_dual(
                lp,
                &res.col_value,
                &y,
                &reduced_costs(lp, &y),
                objective,
                &tol,
            )
        {
            res.objective = obj;
            res.primal_residual = p;
            res.dual_residual = d;
            *row_dual = Some(y);
            return res;
        }
        let zero_dual = vec![0.0; lp.num_row];
        if let Ok((obj, p, d)) = form::verify_primal_dual(
            lp,
            &res.col_value,
            &zero_dual,
            &lp.col_cost,
            objective,
            &tol,
        ) {
            res.objective = obj;
            res.primal_residual = p;
            res.dual_residual = d;
            *row_dual = Some(zero_dual);
            return res;
        }
        let mut primal = res.col_value.clone();
        primal.extend(
            form::original_activities(lp, &res.col_value)
                .into_iter()
                .map(|v| -v),
        );
        let seed = api::CrossoverSeed {
            col_weight: vec![1.0; primal.len()],
            reduced_cost: vec![0.0; primal.len()],
            row_dual: zero_dual,
            primal,
        };
        if let Ok((basic, (p, d, _))) =
            verified_crossover(lp, &seed, &tol, ctl, opts.enable_scaling)
        {
            res.primal_residual = p;
            res.dual_residual = d;
            res.objective = basic.objective;
            res.col_value = basic.col_value;
            *row_dual = Some(basic.row_dual);
            return res;
        }
        res.status = LpStatus::NumericalError;
    }
    if matches!(res.status, LpStatus::NumericalError | LpStatus::Unbounded) {
        res = check_recession(lp, res, opts, ctl);
    }
    if ctl.is_stopped() {
        res.status = LpStatus::TimeLimit;
    }
    res
}

/// A direction certifies unboundedness only in conjunction with a feasible point.
fn check_recession(
    lp: &LpModel,
    mut res: SolveResult,
    opts: &DualSimplexOptions,
    ctl: &Control<'_>,
) -> SolveResult {
    let claimed_unbounded = res.status == LpStatus::Unbounded;
    res.status = LpStatus::NumericalError;
    if claimed_unbounded {
        res.objective = f64::NAN;
    }
    if ctl.is_stopped() {
        res.status = LpStatus::TimeLimit;
        return res;
    }
    if res.iterations >= opts.max_iter || lp.col_cost.iter().all(|&c| c == 0.0) {
        return res;
    }
    if !form::feasible_ray_origin(lp, &res.col_value) {
        if !claimed_unbounded {
            return res;
        }
        // Some simplex exits return a partial vertex. Recover an origin
        // independently on the original constraints with a zero objective.
        let mut feasibility = lp.clone();
        feasibility.col_cost.fill(0.0);
        feasibility.obj_offset = 0.0;
        let origin_opts = DualSimplexOptions {
            max_iter: opts.max_iter - res.iterations,
            ..*opts
        };
        let origin = solve_simplex_controlled(&feasibility, &origin_opts, ctl);
        res.iterations = res.iterations.saturating_add(origin.iterations);
        if !form::feasible_ray_origin(lp, &origin.col_value) {
            if matches!(origin.status, LpStatus::TimeLimit | LpStatus::MaxIterations) {
                res.status = origin.status;
            }
            return res;
        }
        res.col_value = origin.col_value;
    }
    let ray_lp = recession_feasibility(lp);
    let ray_opts = DualSimplexOptions {
        max_iter: opts.max_iter.saturating_sub(res.iterations),
        ..*opts
    };
    // The auxiliary objective is identically zero, so it cannot start a
    // second recession search. Preserve the portfolio cancellation slices.
    let ray = solve_simplex_controlled(&ray_lp, &ray_opts, ctl);
    res.iterations = res.iterations.saturating_add(ray.iterations);
    if ctl.is_stopped() {
        res.status = LpStatus::TimeLimit;
    } else if ray.col_value.len() == lp.num_col
        && zlp_simplex::incremental::certifies_primal_ray(lp, &ray.col_value)
    {
        res.status = LpStatus::Unbounded;
        res.objective = f64::NEG_INFINITY;
    } else if ray.status == LpStatus::TimeLimit || ray.status == LpStatus::MaxIterations {
        res.status = ray.status;
    }
    res
}

/// Find a direction in the recession cone with c'd = -1. A candidate must
/// subsequently pass the outward-rounded ray check on the original matrix.
fn recession_feasibility(lp: &LpModel) -> LpModel {
    use zlp_simplex::dual_row::INF;
    let mut ray = lp.clone();
    ray.obj_offset = 0.0;
    ray.col_cost.fill(0.0);
    for v in ray.col_lb.iter_mut().chain(&mut ray.row_lb) {
        if *v > -0.5 * INF {
            *v = 0.0;
        }
    }
    for v in ray.col_ub.iter_mut().chain(&mut ray.row_ub) {
        if *v < 0.5 * INF {
            *v = 0.0;
        }
    }
    ray.row_lb.push(-1.0);
    ray.row_ub.push(-1.0);
    ray.num_row += 1;
    ray.a_index.clear();
    ray.a_value.clear();
    for j in 0..lp.num_col {
        let entries = lp.a_start[j]..lp.a_start[j + 1];
        ray.a_index.extend_from_slice(&lp.a_index[entries.clone()]);
        ray.a_value.extend_from_slice(&lp.a_value[entries]);
        if lp.col_cost[j] != 0.0 {
            ray.a_index.push(lp.num_row);
            ray.a_value.push(lp.col_cost[j]);
        }
        ray.a_start[j + 1] = ray.a_index.len();
    }
    ray
}

/// Cancellation adapter without changing the legacy simplex interfaces.
/// Auto gets an initial short attempt with its existing primal/dual selector.
/// If it exhausts that slice, resume a stateful dual solver in 16-pivot batches;
/// unlike repeated cold starts, this retains progress on arbitrarily large LPs.
/// A factorization/initialization already in progress must return before joining.
pub fn solve_simplex_controlled(
    lp: &LpModel,
    opts: &DualSimplexOptions,
    ctl: &Control<'_>,
) -> LpSolution {
    solve_simplex_with_dual(lp, opts, ctl).0
}

/// Return the verified multipliers for callers that must postsolve duals.
pub fn solve_simplex_with_dual(
    lp: &LpModel,
    opts: &DualSimplexOptions,
    ctl: &Control<'_>,
) -> (LpSolution, Option<Vec<f64>>) {
    solve_simplex_with_stall_policy(lp, opts, ctl, None)
}

/// As above, optionally yielding to the auto router on a measured dual stall.
pub fn solve_simplex_with_stall_policy(
    lp: &LpModel,
    opts: &DualSimplexOptions,
    ctl: &Control<'_>,
    policy: Option<StallBailoutOptions>,
) -> (LpSolution, Option<Vec<f64>>) {
    let start = Instant::now();
    let mut dual = None;
    let mut res = solve_simplex_controlled_with_slice(
        lp,
        opts,
        ctl,
        Duration::from_millis(25),
        policy,
        &mut dual,
    );
    res.profile.total_secs = start.elapsed().as_secs_f64();
    if res.status != LpStatus::Optimal {
        dual = None;
    }
    (res, dual)
}

/// Conservative peak workspace estimate for simplex (SparseMatrix CSC+CSR,
/// LuFactor row arrays + sparse fill, and primal/dual state vectors).
pub fn estimate_simplex_bytes(rows: usize, cols: usize, nnz: usize) -> usize {
    rows.saturating_mul(512)
        .saturating_add(cols.saturating_mul(256))
        .saturating_add(nnz.saturating_mul(64))
}

fn solve_simplex_controlled_with_slice(
    lp: &LpModel,
    opts: &DualSimplexOptions,
    ctl: &Control<'_>,
    initial_budget: Duration,
    policy: Option<StallBailoutOptions>,
    certified_dual: &mut Option<Vec<f64>>,
) -> LpSolution {
    if ctl.is_stopped() {
        return stopped_result(LpStatus::TimeLimit, 0);
    }
    let required = estimate_simplex_bytes(lp.num_row, lp.num_col, lp.a_value.len());
    if required > ctl.max_bytes {
        return stopped_result(LpStatus::NumericalError, 0);
    }
    let mut local = DualSimplexOptions {
        max_iter: opts.max_iter,
        deadline: ctl.deadline.into_iter().chain(opts.deadline).min(),
        primal_tol: opts.primal_tol,
        dual_tol: opts.dual_tol,
        refactor_freq: opts.refactor_freq,
        enable_scaling: opts.enable_scaling,
        seed: opts.seed,
        method: opts.method,
    };
    let mut solve_checked = |local: &DualSimplexOptions, control: &Control<'_>| {
        let (res, prices) = match (local.method, policy) {
            (SimplexMethod::Primal, _) => solve_primal_with_dual(lp, local),
            (_, Some(policy)) => local.solve_with_stall_bailout(lp, policy),
            (_, None) => simplex::solve_lp_with_dual(lp, local),
        };
        *certified_dual = prices;
        checked_simplex(lp, res, local, control, certified_dual)
    };
    if ctl.cancel.is_none() || simplex::has_cancel_flag() {
        return solve_checked(&local, ctl);
    }
    let start = Instant::now();
    let deadline = local.deadline;
    let slice = Instant::now() + initial_budget;
    local.deadline = Some(deadline.map_or(slice, |end| end.min(slice)));
    let slice_ctl = Control {
        deadline: local.deadline,
        ..*ctl
    };
    let initial = solve_checked(&local, &slice_ctl);
    if ctl.is_stopped() || deadline.is_some_and(|end| Instant::now() >= end) {
        return stopped_result(LpStatus::TimeLimit, initial.iterations);
    }
    if initial.status != LpStatus::TimeLimit
        && !(initial.status == LpStatus::NumericalError
            && local.deadline.is_some_and(|end| Instant::now() >= end))
    {
        return initial;
    }
    use zlp_simplex::incremental::{IncLpStatus, IncrementalDualSimplex};
    let mut iterations = initial.iterations;
    if iterations >= opts.max_iter {
        return stopped_result(LpStatus::MaxIterations, iterations);
    }
    let mut solver = IncrementalDualSimplex::new(lp, opts.enable_scaling);
    loop {
        if ctl.is_stopped() || deadline.is_some_and(|end| Instant::now() >= end) {
            return stopped_result(LpStatus::TimeLimit, iterations);
        }
        let res = solver.solve_with_deadline((opts.max_iter - iterations).min(16), None, deadline);
        iterations = iterations.saturating_add(res.iterations);
        if ctl.is_stopped() {
            return stopped_result(LpStatus::TimeLimit, iterations);
        }
        match res.status {
            IncLpStatus::Optimal => {
                let x = solver.col_values();
                let row_dual: Vec<_> = (0..lp.num_row).map(|r| solver.row_dual(r)).collect();
                let activity = form::original_activities(lp, &x);
                let col_dual = reduced_costs(lp, &row_dual);
                let basic = BasicSolution {
                    objective: form::original_objective(lp, &x),
                    col_value: x,
                    row_activity: activity,
                    row_dual,
                    col_dual,
                    basis: solver.save_basis(),
                };
                let tol = Tolerances {
                    primal_tol: opts.primal_tol,
                    dual_tol: opts.dual_tol,
                    gap_tol: opts.dual_tol,
                };
                return match verify_ipm_basic(lp, &basic, &tol) {
                    Ok((primal, dual, _)) => {
                        let mut result = stopped_result(LpStatus::Optimal, iterations);
                        result.objective = basic.objective;
                        result.col_value = basic.col_value;
                        *certified_dual = Some(basic.row_dual);
                        result.primal_residual = primal;
                        result.dual_residual = dual;
                        result.profile.total_secs = start.elapsed().as_secs_f64();
                        result
                    }
                    Err(_) => {
                        drop(solver);
                        let mut result = stopped_result(LpStatus::NumericalError, iterations);
                        result.col_value = basic.col_value;
                        check_recession(lp, result, opts, ctl)
                    }
                };
            }
            IncLpStatus::Infeasible => {
                let mut result = stopped_result(LpStatus::Infeasible, iterations);
                result.objective = res.objective;
                return result;
            }
            IncLpStatus::Unbounded => {
                let mut result = stopped_result(LpStatus::Unbounded, iterations);
                result.col_value = solver.col_values();
                drop(solver);
                return check_recession(lp, result, opts, ctl);
            }
            IncLpStatus::MaxIterations if iterations < opts.max_iter => continue,
            IncLpStatus::MaxIterations => {
                return stopped_result(LpStatus::MaxIterations, iterations);
            }
            IncLpStatus::NumericalError => {
                let mut result = stopped_result(LpStatus::NumericalError, iterations);
                result.col_value = solver.col_values();
                drop(solver);
                return check_recession(lp, result, opts, ctl);
            }
            _ => return stopped_result(LpStatus::NumericalError, iterations),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::api::*;

    use super::*;
    use zlp_simplex::dual_row::INF;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    fn model(
        rows: &[&[f64]],
        cost: &[f64],
        bounds: &[(f64, f64)],
        sides: &[(f64, f64)],
    ) -> LpModel {
        let mut lp = LpModel {
            name: "ipm-driver-test".into(),
            num_row: rows.len(),
            num_col: cost.len(),
            obj_offset: 3.25,
            col_cost: cost.to_vec(),
            col_lb: bounds.iter().map(|b| b.0).collect(),
            col_ub: bounds.iter().map(|b| b.1).collect(),
            col_is_int: vec![false; cost.len()],
            row_lb: sides.iter().map(|b| b.0).collect(),
            row_ub: sides.iter().map(|b| b.1).collect(),
            a_start: vec![0],
            a_index: vec![],
            a_value: vec![],
        };
        for j in 0..cost.len() {
            for (r, row) in rows.iter().enumerate() {
                if row[j] != 0.0 {
                    lp.a_index.push(r);
                    lp.a_value.push(row[j]);
                }
            }
            lp.a_start.push(lp.a_value.len());
        }
        lp
    }

    #[test]
    fn public_crossover_rejects_a_large_gap_despite_small_reduced_cost() {
        let lp = model(&[], &[-1e-8], &[(0.0, 1e12)], &[]);
        let seed = CrossoverSeed {
            primal: vec![0.0],
            row_dual: vec![],
            reduced_cost: vec![0.0],
            col_weight: vec![1.0],
        };
        let result =
            crossover::run_crossover(&lp, &seed, &Tolerances::default(), &Control::default());
        if let Ok(basic) = result {
            assert_eq!(basic.col_value, [1e12]);
        }
    }

    #[test]
    fn cancelled_unit_in_original_row_blocks_optimal_and_unbounded() {
        let a = 2.0_f64.powi(30);
        let x = 2.0_f64.powi(24);
        let lp = model(
            &[&[a, 1.0, -a]],
            &[0.0; 3],
            &[(x, x), (1.0, 1.0), (x, x)],
            &[(0.0, 0.0)],
        );
        let candidate = [x, 1.0, x];
        let prepared = form::PreparedForm::prepare(&lp, false, &Control::default()).unwrap();
        assert_eq!(prepared.form().b, &[-1.0]);
        assert!(!form::feasible_ray_origin(&lp, &candidate));
        assert!(
            form::verify_primal_dual(
                &lp,
                &candidate,
                &[0.0],
                &[0.0; 3],
                lp.obj_offset,
                &Tolerances::default(),
            )
            .is_err()
        );
        let mut with_ray = model(
            &[&[a, 1.0, -a, 0.0]],
            &[0.0, 0.0, 0.0, -1.0],
            &[(x, x), (1.0, 1.0), (x, x), (0.0, INF)],
            &[(0.0, 0.0)],
        );
        let cancel = AtomicBool::new(false);
        let control = Control {
            cancel: Some(&cancel),
            ..Default::default()
        };
        for lp in [&lp, &with_ray] {
            for res in [
                solve_simplex_controlled(lp, &Default::default(), &Control::default()),
                solve_ipm_lp(lp, &Default::default(), &Control::default()),
                solve_simplex_controlled_with_slice(
                    lp,
                    &Default::default(),
                    &control,
                    Duration::ZERO,
                    None,
                    &mut None,
                ),
            ] {
                assert!(
                    matches!(res.status, LpStatus::Infeasible | LpStatus::NumericalError),
                    "{res:?}"
                );
            }
        }
        // Moving the equality to its exact activity makes the same origin and
        // independent improving ray a valid unboundedness certificate.
        with_ray.row_lb[0] = 1.0;
        with_ray.row_ub[0] = 1.0;
        let candidate = [x, 1.0, x, 0.0];
        assert!(form::feasible_ray_origin(&with_ray, &candidate));
        let mut hint = stopped_result(LpStatus::Unbounded, 0);
        hint.col_value = candidate.to_vec();
        let result = checked_simplex(
            &with_ray,
            hint,
            &Default::default(),
            &Control::default(),
            &mut None,
        );
        assert_eq!(result.status, LpStatus::Unbounded, "{result:?}");
    }

    #[test]
    fn unbounded_hint_requires_an_improving_ray_even_with_a_feasible_origin() {
        let lp = model(&[], &[-1.0], &[(0.0, 1.0)], &[]);
        let mut hint = stopped_result(LpStatus::Unbounded, 0);
        hint.col_value = vec![0.0];
        let result = checked_simplex(
            &lp,
            hint,
            &Default::default(),
            &Control::default(),
            &mut None,
        );
        assert_eq!(result.status, LpStatus::NumericalError, "{result:?}");
    }

    #[test]
    fn fixed_column_objective_keeps_unit_after_cancellation() {
        let a = 2.0_f64.powi(30);
        let x = 2.0_f64.powi(24);
        let lp = model(&[], &[a, 1.0, -a], &[(x, x), (1.0, 1.0), (x, x)], &[]);
        let prepared = form::PreparedForm::prepare(&lp, false, &Control::default()).unwrap();
        assert_eq!(prepared.form().offset, lp.obj_offset + 1.0);
        let res = solve_simplex_controlled(&lp, &Default::default(), &Control::default());
        assert_eq!(res.status, LpStatus::Optimal, "{res:?}");
        assert_eq!(res.objective, lp.obj_offset + 1.0);
    }

    #[test]
    fn integer_recession_ray_beats_unsupported_dual_even_in_cold_recovery() {
        let mut lp = model(
            &[&[-1e8, -2.0, 3.0], &[-2e8, -2.0, 4.0]],
            &[-1.0, 0.0, 0.0],
            &[(0.0, INF); 3],
            &[(-1e8, -1e8), (-2e8, -2e8)],
        );
        lp.obj_offset = 0.0;
        for run_crossover in [true, false] {
            let opts = IpmOptions {
                run_crossover,
                ..Default::default()
            };
            let res = solve_ipm_lp(&lp, &opts, &Control::default());
            assert_eq!(res.status, LpStatus::Unbounded, "{res:?}");
        }
    }

    #[test]
    fn tiny_positive_slack_has_a_ten_unit_objective_improvement() {
        let mut lp = model(
            &[&[1.0, 1.0]],
            &[-1e11, -1e11],
            &[(0.0, INF); 2],
            &[(-INF, 1e-10)],
        );
        lp.obj_offset = 0.0;
        let res = solve_ipm_lp(&lp, &IpmOptions::default(), &Control::default());
        assert_eq!(res.status, LpStatus::Optimal, "{res:?}");
        assert!((res.objective + 10.0).abs() < 1e-9, "{res:?}");
    }

    fn assert_crossover(lp: &LpModel, formulation: KktFormulation) {
        let opts = IpmOptions {
            kkt: KktOptions {
                formulation,
                ..Default::default()
            },
            tol: Tolerances {
                primal_tol: 1e-8,
                dual_tol: 1e-8,
                gap_tol: 1e-8,
            },
            ..Default::default()
        };
        let (res, report) = solve_ipm_lp_with_report(lp, &opts, &Control::default());
        assert_eq!(
            res.status,
            LpStatus::Optimal,
            "{}: {report:?} {res:?}",
            lp.name
        );
        let reference = simplex::solve_lp(lp, &DualSimplexOptions::default());
        assert_eq!(
            reference.status,
            LpStatus::Optimal,
            "{}: {reference:?}",
            lp.name
        );
        assert!(
            (res.objective - reference.objective).abs() < 1e-7,
            "{}: IPM {} vs Dual {}",
            lp.name,
            res.objective,
            reference.objective
        );
        assert!(
            report.crossover_attempted && report.basic_solution.is_some(),
            "must exercise IPM + crossover, not hide a fallback: {} {formulation:?} cost={:?} rows={:?} {report:?}",
            lp.name,
            lp.col_cost,
            lp.a_value
        );
        let basic = report.basic_solution.unwrap();
        let (primal, dual, comp) = verify_ipm_basic(lp, &basic, &opts.tol).unwrap();
        assert!(primal < 1e-7 && dual < 1e-7 && comp < 1e-7);
        assert_eq!(res.primal_residual, primal);
        assert_eq!(res.dual_residual, dual);
        assert_eq!(report.complementarity, Some(comp));
        // A fresh simplex import must preserve this particular verified basis.
        let mut warm = zlp_simplex::incremental::IncrementalDualSimplex::new(lp, false);
        warm.load_basis(&basic.basis).unwrap();
        let cleaned = warm.solve(1000, None);
        assert_eq!(cleaned.status, zlp_simplex::incremental::IncLpStatus::Optimal);
        assert!((cleaned.objective - res.objective).abs() < 1e-7);
    }

    #[test]
    fn driver_crosses_bounded_free_fixed_ranged_and_degenerate_lps() {
        let cases = [
            model(
                &[&[1.0, 1.0]],
                &[-1.0, -2.0],
                &[(0.0, 1.0), (0.0, 2.0)],
                &[(-INF, 3.0)],
            ),
            model(
                &[&[1.0, 1.0, 0.0], &[1.0, 0.0, 1.0]],
                &[1.0, 2.0, 1.0],
                &[(-INF, INF), (2.0, 2.0), (0.0, INF)],
                &[(5.0, 5.0), (5.0, INF)],
            ),
            model(
                &[&[1.0, 1.0], &[1.0, -1.0]],
                &[-1.0, -1.0],
                &[(0.0, INF), (0.0, INF)],
                &[(2.0, 4.0), (0.0, 0.0)],
            ),
            model(
                &[&[1.0, 1.0], &[1.0, 1.0]],
                &[-1.0, -1.0],
                &[(0.0, INF), (0.0, INF)],
                &[(-INF, 1.0), (-INF, 1.0)],
            ),
            model(
                &[&[1.0, 1.0]],
                &[1.0, 1.0],
                &[(-INF, INF), (-INF, INF)],
                &[(1.0, 1.0)],
            ),
            model(
                &[&[1e-5, 1.0], &[1.0, 1e5]],
                &[1e-3, 2.0],
                &[(0.0, 1e6), (0.0, 10.0)],
                &[(1.0, INF), (1e5, INF)],
            ),
        ];
        for lp in cases {
            for formulation in [
                KktFormulation::Auto,
                KktFormulation::NormalEquations,
                KktFormulation::Augmented,
            ] {
                assert_crossover(&lp, formulation);
            }
        }
    }

    #[test]
    fn driver_confirms_infeasible_and_unbounded_indicators_with_simplex() {
        let cases = [
            (
                model(&[&[1.0]], &[1.0], &[(0.0, 1.0)], &[(2.0, INF)]),
                LpStatus::Infeasible,
            ),
            (
                model(&[&[1.0]], &[-1.0], &[(0.0, INF)], &[(1.0, INF)]),
                LpStatus::Unbounded,
            ),
            (
                model(&[&[0.0]], &[1.0], &[(-INF, INF)], &[(1.0, 1.0)]),
                LpStatus::Infeasible,
            ),
            (
                model(&[&[1.0]], &[0.0], &[(2.0, 2.0)], &[(3.0, 3.0)]),
                LpStatus::Infeasible,
            ),
        ];
        for (lp, expected) in cases {
            let (res, report) =
                solve_ipm_lp_with_report(&lp, &IpmOptions::default(), &Control::default());
            assert_eq!(res.status, expected, "{report:?}");
            assert!(report.basic_solution.is_none() && report.fallback_reason.is_some());
        }
    }

    #[test]
    fn driver_uses_finite_best_iterates_at_iteration_limit_and_checks_original_units() {
        let lp = model(
            &[&[1.0, 1.0]],
            &[-1.0, -2.0],
            &[(0.0, 1.0), (0.0, 2.0)],
            &[(-INF, 3.0)],
        );
        let opts = IpmOptions {
            max_iter: 0,
            ..Default::default()
        };
        let (res, report) = solve_ipm_lp_with_report(&lp, &opts, &Control::default());
        assert_eq!(res.status, LpStatus::Optimal, "{report:?}");
        assert_eq!(report.barrier_status, Some(BarrierStatus::MaxIterations));
        assert!(report.crossover_attempted && report.basic_solution.is_some());
        let bad = model(
            &[&[1e10]],
            &[1.0],
            &[(0.0, 1.0)],
            &[(10_000_000_500.0, INF)],
        );
        let res = solve_ipm_lp(&bad, &IpmOptions::default(), &Control::default());
        assert_ne!(res.status, LpStatus::Optimal, "{res:?}");
    }

    #[test]
    fn driver_handles_empty_models_and_disabled_crossover() {
        for lp in [
            model(&[], &[1.0, -1.0], &[(2.0, 5.0), (0.0, 3.0)], &[]),
            model(&[&[]], &[], &[], &[(-1.0, 1.0)]),
            model(&[&[1.0]], &[1.0], &[(2.0, 2.0)], &[(2.0, 2.0)]),
        ] {
            let res = solve_ipm_lp(&lp, &IpmOptions::default(), &Control::default());
            assert_eq!(res.status, LpStatus::Optimal, "{res:?}");
            let opts = IpmOptions {
                run_crossover: false,
                ..Default::default()
            };
            let (res, report) = solve_ipm_lp_with_report(&lp, &opts, &Control::default());
            assert_eq!(res.status, LpStatus::Optimal);
            assert!(!report.crossover_attempted && report.fallback_reason.is_some());
        }
    }

    #[test]
    fn driver_respects_cancellation_deadline_memory_and_invalid_options() {
        let lp = model(&[&[1.0]], &[1.0], &[(0.0, INF)], &[(1.0, INF)]);
        let flag = AtomicBool::new(true);
        for ctl in [
            Control {
                cancel: Some(&flag),
                ..Default::default()
            },
            Control {
                deadline: Some(Instant::now()),
                ..Default::default()
            },
        ] {
            let (res, report) = solve_ipm_lp_with_report(&lp, &IpmOptions::default(), &ctl);
            assert_eq!(res.status, LpStatus::TimeLimit);
            assert!(report.barrier_status.is_none() && !report.crossover_attempted);
        }
        let (res, report) = solve_ipm_lp_with_report(
            &lp,
            &IpmOptions::default(),
            &Control {
                max_bytes: 0,
                ..Default::default()
            },
        );
        assert_eq!(res.status, LpStatus::NumericalError);
        assert!(report.memory_limit);
        for tolerance in [f64::NAN, -1.0, 0.0, f64::INFINITY] {
            let mut opts = IpmOptions::default();
            opts.tol.primal_tol = tolerance;
            assert_eq!(
                solve_ipm_lp(&lp, &opts, &Control::default()).status,
                LpStatus::NumericalError
            );
        }
        let mut malformed = lp.clone();
        malformed.a_start.clear();
        assert_eq!(
            solve_ipm_lp(&malformed, &IpmOptions::default(), &Control::default()).status,
            LpStatus::NumericalError
        );
    }

    #[test]
    fn cancelled_simplex_adapter_starts_no_work() {
        let lp = model(&[&[1.0]], &[1.0], &[(0.0, INF)], &[(1.0, INF)]);
        let flag = Arc::new(AtomicBool::new(true));
        let ctl = Control {
            cancel: Some(&flag),
            ..Default::default()
        };
        assert_eq!(
            solve_simplex_controlled(&lp, &DualSimplexOptions::default(), &ctl).status,
            LpStatus::TimeLimit
        );
        flag.store(false, Ordering::Release);
        assert_eq!(
            solve_simplex_controlled(&lp, &DualSimplexOptions::default(), &ctl).status,
            LpStatus::Optimal
        );
    }

    #[test]
    fn original_complementarity_cannot_hide_behind_a_large_objective_offset() {
        let mut lp = model(&[], &[1e8], &[(0.0, INF)], &[]);
        lp.obj_offset = 1e20;
        let basic = BasicSolution {
            col_value: vec![1e-8],
            row_activity: vec![],
            row_dual: vec![],
            col_dual: vec![1e8],
            objective: 1e20,
            basis: zlp_simplex::incremental::BasisSnapshot {
                num_row: 0,
                base_index: vec![],
                nonbase_index: vec![0],
                nonbasic_move: vec![1],
            },
        };
        assert!(form::verify_basic_solution(&lp, &basic, &Tolerances::default()).is_err());
        assert!(verify_ipm_basic(&lp, &basic, &Tolerances::default()).is_err());
    }

    #[test]
    fn auto_ipm_step_zero_refuses_work_memory_and_analysis_timeout_before_barrier() {
        let lp = model(&[&[1.0]], &[1.0], &[(0.0, INF)], &[(1.0, INF)]);
        let opts = IpmOptions::default();
        let preparation_bytes = (lp.num_col + lp.num_row + 1) * 256 + lp.a_value.len() * 32;
        for (simplex_work, grant, deadline, reason) in [
            (40.0, 0, None, "ipm-factor-work"),
            (39.0, usize::MAX, None, "ipm-factor-work"),
            (41.0, preparation_bytes, None, "KKT analysis: MemoryBudget"),
            (
                41.0,
                usize::MAX,
                Some(Instant::now()),
                "ipm-analysis-deadline",
            ),
        ] {
            let ctl = Control {
                max_bytes: grant,
                ..Default::default()
            };
            let admission = AutoIpmAdmission {
                factor_work_per_iteration: 1.0,
                simplex_work,
                analysis_deadline: deadline,
            };
            let (res, report) = try_auto_ipm(&lp, &opts, &ctl, true, admission);
            assert_eq!((res.status, res.iterations), (LpStatus::NumericalError, 0));
            assert!(
                report.fallback_reason.as_deref().unwrap().contains(reason),
                "{report:?}"
            );
            assert_eq!(report.memory_limit, reason.contains("MemoryBudget"));
            assert_eq!(report.barrier_iterations, 0);
            assert!(report.barrier_status.is_none() && !report.crossover_attempted);
            assert!(report.fallback_time.is_none());
        }
        let admission = AutoIpmAdmission {
            factor_work_per_iteration: 1.0,
            simplex_work: 41.0,
            analysis_deadline: None,
        };
        let (res, report) = try_auto_ipm(&lp, &opts, &Control::default(), true, admission);
        assert_eq!(res.status, LpStatus::Optimal);
        assert!(report.crossover_attempted && report.basic_solution.is_some());
        assert!(report.fallback_time.is_none());
    }

    #[test]
    fn small_symbolic_factorization_is_admitted_without_a_deadline() {
        let lp = model(
            &[&[1.0, 2.0], &[3.0, 1.0]],
            &[1.0, 1.0],
            &[(0.0, INF); 2],
            &[(1.0, INF); 2],
        );
        let opts = IpmOptions::default();
        let ctl = Control::default();
        let prepared = form::PreparedForm::prepare(&lp, true, &ctl).unwrap();
        let cost = kkt::probe_kkt_cost(prepared.form(), &opts.kkt, &ctl).unwrap();
        let admission = AutoIpmAdmission {
            factor_work_per_iteration: 0.0,
            simplex_work: 40.0 * cost.estimated_flops,
            analysis_deadline: None,
        };
        let (res, report) = try_auto_ipm(&lp, &opts, &ctl, true, admission);
        assert_eq!(res.status, LpStatus::Optimal, "{report:?}");
        assert!(report.crossover_attempted && report.basic_solution.is_some());
        assert!(report.fallback_time.is_none());
    }

    #[test]
    fn symbolic_work_reserves_half_the_remaining_time() {
        let sparse = |flops: f64| kkt::KktProbeSummary {
            selected_augmented: false,
            nnz_factor: (flops / 32.0).ceil() as usize,
            estimated_flops: flops,
            estimated_bytes: 0,
            dense_cols: 0,
        };
        // At 2.5 GFLOP/s sparse rate, forty 3.75-GFLOP factors take 60 seconds.
        assert!(symbolic_factor_work_fits(&sparse(3.75e9), 1, None));
        assert!(!symbolic_factor_work_fits(&sparse(3.85e9), 1, None));
        assert!(symbolic_factor_work_fits(
            &sparse(3.75e9),
            1,
            Some(Duration::from_secs(120))
        ));
        assert!(!symbolic_factor_work_fits(
            &sparse(3.75e9),
            1,
            Some(Duration::from_secs(119))
        ));
        assert!(symbolic_factor_work_fits(
            &sparse(10e9),
            1,
            Some(Duration::from_secs(900))
        ));
        // High-intensity supernodal factors scale with arithmetic intensity and threads.
        let dense_10k = kkt::KktProbeSummary {
            selected_augmented: false,
            nnz_factor: 50_000_000,
            estimated_flops: 333e9,
            estimated_bytes: 0,
            dense_cols: 0,
        };
        assert!(symbolic_factor_work_fits(
            &dense_10k,
            1,
            Some(Duration::from_secs(1500))
        ));
        assert!(!symbolic_factor_work_fits(
            &dense_10k,
            1,
            Some(Duration::from_secs(300))
        ));
        assert!(symbolic_factor_work_fits(
            &dense_10k,
            12,
            Some(Duration::from_secs(300))
        ));
    }

    #[test]
    fn explicit_ipm_passes_the_cli_iteration_allowance_to_cold_recovery() {
        let lp = model(
            &[&[1.0, 0.0], &[0.0, 1.0]],
            &[1.0, 1.0],
            &[(0.0, INF); 2],
            &[(1.0, INF); 2],
        );
        let mut opts = IpmOptions::default();
        // Force a non-memory analysis failure, so all pivots belong to simplex.
        opts.kkt.refinement_tol = 0.0;
        for (limit, status) in [
            (1, LpStatus::MaxIterations),
            (usize::MAX, LpStatus::Optimal),
        ] {
            let (res, report) =
                solve_ipm_with_simplex_budget(&lp, &opts, &Control::default(), true, limit);
            assert_eq!(res.status, status);
            assert!(res.iterations <= limit);
            assert!(report.fallback_time.is_some());
            assert_eq!(
                report.fallback_row_dual.is_some(),
                status == LpStatus::Optimal
            );
        }
    }

    #[test]
    fn both_simplex_orientations_export_verified_native_prices() {
        let lp = model(&[&[8.0]], &[2.0], &[(0.0, INF)], &[(16.0, INF)]);
        for method in [SimplexMethod::Primal, SimplexMethod::Dual] {
            for enable_scaling in [true, false] {
                let opts = DualSimplexOptions {
                    method,
                    enable_scaling,
                    ..Default::default()
                };
                let (res, prices) = solve_simplex_with_dual(&lp, &opts, &Control::default());
                assert_eq!(
                    (res.status, res.objective),
                    (LpStatus::Optimal, lp.obj_offset + 4.0)
                );
                assert_eq!(prices.as_deref(), Some([0.25].as_slice()));
            }
        }
    }

    #[test]
    fn kkt_analysis_failure_uses_verified_simplex_recovery() {
        let lp = model(&[&[1.0]], &[1.0], &[(0.0, INF)], &[(1.0, INF)]);
        let mut opts = IpmOptions::default();
        opts.kkt.refinement_tol = 0.0;
        let (res, report) = solve_ipm_lp_with_report(&lp, &opts, &Control::default());
        assert_eq!(res.status, LpStatus::Optimal);
        assert!(res.primal_residual < 1e-7 && res.dual_residual < 1e-7);
        assert!(report.barrier_status.is_none() && report.basic_solution.is_none());
        assert!(report.fallback_reason.unwrap().contains("KKT analysis"));
    }

    #[test]
    fn sliced_simplex_retains_progress_across_pivot_batches() {
        let n = 48;
        let rows: Vec<Vec<f64>> = (0..n)
            .map(|r| (0..n).map(|j| if r == j { 1.0 } else { 0.0 }).collect())
            .collect();
        let slices: Vec<&[f64]> = rows.iter().map(Vec::as_slice).collect();
        let lp = model(
            &slices,
            &vec![1.0; n],
            &vec![(0.0, INF); n],
            &vec![(1.0, INF); n],
        );
        let flag = AtomicBool::new(false);
        let ctl = Control {
            cancel: Some(&flag),
            ..Default::default()
        };
        let res = solve_simplex_controlled_with_slice(
            &lp,
            &DualSimplexOptions::default(),
            &ctl,
            Duration::ZERO,
            None,
            &mut None,
        );
        assert_eq!(res.status, LpStatus::Optimal, "{res:?}");
        assert!(res.iterations >= n, "exercise more than one pivot batch");
        assert_eq!(res.objective, n as f64 + lp.obj_offset);
        assert!(res.primal_residual < 1e-7 && res.dual_residual < 1e-7);
        let opts = DualSimplexOptions {
            max_iter: 1,
            ..Default::default()
        };
        let res =
            solve_simplex_controlled_with_slice(&lp, &opts, &ctl, Duration::ZERO, None, &mut None);
        assert_eq!(res.status, LpStatus::MaxIterations);
        assert_eq!(res.iterations, 1);
    }

    // The checkout's tests/ directories have no on-disk MPS files. Preserve these
    // Small LP test fixtures derived from the MIT-licensed HiGHS test suite so this
    // regression also runs in a clean checkout without ignored reference trees.
    #[test]
    fn real_mps_fixtures_match_dual_in_original_units_without_fallback() {
        for input in [SMALL_LP, AFIRO] {
            let lp = LpModel::from_mps_reader(input.as_bytes()).unwrap();
            for formulation in [KktFormulation::NormalEquations, KktFormulation::Augmented] {
                assert_crossover(&lp, formulation);
            }
        }
    }

    #[test]
    fn dense_oracle_solves_kkt_saddle_point_exactly() {
        // E = [1, 1] (m=1, n=2), h = [2, 3], reg = (0, 0)
        let start = [0usize, 1, 2];
        let row = [0u32, 0];
        let val = [1.0, 1.0];
        let b = [1.0];
        let c = [1.0, 2.0];
        let lower = [0.0, 0.0];
        let upper = [10.0, 10.0];
        let f = Form {
            structural: Csc {
                rows: 1,
                cols: 2,
                start: &start,
                row: &row,
                value: &val,
            },
            logical_row: &[],
            b: &b,
            c: &c,
            lower: &lower,
            upper: &upper,
            offset: 0.0,
        };
        let mut oracle = crate::test_oracle::DenseOracleNewton::from_form(f);
        let ctl = Control::default();
        let reg = Reg {
            primal: 1e-12,
            dual: 1e-10,
        };
        let h = [2.0, 3.0];
        oracle.refactor(&h, reg, &ctl).unwrap();
        let rx = [1.0, -2.0];
        let ry = [0.5];
        let mut dx = [0.0; 2];
        let mut dy = [0.0; 1];
        oracle.solve(&rx, &ry, &mut dx, &mut dy, &ctl).unwrap();
        // Verify KKT residual: -diag(h+rp) dx + E^T dy = rx, E dx + rd dy = ry
        let res_x0 = -(h[0] + reg.primal) * dx[0] + dy[0] - rx[0];
        let res_x1 = -(h[1] + reg.primal) * dx[1] + dy[0] - rx[1];
        let res_y0 = dx[0] + dx[1] + reg.dual * dy[0] - ry[0];
        assert!(res_x0.abs() < 1e-12 && res_x1.abs() < 1e-12 && res_y0.abs() < 1e-12);
    }

    const SMALL_LP: &str = r#"NAME          TESTPROB
ROWS
 N  COST
 L  LIM1
 G  LIM2
 E  MYEQN
COLUMNS
    XONE      COST                 1   LIM1                 1
    XONE      LIM2                 1
    YTWO      COST                 4   LIM1                 1
    YTWO      MYEQN               -1
    ZTHREE    COST                 9   LIM2                 1
    ZTHREE    MYEQN                1
RHS
    RHS1      LIM1                 5   LIM2                10
    RHS1      MYEQN                7
BOUNDS
 UP BND1      XONE                 4
 LO BND1      YTWO                -1
 UP BND1      YTWO                 1
ENDATA"#;

    const AFIRO: &str = r#"NAME          AFIRO   SIZE: N=32, M=28, NZ=115
ROWS
 E  R09
 E  R10
 L  X05
 L  X21
 E  R12
 E  R13
 L  X17
 L  X18
 L  X19
 L  X20
 E  R19
 E  R20
 L  X27
 L  X44
 E  R22
 E  R23
 L  X40
 L  X41
 L  X42
 L  X43
 L  X45
 L  X46
 L  X47
 L  X48
 L  X49
 L  X50
 L  X51
 N  COST
COLUMNS
    X01       X48               .301   R09                -1.
    X01       R10              -1.06   X05                 1.
    X02       X21                -1.   R09                 1.
    X02       COST               -.4
    X03       X46                -1.   R09                 1.
    X04       X50                 1.   R10                 1.
    X06       X49               .301   R12                -1.
    X06       R13              -1.06   X17                 1.
    X07       X49               .313   R12                -1.
    X07       R13              -1.06   X18                 1.
    X08       X49               .313   R12                -1.
    X08       R13               -.96   X19                 1.
    X09       X49               .326   R12                -1.
    X09       R13               -.86   X20                 1.
    X10       X45              2.364   X17                -1.
    X11       X45              2.386   X18                -1.
    X12       X45              2.408   X19                -1.
    X13       X45              2.429   X20                -1.
    X14       X21                1.4   R12                 1.
    X14       COST              -.32
    X15       X47                -1.   R12                 1.
    X16       X51                 1.   R13                 1.
    X22       X46               .109   R19                -1.
    X22       R20               -.43   X27                 1.
    X23       X44                -1.   R19                 1.
    X23       COST               -.6
    X24       X48                -1.   R19                 1.
    X25       X45                -1.   R19                 1.
    X26       X50                 1.   R20                 1.
    X28       X47               .109   R22               -.43
    X28       R23                 1.   X40                 1.
    X29       X47               .108   R22               -.43
    X29       R23                 1.   X41                 1.
    X30       X47               .108   R22               -.39
    X30       R23                 1.   X42                 1.
    X31       X47               .107   R22               -.37
    X31       R23                 1.   X43                 1.
    X32       X45              2.191   X40                -1.
    X33       X45              2.219   X41                -1.
    X34       X45              2.249   X42                -1.
    X35       X45              2.279   X43                -1.
    X36       X44                1.4   R23                -1.
    X36       COST              -.48
    X37       X49                -1.   R23                 1.
    X38       X51                 1.   R22                 1.
    X39       R23                 1.   COST               10.
RHS
    B         X50               310.   X51               300.
    B         X05                80.   X17                80.
    B         X27               500.   R23                44.
    B         X40               500.
ENDATA
"#;

    #[test]
    fn support_repair_certifies_wrong_sign_logical_on_one_sided_rows() {
        use zlp_simplex::dual_row::INF;
        use form::{repair_dual_support, verify_basic, verify_basic_solution};
        for (lower, upper, wrong_sign) in [(-INF, 2., 1.), (0., INF, -1.)] {
            let lp = LpModel {
                name: String::new(),
                num_row: 1,
                num_col: 1,
                obj_offset: 0.0,
                col_cost: vec![1.0],
                col_lb: vec![1.0],
                col_ub: vec![INF],
                col_is_int: vec![false],
                row_lb: vec![lower],
                row_ub: vec![upper],
                a_start: vec![0, 1],
                a_index: vec![0],
                a_value: vec![1.0],
            };
            let tol = Tolerances::default();
            let ctl = Control::default();
            let (result, report) = solve_ipm_lp_with_report(&lp, &Default::default(), &ctl);
            assert_eq!(result.status, LpStatus::Optimal);
            assert_eq!(result.objective, 1.0);
            assert!(result.primal_residual < 1e-9 && result.dual_residual < 1e-9);
            let mut sol = report.basic_solution.unwrap();
            sol.row_dual[0] = wrong_sign * f64::EPSILON / 4.0;
            let (_, residual, _) = verify_basic_solution(&lp, &sol, &tol).unwrap();
            assert_eq!(residual, sol.row_dual[0].abs());
            let strict = Tolerances {
                dual_tol: residual.next_down(),
                ..tol
            };
            assert_eq!(
                verify_basic_solution(&lp, &sol, &strict).unwrap_err(),
                "dual has no finite supporting bound for variable 1"
            );
            assert!(repair_dual_support(&lp, &mut sol.row_dual, &ctl));
            assert_eq!(sol.row_dual, [0.0]);
            assert_eq!(verify_basic(&lp, &sol, &tol).unwrap(), (0., 0., 0., 0.));
            assert!(!repair_dual_support(&lp, &mut sol.row_dual, &ctl));
        }
    }

    #[test]
    fn free_column_shifted_box_solves_via_ipm_without_fallback() {
        use zlp_simplex::dual_row::INF;
        let ctl = Control::default();
        for sign in [1.0, -1.0] {
            let x = [1.0, if sign > 0.0 { 2.0 } else { 3.0 }];
            let activity = x[0] + 64.0 * x[1];
            let lp = LpModel {
                name: String::new(),
                num_row: 1,
                num_col: 2,
                obj_offset: 0.0,
                col_cost: vec![sign, sign * (64.0 + 1.0 / 512.0)],
                col_lb: vec![-INF, 2.0],
                col_ub: vec![INF, 3.0],
                col_is_int: vec![false, false],
                row_lb: vec![if sign > 0.0 { activity } else { activity - 1.0 }],
                row_ub: vec![if sign > 0.0 { activity + 1.0 } else { activity }],
                a_start: vec![0, 1, 2],
                a_index: vec![0, 0],
                a_value: vec![1.0, 64.0],
            };
            let (result, report) = solve_ipm_lp_with_report(&lp, &IpmOptions::default(), &ctl);
            assert!(
                report.basic_solution.is_some() && report.fallback_time.is_none(),
                "{report:?}"
            );
            assert!(result.primal_residual < 1e-9 && result.dual_residual < 1e-9);
        }
    }
}

/// Tiny dense Gaussian-elimination Newton oracle for unit testing `barrier` and `kkt`
/// independently before integration.
#[cfg(test)]
pub(crate) mod test_oracle {
    use crate::api::{Control, FactorStats, Form, KktError, NewtonSystem, Reg, SolveStats};

    pub(crate) struct DenseOracleNewton {
        pub m: usize,
        pub n: usize,
        pub e: Vec<f64>, // row-major m x n
        pub h: Vec<f64>,
        pub reg: Reg,
    }

    impl DenseOracleNewton {
        pub(crate) fn from_form(f: Form<'_>) -> Self {
            let m = f.num_rows();
            let n = f.num_vars();
            let mut e = vec![0.0; m * n];
            for c in 0..f.structural.cols {
                for k in f.structural.start[c]..f.structural.start[c + 1] {
                    let r = f.structural.row[k] as usize;
                    e[r * n + c] += f.structural.value[k];
                }
            }
            for (k, &r) in f.logical_row.iter().enumerate() {
                let c = f.structural.cols + k;
                e[r as usize * n + c] += 1.0;
            }
            Self {
                m,
                n,
                e,
                h: vec![1.0; n],
                reg: Reg::default(),
            }
        }
    }

    impl NewtonSystem for DenseOracleNewton {
        fn refactor(
            &mut self,
            h: &[f64],
            reg: Reg,
            ctl: &Control<'_>,
        ) -> Result<FactorStats, KktError> {
            if ctl.is_stopped() {
                return Err(KktError::Interrupted);
            }
            self.h.clear();
            self.h.extend_from_slice(h);
            self.reg = reg;
            Ok(FactorStats {
                nnz_l: self.m * self.m,
                pivot_perturbations: 0,
                used_woodbury: false,
                used_augmented: true,
            })
        }

        fn solve(
            &mut self,
            rx: &[f64],
            ry: &[f64],
            dx: &mut [f64],
            dy: &mut [f64],
            ctl: &Control<'_>,
        ) -> Result<SolveStats, KktError> {
            if ctl.is_stopped() {
                return Err(KktError::Interrupted);
            }
            let dim = self.n + self.m;
            let mut a = vec![0.0; dim * (dim + 1)];
            for j in 0..self.n {
                a[j * (dim + 1) + j] = -(self.h[j] + self.reg.primal);
                a[j * (dim + 1) + dim] = rx[j];
            }
            for i in 0..self.m {
                for j in 0..self.n {
                    let v = self.e[i * self.n + j];
                    if v != 0.0 {
                        a[j * (dim + 1) + (self.n + i)] = v;
                        a[(self.n + i) * (dim + 1) + j] = v;
                    }
                }
                a[(self.n + i) * (dim + 1) + (self.n + i)] = self.reg.dual;
                a[(self.n + i) * (dim + 1) + dim] = ry[i];
            }
            for col in 0..dim {
                let mut piv = col;
                let mut best = a[col * (dim + 1) + col].abs();
                for row in (col + 1)..dim {
                    let v = a[row * (dim + 1) + col].abs();
                    if v > best {
                        best = v;
                        piv = row;
                    }
                }
                if best < 1e-18 {
                    return Err(KktError::FactorFailed("singular dense oracle".into()));
                }
                if piv != col {
                    for k in col..=dim {
                        a.swap(col * (dim + 1) + k, piv * (dim + 1) + k);
                    }
                }
                let diag = a[col * (dim + 1) + col];
                for row in (col + 1)..dim {
                    let factor = a[row * (dim + 1) + col] / diag;
                    if factor != 0.0 {
                        for k in col..=dim {
                            a[row * (dim + 1) + k] -= factor * a[col * (dim + 1) + k];
                        }
                    }
                }
            }
            let mut sol = vec![0.0; dim];
            for row in (0..dim).rev() {
                let mut sum = a[row * (dim + 1) + dim];
                for k in (row + 1)..dim {
                    sum -= a[row * (dim + 1) + k] * sol[k];
                }
                sol[row] = sum / a[row * (dim + 1) + row];
            }
            dx[..self.n].copy_from_slice(&sol[..self.n]);
            dy[..self.m].copy_from_slice(&sol[self.n..]);
            Ok(SolveStats {
                refinement_steps: 0,
                max_residual: 0.0,
            })
        }
    }
}
