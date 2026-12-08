//! Two-phase primal simplex with a piecewise-linear Phase 1 ratio test,
//! Harris ratio testing, batched Phase 2 box flips, and segmented Devex pricing.
//! Bound perturbations are removed before certification in original units.

use crate::dual_row::{INF, NONBASIC_MOVE_FREE};
use crate::factor::{LuFactor, copy_solve_rhs};
use crate::incremental::{BasisSnapshot as WarmBasis, certifies_infeasibility};
use crate::ipm_form::ProductSum;
use crate::matrix::{PrimalRow, SparseMatrix};
use crate::mps::LpModel;
use crate::scaling::Scaling;
use crate::simplex::{
    CERTIFICATE_TOL, DualSimplexOptions, LpStatus, PivotRetry, SimplexProfile, SolveResult,
    build_simplex_basis, certifies_entering_ray, certify_row_prices, collect_bound_displacement,
    compute_dual, compute_multipliers, compute_primal, consistent_pivot,
    count_dual_infeasibilities, dual_violation, initial_bound, original_primal_certificate,
    original_primal_residual, pivot_solve_history, refine_multipliers, solve_empty_model,
};
use crate::vector::{SparseVec, TINY};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

const BOUND_SHIFT_FACTORS: [f64; 4] = [1.0, 10.0, 100.0, 200.0];
const MAX_DEVEX_WEIGHT: f64 = 1e12;
const DEVEX_FRAMEWORK_LIMIT: usize = 512;
const MAX_PHASE_TWO_FLIPS: usize = 32;
const WARM_DEGENERATE_LIMIT: usize = 4000;
const WARM_PROGRESS_INTERVAL: usize = 64;

enum PrimalRatioResult {
    Pivot {
        row: usize,
        bound: f64,
        movement: i8,
    },
    Flip,
    Ray,
    Unstable,
}

/// Solve an LP using the Two-Phase Primal Simplex method.
pub fn solve_primal_lp(orig: &LpModel, opts: &DualSimplexOptions) -> SolveResult {
    crate::simplex::solve_with_method(orig, opts, crate::simplex::SimplexMethod::Primal)
}

/// Solve by primal simplex and return its final row prices in original row
/// order and units. On Optimal, structural reduced costs are `c - Aᵀy`.
/// All other statuses return no multipliers.
pub fn solve_primal_with_dual(
    orig: &LpModel,
    opts: &DualSimplexOptions,
) -> (SolveResult, Option<Vec<f64>>) {
    let start = Instant::now();
    if opts.deadline.is_some_and(|end| start >= end) || crate::simplex::is_cancelled() {
        return (solve_primal_lp(orig, opts), None);
    }
    let mut dual = Vec::new();
    let mut attempt = |unscaled, iterations, profile| {
        primal_attempt(
            orig,
            opts,
            PrimalStart::Cold {
                unscaled_restart: unscaled,
            },
            iterations,
            profile,
            start,
            Some(&mut dual),
        )
    };
    let mut result = attempt(false, 0, SimplexProfile::default());
    // Match the explicit primal dispatcher's one strict, unscaled retry.
    if result.status == LpStatus::NumericalError {
        if opts.deadline.is_some_and(|end| Instant::now() >= end) || crate::simplex::is_cancelled()
        {
            result.status = LpStatus::TimeLimit;
        } else if result.iterations >= opts.max_iter {
            result.status = LpStatus::MaxIterations;
        } else {
            result = attempt(true, result.iterations, result.profile);
        }
    }
    let optimal = result.status == LpStatus::Optimal;
    (result, optimal.then_some(dual))
}

enum PrimalStart<'a> {
    Cold {
        unscaled_restart: bool,
    },
    Vertex {
        basis: &'a mut WarmBasis,
        unscaled_restart: bool,
        cancel: Option<&'a AtomicBool>,
    },
}

fn stopped(opts: &DualSimplexOptions, cancel: Option<&AtomicBool>) -> bool {
    opts.deadline.is_some_and(|end| Instant::now() >= end)
        || cancel.is_some_and(|flag| flag.load(Ordering::Relaxed))
}

/// Refactor a crossover vertex in [A I] coordinates. Publish its final basis
/// and original-unit row prices together after the optimality checks pass.
/// On a Phase 2 plateau, publish just the partition for warm dual cleanup.
pub fn solve_primal_from_basis(
    lp: &LpModel,
    basis: &mut WarmBasis,
    opts: &DualSimplexOptions,
    cancel: Option<&AtomicBool>,
) -> (SolveResult, Option<Vec<f64>>) {
    // Both methods solve empty models analytically, retaining the supplied
    // bound side for zero-cost variables.
    if lp.num_row == 0 || lp.num_col == 0 {
        return crate::simplex::solve_dual_from_basis(lp, basis, opts, cancel);
    }
    let start = Instant::now();
    let refusal = if stopped(opts, cancel) {
        Some(LpStatus::TimeLimit)
    } else if opts.max_iter == 0 {
        Some(LpStatus::MaxIterations)
    } else if !valid_primal_vertex(lp, basis) {
        Some(LpStatus::NumericalError)
    } else {
        None
    };
    if let Some(status) = refusal {
        return (
            SolveResult {
                status,
                objective: f64::NAN,
                iterations: 0,
                primal_residual: f64::INFINITY,
                dual_residual: f64::INFINITY,
                col_value: Vec::new(),
                profile: SimplexProfile::default(),
            },
            None,
        );
    }

    let mut dual = Vec::new();
    let mut attempt = |unscaled_restart, iters, profile| {
        primal_attempt(
            lp,
            opts,
            PrimalStart::Vertex {
                basis,
                cancel,
                unscaled_restart,
            },
            iters,
            profile,
            start,
            Some(&mut dual),
        )
    };
    let mut result = attempt(false, 0, SimplexProfile::default());
    if opts.needs_certificate_retry(&result) && !stopped(opts, cancel) {
        result = attempt(true, result.iterations, result.profile);
    }
    let optimal = result.status == LpStatus::Optimal;
    (result, optimal.then_some(dual))
}

fn valid_primal_vertex(lp: &LpModel, basis: &WarmBasis) -> bool {
    if basis.num_row != lp.num_row
        || basis.base_index.len() != lp.num_row
        || basis.nonbase_index.len() != lp.num_col
        || basis.nonbasic_move.len() != lp.num_col
    {
        return false;
    }
    let mut seen = vec![false; lp.num_col + lp.num_row];
    for &j in basis.base_index.iter().chain(&basis.nonbase_index) {
        if j >= seen.len() || std::mem::replace(&mut seen[j], true) {
            return false;
        }
    }
    basis
        .nonbase_index
        .iter()
        .zip(&basis.nonbasic_move)
        .all(|(&j, &movement)| {
            let (lo, hi) = if j < lp.num_col {
                (lp.col_lb[j], lp.col_ub[j])
            } else {
                let r = j - lp.num_col;
                (-lp.row_ub[r], -lp.row_lb[r])
            };
            match movement {
                0 => lo == hi && lo.abs() < INF * 0.5,
                1 => lo < hi && lo > -INF * 0.5,
                -1 => lo < hi && hi < INF * 0.5,
                NONBASIC_MOVE_FREE => lo <= -INF * 0.5 && hi >= INF * 0.5,
                _ => false,
            }
        })
}

pub(crate) fn solve_attempt(
    orig: &LpModel,
    opts: &DualSimplexOptions,
    unscaled_restart: bool,
    iterations: usize,
    prof: SimplexProfile,
    t_all: Instant,
) -> SolveResult {
    primal_attempt(
        orig,
        opts,
        PrimalStart::Cold { unscaled_restart },
        iterations,
        prof,
        t_all,
        None,
    )
}

fn primal_attempt(
    orig: &LpModel,
    opts: &DualSimplexOptions,
    start: PrimalStart<'_>,
    mut iterations: usize,
    mut prof: SimplexProfile,
    t_all: Instant,
    row_dual: Option<&mut Vec<f64>>,
) -> SolveResult {
    let t_setup = Instant::now();
    let tls_cancel = crate::simplex::current_cancel_flag();
    let (unscaled_restart, warm, cancel) = match start {
        PrimalStart::Cold { unscaled_restart } => (unscaled_restart, None, None),
        PrimalStart::Vertex {
            unscaled_restart,
            basis,
            cancel,
        } => (unscaled_restart, Some(basis), cancel),
    };
    let cancel = cancel.or(tls_cancel.as_deref());
    let strict_options = unscaled_restart.then(|| opts.for_unscaled_retry());
    let opts = strict_options.as_ref().unwrap_or(opts);
    let mut stable_pivots = unscaled_restart;

    let num_row = orig.num_row;
    let num_col = orig.num_col;
    let tot_num = num_row + num_col;

    if num_row == 0 || num_col == 0 {
        let result = solve_empty_model(orig, opts, iterations, prof, t_all);
        if result.status == LpStatus::Optimal
            && let Some(dual) = row_dual
        {
            dual.resize(num_row, 0.0);
        }
        return result;
    }

    // Copy & optionally scale problem.
    let mut a_value = orig.a_value.clone();
    let mut col_cost = orig.col_cost.clone();
    let mut col_lb = orig.col_lb.clone();
    let mut col_ub = orig.col_ub.clone();
    let mut row_lb = orig.row_lb.clone();
    let mut row_ub = orig.row_ub.clone();

    let scaling = if opts.enable_scaling && !unscaled_restart {
        let s = Scaling::compute_equilibration(
            num_row,
            num_col,
            &orig.a_start,
            &orig.a_index,
            &orig.a_value,
        );
        s.apply(
            num_row,
            num_col,
            &orig.a_start,
            &orig.a_index,
            &mut a_value,
            &mut col_cost,
            &mut col_lb,
            &mut col_ub,
            &mut row_lb,
            &mut row_ub,
        );
        s
    } else {
        Scaling::identity(num_row, num_col)
    };

    // Unified variable representation:
    //   0 .. num_col           : structural variables x_j
    //   num_col .. tot_num     : logical variables s_i with A x + s = 0, s_i in [-row_ub[i], -row_lb[i]]
    let mut orig_lb = vec![-INF; tot_num];
    let mut orig_ub = vec![INF; tot_num];
    let mut orig_cost = vec![0.0; tot_num];
    orig_lb[..num_col].copy_from_slice(&col_lb[..num_col]);
    orig_ub[..num_col].copy_from_slice(&col_ub[..num_col]);
    orig_cost[..num_col].copy_from_slice(&col_cost[..num_col]);
    for r in 0..num_row {
        orig_lb[num_col + r] = if row_ub[r] >= INF * 0.5 {
            -INF
        } else {
            -row_ub[r]
        };
        orig_ub[num_col + r] = if row_lb[r] <= -INF * 0.5 {
            INF
        } else {
            -row_lb[r]
        };
    }

    // Check explicit bound inconsistency.
    for j in 0..tot_num {
        if orig_lb[j] > orig_ub[j] + opts.primal_tol {
            prof.total_secs = t_all.elapsed().as_secs_f64();
            return SolveResult {
                status: LpStatus::Infeasible,
                objective: f64::INFINITY,
                iterations,
                primal_residual: orig_lb[j] - orig_ub[j],
                dual_residual: 0.0,
                col_value: vec![0.0; num_col],
                profile: prof,
            };
        }
    }

    let mut matrix = SparseMatrix::from_csc(
        num_row,
        num_col,
        orig.a_start.clone(),
        orig.a_index.clone(),
        a_value,
    );

    let (mut base_index, mut nonbase_index) = match &warm {
        Some(basis) => (basis.base_index.clone(), basis.nonbase_index.clone()),
        None => ((num_col..tot_num).collect(), (0..num_col).collect()),
    };
    let mut inverse_nonbase = vec![-1i32; tot_num];
    for (slot, &j) in nonbase_index.iter().enumerate() {
        inverse_nonbase[j] = slot as i32;
    }
    let mut work_lb = orig_lb.clone();
    let mut work_ub = orig_ub.clone();
    let mut nonbasic_move = vec![0i8; num_col];
    let mut nonbasic_val = vec![0.0f64; num_col];
    for (slot, &j) in nonbase_index.iter().enumerate() {
        (nonbasic_move[slot], nonbasic_val[slot]) = if let Some(basis) = &warm {
            let movement = basis.nonbasic_move[slot];
            let value = value_on_side(work_lb[j], work_ub[j], movement);
            (movement, value)
        } else {
            initial_bound(work_lb[j], work_ub[j])
        };
    }

    let mut factor = LuFactor::new(num_row);
    if stable_pivots {
        factor.tighten_pivot_threshold();
    }
    let factor_secs_before_crash = prof.factor_secs;
    let crash_factored = warm.is_none()
        && !unscaled_restart
        && crash_start_basis(
            &matrix,
            &mut factor,
            &mut base_index,
            &mut nonbase_index,
            &mut inverse_nonbase,
            &orig_lb,
            &orig_ub,
            &orig_cost,
            &mut nonbasic_move,
            &mut nonbasic_val,
            opts,
            &mut prof,
        );
    let crash_factor_secs = prof.factor_secs - factor_secs_before_crash;
    matrix.rebuild_partition(&inverse_nonbase);

    // Deterministic RNG for anti-degeneracy bound perturbation.
    let mut rng = opts.seed.max(1);
    let mut next_u64 = || -> u64 {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        rng.wrapping_mul(0x2545F4914F6CDD1D)
    };
    let mut pert_rand = vec![0.0f64; tot_num];
    for r in pert_rand.iter_mut() {
        *r = 0.5 + ((next_u64() & 0xFFFF) as f64) / 65536.0;
    }

    let mut basic_primal = vec![0.0f64; num_row];
    let mut work_dual = vec![0.0f64; num_col];
    let mut p1_cost = vec![0.0f64; num_row];

    // Harris Devex state.
    let mut devex_w = vec![1.0f64; num_col];
    let mut in_ref_set = vec![0u8; tot_num];
    for &c in &nonbase_index {
        in_ref_set[c] = 1;
    }
    let mut ref_pivots = 0usize;
    let mut pricing = PrimalPricing::new(num_col, num_row);

    // Reusable scratch vectors.
    let mut pi_vec = SparseVec::new(num_row);
    let mut rho_vec = SparseVec::new(num_row);
    let mut btran_u_ep = SparseVec::new(num_row);
    let mut aq_vec = SparseVec::new(num_row);
    let mut aq_mid = SparseVec::new(num_row);
    let mut alphar = PrimalRow::new(num_col);
    let mut breakpoints = Vec::new();
    let mut flips = Vec::new();
    let mut flip_sums = Vec::new();
    let mut batch_size = MAX_PHASE_TWO_FLIPS;
    let mut next_batch_iteration = iterations;
    let mut delta_c_vec = SparseVec::new(num_row);
    let mut dense_buf = vec![0.0f64; num_row];

    let mut history_density_ftran = 0.01f64;
    let mut history_density_btran = 0.01f64;
    let mut last_ftran_support = 1;
    let mut last_btran_support = 1;

    let mut updates_since_refactor = 0usize;
    let mut reinversion: PrimalReinversion;
    macro_rules! reset_devex {
        () => {{
            pricing.invalidate_all();
            in_ref_set.fill(0);
            for &c in &nonbase_index {
                in_ref_set[c] = 1;
            }
            devex_w.fill(1.0);
            ref_pivots = 0;
        }};
    }

    let start_iterations = iterations;
    let mut retry = PivotRetry::default();
    let mut tightened_pivot_tol = false;
    let mut fresh_unstable = std::collections::BTreeSet::new();
    macro_rules! rebuild {
        () => {{
            let tf = Instant::now();
            let build = build_simplex_basis(
                &mut factor,
                &mut matrix,
                &mut base_index,
                &mut nonbase_index,
                &mut inverse_nonbase,
                &mut nonbasic_move,
                &mut nonbasic_val,
                &work_lb,
                &work_ub,
                warm.is_some(),
                opts.deadline,
                &mut prof,
            );
            prof.factor_secs += tf.elapsed().as_secs_f64();
            let Ok(replacements) = build else {
                prof.total_secs = t_all.elapsed().as_secs_f64();
                return SolveResult {
                    status: if stopped(opts, cancel) {
                        LpStatus::TimeLimit
                    } else {
                        LpStatus::NumericalError
                    },
                    objective: f64::NAN,
                    iterations,
                    primal_residual: f64::NAN,
                    dual_residual: f64::NAN,
                    col_value: vec![0.0; num_col],
                    profile: prof,
                };
            };
            if !replacements.is_empty() {
                if iterations > start_iterations {
                    retry.record_repairs(iterations, num_col, &replacements);
                }
                reset_devex!();
            }
            updates_since_refactor = 0;
            fresh_unstable.clear();
            reinversion = PrimalReinversion::new(&factor, opts.refactor_freq);
        }};
    }

    prof.setup_secs += t_setup.elapsed().as_secs_f64() - crash_factor_secs;
    if !crash_factored {
        rebuild!();
    } else {
        reinversion = PrimalReinversion::new(&factor, opts.refactor_freq);
    }
    let t_setup = Instant::now();

    // Compute initial basic primal values.
    compute_primal(
        &matrix,
        &mut factor,
        &nonbase_index,
        &nonbasic_val,
        &mut basic_primal,
        &mut dense_buf,
        &mut aq_vec,
    );

    let (init_infeas_cnt, _) = recompute_p1_cost(
        &basic_primal,
        &base_index,
        &work_lb,
        &work_ub,
        opts.primal_tol,
        &mut p1_cost,
    );
    let mut phase: u8 = if init_infeas_cnt > 0 { 1 } else { 2 };

    let profile_warm = warm.is_some() && std::env::var_os("ZLP_CROSSOVER_PROFILE").is_some();
    if phase == 2 || profile_warm {
        compute_dual(
            &matrix,
            &mut factor,
            &base_index,
            &nonbase_index,
            &orig_cost,
            &mut work_dual,
            &mut pi_vec,
            &mut dense_buf,
        );
        if profile_warm {
            prof.record_warm_infeasibilities(
                "primal",
                init_infeas_cnt,
                crate::simplex::count_dual_infeasibilities(
                    &nonbasic_move,
                    &work_dual,
                    opts.dual_tol,
                ),
            );
        }
    }
    if phase == 1 {
        compute_phase1_dual(
            &matrix,
            &mut factor,
            &nonbase_index,
            &p1_cost,
            &mut work_dual,
            &mut pi_vec,
        );
    }
    prof.setup_secs += t_setup.elapsed().as_secs_f64();

    let mut status = LpStatus::MaxIterations;
    let mut zero_steps = 0usize;
    let mut perturbation_level = 0usize;
    // After restoring bounds, finish the affected phase on the original LP.
    // Phase 2 can still perturb after a completed Phase 1 cleanup.
    let mut last_perturbed_phase = 0;
    let mut ordered_cleanup = false;
    let mut plateau = WarmPrimalPlateau::default();
    let mut warm_stalled = false;
    let mut progress_sample: Option<(usize, f64)> = None;

    macro_rules! refresh_basic_values {
        () => {
            compute_primal(
                &matrix,
                &mut factor,
                &nonbase_index,
                &nonbasic_val,
                &mut basic_primal,
                &mut dense_buf,
                &mut aq_vec,
            )
        };
    }
    macro_rules! refresh_primal_and_dual {
        () => {{
            pricing.invalidate_all();
            refresh_basic_values!();
            let (infeasible, _) = recompute_p1_cost(
                &basic_primal,
                &base_index,
                &work_lb,
                &work_ub,
                opts.primal_tol,
                &mut p1_cost,
            );
            if phase == 2 && infeasible > 0 {
                phase = 1;
                progress_sample = None;
            }
            if phase == 1 {
                compute_phase1_dual(
                    &matrix,
                    &mut factor,
                    &nonbase_index,
                    &p1_cost,
                    &mut work_dual,
                    &mut pi_vec,
                );
            } else {
                compute_dual(
                    &matrix,
                    &mut factor,
                    &base_index,
                    &nonbase_index,
                    &orig_cost,
                    &mut work_dual,
                    &mut pi_vec,
                    &mut dense_buf,
                );
            }
        }};
    }

    // Flips use the existing basis. Pivots call this after updating the factor
    // and partition, with a zero old slope for the newly basic variable.
    macro_rules! correct_phase1_dual {
        () => {{
            delta_c_vec.clear();
            for &r in &aq_vec.index[..aq_vec.count] {
                let c = base_index[r];
                let slope = p1_row_cost(basic_primal[r], work_lb[c], work_ub[c], opts.primal_tol);
                if slope != p1_cost[r] {
                    delta_c_vec.array[r] = slope - p1_cost[r];
                    delta_c_vec.index[delta_c_vec.count] = r;
                    delta_c_vec.count += 1;
                    p1_cost[r] = slope;
                }
            }
            if delta_c_vec.count != 0 {
                reinversion.record_solve(&factor);
                factor.btran(&mut delta_c_vec, history_density_btran);
                matrix.collect_primal_row(&delta_c_vec, &inverse_nonbase, &mut alphar);
                alphar.drain(|i, v| {
                    work_dual[i] -= v;
                    pricing.changed(i);
                });
            }
        }};
    }

    let mut flipped_since_refresh = false;
    macro_rules! recover_basis {
        ($candidate:expr, $reason:literal) => {{
            if warm.is_some() {
                if profile_warm {
                    eprintln!("crossover primal recovery: iter={iterations} phase={phase} updates={updates_since_refactor} reason={}", $reason);
                }
                if retry.already_rebuilt(iterations) {
                    if let Some(slot) = $candidate {
                        if updates_since_refactor == 0 && !flipped_since_refresh {
                            fresh_unstable.insert(nonbase_index[slot]);
                        }
                        retry.rejected.insert(slot);
                        continue;
                    }
                    status = LpStatus::NumericalError;
                    break;
                }
                // Avoid thrashing full LU refactorizations when the basis is already
                // freshly factorized with the tightened Markowitz threshold, or when
                // a column already proved unstable on the current fresh basis recurs.
                if let Some(slot) = $candidate {
                    let already_fresh =
                        updates_since_refactor == 0 && !flipped_since_refresh && tightened_pivot_tol;
                    let known_unstable =
                        !flipped_since_refresh && fresh_unstable.contains(&nonbase_index[slot]);
                    if already_fresh || known_unstable {
                        if updates_since_refactor == 0 && !flipped_since_refresh {
                            fresh_unstable.insert(nonbase_index[slot]);
                        }
                        retry.rejected.insert(slot);
                        continue;
                    }
                }
                factor.tighten_pivot_threshold();
                tightened_pivot_tol = true;
            } else if updates_since_refactor == 0 {
                if stable_pivots {
                    status = LpStatus::NumericalError;
                    break;
                }
                stable_pivots = true;
                factor.tighten_pivot_threshold();
                tightened_pivot_tol = true;
            }
            reset_devex!();
            rebuild!();
            refresh_primal_and_dual!();
            continue;
        }};
    }

    macro_rules! unperturb_bounds {
        () => {{
            work_lb.copy_from_slice(&orig_lb);
            work_ub.copy_from_slice(&orig_ub);
            for (i, &col) in nonbase_index.iter().enumerate() {
                let lo = orig_lb[col];
                let hi = orig_ub[col];
                if hi == lo {
                    nonbasic_move[i] = 0;
                }
                nonbasic_val[i] = value_on_side(lo, hi, nonbasic_move[i]);
            }
        }};
    }

    let mut window_degen: usize = 0;
    let mut window_iters: usize = 0;

    macro_rules! finish_perturbation {
        () => {{
            unperturb_bounds!();
            last_perturbed_phase = last_perturbed_phase.max(phase);
            perturbation_level = 0;
            progress_sample = None;
            zero_steps = 0;
            window_degen = 0;
            window_iters = 0;
            phase = 2;
            refresh_primal_and_dual!();
        }};
    }

    let base_shift = 1e-5_f64.max(10.0 * opts.primal_tol);
    let warm_bounds = |j: usize, level: usize, jitter: f64| {
        outward_bounds(
            orig_lb[j],
            orig_ub[j],
            5e-6,
            BOUND_SHIFT_FACTORS[level - 1],
            jitter,
        )
    };
    let relaxed_bounds = |j: usize, level: usize, jitter: f64| {
        outward_bounds(
            orig_lb[j],
            orig_ub[j],
            base_shift,
            BOUND_SHIFT_FACTORS[level - 1],
            jitter,
        )
    };

    // A crossover vertex can already be on the optimal face. Relax its
    // working bounds promptly when successive pivots only exchange blockers.
    let initial_stall_window = if warm.is_some() { 4 } else { 16 };
    let mut stop_countdown = 0u32;
    let mut check_stopped = || {
        if cancel.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
            return true;
        }
        if let Some(end) = opts.deadline {
            if stop_countdown == 0 {
                stop_countdown = 63;
                return Instant::now() >= end;
            }
            stop_countdown -= 1;
        }
        false
    };
    let mut loop_steps = 0usize;
    while iterations < opts.max_iter {
        if check_stopped() {
            status = LpStatus::TimeLimit;
            break;
        }
        let sample_time = (loop_steps & 63) == 0;
        let time_scale = if loop_steps >= 64 { 64.0 } else { 1.0 };
        loop_steps += 1;
        if updates_since_refactor > 0 && reinversion.due(&factor, updates_since_refactor) {
            rebuild!();
            refresh_primal_and_dual!();
            continue;
        }
        if warm.is_some() {
            stable_pivots = retry.advance(iterations) || unscaled_restart;
        }
        // 1. Pricing: select entering nonbasic column (Devex + cyclic block pricing for wide LPs).
        let t_price = sample_time.then(Instant::now);
        let active_dual_tol = if phase == 1 {
            opts.dual_tol * 0.5
        } else {
            opts.dual_tol
        };
        let exact_cleanup = perturbation_level == 0 && phase <= last_perturbed_phase;
        let bland = ordered_cleanup && exact_cleanup;
        let mut price = |tol| {
            if bland {
                bland_entering(&inverse_nonbase, &work_dual, &nonbasic_move, tol)
            } else {
                pricing.choose(&work_dual, &nonbasic_move, &devex_w, tol)
            }
        };
        let chosen = price(active_dual_tol);
        let chosen = if chosen.is_some_and(|(slot, _)| retry.rejected.contains(&slot)) {
            let tol = if phase == 1 {
                opts.dual_tol * 0.01
            } else {
                active_dual_tol
            };
            let alt = alternate_entering(&work_dual, &nonbasic_move, tol, &retry);
            if alt.is_none() {
                if warm.is_some()
                    && !fresh_unstable.is_empty()
                    && (updates_since_refactor > 0 || flipped_since_refresh)
                {
                    flipped_since_refresh = false;
                    retry.rejected.clear();
                    reset_devex!();
                    rebuild!();
                    refresh_primal_and_dual!();
                    continue;
                }
                status = LpStatus::NumericalError;
                break;
            }
            alt
        } else {
            chosen
        };
        if let Some(t_price) = t_price {
            prof.dual_rhs_secs += t_price.elapsed().as_secs_f64() * time_scale;
        }

        let (col_in_nb, direction) = match chosen {
            Some(pair) => pair,
            None => {
                // Verify optimality / Phase-1 completion on a freshly factorized basis.
                if updates_since_refactor > 0 || flipped_since_refresh {
                    flipped_since_refresh = false;
                    if updates_since_refactor > 0 {
                        rebuild!();
                    }
                    refresh_primal_and_dual!();
                    continue;
                }

                if basic_primal
                    .iter()
                    .chain(&work_dual)
                    .any(|v| !v.is_finite())
                {
                    recover_basis!(None, "nonfinite primal or dual value");
                }

                // A feasible Phase 1 basis can continue on the same working
                // bounds. Restore before certifying either terminal phase.
                if perturbation_level != 0 && (phase == 2 || p1_cost.iter().any(|&c| c != 0.0)) {
                    finish_perturbation!();
                    continue;
                }

                if phase == 1 {
                    let (infeas_cnt, _) = recompute_p1_cost(
                        &basic_primal,
                        &base_index,
                        &work_lb,
                        &work_ub,
                        opts.primal_tol,
                        &mut p1_cost,
                    );
                    if infeas_cnt == 0 {
                        // Phase 1 succeeded -> transition cleanly to Phase 2.
                        phase = 2;
                        progress_sample = None;
                        zero_steps = 0;
                        reset_devex!();
                        compute_dual(
                            &matrix,
                            &mut factor,
                            &base_index,
                            &nonbase_index,
                            &orig_cost,
                            &mut work_dual,
                            &mut pi_vec,
                            &mut dense_buf,
                        );
                        continue;
                    }
                    // Try a tighter dual tolerance once before declaring Infeasible.
                    let tol = opts.dual_tol * 0.01;
                    let alternate = if retry.rejected.is_empty() {
                        price(tol)
                    } else {
                        alternate_entering(&work_dual, &nonbasic_move, tol, &retry)
                    };
                    if let Some(pair) = alternate {
                        pair
                    } else {
                        // Recompute the Phase 1 multipliers after any bound flips.
                        copy_solve_rhs(&mut pi_vec, &p1_cost);
                        factor.btran(&mut pi_vec, 1.0);
                        for r in 0..num_row {
                            dense_buf[r] = pi_vec.array[r] * scaling.row_scale[r];
                        }
                        if certifies_infeasibility(orig, &matrix.a_index, &dense_buf) {
                            status = LpStatus::Infeasible;
                            break;
                        }
                        recover_basis!(None, "uncertified phase one infeasibility");
                    }
                } else {
                    // Phase 2: verify primal feasibility against exact bounds.
                    let (infeas_cnt, _) = recompute_p1_cost(
                        &basic_primal,
                        &base_index,
                        &work_lb,
                        &work_ub,
                        opts.primal_tol,
                        &mut p1_cost,
                    );
                    if infeas_cnt > 0 {
                        phase = 1;
                        pricing.invalidate_all();
                        progress_sample = None;
                        compute_phase1_dual(
                            &matrix,
                            &mut factor,
                            &nonbase_index,
                            &p1_cost,
                            &mut work_dual,
                            &mut pi_vec,
                        );
                        continue;
                    }
                    status = LpStatus::Optimal;
                    break;
                }
            }
        };

        if !work_dual[col_in_nb].is_finite() {
            recover_basis!(Some(col_in_nb), "nonfinite reduced cost");
        }

        let phase_two_objective = || {
            base_index
                .iter()
                .zip(&basic_primal)
                .chain(nonbase_index.iter().zip(&nonbasic_val))
                .map(|(&j, &x)| orig_cost[j] * x)
                .sum::<f64>()
        };
        let warm_phase_two = warm.is_some() && phase == 2;
        if warm_phase_two {
            if plateau.stalled(prof.degenerate_pivots, || {
                // Ax+s=0 implies c'x = reduced_cost_N' x_N. Use the
                // original bound sides so a shift or its removal cannot
                // masquerade as objective progress on this partition.
                let objective = nonbase_index
                    .iter()
                    .enumerate()
                    .map(|(i, &j)| {
                        work_dual[i] * value_on_side(orig_lb[j], orig_ub[j], nonbasic_move[i])
                    })
                    .sum();
                (
                    count_dual_infeasibilities(&nonbasic_move, &work_dual, opts.dual_tol),
                    objective,
                )
            }) {
                prof.stalled_windows += 1;
                warm_stalled = true;
                prof.stall_bailout = true;
                break;
            }
        } else {
            plateau = WarmPrimalPlateau::default();
        }

        // Relax bounds on sustained degeneracy or a flat phase objective.
        let pert_trigger = if exact_cleanup || warm_phase_two {
            128
        } else {
            initial_stall_window << perturbation_level
        };
        let window_stalled = stalled(&mut progress_sample, iterations, pert_trigger, || {
            if phase == 1 {
                base_index
                    .iter()
                    .zip(&basic_primal)
                    .map(|(&c, &x)| (work_lb[c] - x).max(x - work_ub[c]).max(0.0))
                    .sum()
            } else {
                phase_two_objective()
            }
        });
        // Once ordered pivots make sustained progress, resume Devex on exact
        // bounds. Full least-index pricing is expensive on wide models.
        if bland && window_stalled == Some(false) {
            ordered_cleanup = false;
            zero_steps = 0;
            continue;
        }
        // Consecutive zero steps are direct evidence. A merely small net
        // change in objective needs the full sampling window.
        let zero_trigger = if exact_cleanup {
            pert_trigger
        } else {
            pert_trigger / 2
        };
        let heavy_degeneracy = if perturbation_level > 0 && window_iters >= pert_trigger {
            let triggered = window_degen * 2 >= window_iters;
            window_iters = 0;
            window_degen = 0;
            triggered
        } else {
            false
        };
        if !bland
            && (zero_steps >= zero_trigger || window_stalled == Some(true) || heavy_degeneracy)
        {
            if perturbation_level == BOUND_SHIFT_FACTORS.len() {
                ordered_cleanup = true;
                finish_perturbation!();
                continue;
            }
            if exact_cleanup {
                progress_sample = None;
                ordered_cleanup = true;
                continue;
            }
            ordered_cleanup = false;
            perturbation_level += 1;
            last_perturbed_phase = last_perturbed_phase.max(phase);
            zero_steps = 0;
            window_degen = 0;
            window_iters = 0;
            progress_sample = None;
            // Fresh deterministic pseudo-random shifts on each escalation level.
            if perturbation_level > 1 {
                for r in pert_rand.iter_mut() {
                    *r = 0.5 + ((next_u64() & 0xFFFF) as f64) / 65536.0;
                }
            }
            if warm_phase_two {
                // Moving nonbasics on their actual side perturbs the basic RHS
                // as well. Reconstruct Bx_B = -Nx_N before the next ratio test.
                let mut shifted = false;
                for j in 0..tot_num {
                    if orig_lb[j] < orig_ub[j] {
                        let bounds = warm_bounds(j, perturbation_level, pert_rand[j]);
                        shifted |= bounds != (orig_lb[j], orig_ub[j]);
                        (work_lb[j], work_ub[j]) = bounds;
                    }
                }
                if !shifted {
                    perturbation_level = 0;
                    ordered_cleanup = true;
                    continue;
                }
                prof.bound_perturbations += 1;
                for (slot, &j) in nonbase_index.iter().enumerate() {
                    nonbasic_val[slot] = value_on_side(work_lb[j], work_ub[j], nonbasic_move[slot]);
                }
                refresh_basic_values!();
                if base_index.iter().zip(&basic_primal).any(|(&j, &x)| {
                    !x.is_finite()
                        || x < work_lb[j] - opts.primal_tol
                        || x > work_ub[j] + opts.primal_tol
                }) {
                    // A displaced nonbasic can violate a fixed basic equality.
                    // Keep the entering side anchored until it joins the basis,
                    // so the RHS perturbation does not create a Phase 1 problem.
                    for (i, &j) in nonbase_index.iter().enumerate() {
                        match nonbasic_move[i] {
                            1 => work_lb[j] = orig_lb[j],
                            -1 => work_ub[j] = orig_ub[j],
                            _ => {}
                        }
                        nonbasic_val[i] = value_on_side(work_lb[j], work_ub[j], nonbasic_move[i]);
                    }
                    refresh_primal_and_dual!();
                }
                continue;
            }
            prof.bound_perturbations += 1;
            // Leave all nonbasics anchored at their working bounds.
            for &j in &base_index {
                if warm.is_none() || orig_lb[j] < orig_ub[j] {
                    (work_lb[j], work_ub[j]) = relaxed_bounds(j, perturbation_level, pert_rand[j]);
                }
            }
            if phase == 1 {
                pricing.invalidate_all();
                recompute_p1_cost(
                    &basic_primal,
                    &base_index,
                    &work_lb,
                    &work_ub,
                    opts.primal_tol,
                    &mut p1_cost,
                );
                compute_phase1_dual(
                    &matrix,
                    &mut factor,
                    &nonbase_index,
                    &p1_cost,
                    &mut work_dual,
                    &mut pi_vec,
                );
            }
            continue;
        }

        let entering_col = nonbase_index[col_in_nb];

        // The strict numerical restart and anti-cycling cleanup use ordinary
        // one-column steps. Batch only on an unperturbed, feasible basis.
        if phase == 2
            && !stable_pivots
            && !bland
            && perturbation_level == 0
            && num_col > num_row
            && iterations >= next_batch_iteration
        {
            let limit = batch_size.min(opts.max_iter - iterations);
            phase_two_flip_candidates(
                col_in_nb,
                limit,
                &nonbase_index,
                &nonbasic_move,
                &work_dual,
                &work_lb,
                &work_ub,
                active_dual_tol,
                &mut flips,
            );
            if flips.len() >= 2 {
                // Along this joint direction all nonbasics stay inside their
                // boxes. Basic motion is linear, so testing its endpoint
                // tests the entire segment, even for opposing column moves.
                let tf = sample_time.then(Instant::now);
                let finite_rhs = collect_flip_displacement(
                    &matrix,
                    &nonbase_index,
                    &nonbasic_val,
                    &flips,
                    &mut flip_sums,
                    &mut aq_vec,
                );
                // For a basic logical column B e_r = e_r, even after other
                // columns have pivoted. Its RHS needs no triangular solve.
                if finite_rhs
                    && aq_vec.index[..aq_vec.count]
                        .iter()
                        .any(|&r| base_index[r] != num_col + r)
                {
                    reinversion.record_solve(&factor);
                    factor.ftran(&mut aq_vec, history_density_ftran);
                    prof.bfrt_ftrans += 1;
                }
                if let Some(tf) = tf {
                    prof.ftran_secs += tf.elapsed().as_secs_f64() * time_scale;
                }
                if check_stopped() {
                    status = LpStatus::TimeLimit;
                    break;
                }
                let affected = &aq_vec.index[..aq_vec.count];
                if finite_rhs
                    && affected.iter().all(|&r| {
                        let j = base_index[r];
                        let end = basic_primal[r] + aq_vec.array[r];
                        end.is_finite()
                            && end >= work_lb[j] - 0.5 * opts.primal_tol
                            && end <= work_ub[j] + 0.5 * opts.primal_tol
                    })
                {
                    for &r in affected {
                        basic_primal[r] += aq_vec.array[r];
                    }
                    for &(slot, bound) in &flips {
                        nonbasic_val[slot] = bound;
                        nonbasic_move[slot] = -nonbasic_move[slot];
                        pricing.changed(slot);
                    }
                    flipped_since_refresh = true;
                    iterations += flips.len();
                    batch_size = (2 * batch_size).min(MAX_PHASE_TWO_FLIPS);
                    zero_steps = 0;
                    continue;
                }
                // Try fewer columns after enough ordinary steps have changed
                // the basis or its headroom. Back off fully if even a pair fails.
                batch_size = (flips.len() / 2).max(2);
                let delay = if flips.len() == 2 {
                    MAX_PHASE_TWO_FLIPS
                } else {
                    flips.len()
                };
                next_batch_iteration = iterations.saturating_add(delay);
            }
        }

        // 2. FTRAN for entering column: B * aq = a_{entering_col}.
        let t_ftran = sample_time.then(Instant::now);
        matrix.collect_col(entering_col, &mut aq_vec);
        if aq_vec.count != 0 {
            reinversion.record_solve(&factor);
        }
        let hint = pivot_solve_history(
            num_row,
            aq_vec.count,
            last_ftran_support,
            history_density_ftran,
        );
        factor.ftran_save_mid(&mut aq_vec, &mut aq_mid, hint);
        last_ftran_support = aq_mid.count.max(aq_vec.count);
        history_density_ftran = 0.95 * history_density_ftran + 0.05 * aq_vec.density();
        if let Some(t_ftran) = t_ftran {
            prof.ftran_secs += t_ftran.elapsed().as_secs_f64() * time_scale;
        }

        // 3. Harris 2-pass primal ratio test (+ bound flipping).
        let t_ratio = sample_time.then(Instant::now);
        let entering_bound = if direction > 0.0 {
            work_ub[entering_col]
        } else {
            work_lb[entering_col]
        };
        let entering_step = if entering_bound.abs() < INF * 0.5 {
            (direction * (entering_bound - nonbasic_val[col_in_nb])).max(0.0)
        } else {
            INF
        };

        let pivot_tol = if updates_since_refactor == 0 {
            1e-10
        } else {
            1e-9
        };
        let long_step = if phase == 1 && !bland {
            phase_one_long_step(
                &aq_vec,
                direction,
                entering_step,
                -direction * work_dual[col_in_nb],
                &basic_primal,
                &base_index,
                &work_lb,
                &work_ub,
                opts.primal_tol,
                pivot_tol,
                &mut breakpoints,
            )
        } else {
            None
        };
        let step_result = long_step.unwrap_or_else(|| {
            harris_primal_ratio_test(
                &aq_vec,
                direction,
                entering_step,
                &basic_primal,
                &base_index,
                &work_lb,
                &work_ub,
                opts.primal_tol,
                pivot_tol,
                phase == 1,
                bland,
            )
        });
        if let Some(t_ratio) = t_ratio {
            prof.dual_row_secs += t_ratio.elapsed().as_secs_f64() * time_scale;
        }

        if check_stopped() {
            status = LpStatus::TimeLimit;
            break;
        }

        match step_result {
            PrimalRatioResult::Ray => {
                if updates_since_refactor > 0 || flipped_since_refresh {
                    flipped_since_refresh = false;
                    if updates_since_refactor > 0 {
                        rebuild!();
                    }
                    refresh_primal_and_dual!();
                    continue;
                }
                if perturbation_level != 0 {
                    finish_perturbation!();
                    continue;
                }
                if phase == 1 {
                    // Phase 1 objective is bounded below by 0; numerical drift if Ray appears.
                    recover_basis!(Some(col_in_nb), "phase one ray");
                }
                if !certifies_entering_ray(
                    orig,
                    &scaling,
                    &base_index,
                    entering_col,
                    direction,
                    &aq_vec,
                ) {
                    recover_basis!(Some(col_in_nb), "uncertified primal ray");
                }
                status = LpStatus::Unbounded;
                break;
            }
            PrimalRatioResult::Unstable => {
                recover_basis!(Some(col_in_nb), "no stable Harris blocker")
            }
            PrimalRatioResult::Flip => {
                // Only this column was included in the single-edge ratio test.
                let t_upd = sample_time.then(Instant::now);
                flipped_since_refresh = true;
                let delta_x = direction * entering_step;
                for k in 0..aq_vec.count {
                    let r = aq_vec.index[k];
                    basic_primal[r] -= delta_x * aq_vec.array[r];
                }
                pricing.changed(col_in_nb);
                nonbasic_val[col_in_nb] = entering_bound;
                nonbasic_move[col_in_nb] = if work_ub[entering_col] == work_lb[entering_col] {
                    0
                } else if direction > 0.0 {
                    -1
                } else {
                    1
                };
                window_iters += 1;
                if entering_step.abs() <= 1e-12 {
                    zero_steps += 1;
                    window_degen += 1;
                } else {
                    zero_steps = 0;
                }

                // In Phase 1, if any touched basic variable changed infeasibility status,
                // update work_dual via one sparse BTRAN + collect_nonbasic_row.
                if phase == 1 {
                    correct_phase1_dual!();
                }
                if let Some(t_upd) = t_upd {
                    prof.update_secs += t_upd.elapsed().as_secs_f64() * time_scale;
                }
                iterations += 1;
                continue;
            }
            PrimalRatioResult::Pivot {
                row: row_out,
                bound: out_bound,
                movement: out_move,
            } => {
                // 4. BTRAN for pivot row: B^T rho = e_{row_out}, saving U^-T e_p for FT update.
                let t_btran = sample_time.then(Instant::now);
                rho_vec.set_unit(row_out);
                reinversion.record_solve(&factor);
                let hint =
                    pivot_solve_history(num_row, 1, last_btran_support, history_density_btran);
                factor.btran_save_u(&mut rho_vec, &mut btran_u_ep, hint);
                last_btran_support = btran_u_ep.count.max(rho_vec.count);
                history_density_btran = 0.95 * history_density_btran + 0.05 * rho_vec.density();
                if let Some(t_btran) = t_btran {
                    prof.btran_secs += t_btran.elapsed().as_secs_f64() * time_scale;
                }

                // 5. Collect pivot row: alphar = rho^T A_N.
                let t_prow = sample_time.then(Instant::now);
                matrix.collect_primal_row(&rho_vec, &inverse_nonbase, &mut alphar);
                if let Some(t_prow) = t_prow {
                    prof.pivot_row_secs += t_prow.elapsed().as_secs_f64() * time_scale;
                }

                let alpha_p = aq_vec.array[row_out];
                let alpha_r = alphar.coefficient(col_in_nb);
                if alpha_p.abs() <= pivot_tol || !consistent_pivot(alpha_p, alpha_r) {
                    recover_basis!(Some(col_in_nb), "small or inconsistent tableau pivot");
                }

                // 6. Update reduced costs, Devex weights, primal values, basis, and LU.
                let t_upd = sample_time.then(Instant::now);
                let out_col = base_index[row_out];
                let c_out_p1 = if phase == 1 { p1_cost[row_out] } else { 0.0 };

                // 6a. Exact Devex entering norm squared before basis swap.
                let mut exact_norm_sq = f64::from(in_ref_set[entering_col]);
                for k in 0..aq_vec.count {
                    let r = aq_vec.index[k];
                    if in_ref_set[base_index[r]] != 0 {
                        let v = aq_vec.array[r];
                        exact_norm_sq += v * v;
                    }
                }

                // 6b. Update reduced costs: d_N <- d_N - (d_q / alpha_p) * alphar.
                let theta_d = work_dual[col_in_nb] / alpha_p;
                let theta_primal = (basic_primal[row_out] - out_bound) / alpha_p;
                if !theta_primal.is_finite() || !theta_d.is_finite() {
                    recover_basis!(Some(col_in_nb), "nonfinite pivot step");
                }
                let weights_ok = update_dual_and_devex(
                    &mut work_dual,
                    &mut devex_w,
                    &mut alphar,
                    col_in_nb,
                    theta_d,
                    c_out_p1,
                    alpha_p,
                    exact_norm_sq,
                    ref_pivots,
                    |slot| pricing.changed(slot),
                );
                ref_pivots += 1;

                // 6d. Update primal values.
                window_iters += 1;
                if theta_primal.abs() <= 1e-12 {
                    prof.degenerate_pivots += 1;
                    zero_steps += 1;
                    window_degen += 1;
                } else {
                    zero_steps = 0;
                }
                for k in 0..aq_vec.count {
                    let r = aq_vec.index[k];
                    basic_primal[r] -= theta_primal * aq_vec.array[r];
                }
                basic_primal[row_out] = nonbasic_val[col_in_nb] + theta_primal;

                // In Phase 2 a zero-step entrant can immediately block the
                // reverse direction at its previous nonbasic bound. Extend
                // the current perturbation to it once it joins the basis.
                if phase == 2
                    && last_perturbed_phase == 2
                    && perturbation_level != 0
                    && theta_primal.abs()
                        <= base_shift * BOUND_SHIFT_FACTORS[perturbation_level - 1]
                {
                    (work_lb[entering_col], work_ub[entering_col]) = if warm.is_some() {
                        warm_bounds(entering_col, perturbation_level, pert_rand[entering_col])
                    } else {
                        relaxed_bounds(entering_col, perturbation_level, pert_rand[entering_col])
                    };
                }

                // 6e. Swap basis & update CSR partition.
                base_index[row_out] = entering_col;
                nonbase_index[col_in_nb] = out_col;
                inverse_nonbase[entering_col] = -1;
                inverse_nonbase[out_col] = col_in_nb as i32;

                nonbasic_val[col_in_nb] = out_bound;
                nonbasic_move[col_in_nb] = if work_ub[out_col] == work_lb[out_col] {
                    0
                } else {
                    out_move
                };
                matrix.update_partition(col_in_nb, entering_col, out_col);

                if !weights_ok {
                    reset_devex!();
                }

                // 6f. Update LU factorization (Forrest-Tomlin) or refactorize periodically.
                updates_since_refactor += 1;
                iterations += 1;
                prof.basis_pivots += 1;
                prof.primal_phase1_pivots += usize::from(phase == 1);

                if factor
                    .update_precomputed(&aq_mid, &btran_u_ep, row_out)
                    .is_err()
                {
                    if let Some(t_upd) = t_upd {
                        prof.update_secs += t_upd.elapsed().as_secs_f64() * time_scale;
                    }
                    if warm.is_some() {
                        factor.tighten_pivot_threshold();
                    }
                    rebuild!();
                    refresh_primal_and_dual!();
                } else {
                    // In Phase 1, apply exact sparse correction for any basic row whose
                    // Phase-1 cost slope changed (using updated B_new and N_new).
                    if phase == 1 {
                        p1_cost[row_out] = 0.0;
                        correct_phase1_dual!();
                    }
                    if let Some(t_upd) = t_upd {
                        prof.update_secs += t_upd.elapsed().as_secs_f64() * time_scale;
                    }
                }
            }
        }
    }

    // A budget can expire with relaxed nonbasics. Return the current basis
    // evaluated at the original bounds, including its actual infeasibility.
    if perturbation_level != 0 {
        unperturb_bounds!();
        compute_primal(
            &matrix,
            &mut factor,
            &nonbase_index,
            &nonbasic_val,
            &mut basic_primal,
            &mut dense_buf,
            &mut aq_vec,
        );
    }

    // Reconstruct unscaled primal solution & compute true objective and residuals.
    let mut all_x = vec![0.0f64; tot_num];
    for i in 0..num_col {
        all_x[nonbase_index[i]] = nonbasic_val[i];
    }
    for r in 0..num_row {
        all_x[base_index[r]] = basic_primal[r];
    }

    let mut col_value = vec![0.0f64; num_col];
    let mut objective = orig.obj_offset;
    for c in 0..num_col {
        let v = all_x[c] * scaling.col_scale[c];
        col_value[c] = v;
        objective += orig.col_cost[c] * v;
    }

    let certifying = matches!(status, LpStatus::Optimal | LpStatus::Unbounded);
    let primal_tol = opts.primal_tol.min(CERTIFICATE_TOL);
    let (primal_residual, primal_ok) = if certifying {
        original_primal_certificate(orig, &col_value, primal_tol)
    } else {
        (original_primal_residual(orig, &col_value, None), true)
    };
    if certifying && (!primal_ok || !objective.is_finite()) {
        if profile_warm {
            eprintln!(
                "crossover primal certificate: iter={iterations} primal={primal_residual:e} objective={objective:e}"
            );
        }
        status = LpStatus::NumericalError;
    }

    let dual_residual = if status == LpStatus::Optimal || warm_stalled {
        compute_multipliers(
            &mut factor,
            &base_index,
            &orig_cost,
            &mut pi_vec,
            &mut dense_buf,
        );
        refine_multipliers(
            &matrix,
            &mut factor,
            &base_index,
            &orig_cost,
            &mut pi_vec,
            &mut dense_buf,
        );
        let cert_dual_tol = opts.dual_tol.min(CERTIFICATE_TOL);
        let (stationarity, residual, dual_ok) = certify_row_prices(
            orig,
            &scaling,
            &inverse_nonbase,
            &nonbasic_move,
            &mut pi_vec.array,
            cert_dual_tol,
        );
        let certificate_residual = stationarity.max(residual);
        if warm_stalled {
            certificate_residual
        } else if !stationarity.is_finite() || !residual.is_finite() || !dual_ok {
            if profile_warm {
                eprintln!(
                    "crossover primal certificate: iter={iterations} stationarity={stationarity:e} dual={residual:e}"
                );
            }
            status = LpStatus::NumericalError;
            certificate_residual
        } else {
            if let Some(dual) = row_dual {
                for (pi, scale) in pi_vec.array.iter_mut().zip(&scaling.row_scale) {
                    *pi *= scale;
                }
                *dual = pi_vec.array;
            }
            // Preserve the result's reduced-cost feasibility diagnostic; basic
            // stationarity is a separate prerequisite for accepting Optimal.
            residual
        }
    } else {
        0.0
    };

    if let Some(basis) = warm {
        if stopped(opts, cancel) {
            status = LpStatus::TimeLimit;
        } else if status == LpStatus::Optimal || (status == LpStatus::MaxIterations && warm_stalled)
        {
            basis.base_index = base_index;
            basis.nonbase_index = nonbase_index;
            basis.nonbasic_move = nonbasic_move;
        }
    }
    prof.total_secs = t_all.elapsed().as_secs_f64();
    SolveResult {
        status,
        objective,
        iterations,
        primal_residual,
        dual_residual,
        col_value,
        profile: prof,
    }
}

/// Estimate fresh LU work from the symbolic sizes of its elimination outer
/// products. Only charge subsequent solves for the additional FT eta chain.
struct PrimalReinversion {
    build_work: usize,
    eta_work: usize,
    max_updates: usize,
    max_entries: usize,
}

impl PrimalReinversion {
    fn new(factor: &LuFactor, requested: usize) -> Self {
        let entries = factor.l_index.len() + factor.u_index.len();
        let max_updates = factor_update_limit(factor.num_row, requested);
        let mut build_work = (factor.num_row + entries).saturating_mul(4);
        for (row, col) in factor.l_start.windows(2).enumerate().take(factor.num_row) {
            let lower = col[1] - col[0];
            let upper = factor.ur_lastp[row] - factor.ur_start[row];
            build_work = build_work.saturating_add(lower.saturating_mul(upper));
        }
        Self {
            build_work,
            eta_work: 0,
            max_updates,
            // Scale-invariant FT storage budget: proportional to L+U size
            // rather than an arbitrary row-count step cliff.
            max_entries: entries.max(4096),
        }
    }

    fn record_solve(&mut self, factor: &LuFactor) {
        self.eta_work = self
            .eta_work
            .saturating_add(factor.pf_pivot_index.len() + factor.pf_index.len());
    }

    fn due(&self, factor: &LuFactor, updates: usize) -> bool {
        updates >= self.max_updates
            || factor.pf_index.len() > self.max_entries
            || (updates >= 16 && self.eta_work >= self.build_work)
    }
}

/// Limit update age even when a caller asks for a longer interval: long FT
/// chains can accumulate floating-point rounding drift before storage fills.
fn factor_update_limit(rows: usize, requested: usize) -> usize {
    if requested == 100 {
        (rows / 100).clamp(250, 750)
    } else {
        requested.min(750)
    }
}

/// Construct and validate a cold basis before partitioning the original CSR.
#[allow(clippy::too_many_arguments)]
pub(crate) fn crash_start_basis(
    matrix: &SparseMatrix,
    factor: &mut LuFactor,
    base: &mut [usize],
    nonbase: &mut [usize],
    inverse: &mut [i32],
    lower: &[f64],
    upper: &[f64],
    cost: &[f64],
    moves: &mut [i8],
    values: &mut [f64],
    opts: &DualSimplexOptions,
    profile: &mut SimplexProfile,
) -> bool {
    let logical_dual_feasible = dual_violation(moves, &cost[..matrix.num_col]) == 0.;
    let pivots = triangular_crash(
        matrix,
        lower,
        upper,
        cost,
        values,
        opts.primal_tol,
        logical_dual_feasible,
    );
    if pivots.is_empty() {
        return false;
    }
    let start = Instant::now();
    let accepted = try_crash_basis(
        matrix,
        factor,
        &pivots,
        base,
        nonbase,
        inverse,
        opts.deadline,
    );
    profile.factor_secs += start.elapsed().as_secs_f64();
    profile.refactor_count += 1;
    if accepted {
        for pivot in pivots {
            moves[pivot.column] = pivot.slack_move;
            values[pivot.column] = pivot.slack_bound;
        }
    }
    accepted
}

struct CrashPivot {
    row: usize,
    column: usize,
    slack_move: i8,
    slack_bound: f64,
}

/// Each accepted row blocks all its incident columns from subsequent pivots.
/// In selection order (remaining slacks last), the basis is lower triangular.
/// Return the leaving slack's move and bound along with each structural pivot.
fn triangular_crash(
    matrix: &SparseMatrix,
    lb: &[f64],
    ub: &[f64],
    cost: &[f64],
    initial: &[f64],
    tol: f64,
    logical_dual_feasible: bool,
) -> Vec<CrashPivot> {
    let n = matrix.num_col;
    let mut slack = vec![0.0; matrix.num_row];
    for (c, &x) in initial.iter().enumerate() {
        if x != 0.0 {
            matrix.axpy_col(c, -x, &mut slack);
        }
    }
    // When the logical vertex already satisfies both sets of bounds and
    // reduced-cost signs, a structural basis cannot save a pivot.
    if logical_dual_feasible
        && slack
            .iter()
            .enumerate()
            .all(|(r, &s)| s >= lb[n + r] && s <= ub[n + r])
    {
        return Vec::new();
    }
    let mut rows: Vec<_> = (0..matrix.num_row)
        .filter(|&r| {
            ub[n + r] - lb[n + r] <= tol || slack[r] < lb[n + r] - tol || slack[r] > ub[n + r] + tol
        })
        .collect();
    rows.sort_unstable_by_key(|&r| (matrix.unpartitioned_row(r).0.len(), r));
    if rows.is_empty() {
        return Vec::new();
    }

    let mut blocked = vec![false; n];
    let mut col_max = vec![0.0_f64; n];
    let mut last_col = vec![usize::MAX; matrix.num_row];
    for c in 0..n {
        blocked[c] = ub[c] == lb[c];
        for k in matrix.a_start[c]..matrix.a_start[c + 1] {
            let r = matrix.a_index[k] as usize;
            let a = matrix.a_value[k];
            // LU assumes unique row indices. Keep noncanonical columns nonbasic.
            blocked[c] |= last_col[r] == c || !a.is_finite() || (a != 0.0 && a.abs() <= TINY);
            last_col[r] = c;
            col_max[c] = col_max[c].max(a.abs());
        }
    }
    // On large equality systems peel newly exposed singleton rows before the
    // original static order. Blocking a column visits its CSC incidence once.
    let mut remaining = Vec::new();
    let mut singletons = std::collections::VecDeque::new();
    if matrix.num_row >= 4096 {
        remaining.resize(matrix.num_row, 0usize);
        for &r in &rows {
            if lb[n + r] == ub[n + r] {
                let degree = matrix
                    .unpartitioned_row(r)
                    .0
                    .iter()
                    .filter(|&&c| !blocked[c as usize])
                    .count();
                remaining[r] = degree;
                if degree == 1 && (slack[r] - lb[n + r]).abs() > tol {
                    singletons.push_back(r);
                }
            }
        }
    }
    let mut pivots = Vec::new();
    let mut rows = rows.into_iter();
    while let Some(r) = singletons.pop_front().or_else(|| rows.next()) {
        let lo = lb[n + r];
        let hi = ub[n + r];
        let (movement, bound) = if hi == lo {
            (0, lo)
        } else if slack[r] < lo {
            (1, lo)
        } else if slack[r] > hi {
            (-1, hi)
        } else {
            continue;
        };
        let (columns, values) = matrix.unpartitioned_row(r);
        let mut best = None;
        let mut best_degree = usize::MAX;
        let mut best_cost = f64::INFINITY;
        for (&col, &a) in columns.iter().zip(values) {
            let c = col as usize;
            if blocked[c] || a.abs() < 1e-8_f64.max(0.1 * col_max[c]) {
                continue;
            }
            let delta = (slack[r] - bound) / a;
            let x = initial[c] + delta;
            if !x.is_finite() || x < lb[c] - tol || x > ub[c] + tol {
                continue;
            }
            let degree = matrix.a_start[c + 1] - matrix.a_start[c];
            let cost_change = cost[c] * delta;
            if degree < best_degree || (degree == best_degree && cost_change < best_cost) {
                best = Some((c, delta));
                best_degree = degree;
                best_cost = cost_change;
            }
        }
        if let Some((c, delta)) = best {
            pivots.push(CrashPivot {
                row: r,
                column: c,
                slack_move: movement,
                slack_bound: bound,
            });
            matrix.axpy_col(c, -delta, &mut slack);
            for &col in columns {
                let c = col as usize;
                if !std::mem::replace(&mut blocked[c], true) && !remaining.is_empty() {
                    for &i in &matrix.a_index[matrix.a_start[c]..matrix.a_start[c + 1]] {
                        let i = i as usize;
                        let degree = &mut remaining[i];
                        if *degree > 0 {
                            *degree -= 1;
                            if *degree == 1 && (slack[i] - lb[n + i]).abs() > tol {
                                singletons.push_back(i);
                            }
                        }
                    }
                }
            }
        }
    }
    pivots
}

fn try_crash_basis(
    matrix: &SparseMatrix,
    factor: &mut LuFactor,
    pivots: &[CrashPivot],
    base: &mut [usize],
    nonbase: &mut [usize],
    inverse: &mut [i32],
    deadline: Option<Instant>,
) -> bool {
    let n = matrix.num_col;
    for pivot in pivots {
        std::mem::swap(&mut base[pivot.row], &mut nonbase[pivot.column]);
        inverse[pivot.column] = -1;
        inverse[n + pivot.row] = pivot.column as i32;
    }
    if matches!(
        factor.build_with_deadline(matrix, base, nonbase, inverse, deadline),
        Ok(0)
    ) && well_conditioned_triangular_factor(factor)
    {
        return true;
    }
    // Singular repair may already have changed all three maps. The caller
    // builds the identity before initializing any basis-dependent workspaces.
    restore_logical_basis(base, nonbase, inverse);
    false
}

pub(crate) fn restore_logical_basis(
    base: &mut [usize],
    nonbase: &mut [usize],
    inverse: &mut [i32],
) {
    let n = nonbase.len();
    for (r, col) in base.iter_mut().enumerate() {
        *col = n + r;
    }
    inverse[n..].fill(-1);
    for (c, col) in nonbase.iter_mut().enumerate() {
        *col = c;
        inverse[c] = c as i32;
    }
}

/// Column singleton peeling gives B = P U Q. For each column of U, bound the
/// 1-norm of its inverse column by forward substitution in the comparison
/// matrix. This catches long chains of growth even when every pivot is one.
fn well_conditioned_triangular_factor(factor: &LuFactor) -> bool {
    if !factor.l_index.is_empty() {
        return false;
    }
    let mut inverse_col = vec![0.0; factor.num_row];
    let mut norm = 0.0_f64;
    let mut inverse_norm = 0.0_f64;
    for k in 0..factor.num_row {
        let diagonal = factor.u_pivot_value[k].abs();
        let mut col_sum = diagonal;
        let mut growth = 1.0;
        for i in factor.u_start[k]..factor.u_lastp[k] {
            let a = factor.u_value[i].abs();
            col_sum += a;
            growth += a * inverse_col[factor.u_index[i] as usize];
        }
        let bound = growth / diagonal;
        if !bound.is_finite() || !col_sum.is_finite() {
            return false;
        }
        inverse_col[factor.u_pivot_index[k] as usize] = bound;
        norm = norm.max(col_sum);
        inverse_norm = inverse_norm.max(bound);
    }
    norm * inverse_norm <= 1e9
}

#[inline]
fn p1_row_cost(val: f64, lo: f64, hi: f64, tol: f64) -> f64 {
    if val < lo - tol {
        -1.0
    } else if val > hi + tol {
        1.0
    } else {
        0.0
    }
}

/// Recompute Phase-1 basic costs, returning `(infeas_count, max_infeas)`.
fn recompute_p1_cost(
    basic_primal: &[f64],
    base_index: &[usize],
    lb: &[f64],
    ub: &[f64],
    tol: f64,
    p1_cost: &mut [f64],
) -> (usize, f64) {
    let mut cnt = 0usize;
    let mut max_inf = 0.0f64;
    for r in 0..base_index.len() {
        let col = base_index[r];
        let x = basic_primal[r];
        let lo = lb[col];
        let hi = ub[col];
        if x < lo - tol {
            p1_cost[r] = -1.0;
            cnt += 1;
            max_inf = max_inf.max(lo - x);
        } else if x > hi + tol {
            p1_cost[r] = 1.0;
            cnt += 1;
            max_inf = max_inf.max(x - hi);
        } else {
            p1_cost[r] = 0.0;
        }
    }
    (cnt, max_inf)
}

/// Compute Phase-1 reduced costs: `pi = B^{-T} p1_cost`, `d_N = -N^T pi`.
fn compute_phase1_dual(
    matrix: &SparseMatrix,
    factor: &mut LuFactor,
    nonbase_index: &[usize],
    p1_cost: &[f64],
    work_dual: &mut [f64],
    pi: &mut SparseVec,
) {
    copy_solve_rhs(pi, p1_cost);
    if pi.count == 0 {
        work_dual.fill(0.0);
        return;
    }
    factor.btran(pi, 1.0);
    let num_col = matrix.num_col;
    let a_start = &matrix.a_start[..=num_col];
    let a_index = matrix.a_index.as_slice();
    let a_value = matrix.a_value.as_slice();
    let pi_arr = pi.array.as_slice();
    for (dual_out, &col) in work_dual.iter_mut().zip(nonbase_index) {
        let dot = if col < num_col {
            let s = a_start[col];
            let e = a_start[col + 1];
            let mut sum = 0.0;
            for (&r, &v) in a_index[s..e].iter().zip(&a_value[s..e]) {
                sum += v * pi_arr[r as usize];
            }
            sum
        } else {
            pi_arr[col - num_col]
        };
        *dual_out = -dot;
    }
}

/// Returns false if the reference set must be reset after the basis exchange.
#[allow(clippy::too_many_arguments)]
fn update_dual_and_devex(
    dual: &mut [f64],
    weights: &mut [f64],
    row: &mut PrimalRow,
    entering: usize,
    theta: f64,
    leaving_cost: f64,
    pivot: f64,
    norm_sq: f64,
    ref_pivots: usize,
    mut changed: impl FnMut(usize),
) -> bool {
    let stored = weights[entering];
    // The pivot update below uses the exact entering norm. An underestimated
    // weight is corrected by that update. Overestimates, however, cannot
    // decay under max-updates until we start a new reference framework.
    let reset = ref_pivots >= DEVEX_FRAMEWORK_LIMIT
        || !norm_sq.is_finite()
        || norm_sq >= MAX_DEVEX_WEIGHT
        || (ref_pivots >= 25 && norm_sq.max(1.0) < 0.25 * stored);
    let mut valid = !reset;
    if reset {
        row.drain(|i, v| {
            if theta != 0.0 {
                dual[i] -= theta * v;
                changed(i);
            }
        });
    } else {
        // The leaving column has coefficient one before division by the pivot.
        // Its reduced cost is assigned below, and its weight starts afresh.
        row.replace_entering(entering);
        weights[entering] = 1.0;
        let inv = 1.0 / pivot;
        let norm = norm_sq.max(1.0);
        row.drain(|i, v| {
            if theta != 0.0 {
                dual[i] -= theta * v;
            }
            let ratio = v * inv;
            let estimate = ratio * ratio * norm;
            valid &= estimate < MAX_DEVEX_WEIGHT;
            if estimate > weights[i] {
                weights[i] = estimate;
                changed(i);
            } else if theta != 0.0 {
                changed(i);
            }
        });
    }
    changed(entering);
    dual[entering] = -theta - leaving_cost;
    valid
}

fn value_on_side(lo: f64, hi: f64, movement: i8) -> f64 {
    match movement {
        0 | 1 => lo,
        -1 => hi,
        NONBASIC_MOVE_FREE => 0.,
        _ => unreachable!("invalid nonbasic side"),
    }
}

/// Keep each relaxation representable even at large finite bounds. Compute
/// every level from the original interval so repeated pivots cannot add drift.
fn outward_bounds(lo: f64, hi: f64, base: f64, factor: f64, jitter: f64) -> (f64, f64) {
    let shift = |bound: f64| base.max(4.0 * f64::EPSILON * bound.abs()) * factor * jitter;
    (
        if lo > -INF * 0.5 { lo - shift(lo) } else { lo },
        if hi < INF * 0.5 { hi + shift(hi) } else { hi },
    )
}

/// Measure progress at a fixed cadence of degenerate pivots. A plateau
/// can contain occasional nonzero steps; compare against the best sampled
/// objective and count so cycling between two values cannot restart the clock.
#[derive(Default)]
struct WarmPrimalPlateau {
    next_sample: usize,
    last_progress: usize,
    best: Option<(usize, f64)>,
}

impl WarmPrimalPlateau {
    fn stalled(&mut self, degenerate: usize, measure: impl FnOnce() -> (usize, f64)) -> bool {
        if degenerate < self.next_sample {
            return false;
        }
        let (count, objective) = measure();
        let (best_count, best_objective) = self.best.unwrap_or((usize::MAX, objective));
        let improved = objective < best_objective - 1e-12 * best_objective.abs().max(1.);
        if count < best_count || improved {
            self.last_progress = degenerate;
            self.best = Some((count.min(best_count), objective.min(best_objective)));
        }
        self.next_sample =
            (degenerate + WARM_PROGRESS_INTERVAL).min(self.last_progress + WARM_DEGENERATE_LIMIT);
        count > 0 && degenerate - self.last_progress >= WARM_DEGENERATE_LIMIT
    }
}

/// Sample the current phase objective once per window. Nonzero simplex steps
/// can still stall when they cycle or buy only roundoff-sized improvement.
fn stalled(
    sample: &mut Option<(usize, f64)>,
    iterations: usize,
    window: usize,
    objective: impl FnOnce() -> f64,
) -> Option<bool> {
    if sample.is_some_and(|(start, _)| iterations - start < window) {
        return None;
    }
    let value = objective();
    sample
        .replace((iterations, value))
        .map(|(_, previous)| previous - value <= 1e-12 * previous.abs().max(value.abs()).max(1.0))
}

#[inline]
fn improves(movement: i8, cost: f64, tol: f64) -> bool {
    let free = movement == NONBASIC_MOVE_FREE;
    ((cost < -tol) & ((movement == 1) | free))
        | ((cost > tol) & ((movement == -1) | free))
        | !cost.is_finite()
}

/// Least-index eligible entrant when a fresh factor still rejects a column.
/// Keep the actual reduced costs intact for certification.
pub(crate) fn alternate_entering(
    dual: &[f64],
    moves: &[i8],
    tol: f64,
    retry: &PivotRetry,
) -> Option<(usize, f64)> {
    let slot = (0..moves.len())
        .find(|&i| improves(moves[i], dual[i], tol) && !retry.rejected.contains(&i))?;
    let direction = if moves[slot] == NONBASIC_MOVE_FREE {
        -dual[slot].signum()
    } else {
        f64::from(moves[slot])
    };
    Some((slot, direction))
}

#[inline]
fn bland_entering(
    inverse_nonbase: &[i32],
    dual: &[f64],
    moves: &[i8],
    tol: f64,
) -> Option<(usize, f64)> {
    let i = inverse_nonbase
        .iter()
        .copied()
        .filter(|&slot| slot >= 0)
        .map(|slot| slot as usize)
        .find(|&i| improves(moves[i], dual[i], tol))?;
    let direction = if moves[i] == NONBASIC_MOVE_FREE {
        -dual[i].signum()
    } else {
        f64::from(moves[i])
    };
    Some((i, direction))
}

#[inline]
fn devex_merit(cost: f64, weight: f64) -> f64 {
    if cost.is_finite() {
        cost * cost / weight
    } else {
        f64::INFINITY
    }
}

// Screen consecutive columns together. Near optimality most groups have no
// improving column, so they need neither weight loads nor divisions.
fn best_in_group(dual: &[f64], moves: &[i8], weights: &[f64], tol: f64) -> (f64, usize) {
    const LANES: usize = 8;
    let (costs, tail) = dual.as_chunks::<LANES>();
    let (movements, tail_moves) = moves.as_chunks::<LANES>();
    let (weight_groups, tail_weights) = weights.as_chunks::<LANES>();
    let mut best = (-1.0, usize::MAX);
    for (group, ((cost, movement), weight)) in
        costs.iter().zip(movements).zip(weight_groups).enumerate()
    {
        let mut mask = 0u8;
        for lane in 0..LANES {
            mask |= u8::from(improves(movement[lane], cost[lane], tol)) << lane;
        }
        while mask != 0 {
            let lane = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let score = devex_merit(cost[lane], weight[lane]);
            if score > best.0 {
                best = (score, group * LANES + lane);
            }
        }
    }
    for (i, ((&cost, &movement), &weight)) in
        tail.iter().zip(tail_moves).zip(tail_weights).enumerate()
    {
        if improves(movement, cost, tol) {
            let score = devex_merit(cost, weight);
            if score > best.0 {
                best = (score, costs.len() * LANES + i);
            }
        }
    }
    best
}

#[derive(Clone, Copy)]
enum GroupChange {
    Clean,
    One(usize),
    Rescan,
}

/// Keep one candidate per group. Slots can exchange variables at a pivot, so
/// always reprice cached slots using the current moves, costs and weights.
pub(crate) struct PrimalPricing {
    cursor: usize,
    group_size: usize,
    winners: Vec<usize>,
    dirty: Vec<GroupChange>,
    group_shift: u32,
    tolerance: Option<f64>,
    #[cfg(test)]
    examined_slots: usize,
    previous_score: f64,
    min_groups: usize,
    preferred_max_groups: usize,
}

impl PrimalPricing {
    const SCAN_COLS: usize = 2048;

    pub(crate) fn new(cols: usize, rows: usize) -> Self {
        // With very few basis rows per column, scanning the entire matrix can
        // cost more than taking another pivot. Limit the extra work once we
        // already have an improving candidate.
        let short_wide = cols > 16_000 && cols / rows.max(1) >= 64;
        let group_size = if cols <= Self::SCAN_COLS {
            // Still use exact pricing here. Small segments let sparse pivots
            // keep their unaffected winners without another full scan.
            cols.clamp(1, 64)
        } else {
            cols.div_ceil(512).max(if short_wide { 128 } else { 32 })
        }
        .next_power_of_two();
        let groups = cols.div_ceil(group_size);
        Self {
            cursor: 0,
            group_size,
            winners: vec![usize::MAX; groups],
            dirty: vec![GroupChange::Rescan; groups],
            group_shift: group_size.trailing_zeros(),
            tolerance: None,
            #[cfg(test)]
            examined_slots: 0,
            previous_score: f64::INFINITY,
            min_groups: if short_wide {
                1
            } else {
                Self::SCAN_COLS.div_ceil(group_size)
            },
            preferred_max_groups: if short_wide {
                4096usize.div_ceil(group_size)
            } else {
                usize::MAX
            },
        }
    }

    pub(crate) fn changed(&mut self, slot: usize) {
        let change = &mut self.dirty[slot >> self.group_shift];
        match *change {
            GroupChange::Clean => *change = GroupChange::One(slot),
            GroupChange::One(other) if other != slot => *change = GroupChange::Rescan,
            _ => {}
        }
    }

    pub(crate) fn invalidate_all(&mut self) {
        self.dirty.fill(GroupChange::Rescan);
    }

    pub(crate) fn choose(
        &mut self,
        dual: &[f64],
        moves: &[i8],
        weights: &[f64],
        tol: f64,
    ) -> Option<(usize, f64)> {
        if self.tolerance != Some(tol) {
            self.invalidate_all();
            self.tolerance = Some(tol);
        }
        let mut best = usize::MAX;
        let mut best_score = -1.0;
        for &i in &self.winners {
            if i != usize::MAX && improves(moves[i], dual[i], tol) {
                let score = devex_merit(dual[i], weights[i]);
                if score > best_score {
                    best_score = score;
                    best = i;
                }
            }
        }

        // Extend the scan when no candidate has half the previous squared
        // merit. A scan without an improving column always covers the ring.
        for refreshed in 1..=self.winners.len() {
            // A clean group has exactly the same Devex winner, even when
            // its previous scan found no improving column. Sparse pivot rows
            // therefore reprice only segments whose costs, moves or weights changed.
            let cached = self.winners[self.cursor];
            if let GroupChange::One(slot) = self.dirty[self.cursor]
                && slot != cached
            {
                // The old winner (possibly none) still dominates every
                // unchanged slot. Only this challenger needs pricing.
                #[cfg(test)]
                {
                    self.examined_slots += 1;
                }
                if improves(moves[slot], dual[slot], tol) {
                    let score = devex_merit(dual[slot], weights[slot]);
                    let old = if cached == usize::MAX {
                        -1.0
                    } else {
                        devex_merit(dual[cached], weights[cached])
                    };
                    if score > old || (score == old && slot < cached) {
                        self.winners[self.cursor] = slot;
                        if score > best_score || (score == best_score && slot < best) {
                            best_score = score;
                            best = slot;
                        }
                    }
                }
                self.dirty[self.cursor] = GroupChange::Clean;
            } else if !matches!(self.dirty[self.cursor], GroupChange::Clean) {
                let first = self.cursor * self.group_size;
                let end = (first + self.group_size).min(dual.len());
                #[cfg(test)]
                {
                    self.examined_slots += end - first;
                }
                let (score, offset) = best_in_group(
                    &dual[first..end],
                    &moves[first..end],
                    &weights[first..end],
                    tol,
                );
                let winner = if offset == usize::MAX {
                    usize::MAX
                } else {
                    first + offset
                };
                self.winners[self.cursor] = winner;
                self.dirty[self.cursor] = GroupChange::Clean;
                if score > best_score || (score == best_score && winner < best) {
                    best_score = score;
                    best = winner;
                }
            }
            self.cursor += 1;
            if self.cursor == self.winners.len() {
                self.cursor = 0;
            }
            if best != usize::MAX
                && refreshed >= self.min_groups
                && (best_score >= 0.5 * self.previous_score
                    || refreshed >= self.preferred_max_groups)
            {
                break;
            }
        }

        if best == usize::MAX {
            return None;
        }
        self.previous_score = best_score;
        let direction = if moves[best] == NONBASIC_MOVE_FREE {
            -dual[best].signum()
        } else {
            f64::from(moves[best])
        };
        Some((best, direction))
    }
}

/// Start at the priced entrant and inspect a bounded window of nearby slots.
/// Only finite boxes with a strictly improving move can contribute to a
/// Phase 2 batch. A failed trial falls back to the same priced entrant.
#[allow(clippy::too_many_arguments)]
fn phase_two_flip_candidates(
    entering: usize,
    limit: usize,
    nonbase: &[usize],
    moves: &[i8],
    dual: &[f64],
    lb: &[f64],
    ub: &[f64],
    tol: f64,
    flips: &mut Vec<(usize, f64)>,
) {
    flips.clear();
    if limit < 2 {
        return;
    }
    for offset in 0..nonbase.len().min(2 * limit) {
        let slot = (entering + offset) % nonbase.len();
        let var = nonbase[slot];
        let movement = moves[slot];
        if matches!(movement, 1 | -1)
            && lb[var] > -INF * 0.5
            && ub[var] < INF * 0.5
            && lb[var] < ub[var]
            && dual[slot].is_finite()
            && f64::from(movement) * dual[slot] < -tol
        {
            flips.push((slot, if movement == 1 { ub[var] } else { lb[var] }));
            if flips.len() == limit {
                break;
            }
        } else if offset == 0 {
            break;
        }
    }
}

/// Form -A_N Δx before FTRAN. Cancellation between large, opposing flips
/// must preserve small row displacements that can still block the batch.
fn collect_flip_displacement(
    matrix: &SparseMatrix,
    nonbase: &[usize],
    values: &[f64],
    flips: &[(usize, f64)],
    sums: &mut Vec<ProductSum>,
    rhs: &mut SparseVec,
) -> bool {
    collect_bound_displacement(
        matrix,
        flips
            .iter()
            .map(|&(i, bound)| (nonbase[i], bound, values[i])),
        sums,
        rhs,
    )
}

struct Breakpoint {
    step: f64,
    row: usize,
    bound: f64,
    movement: i8,
}

/// Minimize the piecewise-linear sum of bound violations along the entering
/// edge. Each crossed bound increases the directional derivative by |aq[r]|.
/// A fixed row contributes two slope changes at the same point.
#[allow(clippy::too_many_arguments)]
fn phase_one_long_step(
    column: &SparseVec,
    direction: f64,
    entering_step: f64,
    mut improvement: f64,
    primal: &[f64],
    basis: &[usize],
    lb: &[f64],
    ub: &[f64],
    primal_tol: f64,
    pivot_tol: f64,
    events: &mut Vec<Breakpoint>,
) -> Option<PrimalRatioResult> {
    events.clear();
    let roundoff = 32.0 * f64::EPSILON * improvement;
    let mut total_change = 0.0;
    for &row in &column.index[..column.count] {
        let delta = -direction * column.array[row];
        let var = basis[row];
        let x = primal[row];
        if !x.is_finite() || !delta.is_finite() {
            return Some(PrimalRatioResult::Unstable);
        }
        let slope = p1_row_cost(x, lb[var], ub[var], primal_tol);
        // A row within feasibility tolerance is already priced at slope zero.
        // Only include transitions ahead of that slope in this direction.
        for (bound, movement, crosses) in [
            (
                lb[var],
                1,
                (delta > 0.0 && slope < 0.0) || (delta < 0.0 && slope >= 0.0),
            ),
            (
                ub[var],
                -1,
                (delta < 0.0 && slope > 0.0) || (delta > 0.0 && slope <= 0.0),
            ),
        ] {
            if !crosses || bound.abs() >= INF * 0.5 {
                continue;
            }
            let step = (bound - x) / delta;
            if step < 0.0 {
                // Tolerance placed x just outside the bound. Leave selection
                // of a degenerate step to the ordinary Harris test.
                return None;
            }
            if step <= entering_step {
                total_change += delta.abs();
                events.push(Breakpoint {
                    step,
                    row,
                    bound,
                    movement,
                });
            }
        }
    }
    if entering_step < INF * 0.5 && total_change + roundoff < improvement {
        return Some(PrimalRatioResult::Flip);
    }
    events.sort_unstable_by(|a, b| a.step.total_cmp(&b.step));
    for tied in events.chunk_by(|a, b| a.step == b.step) {
        let mut best = &tied[0];
        for e in tied {
            let rate = column.array[e.row].abs();
            improvement -= rate;
            let best_rate = column.array[best.row].abs();
            if rate > best_rate || (rate == best_rate && basis[e.row] < basis[best.row]) {
                best = e;
            }
        }
        if improvement <= roundoff {
            if best.step == entering_step && entering_step < INF * 0.5 {
                return Some(PrimalRatioResult::Flip);
            }
            return (column.array[best.row].abs() > pivot_tol).then_some(
                PrimalRatioResult::Pivot {
                    row: best.row,
                    bound: best.bound,
                    movement: best.movement,
                },
            );
        }
    }
    (entering_step < INF * 0.5).then_some(PrimalRatioResult::Flip)
}

/// Harris 2-pass primal ratio test supporting both Phase 1 (infeasible basics moving
/// toward feasibility + feasible basics staying feasible) and Phase 2, plus bound-flipping.
#[allow(clippy::too_many_arguments)]
fn harris_primal_ratio_test(
    column: &SparseVec,
    direction: f64,
    entering_step: f64,
    primal: &[f64],
    basis: &[usize],
    lb: &[f64],
    ub: &[f64],
    primal_tol: f64,
    pivot_tol: f64,
    is_phase1: bool,
    bland: bool,
) -> PrimalRatioResult {
    let mut limit = entering_step;
    let mut blockers = false;

    // Pass 1: find tightest relaxed step limit.
    for k in 0..column.count {
        let row = column.index[k];
        let delta = -direction * column.array[row];
        if delta.abs() <= TINY {
            continue;
        }
        let var = basis[row];
        let x = primal[row];
        let lo = lb[var];
        let hi = ub[var];

        let blocker = if is_phase1 {
            if x < lo - primal_tol {
                // Infeasible below lb: moving UP toward lb restores feasibility.
                if delta > 0.0 {
                    Some((lo - x, delta))
                } else {
                    None
                }
            } else if x > hi + primal_tol {
                // Infeasible above ub: moving DOWN toward ub restores feasibility.
                if delta < 0.0 {
                    Some((x - hi, -delta))
                } else {
                    None
                }
            } else if delta > 0.0 && hi < INF * 0.5 {
                Some((hi - x, delta))
            } else if delta < 0.0 && lo > -INF * 0.5 {
                Some((x - lo, -delta))
            } else {
                None
            }
        } else if delta > 0.0 && hi < INF * 0.5 {
            Some((hi - x, delta))
        } else if delta < 0.0 && lo > -INF * 0.5 {
            Some((x - lo, -delta))
        } else {
            None
        };

        if let Some((distance, rate)) = blocker {
            blockers = true;
            // A tiny coefficient (TINY < rate <= pivot_tol) cannot be pivoted
            // out in Pass 2. Only let it cap large steps/flips/rays that would
            // push it past primal_tol, never clamp `limit` to 0 on tolerance noise.
            let relaxed = if rate > pivot_tol {
                (distance + 0.5 * primal_tol).max(0.0) / rate
            } else {
                (distance.max(0.0) + primal_tol) / rate
            };
            limit = limit.min(relaxed);
        }
    }

    // At a boxed entrant's endpoint the same basis is still feasible when
    // every basic row is within Harris tolerance. This includes exact ties.
    if !is_phase1 && !bland && entering_step < INF * 0.5 && entering_step <= limit {
        return PrimalRatioResult::Flip;
    }

    // Harris prefers the largest stable pivot, including when every step is
    // zero. In stalled exact cleanup use the minimum admissible step with
    // Bland's variable order to break ties independently of sparse storage.
    let mut best_rate = pivot_tol;
    let mut best_step = f64::INFINITY;
    let mut best_var = usize::MAX;
    let mut best_fixed = false;
    let mut best: Option<PrimalRatioResult> = None;

    for k in 0..column.count {
        let row = column.index[k];
        let delta = -direction * column.array[row];
        if delta.abs() <= pivot_tol || (!bland && delta.abs() < best_rate) {
            continue;
        }
        let var = basis[row];
        let x = primal[row];
        let lo = lb[var];
        let hi = ub[var];

        let candidate = if is_phase1 {
            if x < lo - primal_tol {
                if delta > 0.0 {
                    Some((lo, 1i8, lo - x, delta))
                } else {
                    None
                }
            } else if x > hi + primal_tol {
                if delta < 0.0 {
                    Some((hi, -1i8, x - hi, -delta))
                } else {
                    None
                }
            } else if delta > 0.0 && hi < INF * 0.5 {
                Some((hi, -1i8, hi - x, delta))
            } else if delta < 0.0 && lo > -INF * 0.5 {
                Some((lo, 1i8, x - lo, -delta))
            } else {
                None
            }
        } else if delta > 0.0 && hi < INF * 0.5 {
            Some((hi, -1i8, hi - x, delta))
        } else if delta < 0.0 && lo > -INF * 0.5 {
            Some((lo, 1i8, x - lo, -delta))
        } else {
            None
        };

        if let Some((bound, movement, distance, rate)) = candidate {
            let step = distance.max(0.0) / rate;
            // On a Harris tie, releasing a fixed basic prevents a reverse
            // move from this slot. Keep the ordered cleanup rule unchanged.
            let preferred = if bland {
                step < best_step || (step == best_step && var < best_var)
            } else {
                rate > best_rate || (step == best_step && lo == hi && !best_fixed)
            };
            if step <= limit && preferred {
                best_step = step;
                best_var = var;
                best_fixed = lo == hi;
                best_rate = rate;
                best = Some(PrimalRatioResult::Pivot {
                    row,
                    bound,
                    movement,
                });
            }
        }
    }

    if let Some(piv) = best {
        // Prefer O(nnz) bound flip if entering_step is strictly tighter than any pivot,
        // otherwise execute the chosen stable pivot.
        piv
    } else if entering_step < INF * 0.5 && entering_step <= limit {
        PrimalRatioResult::Flip
    } else if blockers {
        PrimalRatioResult::Unstable
    } else {
        PrimalRatioResult::Ray
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simplex::{SimplexMethod, solve_lp};

    fn make_lp(
        num_row: usize,
        num_col: usize,
        col_cost: Vec<f64>,
        col_lb: Vec<f64>,
        col_ub: Vec<f64>,
        row_lb: Vec<f64>,
        row_ub: Vec<f64>,
        triplets: &[(usize, usize, f64)],
    ) -> LpModel {
        let mut cols: Vec<Vec<(usize, f64)>> = vec![Vec::new(); num_col];
        for &(r, c, v) in triplets {
            cols[c].push((r, v));
        }
        let mut a_start = Vec::with_capacity(num_col + 1);
        let mut a_index = Vec::new();
        let mut a_value = Vec::new();
        a_start.push(0);
        for col in cols {
            for (r, v) in col {
                a_index.push(r);
                a_value.push(v);
            }
            a_start.push(a_index.len());
        }
        LpModel {
            name: "test".to_string(),
            num_row,
            num_col,
            obj_offset: 0.0,
            col_cost,
            col_lb,
            col_ub,
            col_is_int: vec![false; num_col],
            row_lb,
            row_ub,
            a_start,
            a_index,
            a_value,
        }
    }

    #[test]
    fn audit_primal_factor_limits_prevent_long_ft_chains() {
        for rows in [1, 49_999, 50_000, 75_000, 409_600, 1_000_000] {
            for requested in [1, 99, 100, 750, 4096, usize::MAX] {
                let frequency = factor_update_limit(rows, requested);
                assert!(frequency <= 750);
                if requested < 100 {
                    assert_eq!(frequency, requested);
                }
            }
        }
        assert_eq!(factor_update_limit(50_000, 100), 500);
        assert_eq!(factor_update_limit(409_600, 100), 750);
    }

    #[test]
    fn audit_primal_deadline_reaches_crash_and_refactor_builds() {
        let lp = make_lp(
            1,
            1,
            vec![1.0],
            vec![0.0],
            vec![INF],
            vec![1.0],
            vec![1.0],
            &[(0, 0, 1.0)],
        );
        let opts = DualSimplexOptions {
            deadline: Some(Instant::now()),
            enable_scaling: false,
            ..Default::default()
        };
        // Call the attempt directly so the dispatcher's deadline guard cannot
        // hide a factorization that forgot to receive the deadline.
        for unscaled in [false, true] {
            let result = solve_attempt(
                &lp,
                &opts,
                unscaled,
                0,
                SimplexProfile::default(),
                Instant::now(),
            );
            assert_eq!(result.status, LpStatus::TimeLimit);
            assert_eq!(result.iterations, 0);
            assert_eq!(result.profile.refactor_count, if unscaled { 1 } else { 2 });
        }
        let matrix = SparseMatrix::from_csc(1, 1, vec![0, 1], vec![0], vec![1.0]);
        let mut factor = LuFactor::new(1);
        let mut base = [1];
        let mut nonbase = [0];
        let mut inverse = [0, -1];
        let pivots = [CrashPivot {
            row: 0,
            column: 0,
            slack_move: 0,
            slack_bound: -1.0,
        }];
        assert!(!try_crash_basis(
            &matrix,
            &mut factor,
            &pivots,
            &mut base,
            &mut nonbase,
            &mut inverse,
            opts.deadline
        ));
        assert!(factor.u_pivot_value.is_empty());
        assert_eq!((base, nonbase, inverse), ([1], [0], [0, -1]));
    }

    #[test]
    fn audit_scaled_wide_unbounded_ray() {
        let n = 2000;
        let mut entries = vec![(0, 0, 1e12), (1, 0, -1e12), (0, 1, -1e12), (1, 1, 1e12)];
        for j in 0..n - 2 {
            entries.extend([(0, j + 2, 1.0), (1, j + 2, -((j + 2) as f64))]);
        }
        let mut costs = vec![0.0; n];
        costs[0] = -0.02;
        let lp = make_lp(
            2,
            n,
            costs,
            vec![0.0; n],
            vec![INF; n],
            vec![-INF; 2],
            vec![1.0; 2],
            &entries,
        );
        let scaled = solve_attempt(
            &lp,
            &DualSimplexOptions::default(),
            false,
            0,
            SimplexProfile::default(),
            Instant::now(),
        );
        assert_eq!(scaled.status, LpStatus::NumericalError);
        assert_eq!(scaled.dual_residual, 0.02);
        for method in [
            SimplexMethod::Auto,
            SimplexMethod::Primal,
            SimplexMethod::Dual,
        ] {
            let opts = DualSimplexOptions {
                method,
                ..Default::default()
            };
            let result = solve_lp(&lp, &opts);
            assert_eq!(
                result.status,
                LpStatus::Unbounded,
                "{method:?}: {:?}",
                result.status
            );
        }
    }

    #[test]
    fn audit_tiny_multiplier_must_survive_original_matrix_pricing() {
        let lp = make_lp(
            1,
            2,
            vec![-0.01, 0.0],
            vec![0.0; 2],
            vec![INF; 2],
            vec![-INF],
            vec![1.0],
            &[(0, 0, 1e12), (0, 1, -1e12)],
        );
        for enable_scaling in [false, true] {
            for method in [
                SimplexMethod::Dual,
                SimplexMethod::Primal,
                SimplexMethod::Auto,
            ] {
                let opts = DualSimplexOptions {
                    method,
                    enable_scaling,
                    ..Default::default()
                };
                let result = solve_lp(&lp, &opts);
                assert_eq!(
                    result.status,
                    LpStatus::Unbounded,
                    "{method:?}, scaling={enable_scaling}: {result:?}"
                );
            }
        }
    }

    #[test]
    fn audit_narrow_rows_and_columns_remain_movable() {
        for (row_lb, row_ub, col_ub) in [(0.0, 1e-12, INF), (0.0, INF, 1e-12)] {
            let lp = make_lp(
                1,
                1,
                vec![1e14],
                vec![0.0],
                vec![col_ub],
                vec![row_lb],
                vec![row_ub],
                &[(0, 0, 1.0)],
            );
            for method in [
                SimplexMethod::Dual,
                SimplexMethod::Primal,
                SimplexMethod::Auto,
            ] {
                let result = solve_lp(
                    &lp,
                    &DualSimplexOptions {
                        method,
                        ..Default::default()
                    },
                );
                assert_eq!(result.status, LpStatus::Optimal, "{method:?}: {result:?}");
                assert_eq!(result.objective, 0.0, "{method:?}");
                assert_eq!(result.col_value, [0.0]);
            }
        }
        assert_eq!(initial_bound(0.0, 1e-12), (1, 0.0));
    }

    #[test]
    fn audit_empty_models_check_feasibility_before_optimization() {
        let empty_columns = make_lp(1, 0, vec![], vec![], vec![], vec![1.0], vec![INF], &[]);
        for cost in [0.0, 1.0, -1.0] {
            // The inconsistent column comes after an otherwise unbounded one.
            let empty_rows = make_lp(
                0,
                2,
                vec![-1.0, cost],
                vec![0.0, 1.0],
                vec![INF, 0.999999999],
                vec![],
                vec![],
                &[],
            );
            let inverted_column = make_lp(
                0,
                1,
                vec![cost],
                vec![1.0],
                vec![0.999999999],
                vec![],
                vec![],
                &[],
            );
            for lp in [&empty_columns, &empty_rows, &inverted_column] {
                for method in [
                    SimplexMethod::Dual,
                    SimplexMethod::Primal,
                    SimplexMethod::Auto,
                ] {
                    let result = solve_lp(
                        lp,
                        &DualSimplexOptions {
                            method,
                            ..Default::default()
                        },
                    );
                    assert_eq!(
                        result.status,
                        LpStatus::Infeasible,
                        "{method:?}: {result:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn audit_feasible_empty_models_preserve_bounds_and_objective() {
        let mut lp = make_lp(
            0,
            3,
            vec![2.0, -3.0, 0.0],
            vec![-2.0, -1.0, 1.0],
            vec![1.0, 4.0, 2.0],
            vec![],
            vec![],
            &[],
        );
        lp.obj_offset = 7.0;
        let empty_columns = make_lp(1, 0, vec![], vec![], vec![], vec![-1.0], vec![1.0], &[]);
        for method in [
            SimplexMethod::Dual,
            SimplexMethod::Primal,
            SimplexMethod::Auto,
        ] {
            let opts = DualSimplexOptions {
                method,
                ..Default::default()
            };
            let result = solve_lp(&lp, &opts);
            assert_eq!(result.status, LpStatus::Optimal);
            assert_eq!(result.col_value, [-2.0, 4.0, 1.0]);
            assert_eq!(result.objective, -9.0);
            let result = solve_lp(&empty_columns, &opts);
            assert_eq!(result.status, LpStatus::Optimal);
            assert_eq!(result.objective, 0.0);
            assert_eq!(result.primal_residual, 0.0);
        }
    }

    fn assert_matches_dual(lp: &LpModel) {
        let dual_opts = DualSimplexOptions {
            method: SimplexMethod::Dual,
            ..DualSimplexOptions::default()
        };
        let primal_opts = DualSimplexOptions {
            method: SimplexMethod::Primal,
            ..DualSimplexOptions::default()
        };
        let r_dual = solve_lp(lp, &dual_opts);
        let r_primal = solve_lp(lp, &primal_opts);
        assert_eq!(
            r_primal.status, r_dual.status,
            "status mismatch: primal={:?}, dual={:?}",
            r_primal.status, r_dual.status
        );
        if r_dual.status == LpStatus::Optimal {
            let denom = r_dual.objective.abs().max(1.0);
            let rel_err = (r_primal.objective - r_dual.objective).abs() / denom;
            assert!(
                rel_err < 1e-10,
                "objective mismatch: primal={}, dual={}, rel_err={:.3e}",
                r_primal.objective,
                r_dual.objective,
                rel_err
            );
            assert!(
                r_primal.primal_residual < 1e-7,
                "primal residual too large: {:.3e}",
                r_primal.primal_residual
            );
            assert!(
                r_primal.dual_residual < 1e-6,
                "dual residual too large: {:.3e}",
                r_primal.dual_residual
            );
        }
    }

    #[test]
    fn crash_removes_all_phase_one_pivots_on_wide_equalities() {
        let m = 1024;
        let n = 4 * m;
        // Four identical candidates per row. Minimum cost breaks the sparsity tie.
        let entries: Vec<_> = (0..n).map(|c| (c % m, c, 1.0)).collect();
        let lp = make_lp(
            m,
            n,
            (0..n).map(|c| (c / m + 1) as f64).collect(),
            vec![0.0; n],
            vec![INF; n],
            vec![1.0; m],
            vec![1.0; m],
            &entries,
        );
        let opts = DualSimplexOptions {
            enable_scaling: false,
            ..Default::default()
        };
        let crash = solve_primal_lp(&lp, &opts);
        let slack = solve_attempt(
            &lp,
            &opts,
            true,
            0,
            SimplexProfile::default(),
            Instant::now(),
        );
        assert_eq!(
            (crash.status, slack.status),
            (LpStatus::Optimal, LpStatus::Optimal)
        );
        assert_eq!((crash.iterations, slack.iterations), (0, m));
        assert_eq!(crash.col_value, slack.col_value);
        assert_eq!(crash.objective, m as f64);
    }

    #[test]
    fn large_permuted_equalities_start_at_a_certified_structural_vertex() {
        let m = 4096;
        let row = |c: usize| (c / 64) * 64 + (c * 37) % 64;
        let mut entries = Vec::new();
        let mut rhs = vec![1.25; m];
        for c in 0..m {
            entries.push((row(c), c, 1.0));
            if c % 64 != 63 {
                entries.push((row(c + 1), c, 0.25));
            }
            if c % 64 == 0 {
                rhs[row(c)] = 1.;
            }
        }
        let lp = make_lp(
            m,
            m,
            vec![1.; m],
            vec![0.; m],
            vec![INF; m],
            rhs.clone(),
            rhs,
            &entries,
        );
        let opts = DualSimplexOptions {
            method: SimplexMethod::Dual,
            max_iter: 1,
            ..Default::default()
        };
        for (result, prices) in [
            solve_primal_with_dual(&lp, &opts),
            crate::simplex::solve_lp_with_dual(&lp, &opts),
        ] {
            assert_eq!((result.status, result.iterations), (LpStatus::Optimal, 0));
            assert_eq!(result.profile.refactor_count, 1);
            assert_eq!(result.objective, m as f64);
            assert!(result.col_value.iter().all(|&x| x == 1.));
            let y = prices.unwrap();
            for c in 0..m {
                let reduced = 1.
                    - y[row(c)]
                    - if c % 64 == 63 {
                        0.
                    } else {
                        0.25 * y[row(c + 1)]
                    };
                assert!(reduced.abs() <= 1e-9);
            }
        }
        // A supplied logical vertex must still do the requested pivot.
        for solve in [
            solve_primal_from_basis,
            crate::simplex::solve_dual_from_basis,
        ] {
            let mut start = WarmBasis {
                num_row: m,
                base_index: (m..2 * m).collect(),
                nonbase_index: (0..m).collect(),
                nonbasic_move: vec![1; m],
            };
            let (result, _) = solve(&lp, &mut start, &opts, None);
            assert_eq!(
                (result.status, result.iterations),
                (LpStatus::MaxIterations, 1)
            );
        }
    }

    #[test]
    fn dual_crash_reprices_one_sided_columns_before_selecting_phase() {
        let m = 4096;
        let mut entries: Vec<_> = (0..m).map(|r| (r, r, 1.)).collect();
        entries.extend([(0, m, 1.), (1, m, 1.)]);
        let mut cost = vec![1.; m + 1];
        cost[m] = -1.;
        let mut lp = make_lp(
            m,
            m + 1,
            cost,
            vec![0.; m + 1],
            vec![INF; m + 1],
            vec![1.; m],
            vec![1.; m],
            &entries,
        );
        let opts = DualSimplexOptions {
            method: SimplexMethod::Dual,
            ..Default::default()
        };
        // The singleton choices cost one each. Once both are basic, the
        // linking column has reduced cost -3 and must enter.
        let (result, prices) = crate::simplex::solve_lp_with_dual(&lp, &opts);
        assert_eq!(result.status, LpStatus::Optimal);
        assert_eq!(result.objective, (m - 3) as f64);
        assert_eq!(result.col_value[m], 1.);
        assert!(result.profile.dual_phase1_pivots > 0 && prices.is_some());

        // A distant opposite box would make the crash dual bound much
        // worse than zero. Reject it and refactor the original logical basis.
        lp.col_cost[m] = 0.;
        lp.col_ub[m] = 100. * m as f64;
        let one_pivot = DualSimplexOptions {
            max_iter: 1,
            ..opts
        };
        let result = solve_lp(&lp, &one_pivot);
        assert_eq!(
            (result.status, result.iterations),
            (LpStatus::MaxIterations, 1)
        );
        assert_eq!(result.profile.refactor_count, 2);
        assert!(result.primal_residual <= 1.);

        // At a feasible zero RHS the same logical basis is already optimal.
        lp.row_lb.fill(0.);
        lp.row_ub.fill(0.);
        let (result, prices) = crate::simplex::solve_lp_with_dual(&lp, &opts);
        assert_eq!((result.status, result.iterations), (LpStatus::Optimal, 0));
        assert!(prices.unwrap().iter().all(|&y| y == 0.));
    }

    #[test]
    fn crash_respects_row_order_bounds_and_pivot_floors() {
        // Row 1 is sparsest and claims column 0. Row 0 must then use the
        // structural singleton. The third row has only tiny, zero or fixed pivots.
        let matrix = SparseMatrix::from_csc(
            3,
            5,
            vec![0, 2, 3, 4, 5, 6],
            vec![0, 1, 0, 2, 2, 2],
            vec![1.0, 1.0, 1.0, 1e-12, 0.0, 1.0],
        );
        let lb = [0., 0., 0., 0., 1., -5., -1., -3.];
        let ub = [INF, INF, INF, INF, 1., -4., -1., -3.];
        let pivots = triangular_crash(
            &matrix,
            &lb,
            &ub,
            &[0.; 8],
            &[0., 0., 0., 0., 1.],
            1e-7,
            false,
        );
        assert_eq!(
            pivots.iter().map(|p| (p.row, p.column)).collect::<Vec<_>>(),
            [(1, 0), (0, 1)]
        );
        assert_eq!((pivots[1].slack_move, pivots[1].slack_bound), (-1, -4.0));
    }

    #[test]
    fn singular_candidate_discards_lu_repairs_and_restores_slacks() {
        let matrix = SparseMatrix::from_csc(2, 2, vec![0, 2, 4], vec![0, 1, 0, 1], vec![1.0; 4]);
        let mut factor = LuFactor::new(2);
        let mut base = [2, 3];
        let mut nonbase = [0, 1];
        let mut inverse = [0, 1, -1, -1];
        let pivots = [0, 1].map(|r| CrashPivot {
            row: r,
            column: r,
            slack_move: 0,
            slack_bound: -1.0,
        });
        assert!(!try_crash_basis(
            &matrix,
            &mut factor,
            &pivots,
            &mut base,
            &mut nonbase,
            &mut inverse,
            None
        ));
        assert_eq!((base, nonbase, inverse), ([2, 3], [0, 1], [0, 1, -1, -1]));
        assert_eq!(
            factor.build(&matrix, &mut base, &mut nonbase, &mut inverse),
            Ok(0)
        );
        let natural = triangular_crash(
            &matrix,
            &[0., 0., -1., -1.],
            &[INF, INF, -1., -1.],
            &[0.; 4],
            &[0.; 2],
            1e-7,
            false,
        );
        assert_eq!(natural.len(), 1);
    }

    #[test]
    fn ill_conditioned_unit_diagonal_chain_restarts_with_identity() {
        let m = 40;
        let mut entries: Vec<_> = (0..m).map(|r| (r, r, 1.0)).collect();
        entries.extend((1..m).map(|r| (r, r - 1, -2.0)));
        let mut rhs = vec![-1.0; m];
        rhs[0] = 1.0;
        let lp = make_lp(
            m,
            m,
            vec![0.0; m],
            vec![0.0; m],
            vec![INF; m],
            rhs.clone(),
            rhs,
            &entries,
        );
        let opts = DualSimplexOptions {
            enable_scaling: false,
            max_iter: 0,
            ..Default::default()
        };
        let start = solve_primal_lp(&lp, &opts);
        assert_eq!(start.profile.refactor_count, 2);
        assert_eq!(start.col_value, vec![0.0; m]);
        assert_eq!(start.primal_residual, 1.0);
    }

    #[test]
    fn primal_basic_feasible_lp() {
        // min -3 x0 - 2 x1 s.t. x0 + x1 <= 4, 2 x0 + x1 <= 6, x >= 0
        // Optimal: x0 = 2, x1 = 2, obj = -10
        let lp = make_lp(
            2,
            2,
            vec![-3.0, -2.0],
            vec![0.0, 0.0],
            vec![INF, INF],
            vec![-INF, -INF],
            vec![4.0, 6.0],
            &[(0, 0, 1.0), (0, 1, 1.0), (1, 0, 2.0), (1, 1, 1.0)],
        );
        let res = solve_primal_lp(&lp, &DualSimplexOptions::default());
        assert_eq!(res.status, LpStatus::Optimal);
        assert!((res.objective - (-10.0)).abs() < 1e-10);
        assert!(res.primal_residual < 1e-10);
        assert_matches_dual(&lp);
    }

    #[test]
    fn primal_phase1_required_lp() {
        // min 2 x0 + 3 x1 + x2
        // s.t. x0 + x1 + x2 = 10
        //      2 x0 + x1 >= 12
        //      x0, x1, x2 >= 0
        // Optimal: x0 = 6, x1 = 0, x2 = 4 -> obj = 16
        let lp = make_lp(
            2,
            3,
            vec![2.0, 3.0, 1.0],
            vec![0.0, 0.0, 0.0],
            vec![INF, INF, INF],
            vec![10.0, 12.0],
            vec![10.0, INF],
            &[
                (0, 0, 1.0),
                (0, 1, 1.0),
                (0, 2, 1.0),
                (1, 0, 2.0),
                (1, 1, 1.0),
            ],
        );
        let res = solve_primal_lp(&lp, &DualSimplexOptions::default());
        assert_eq!(res.status, LpStatus::Optimal);
        assert!((res.objective - 16.0).abs() < 1e-10);
        assert_matches_dual(&lp);
    }

    #[test]
    fn primal_infeasible_lp() {
        // x0 + x1 <= 2, x0 + x1 >= 5, x >= 0
        let lp = make_lp(
            2,
            2,
            vec![1.0, 1.0],
            vec![0.0, 0.0],
            vec![INF, INF],
            vec![-INF, 5.0],
            vec![2.0, INF],
            &[(0, 0, 1.0), (0, 1, 1.0), (1, 0, 1.0), (1, 1, 1.0)],
        );
        let res = solve_primal_lp(&lp, &DualSimplexOptions::default());
        assert_eq!(res.status, LpStatus::Infeasible);
        assert_matches_dual(&lp);
    }

    #[test]
    fn primal_unbounded_lp() {
        // min -x0 - 2 x1 s.t. x0 - x1 <= 1, x0, x1 >= 0
        let lp = make_lp(
            1,
            2,
            vec![-1.0, -2.0],
            vec![0.0, 0.0],
            vec![INF, INF],
            vec![-INF],
            vec![1.0],
            &[(0, 0, 1.0), (0, 1, -1.0)],
        );
        let res = solve_primal_lp(&lp, &DualSimplexOptions::default());
        assert_eq!(res.status, LpStatus::Unbounded);
        assert_matches_dual(&lp);
    }

    #[test]
    fn primal_free_ranged_fixed_vars() {
        // x0 free, x1 fixed at 3, x2 in [-2, 5]
        // s.t. 1 <= x0 + x1 - x2 <= 4, x0 + 2 x2 = 7
        // min x0 - 4 x2 + 2 x1
        let lp = make_lp(
            2,
            3,
            vec![1.0, 2.0, -4.0],
            vec![-INF, 3.0, -2.0],
            vec![INF, 3.0, 5.0],
            vec![1.0, 7.0],
            vec![4.0, 7.0],
            &[
                (0, 0, 1.0),
                (0, 1, 1.0),
                (0, 2, -1.0),
                (1, 0, 1.0),
                (1, 2, 2.0),
            ],
        );
        assert_matches_dual(&lp);
    }

    #[test]
    fn primal_warm_vertex_needs_one_pivot_and_exports_native_prices() {
        // Each row allows x_r + z_r <= 2, with identical costs on x_r and
        // z_r. All but the last row already bind at the crossover vertex.
        let m = 32;
        let n = 2 * m + 1;
        let scale: Vec<_> = (0..m)
            .map(|r| if r % 2 == 0 { 64.0 } else { 0.0625 })
            .collect();
        let entries: Vec<_> = (0..2 * m).map(|j| (j % m, j, scale[j % m])).collect();
        let mut lp = make_lp(
            m,
            n,
            vec![-2.0; n],
            vec![0.0; n],
            vec![INF; n],
            vec![-INF; m],
            scale.iter().map(|a| 2.0 * a).collect(),
            &entries,
        );
        // This neutral column distinguishes preserving an upper-side nonbasic
        // from silently reinitializing it at the more usual lower side.
        lp.col_cost[n - 1] = 0.0;
        lp.col_ub[n - 1] = 7.0;
        let vertex = WarmBasis {
            num_row: m,
            base_index: (0..m - 1).chain([n + m - 1]).rev().collect(),
            nonbase_index: (m - 1..n).chain(n..n + m - 1).collect(),
            nonbasic_move: (m - 1..n)
                .map(|j| if j == n - 1 { -1 } else { 1 })
                .chain(std::iter::repeat_n(1, m - 1))
                .collect(),
        };
        let expected_y: Vec<_> = scale.iter().map(|a| -2.0 / a).collect();
        for enable_scaling in [true, false] {
            let opts = DualSimplexOptions {
                enable_scaling,
                ..Default::default()
            };
            let cold = solve_primal_lp(&lp, &opts);
            assert_eq!((cold.status, cold.iterations), (LpStatus::Optimal, m));
            let mut basis = vertex.clone();
            // Reusing the returned optimum must require no further exchanges.
            for pivots in [1, 0] {
                let (result, y) = solve_primal_from_basis(&lp, &mut basis, &opts, None);
                assert_eq!(
                    (result.status, result.iterations),
                    (LpStatus::Optimal, pivots)
                );
                assert_eq!(result.objective, -4.0 * m as f64);
                assert_eq!((result.primal_residual, result.dual_residual), (0.0, 0.0));
                assert_eq!(result.col_value[n - 1], 7.0);
                let y = y.unwrap();
                assert_eq!(y, expected_y);
                crate::ipm_form::verify_primal_dual(
                    &lp,
                    &result.col_value,
                    &y,
                    &vec![0.0; n],
                    result.objective,
                    &Default::default(),
                )
                .unwrap();
            }
        }
    }

    #[test]
    fn primal_warm_infeasible_vertex_recovers_in_phase_one() {
        // x + z = 3. With x basic and z at its upper bound, x starts at -1.
        // Feasibility requires z to enter and x to leave at its lower bound.
        let lp = make_lp(
            1,
            2,
            vec![1.0, 0.0],
            vec![0.0; 2],
            vec![INF, 4.0],
            vec![3.0],
            vec![3.0],
            &[(0, 0, 1.0), (0, 1, 1.0)],
        );
        let mut basis = WarmBasis {
            num_row: 1,
            base_index: vec![0],
            nonbase_index: vec![2, 1],
            nonbasic_move: vec![0, -1],
        };
        let (result, y) = solve_primal_from_basis(&lp, &mut basis, &Default::default(), None);
        assert_eq!((result.status, result.iterations), (LpStatus::Optimal, 1));
        assert_eq!(result.col_value, [0.0, 3.0]);
        assert_eq!(y.unwrap(), [0.0]);
        assert_eq!(basis.base_index, [1]);
        assert_eq!(basis.nonbase_index, [2, 0]);
        assert_eq!(basis.nonbasic_move, [0, 1]);
    }

    #[test]
    fn primal_warm_withholds_prices_when_scaled_pricing_misses_an_original_violation() {
        // Equilibration shrinks x's improving cost below the pricing tolerance.
        // In original units the same lower-side reduced cost fails the certificate.
        let lp = make_lp(
            2,
            2,
            vec![-4e-7, 0.0],
            vec![0.0; 2],
            vec![INF; 2],
            vec![-INF; 2],
            vec![64.0, 1.0],
            &[(0, 0, 64.0), (1, 1, 0.0625)],
        );
        let mut basis = WarmBasis {
            num_row: 2,
            base_index: vec![2, 3],
            nonbase_index: vec![0, 1],
            nonbasic_move: vec![1, 1],
        };
        let (result, y) = solve_primal_from_basis(&lp, &mut basis, &Default::default(), None);
        assert_eq!(
            (result.status, result.iterations, y),
            (LpStatus::NumericalError, 0, None)
        );
        assert_eq!(result.dual_residual, 4e-7);
        assert_eq!(basis.base_index, [2, 3]);
    }

    #[test]
    fn primal_warm_recomputes_basic_value_after_cancelling_bound_flip() {
        // Initially b = t + 1 rounds to t. Flipping t to zero by subtraction
        // gives b = 0, although a solve from the new bounds gives b = 1.
        let lp = make_lp(
            1,
            3,
            vec![0., 1., 0.],
            vec![-INF, 0., 1.],
            vec![INF, 2f64.powi(54), 1.],
            vec![0.],
            vec![0.],
            &[(0, 0, 1.), (0, 1, -1.), (0, 2, -1.)],
        );
        let mut basis = WarmBasis {
            num_row: 1,
            base_index: vec![0],
            nonbase_index: vec![3, 1, 2],
            nonbasic_move: vec![0, -1, 0],
        };
        let opts = DualSimplexOptions {
            enable_scaling: false,
            ..Default::default()
        };
        let (result, prices) = solve_primal_from_basis(&lp, &mut basis, &opts, None);
        assert_eq!(result.status, LpStatus::Optimal);
        assert_eq!(result.col_value, [1., 0., 1.]);
        assert_eq!(prices.unwrap(), [0.]);
        assert_eq!(result.profile.basis_pivots, 0);
        assert!(result.primal_residual <= 1e-8 && result.dual_residual <= 1e-8);
    }

    #[test]
    fn primal_warm_repairs_singular_structural_basis_after_ft_failure() {
        // The tableau pivot is 5e-7, but the entering column has an absolute
        // LU pivot of 5e-11. Both the FT update and the fresh build reject it.
        let lp = make_lp(
            3,
            3,
            vec![0., -2., -1.],
            vec![0.; 3],
            vec![INF, 1., 1.],
            vec![0., -INF, -INF],
            vec![0., INF, INF],
            &[(0, 0, 1e-4), (0, 1, 5e-11), (0, 2, -1.)],
        );
        let mut basis = WarmBasis {
            num_row: 3,
            base_index: vec![0, 4, 5],
            nonbase_index: vec![3, 1, 2],
            nonbasic_move: vec![0, 1, 1],
        };
        let opts = DualSimplexOptions {
            enable_scaling: false,
            primal_tol: 1e-12,
            max_iter: 16,
            ..Default::default()
        };
        let (result, prices) = solve_primal_from_basis(&lp, &mut basis, &opts, None);
        assert_eq!(result.status, LpStatus::Optimal);
        assert_eq!(result.objective, -3.);
        assert_eq!(result.col_value[1..], [1., 1.]);
        assert_eq!(prices.unwrap(), [0.; 3]);
        assert!(result.profile.basis_pivots > 0 && result.profile.refactor_count >= 3);
        assert!(result.primal_residual <= 1e-8 && result.dual_residual <= 1e-8);
    }

    #[test]
    fn primal_warm_reprices_after_tiny_blocker() {
        // x has the best price, but cannot yet reach its upper bound. Moving y
        // first creates enough room for x without pivoting on 5e-11.
        let lp = make_lp(
            2,
            2,
            vec![-2., -1.],
            vec![0.; 2],
            vec![1.; 2],
            vec![-INF; 2],
            vec![0., INF],
            &[(0, 0, 5e-11), (0, 1, -1.)],
        );
        let mut basis = WarmBasis {
            num_row: 2,
            base_index: vec![2, 3],
            nonbase_index: vec![0, 1],
            nonbasic_move: vec![1, 1],
        };
        let opts = DualSimplexOptions {
            enable_scaling: false,
            primal_tol: 1e-12,
            ..Default::default()
        };
        let (result, prices) = solve_primal_from_basis(&lp, &mut basis, &opts, None);
        assert_eq!(result.status, LpStatus::Optimal);
        assert_eq!(result.col_value, [1., 1.]);
        assert_eq!(prices.unwrap(), [0.; 2]);
        assert_eq!(result.objective, -3.);
        assert!(result.primal_residual <= 1e-8 && result.dual_residual <= 1e-8);
    }

    #[test]
    fn primal_and_dual_simplex_repair_tall_warm_basis_in_original_units() {
        let rows = 31_931;
        let mut entries = vec![(0, 0, 1.), (1, 0, 1.), (0, 1, 1.)];
        entries.extend((2..rows).map(|r| (r, 0, 0.5)));
        let mut lower = vec![-INF; rows];
        let mut upper = vec![3.; rows];
        (lower[0], upper[0]) = (1., 1.);
        for delta in [0., 2f64.powi(-42)] {
            let mut coefficients = entries.clone();
            coefficients.push((1, 1, 1. + delta));
            let lp = make_lp(
                rows,
                3,
                vec![0., 1., 0.],
                vec![2., -INF, 0.],
                vec![2., -1., 7.],
                lower.clone(),
                upper.clone(),
                &coefficients,
            );
            let mut basic: Vec<_> = (3..3 + rows).collect();
            basic[..2].copy_from_slice(&[0, 1]);
            let start = WarmBasis {
                num_row: rows,
                base_index: basic,
                nonbase_index: vec![3, 4, 2],
                nonbasic_move: vec![0, 1, -1],
            };
            for scaled in [false, true] {
                let opts = DualSimplexOptions {
                    enable_scaling: scaled,
                    ..Default::default()
                };
                for solve in [
                    solve_primal_from_basis,
                    crate::simplex::solve_dual_from_basis,
                ] {
                    let mut basis = start.clone();
                    let (result, prices) = solve(&lp, &mut basis, &opts, None);
                    assert_eq!(result.status, LpStatus::Optimal);
                    assert!(result.profile.refactor_count >= 2);
                    assert!(valid_primal_vertex(&lp, &basis));
                    assert_eq!(result.col_value, [2., -1., 7.]);
                    assert_eq!(result.objective, -1.);
                    assert!(result.primal_residual <= 1e-8 && result.dual_residual <= 1e-8);
                    let y = prices.unwrap();
                    assert!((y[0] + (1. + delta) * y[1] - 1.).abs() <= 1e-8);
                }
            }
        }
    }

    #[test]
    fn primal_warm_rejects_invalid_and_interrupted_starts_atomically() {
        let lp = make_lp(
            1,
            2,
            vec![-1.0, 0.0],
            vec![0.0; 2],
            vec![INF; 2],
            vec![-INF],
            vec![2.0],
            &[(0, 0, 1.0)],
        );
        let canceled = AtomicBool::new(true);
        for (basic, nonbasic, moves, max_iter, cancel, status) in [
            (2, [0, 2], [1, 1], 10, None, LpStatus::NumericalError),
            (2, [0, 1], [1, -1], 10, None, LpStatus::NumericalError),
            (2, [0, 1], [1, 1], 10, Some(&canceled), LpStatus::TimeLimit),
            (2, [0, 1], [1, 1], 1, None, LpStatus::MaxIterations),
        ] {
            let mut basis = WarmBasis {
                num_row: 1,
                base_index: vec![basic],
                nonbase_index: nonbasic.to_vec(),
                nonbasic_move: moves.to_vec(),
            };
            let opts = DualSimplexOptions {
                max_iter,
                ..Default::default()
            };
            let (result, y) = solve_primal_from_basis(&lp, &mut basis, &opts, cancel);
            assert_eq!((result.status, y), (status, None));
            assert_eq!(basis.base_index, [basic]);
            assert_eq!(basis.nonbase_index, nonbasic);
            assert_eq!(basis.nonbasic_move, moves);
        }
    }

    #[test]
    fn primal_native_row_duals_certify_original_stationarity_and_objective() {
        // Both rows bind, x is free and z attains its upper bound. Their
        // different coefficient scales make exporting a scaled price visible.
        let mut lp = make_lp(
            2,
            3,
            vec![4.0, -1.0, -3.0],
            vec![-INF, 0.0, 0.0],
            vec![INF, INF, 2.0],
            vec![128.0, -INF],
            vec![INF, 0.25],
            &[
                (0, 0, 64.0),
                (1, 1, 1.0 / 16.0),
                (0, 2, 32.0),
                (1, 2, 1.0 / 32.0),
            ],
        );
        lp.obj_offset = 9.0;
        for enable_scaling in [true, false] {
            let opts = DualSimplexOptions {
                enable_scaling,
                ..Default::default()
            };
            let (result, dual) = solve_primal_with_dual(&lp, &opts);
            assert_eq!(result.status, LpStatus::Optimal);
            assert_eq!(result.col_value, [1.0, 3.0, 2.0]);
            let y = dual.unwrap();
            assert_eq!(y, [1.0 / 16.0, -16.0]);
            let mut rc = lp.col_cost.clone();
            for (j, reduced) in rc.iter_mut().enumerate() {
                for k in lp.a_start[j]..lp.a_start[j + 1] {
                    *reduced -= lp.a_value[k] * y[lp.a_index[k]];
                }
            }
            assert_eq!(rc, [0.0, 0.0, -4.5]);
            let dual_obj =
                lp.obj_offset + lp.row_lb[0] * y[0] + lp.row_ub[1] * y[1] + lp.col_ub[2] * rc[2];
            assert_eq!((dual_obj, result.objective), (4.0, 4.0));
            crate::ipm_form::verify_primal_dual(
                &lp,
                &result.col_value,
                &y,
                &rc,
                result.objective,
                &Default::default(),
            )
            .unwrap();
        }
    }

    #[test]
    fn primal_native_row_duals_cover_empty_and_nonoptimal_exits() {
        let opts = DualSimplexOptions::default();
        let mut lp = make_lp(1, 0, vec![], vec![], vec![], vec![-1.0], vec![1.0], &[]);
        let (result, y) = solve_primal_with_dual(&lp, &opts);
        assert_eq!((result.status, y), (LpStatus::Optimal, Some(vec![0.0])));
        lp.row_lb[0] = 1.0;
        let (result, y) = solve_primal_with_dual(&lp, &opts);
        assert_eq!((result.status, y), (LpStatus::Infeasible, None));
        let mut lp = make_lp(0, 1, vec![-1.0], vec![0.0], vec![1.0], vec![], vec![], &[]);
        let (result, y) = solve_primal_with_dual(&lp, &opts);
        assert_eq!((result.status, y), (LpStatus::Optimal, Some(vec![])));
        lp.col_ub[0] = INF;
        let (result, y) = solve_primal_with_dual(&lp, &opts);
        assert_eq!((result.status, y), (LpStatus::Unbounded, None));
        let opts = DualSimplexOptions {
            deadline: Some(Instant::now()),
            ..opts
        };
        let (result, y) = solve_primal_with_dual(&lp, &opts);
        assert_eq!((result.status, y), (LpStatus::TimeLimit, None));
    }

    #[test]
    fn primal_phase_two_multi_flip_crosses_boxed_basics_without_pivots() {
        // Each row has 0 <= 2x + z <= 1. Flipping x or z alone is
        // blocked. Flipping both moves the basic slack from 0 to -1.
        let rows = 8;
        let entries: Vec<_> = (0..rows)
            .flat_map(|r| [(r, 2 * r, 2.0), (r, 2 * r + 1, 1.0)])
            .collect();
        let lp = make_lp(
            rows,
            2 * rows,
            [-1.0, 1.0].repeat(rows),
            [0.0, -1.0].repeat(rows),
            [1.0, 0.0].repeat(rows),
            vec![0.0; rows],
            vec![1.0; rows],
            &entries,
        );
        // Neither attempt scales or crashes. Rebuilding after every exchange
        // makes the pivot count observable independently of the flip count.
        let opts = DualSimplexOptions {
            enable_scaling: false,
            refactor_freq: 1,
            ..Default::default()
        };
        let (batch, y) = solve_primal_with_dual(&lp, &opts);
        let single = solve_attempt(&lp, &opts, true, 0, Default::default(), Instant::now());
        for result in [&batch, &single] {
            assert_eq!(result.status, LpStatus::Optimal);
            assert_eq!(result.col_value, [1.0, -1.0].repeat(rows));
            assert_eq!(result.objective, -(2.0 * rows as f64));
            assert_eq!((result.primal_residual, result.dual_residual), (0.0, 0.0));
        }
        assert_eq!(batch.profile.bfrt_ftrans, 0);
        assert_eq!(batch.profile.refactor_count - 1, 0);
        assert_eq!(single.profile.refactor_count - 1, rows);
        assert_eq!(y.unwrap(), vec![0.0; rows]);

        // Permuting the logical basis makes the aggregate displacement require
        // an actual FTRAN. Both variables per row must still flip together.
        let mut basis = WarmBasis {
            num_row: rows,
            base_index: (lp.num_col..lp.num_col + rows).rev().collect(),
            nonbase_index: (0..lp.num_col).collect(),
            nonbasic_move: [1, -1].repeat(rows),
        };
        let (warm, y) = solve_primal_from_basis(&lp, &mut basis, &opts, None);
        assert_eq!(warm.status, LpStatus::Optimal);
        assert_eq!(warm.col_value, batch.col_value);
        assert_eq!(warm.profile.bfrt_ftrans, 1);
        assert_eq!(warm.profile.refactor_count, 1);
        assert_eq!(basis.nonbasic_move, [-1, 1].repeat(rows));
        assert_eq!(y.unwrap(), vec![0.0; rows]);

        let limited = DualSimplexOptions {
            max_iter: 2,
            ..opts
        };
        let (partial, y) = solve_primal_with_dual(&lp, &limited);
        assert_eq!(
            (partial.status, partial.iterations, y),
            (LpStatus::MaxIterations, 2, None)
        );
        assert_eq!(partial.objective, -2.0);
        assert_eq!(partial.primal_residual, 0.0);
    }

    #[test]
    fn primal_phase_two_rejects_joint_flip_at_shared_blocker() {
        let lp = make_lp(
            1,
            2,
            vec![-2.0, -1.0],
            vec![0.0; 2],
            vec![1.0; 2],
            vec![-INF],
            vec![1.5],
            &[(0, 0, 1.0), (0, 1, 1.0)],
        );
        let (result, y) = solve_primal_with_dual(&lp, &Default::default());
        assert_eq!(result.status, LpStatus::Optimal);
        assert_eq!(result.col_value, [1.0, 0.5]);
        assert_eq!(result.objective, -2.5);
        assert_eq!(y.unwrap(), [-1.0]);
    }

    #[test]
    fn primal_phase_two_multi_flip_moves_structural_basic_to_opposite_bound() {
        // The crash basis uses 8b in the equality. Both improving nonbasics
        // flip and move b across its entire box under that same non-unit basis.
        let lp = make_lp(
            2,
            3,
            vec![4.0, -2.0, 8.0],
            vec![0.0, 0.0, -1.0],
            vec![1.0, 1.0, 0.0],
            vec![8.0, -INF],
            vec![8.0, 2.0],
            &[
                (0, 0, 8.0),
                (0, 1, 16.0),
                (1, 1, 1.0),
                (0, 2, 8.0),
                (1, 2, 1.0),
            ],
        );
        let opts = DualSimplexOptions {
            enable_scaling: false,
            ..Default::default()
        };
        let (result, y) = solve_primal_with_dual(&lp, &opts);
        assert_eq!(result.status, LpStatus::Optimal);
        assert_eq!(result.col_value, [0.0, 1.0, -1.0]);
        assert_eq!(result.objective, -10.0);
        assert_eq!(result.profile.refactor_count, 1);
        assert_eq!(result.profile.bfrt_ftrans, 1);
        assert_eq!(y.unwrap(), [0.5, 0.0]);
    }

    #[test]
    fn primal_phase_two_flip_rhs_preserves_small_blocker_after_cancellation() {
        let large = 2.0_f64.powi(54);
        let m = 16_384;
        let matrix = SparseMatrix::from_csc(
            m,
            3,
            vec![0, 1, 2, 3],
            vec![m - 1; 3],
            vec![large, 1.0, -large],
        );
        let mut sums = Vec::new();
        let mut rhs = SparseVec::new(m);
        for bound in [1.0, -1.0] {
            let flips = [(0, bound), (1, bound), (2, bound)];
            assert!(collect_flip_displacement(
                &matrix,
                &[0, 1, 2],
                &[0.0; 3],
                &flips,
                &mut sums,
                &mut rhs
            ));
            assert_eq!(rhs.count, 1);
            assert_eq!(rhs.array[m - 1], -bound);
            assert_eq!(sums.len(), 1);
        }
    }

    #[test]
    fn primal_bound_flipping_lp() {
        // Many bounded variables with negative costs and loose capacity so bound flips dominate.
        let n = 20;
        let mut triplets = Vec::new();
        for c in 0..n {
            triplets.push((0, c, 1.0));
        }
        let lp = make_lp(
            1,
            n,
            (0..n).map(|c| -((c + 1) as f64)).collect(),
            vec![0.0; n],
            vec![1.0; n],
            vec![-INF],
            vec![12.5],
            &triplets,
        );
        assert_matches_dual(&lp);
    }

    #[test]
    fn primal_degenerate_lp_perturbation_and_unperturbation() {
        // Classic highly degenerate LP (Beale-style / multiple zero-RHS constraints).
        let m = 12;
        let n = 20;
        let mut triplets = Vec::new();
        let mut row_lb = vec![-INF; m];
        let mut row_ub = vec![0.0; m];
        for r in 0..m {
            for c in 0..n {
                let coeff = (((r * 7 + c * 13) % 11) as f64) - 5.0;
                if coeff != 0.0 {
                    triplets.push((r, c, coeff));
                }
            }
            if r < 4 {
                row_lb[r] = 0.0;
                row_ub[r] = 0.0;
            } else {
                row_ub[r] = if r % 2 == 0 { 0.0 } else { 1.0 };
            }
        }
        let lp = make_lp(
            m,
            n,
            (0..n)
                .map(|c| if c % 3 == 0 { -1.0 } else { 0.5 })
                .collect(),
            vec![0.0; n],
            vec![5.0; n],
            row_lb,
            row_ub,
            &triplets,
        );
        assert_matches_dual(&lp);
    }

    #[test]
    fn primal_reprices_a_tiny_blocker_after_fresh_lu() {
        // The second column is stable on a fresh LU but below the floor
        // for an updated LU. Flipping it to its upper bound violates row 1.
        let coeff = 2.0_f64.powi(-31);
        let lp = make_lp(
            2,
            2,
            vec![-2.0, -1.0],
            vec![0.0; 2],
            vec![INF, 4.0 / coeff],
            vec![-INF; 2],
            vec![1.0; 2],
            &[(0, 0, 1.0), (1, 1, coeff)],
        );
        let opts = DualSimplexOptions {
            enable_scaling: false,
            ..Default::default()
        };
        let result = solve_primal_lp(&lp, &opts);
        assert_eq!(result.status, LpStatus::Optimal);
        assert_eq!(result.col_value, [1.0, 1.0 / coeff]);
        assert_eq!((result.primal_residual, result.dual_residual), (0.0, 0.0));
        assert_eq!(result.iterations, 2);
        assert!(result.profile.refactor_count >= 3);
    }

    #[test]
    fn primal_unscaled_restart_recovers_and_shares_iteration_budget() {
        // The large inactive row and fixed column hide the only blocker
        // for x in scaled coordinates. An independent pivot is spent first.
        let small = 2.0_f64.powi(-15);
        let large = 2.0_f64.powi(26);
        let lp = make_lp(
            3,
            3,
            vec![-1.0, 0.0, -2.0],
            vec![0.0; 3],
            vec![INF, 0.0, INF],
            vec![-INF; 3],
            vec![1.0, INF, 1.0],
            &[(0, 0, small), (1, 0, large), (0, 1, large), (2, 2, 1.0)],
        );
        let mut opts = DualSimplexOptions {
            method: SimplexMethod::Primal,
            ..Default::default()
        };
        let scaled = solve_attempt(
            &lp,
            &opts,
            false,
            0,
            SimplexProfile::default(),
            Instant::now(),
        );
        assert_eq!(
            (scaled.status, scaled.iterations),
            (LpStatus::NumericalError, 1)
        );
        // Initial slacks, fresh LU after the first pivot, then stronger Markowitz.
        assert_eq!(scaled.profile.refactor_count, 3);
        let result = solve_lp(&lp, &opts);
        assert_eq!((result.status, result.iterations), (LpStatus::Optimal, 3));
        assert_eq!(result.col_value, [1.0 / small, 0.0, 1.0]);
        assert_eq!(result.objective, -1.0 / small - 2.0);
        assert_eq!((result.primal_residual, result.dual_residual), (0.0, 0.0));
        let (native, y) = solve_primal_with_dual(&lp, &opts);
        assert_eq!((native.status, native.iterations), (LpStatus::Optimal, 3));
        assert_eq!(y.unwrap(), [-1.0 / small, 0.0, -2.0]);
        opts.max_iter = 2;
        let limited = solve_lp(&lp, &opts);
        assert_eq!(
            (limited.status, limited.iterations),
            (LpStatus::MaxIterations, 2)
        );
        let (native, y) = solve_primal_with_dual(&lp, &opts);
        assert_eq!(
            (native.status, native.iterations, y),
            (LpStatus::MaxIterations, 2, None)
        );
    }

    #[test]
    fn primal_dropped_blocker_cannot_certify_a_ray_or_infeasibility() {
        let mut lp = make_lp(
            1,
            1,
            vec![-1.0],
            vec![0.0],
            vec![INF],
            vec![-INF],
            vec![1.0],
            &[(0, 0, 2.0_f64.powi(-50))],
        );
        let opts = DualSimplexOptions {
            enable_scaling: false,
            ..Default::default()
        };
        for lower in [-INF, 1.0] {
            lp.row_lb[0] = lower;
            let result = solve_primal_lp(&lp, &opts);
            assert_eq!(result.status, LpStatus::NumericalError);
            assert_eq!(result.profile.refactor_count, 3);
        }
    }

    #[test]
    fn primal_tied_zero_steps_release_the_fixed_basic_first() {
        // Each column has its own zero capacity. A final equality fixes
        // their sum at zero, and its multiplier prices every column at once.
        let n = 40;
        let entries: Vec<_> = (0..n).flat_map(|c| [(c, c, 1.0), (n, c, 1.0)]).collect();
        let mut lower = vec![-INF; n];
        lower.push(0.0);
        let lp = make_lp(
            n + 1,
            n,
            vec![-1.; n],
            vec![0.; n],
            vec![INF; n],
            lower,
            vec![0.; n + 1],
            &entries,
        );
        let mut basis = WarmBasis {
            num_row: n + 1,
            base_index: (n..=2 * n).collect(),
            nonbase_index: (0..n).collect(),
            nonbasic_move: vec![1; n],
        };
        let opts = DualSimplexOptions {
            primal_tol: 1e-9,
            dual_tol: 1e-9,
            ..Default::default()
        };
        let (result, y) = solve_primal_from_basis(&lp, &mut basis, &opts, None);
        assert_eq!((result.status, result.iterations), (LpStatus::Optimal, 1));
        assert_eq!(result.col_value, vec![0.; n]);
        assert_eq!(
            (
                result.objective,
                result.primal_residual,
                result.dual_residual
            ),
            (0., 0., 0.)
        );
        assert_eq!(y.unwrap()[n], -1.0);
        assert_eq!(
            solve_primal_from_basis(&lp, &mut basis, &opts, None)
                .0
                .iterations,
            0
        );
    }

    #[test]
    fn primal_stalled_degenerate_rows_restore_exact_bounds() {
        // A run of zero-length pivots triggers outward relaxation. Every
        // structural variable must return to exactly zero at termination.
        let n = 48;
        let entries: Vec<_> = (0..n).map(|r| (r, r, 1.0)).collect();
        let lp = make_lp(
            n,
            n,
            vec![-1.0; n],
            vec![0.0; n],
            vec![INF; n],
            vec![-INF; n],
            vec![0.0; n],
            &entries,
        );
        let result = solve_primal_lp(&lp, &Default::default());
        assert_eq!(result.status, LpStatus::Optimal);
        assert_eq!(result.iterations, n);
        assert_eq!(result.col_value, vec![0.0; n]);
        assert_eq!(
            (
                result.objective,
                result.primal_residual,
                result.dual_residual
            ),
            (0.0, 0.0, 0.0)
        );

        // Stop while the working bounds are relaxed. The original LP forces
        // every column to zero even though the basis is only partly optimized.
        let opts = DualSimplexOptions {
            max_iter: 20,
            ..Default::default()
        };
        let limited = solve_primal_lp(&lp, &opts);
        assert_eq!(
            (limited.status, limited.iterations),
            (LpStatus::MaxIterations, 20)
        );
        assert_eq!(limited.col_value, vec![0.0; n]);
        assert_eq!((limited.objective, limited.primal_residual), (0.0, 0.0));
    }

    #[test]
    fn overlapping_zero_capacity_rows_finish_on_exact_bounds() {
        // Each column consumes four different resources of capacity zero.
        // The origin is the unique feasible point, with many possible bases.
        let m = 160;
        let n = 4 * m;
        let mut state = 2022u64;
        let mut entries = Vec::with_capacity(4 * n);
        for c in 0..n {
            let mut rows = [usize::MAX; 4];
            for k in 0..4 {
                loop {
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                    let r = (state >> 32) as usize % m;
                    if !rows[..k].contains(&r) {
                        rows[k] = r;
                        break;
                    }
                }
            }
            rows.sort_unstable();
            entries.extend(rows.map(|r| (r, c, 1.0)));
        }
        let model = make_lp(
            m,
            n,
            vec![-1.0; n],
            vec![0.0; n],
            vec![INF; n],
            vec![-INF; m],
            vec![0.0; m],
            &entries,
        );
        // Perturbing just the original basic variables took 398 iterations.
        let opts = DualSimplexOptions {
            max_iter: 250,
            ..Default::default()
        };
        let result = solve_primal_lp(&model, &opts);
        assert_eq!(result.status, LpStatus::Optimal);
        assert_eq!((result.objective, result.primal_residual), (0.0, 0.0));
        assert!(result.dual_residual <= opts.dual_tol);
        assert_eq!(result.col_value, vec![0.0; n]);
    }

    #[test]
    fn primal_warm_tiny_prices_escape_zero_capacity_chains() {
        // Each chain has six successively blocking rows at the origin. One
        // shared capacity row prices all 41 heads, but loses the zero-step
        // Harris ties to the larger coefficients of the individual blockers.
        let chains = 41;
        let depth = 6;
        let n = chains * depth;
        let mut entries = Vec::new();
        let mut costs = vec![0.; n];
        for (j, cost) in costs.iter_mut().enumerate() {
            entries.push((j, j, 1.));
            if j % depth == 0 {
                *cost = -2e-6;
                entries.push((n, j, 0.25));
            } else {
                entries.push((j - 1, j, -1.));
            }
        }
        let lp = make_lp(
            n + 1,
            n,
            costs,
            vec![0.; n],
            vec![INF; n],
            vec![-INF; n + 1],
            vec![0.; n + 1],
            &entries,
        );
        let mut basis = WarmBasis {
            num_row: n + 1,
            base_index: (n..=2 * n).collect(),
            nonbase_index: (0..n).collect(),
            nonbasic_move: vec![1; n],
        };
        let opts = DualSimplexOptions {
            max_iter: 200,
            primal_tol: 1e-8,
            dual_tol: 1e-8,
            enable_scaling: false,
            ..Default::default()
        };
        let (result, prices) = solve_primal_from_basis(&lp, &mut basis, &opts, None);
        assert_eq!(result.status, LpStatus::Optimal, "{:?}", result.profile);
        assert!(result.profile.bound_perturbations > 0);
        assert!(result.profile.degenerate_pivots >= 64 && result.profile.basis_pivots < 200);
        assert!(result.primal_residual <= 1e-8 && result.dual_residual <= 1e-8);
        assert_eq!(result.col_value, vec![0.; n]);
        assert!(prices.is_some());
        let (polished, _) = solve_primal_from_basis(&lp, &mut basis, &opts, None);
        assert_eq!(
            (polished.status, polished.iterations),
            (LpStatus::Optimal, 0)
        );
    }

    #[test]
    fn primal_warm_rhs_keeps_upper_sides_when_a_fixed_row_blocks_the_shift() {
        // The last boxed nonbasic is at its upper bound and fixed there by
        // an equality. Moving it outward makes the equality logical infeasible.
        let n = 96;
        let entries: Vec<_> = (0..n).map(|i| (i, i, 1.)).collect();
        let mut cost = vec![2e-6; n];
        cost[n - 1] = 0.;
        let mut row_upper = vec![INF; n];
        row_upper[n - 1] = 3.;
        let lp = make_lp(
            n,
            n,
            cost,
            vec![0.; n],
            vec![3.; n],
            vec![3.; n],
            row_upper,
            &entries,
        );
        let mut basis = WarmBasis {
            num_row: n,
            base_index: (n..2 * n).collect(),
            nonbase_index: (0..n).collect(),
            nonbasic_move: vec![-1; n],
        };
        let (result, y) = solve_primal_from_basis(&lp, &mut basis, &Default::default(), None);
        assert_eq!(result.status, LpStatus::Optimal);
        assert_eq!(result.profile.bound_perturbations, 1);
        assert_eq!(result.profile.primal_phase1_pivots, 0);
        assert_eq!(result.col_value, vec![3.; n]);
        assert_eq!((result.primal_residual, result.dual_residual), (0., 0.));
        assert!(y.is_some());
        let slot = basis
            .nonbase_index
            .iter()
            .position(|&j| j == n - 1)
            .unwrap();
        assert_eq!(basis.nonbasic_move[slot], -1);
    }

    #[test]
    fn outward_relaxation_escalates_at_large_bounds_and_preserves_infinity() {
        let bound = 1e15;
        let mut previous = (bound, bound);
        for scale in BOUND_SHIFT_FACTORS {
            let relaxed = outward_bounds(bound, bound, 1e-5, scale, 0.5);
            assert!(relaxed.0 < previous.0 && relaxed.1 > previous.1);
            previous = relaxed;
            assert_eq!(outward_bounds(-INF, INF, 1e-5, scale, 1.0), (-INF, INF));
        }
    }

    #[test]
    fn harris_and_ordered_cleanup_resolve_zero_steps_in_both_row_orders() {
        let mut column = SparseVec::new(3);
        column.copy_from_slice(&[2.0, 5.0, 1e-11]);
        // The largest stable pivot is in row 1. The smallest basic variable
        // is in row 2 but its pivot is below the stability floor.
        for _ in 0..2 {
            for phase_one in [false, true] {
                for (bland, expected) in [(false, 1), (true, 0)] {
                    assert!(matches!(
                        harris_primal_ratio_test(&column, 1.0, INF, &[0.0; 3], &[1, 2, 0],
                            &[0.0; 3], &[INF; 3], 1e-7, 1e-9, phase_one, bland),
                        PrimalRatioResult::Pivot {row, ..} if row == expected
                    ));
                }
            }
            column.index[..column.count].reverse();
        }
        assert_eq!(
            bland_entering(
                &[-1, 2, 1, 0],
                &[-9.0, -5.0, 3.0],
                &[1, 1, NONBASIC_MOVE_FREE],
                1e-7
            ),
            Some((2, -1.0))
        );
    }

    #[test]
    fn devex_propagates_corrected_norms_and_resets_unreliable_weights() {
        let inverse = [0, 1, -1];
        let mut input = SparseVec::new(1);
        input.set_unit(0);
        for (coefficient, stored, norm_sq, pivots, expected) in [
            (2.0, 1.0, 1.0, 0, Some([1.0, 4.0])),
            (2.0, 1.0, 9.0, 0, Some([9.0, 36.0])),
            (2.0, 16.0, 1.0, 25, None),
            (2e6, 1.0, 1.0, 0, None),
        ] {
            let mut matrix =
                SparseMatrix::from_csc(1, 2, vec![0, 1, 2], vec![0, 0], vec![1.0, coefficient]);
            matrix.rebuild_partition(&inverse);
            let mut row = PrimalRow::new(2);
            matrix.collect_primal_row(&input, &inverse, &mut row);
            let mut weights = [stored, 1.0];
            let mut dual = [0.0; 2];
            assert_eq!(
                update_dual_and_devex(
                    &mut dual,
                    &mut weights,
                    &mut row,
                    0,
                    0.5,
                    0.0,
                    1.0,
                    norm_sq,
                    pivots,
                    |_| {},
                ),
                expected.is_some()
            );
            assert_eq!(dual, [-0.5, -0.5 * coefficient]);
            if let Some(expected_weights) = expected {
                assert_eq!(weights, expected_weights);
            }
        }
    }

    #[test]
    fn fused_update_matches_separate_dual_and_devex_passes() {
        let inverse = [0, 1, 2, 3, -1];
        let mut input = SparseVec::new(1);
        input.set_unit(0);
        for (large, ref_pivots) in [(3.0, 0), (3e7, 0), (3.0, DEVEX_FRAMEWORK_LIMIT)] {
            let coefficients = [large, -1.75, TINY, 2.125];
            let mut matrix = SparseMatrix::from_csc(
                1,
                4,
                vec![0, 1, 2, 3, 4],
                vec![0; 4],
                coefficients.to_vec(),
            );
            matrix.rebuild_partition(&inverse);
            let mut row = PrimalRow::new(4);
            for theta in [0.0, -0.0, -0.375] {
                let mut dual = [-0.0, 1.0, 2.0, -5.25];
                let mut weights = [5.0, 1.25, 3.0, 4.0];
                let mut expected_dual = dual;
                let mut expected_weights = weights;
                let pivot = 2.125;
                let inv = 1.0 / pivot;
                for i in [0, 1, 3] {
                    if theta != 0.0 {
                        expected_dual[i] -= theta * coefficients[i];
                    }
                }
                expected_dual[3] = -theta - 1.0;
                let mut valid = ref_pivots < DEVEX_FRAMEWORK_LIMIT;
                for i in [0, 1, 3] {
                    if !valid {
                        break;
                    }
                    let ratio = if i == 3 { inv } else { coefficients[i] * inv };
                    let estimated = ratio * ratio * 2.5;
                    valid = estimated < MAX_DEVEX_WEIGHT;
                    expected_weights[i] = if i == 3 {
                        estimated.max(1.0)
                    } else {
                        f64::max(weights[i], estimated)
                    };
                }
                matrix.collect_primal_row(&input, &inverse, &mut row);
                assert_eq!(
                    update_dual_and_devex(
                        &mut dual,
                        &mut weights,
                        &mut row,
                        3,
                        theta,
                        1.0,
                        pivot,
                        2.5,
                        ref_pivots,
                        |_| {},
                    ),
                    valid
                );
                assert_eq!(dual.map(f64::to_bits), expected_dual.map(f64::to_bits));
                if valid {
                    assert_eq!(
                        weights.map(f64::to_bits),
                        expected_weights.map(f64::to_bits)
                    );
                }
            }
        }
    }

    #[test]
    fn primal_warm_plateau_resets_on_either_objective_or_count_progress() {
        let mut plateau = WarmPrimalPlateau::default();
        for k in 0..=3 * WARM_DEGENERATE_LIMIT {
            let count = if k < WARM_DEGENERATE_LIMIT { 41 } else { 40 };
            let objective = if k < 2 * WARM_DEGENERATE_LIMIT {
                0.
            } else {
                -2e-6
            };
            // Oscillating back to a previously observed count cannot buy
            // another window. No measurement is needed on ordinary pivots.
            let oscillation = usize::from(k > 2 * WARM_DEGENERATE_LIMIT && k % 128 < 64);
            assert_eq!(
                plateau.stalled(k, || (count + oscillation, objective)),
                k == 3 * WARM_DEGENERATE_LIMIT
            );
        }
    }

    #[test]
    fn stall_detection_compares_progress_across_a_full_window() {
        let mut sample = None;
        assert_eq!(stalled(&mut sample, 0, 16, || 100.0), None);
        assert_eq!(stalled(&mut sample, 15, 16, || unreachable!()), None);
        assert_eq!(stalled(&mut sample, 16, 16, || 90.0), Some(false));
        assert_eq!(stalled(&mut sample, 32, 16, || 90.0 - 1e-13), Some(true));
    }

    #[test]
    fn wide_pricing_rechecks_cached_slots_and_covers_the_ring() {
        let n = 40_003;
        let mut pricing = PrimalPricing::new(n, 128);
        let mut moves = vec![1; n];
        let mut weights = vec![1.0; n];
        let mut dual = vec![0.0; n];
        dual[n - 1] = -8.0;
        assert_eq!(
            pricing.choose(&dual, &moves, &weights, 1e-7),
            Some((n - 1, 1.0))
        );

        // A pivot can replace a cached slot with a fixed leaving variable.
        // The last group also contains a free column moving down from zero.
        pricing.changed(n - 1);
        pricing.changed(n - 2);
        moves[n - 1] = 0;
        moves[n - 2] = NONBASIC_MOVE_FREE;
        dual[n - 2] = 4.0;
        assert_eq!(
            pricing.choose(&dual, &moves, &weights, 1e-7),
            Some((n - 2, -1.0))
        );

        // The cached free column still improves, but now has lower merit
        // than a smaller raw violation in the next group to be scanned.
        pricing.changed(n - 2);
        pricing.changed(1);
        weights[n - 2] = 64.0;
        dual[1] = -2.0;
        assert_eq!(
            pricing.choose(&dual, &moves, &weights, 1e-7),
            Some((1, 1.0))
        );
        dual.fill(0.0);
        pricing.invalidate_all();
        assert_eq!(pricing.choose(&dual, &moves, &weights, 1e-7), None);
        dual[n / 2] = -5e-8;
        pricing.changed(n / 2);
        assert_eq!(pricing.choose(&dual, &moves, &weights, 1e-7), None);
        assert_eq!(
            pricing.choose(&dual, &moves, &weights, 1e-9),
            Some((n / 2, 1.0))
        );
    }

    #[test]
    fn primal_sparse_pricing_rescans_only_the_modified_segment() {
        let n = 40_003;
        let mut pricing = PrimalPricing::new(n, 128);
        let mut costs = vec![0.0; n];
        let moves = vec![1; n];
        let weights = vec![1.0; n];
        assert_eq!(pricing.choose(&costs, &moves, &weights, 1e-7), None);
        assert_eq!(pricing.examined_slots, n);
        let slot = n / 2;
        costs[slot] = -1.0;
        pricing.changed(slot);
        assert_eq!(
            pricing.choose(&costs, &moves, &weights, 1e-7),
            Some((slot, 1.0))
        );
        assert_eq!(pricing.examined_slots - n, 1);
        costs[slot] = 0.0;
        pricing.changed(slot);
        assert_eq!(pricing.choose(&costs, &moves, &weights, 1e-7), None);
        assert_eq!(pricing.examined_slots - n, 1 + pricing.group_size);
    }

    #[test]
    fn pricing_group_matches_scalar_devex_including_tails_and_ties() {
        let free = NONBASIC_MOVE_FREE;
        let costs = [
            -2.,
            2.,
            0.,
            -1e-8,
            9.,
            2.,
            -1.,
            -2.,
            -4.,
            f64::INFINITY,
            f64::NAN,
            -8.,
            16.,
            0.,
            1e-7,
            -1e-7,
            0.,
        ];
        let moves = [1, -1, 0, 1, 1, free, -1, 1, 1, 0, -1, 0, free, -1, -1, 1, 0];
        let mut weights = [1.0; 17];
        weights[8] = 4.0;
        weights[12] = 8.0;
        for start in 0..costs.len() {
            for end in start..=costs.len() {
                let mut expected = (-1.0, usize::MAX);
                for i in start..end {
                    let v = crate::simplex::dual_infeasibility(moves[i], costs[i]);
                    let score = v * v / weights[i];
                    if v > 1e-7 && score > expected.0 {
                        expected = (score, i - start);
                    }
                }
                assert_eq!(
                    best_in_group(
                        &costs[start..end],
                        &moves[start..end],
                        &weights[start..end],
                        1e-7
                    ),
                    expected
                );
            }
        }
    }

    #[test]
    fn primal_long_step_crosses_both_box_bounds_until_the_slope_flattens() {
        // x starts below [1,2] and three lower bounds 3, 4, 5. Each crossing
        // consumes one unit of the initial four-unit improvement rate.
        for direction in [-1.0, 1.0] {
            let mut column = SparseVec::new(4);
            column.copy_from_slice(&[-direction; 4]);
            let mut events = Vec::new();
            for _ in 0..2 {
                let mut ratio = |cap| {
                    phase_one_long_step(
                        &column,
                        direction,
                        cap,
                        4.0,
                        &[0.0; 4],
                        &[0, 1, 2, 3],
                        &[1.0, 3.0, 4.0, 5.0],
                        &[2.0, INF, INF, INF],
                        1e-7,
                        1e-9,
                        &mut events,
                    )
                };
                assert!(matches!(ratio(3.5), Some(PrimalRatioResult::Flip)));
                assert!(matches!(
                    ratio(9.0),
                    Some(PrimalRatioResult::Pivot {
                        row: 2,
                        bound: 4.0,
                        movement: 1,
                    })
                ));
                column.index[..column.count].reverse();
            }
        }
    }

    #[test]
    fn primal_long_step_restores_twelve_rows_in_one_pivot() {
        let m = 12;
        let entries: Vec<_> = (0..m).map(|r| (r, 0, 1.0)).collect();
        let lp = make_lp(
            m,
            1,
            vec![1.0],
            vec![0.0],
            vec![20.0],
            (1..=m).map(|r| r as f64).collect(),
            vec![INF; m],
            &entries,
        );
        // Start from slacks so that the crash basis cannot mask the ratio test.
        let result = solve_attempt(
            &lp,
            &Default::default(),
            true,
            0,
            SimplexProfile::default(),
            Instant::now(),
        );
        assert_eq!((result.status, result.iterations), (LpStatus::Optimal, 1));
        assert_eq!(result.col_value, [12.0]);
        assert_eq!((result.primal_residual, result.dual_residual), (0.0, 0.0));
    }

    #[test]
    fn primal_harris_pivots_at_a_blocking_box_and_flips_at_an_endpoint_tie() {
        let mut column = SparseVec::new(1);
        column.set_unit(0);
        for (direction, expected_bound) in [(1.0, 0.0), (-1.0, 2.0)] {
            let ratio = |step| {
                harris_primal_ratio_test(
                    &column,
                    direction,
                    step,
                    &[1.0],
                    &[0],
                    &[0.0],
                    &[2.0],
                    1e-7,
                    1e-9,
                    false,
                    false,
                )
            };
            assert!(matches!(ratio(1.0), PrimalRatioResult::Flip));
            assert!(
                matches!(ratio(2.0), PrimalRatioResult::Pivot {row: 0, bound, ..} if bound == expected_bound)
            );
        }
    }

    #[test]
    fn primal_wide_boxed_endpoint_ties_need_no_basis_exchanges() {
        let m = 4;
        let n = 8192;
        let entries: Vec<_> = (0..n).map(|j| (j % m, j, 1.0)).collect();
        let lp = make_lp(
            m,
            n,
            vec![-1.0; n],
            vec![0.0; n],
            vec![1.0; n],
            vec![-INF; m],
            vec![(n / m) as f64; m],
            &entries,
        );
        let result = solve_primal_lp(&lp, &Default::default());
        assert_eq!(result.status, LpStatus::Optimal);
        assert_eq!(result.profile.refactor_count, 1);
        assert_eq!(result.iterations, n);
        assert_eq!(result.col_value, vec![1.0; n]);
        assert_eq!(result.objective, -(n as f64));
        assert_eq!((result.primal_residual, result.dual_residual), (0.0, 0.0));
    }

    #[test]
    fn primal_beale_cycling_example_reaches_the_certified_optimum() {
        let lp = make_lp(
            3,
            4,
            vec![-10.0, 57.0, 9.0, 24.0],
            vec![0.0; 4],
            vec![INF; 4],
            vec![-INF; 3],
            vec![0.0, 0.0, 1.0],
            &[
                (0, 0, 0.5),
                (0, 1, -5.5),
                (0, 2, -2.5),
                (0, 3, 9.0),
                (1, 0, 0.5),
                (1, 1, -1.5),
                (1, 2, -0.5),
                (1, 3, 1.0),
                (2, 0, 1.0),
            ],
        );
        for scaling in [false, true] {
            let opts = DualSimplexOptions {
                max_iter: 200,
                enable_scaling: scaling,
                ..Default::default()
            };
            let result = solve_primal_lp(&lp, &opts);
            assert_eq!(result.status, LpStatus::Optimal);
            assert!((result.objective + 1.0).abs() <= opts.primal_tol);
            assert!(
                result.primal_residual <= opts.primal_tol && result.dual_residual <= opts.dual_tol
            );
        }
    }

    #[test]
    fn primal_reinversion_charges_existing_etas_on_repeated_solves() {
        // Identity has no elimination fill. An empty update chain can pass
        // 100 pivots, while repeated solves with the same eta incur work.
        let mut factor = LuFactor::new(100);
        factor.l_start = vec![0; 101];
        factor.ur_start = vec![0; 100];
        factor.ur_lastp = vec![0; 100];
        let mut schedule = PrimalReinversion::new(&factor, 100);
        for _ in 0..120 {
            schedule.record_solve(&factor);
        }
        assert!(!schedule.due(&factor, 120));
        assert!(schedule.due(&factor, 750));
        factor.pf_pivot_index.push(0);
        factor.pf_index.extend(1..50);
        for _ in 0..7 {
            schedule.record_solve(&factor);
        }
        assert!(!schedule.due(&factor, 16));
        schedule.record_solve(&factor);
        assert!(schedule.due(&factor, 16));
        assert!(PrimalReinversion::new(&factor, 3).due(&factor, 3));
    }

    #[test]
    fn a_second_bound_flip_needs_a_new_ratio_test() {
        // Each unit move fits in the original 1.5 units of slack. After one
        // flip, the other column must pivot after only half a unit of travel.
        let mut column = SparseVec::new(1);
        column.set_unit(0);
        for phase_one in [false, true] {
            let check = |x| {
                harris_primal_ratio_test(
                    &column,
                    1.0,
                    1.0,
                    &[x],
                    &[0],
                    &[0.0],
                    &[INF],
                    1e-7,
                    1e-9,
                    phase_one,
                    false,
                )
            };
            assert!(matches!(check(1.5), PrimalRatioResult::Flip));
            assert!(matches!(
                check(0.5),
                PrimalRatioResult::Pivot { row: 0, .. }
            ));
        }
    }

    #[test]
    fn primal_wide_lp_matches_dual() {
        // 200 rows x 2000 cols sparse LP.
        let m = 200;
        let n = 2_000;
        let mut rng = 0x1234_5678_9abc_def0u64;
        let mut next = || -> u64 {
            rng ^= rng >> 12;
            rng ^= rng << 25;
            rng ^= rng >> 27;
            rng.wrapping_mul(0x2545F4914F6CDD1D)
        };
        let mut triplets = Vec::with_capacity(n * 4);
        let mut col_cost = Vec::with_capacity(n);
        let mut col_ub = Vec::with_capacity(n);
        for c in 0..n {
            let cost = ((next() % 200) as f64) - 120.0;
            col_cost.push(cost);
            col_ub.push(1.0 + (next() % 10) as f64);
            let mut rows = [0usize; 3];
            for r_slot in rows.iter_mut() {
                *r_slot = (next() as usize) % m;
            }
            rows.sort_unstable();
            let mut prev = usize::MAX;
            for r in rows {
                if r != prev {
                    let val = 0.5 + ((next() % 10) as f64) * 0.25;
                    triplets.push((r, c, val));
                    prev = r;
                }
            }
        }
        let row_lb = vec![-INF; m];
        let row_ub = vec![20.0; m];
        let lp = make_lp(
            m,
            n,
            col_cost,
            vec![0.0; n],
            col_ub,
            row_lb,
            row_ub,
            &triplets,
        );
        assert_matches_dual(&lp);
    }

    #[test]
    fn primal_harris_tiny_tolerance_noise_does_not_block_stable_pivot() {
        // Row 0 has a tiny FTRAN entry (5e-11 <= pivot_tol=1e-10) and is
        // slightly outside its upper bound by 0.6 * primal_tol (still feasible).
        // Row 1 has a clean stable pivot of magnitude 1.0 at distance 2.0.
        // Pass 1 must not let row 0 clamp the Harris limit to 0 and force Unstable.
        let mut col = SparseVec::new(2);
        col.array[0] = -5e-11;
        col.index[0] = 0;
        col.array[1] = -1.0;
        col.index[1] = 1;
        col.count = 2;

        let primal_tol = 1e-7;
        let pivot_tol = 1e-10;
        let primal = [1.0 + 0.6 * primal_tol, 0.0];
        let basis = [0, 1];
        let lb = [0.0, 0.0];
        let ub = [1.0, 2.0];

        let res = harris_primal_ratio_test(
            &col,
            1.0,
            INF,
            &primal,
            &basis,
            &lb,
            &ub,
            primal_tol,
            pivot_tol,
            false,
            false,
        );
        match res {
            PrimalRatioResult::Pivot { row, bound, .. } => {
                assert_eq!(row, 1);
                assert_eq!(bound, 2.0);
            }
            _ => panic!("expected stable pivot on row 1, not Unstable/Ray/Flip"),
        }
    }

    #[test]
    fn primal_warm_recovery_does_not_thrash_refactors_on_updates_zero() {
        // Column 0 has a very attractive reduced cost (-100) so Devex always
        // picks it first, but its only blocker has tiny coefficient 5e-11
        // (<= pivot_tol=1e-10), so Harris returns Unstable on a fresh basis.
        // Columns 1..=m are clean unit columns that should pivot without
        // triggering back-to-back LU refactorizations on every iteration.
        let m = 24;
        let n = m + 1;
        let mut entries = Vec::with_capacity(m + 1);
        entries.push((0, 0, 5e-11));
        for r in 0..m {
            entries.push((r, r + 1, 1.0));
        }
        let mut col_cost = vec![-1.0; n];
        col_cost[0] = -100.0;
        let lp = make_lp(
            m,
            n,
            col_cost,
            vec![0.0; n],
            vec![INF; n],
            vec![-INF; m],
            vec![1.0; m],
            &entries,
        );
        let mut basis = WarmBasis {
            num_row: m,
            base_index: (n..n + m).collect(),
            nonbase_index: (0..n).collect(),
            nonbasic_move: vec![1; n],
        };
        let opts = DualSimplexOptions {
            max_iter: 200,
            enable_scaling: false,
            ..Default::default()
        };
        let (result, _) = solve_primal_from_basis(&lp, &mut basis, &opts, None);
        // Column 0 is rejected once per refresh without refactoring on every pivot;
        // refactor_count must stay small (not O(m) back-to-back updates=0 refactors).
        assert!(
            result.profile.refactor_count <= 4,
            "excessive LU refactor thrashing: {:?}",
            result.profile
        );
        assert!(result.profile.basis_pivots >= m - 1);
    }

    #[test]
    fn primal_warm_progressive_perturbation_escalates_and_unperturbs_cleanly() {
        // Warm-start Phase 2 LP with large objective magnitude (1e6) and 220
        // degenerate zero-capacity rows: the first 64 zero steps trigger
        // perturbation level 1 (5e-6). Over the next 128-iteration window,
        // each 5e-6 step improves the objective by ~5e-12 (far below 1e-12 * |obj|),
        // so warm primal simplex must escalate to perturbation_level >= 2, then
        // cleanly unperturb back to the exact unperturbed optimal objective and
        // residuals <= 1e-7.
        let n = 220;
        let total_cols = n + 1;
        let total_rows = n + 1;
        let mut entries = Vec::with_capacity(total_cols);
        let mut costs = vec![-1e-6; total_cols];
        for j in 0..n {
            entries.push((j, j, 1.0));
        }
        // Fixed basic column with large cost to set |obj| = 1e6.
        entries.push((n, n, 1.0));
        costs[n] = 1e6;
        let mut col_lb = vec![0.0; total_cols];
        let mut col_ub = vec![INF; total_cols];
        col_lb[n] = 1.0;
        col_ub[n] = 1.0;
        let mut row_lb = vec![-INF; total_rows];
        let mut row_ub = vec![0.0; total_rows];
        row_lb[n] = 1.0;
        row_ub[n] = 1.0;
        let lp = make_lp(
            total_rows,
            total_cols,
            costs,
            col_lb,
            col_ub,
            row_lb,
            row_ub,
            &entries,
        );
        let mut basis = WarmBasis {
            num_row: total_rows,
            base_index: (total_cols..total_cols + total_rows).collect(),
            nonbase_index: (0..total_cols).collect(),
            nonbasic_move: vec![1; total_cols],
        };
        // Put the fixed unit column in the basis on its own row so the starting
        // warm basis is primal feasible in Phase 2 with objective = 1e6.
        std::mem::swap(&mut basis.base_index[n], &mut basis.nonbase_index[n]);
        basis.nonbasic_move[n] = 0;
        let opts = DualSimplexOptions {
            max_iter: 2000,
            primal_tol: 1e-8,
            dual_tol: 1e-8,
            enable_scaling: false,
            ..Default::default()
        };
        let (result, prices) = solve_primal_from_basis(&lp, &mut basis, &opts, None);
        assert_eq!(result.status, LpStatus::Optimal, "{:?}", result.profile);
        assert!(
            result.profile.bound_perturbations >= 2,
            "expected progressive escalation >= 2, got {:?}",
            result.profile
        );
        assert!((result.objective - 1e6).abs() <= 1e-7);
        assert!(result.primal_residual <= 1e-7);
        assert!(result.dual_residual <= 1e-7);
        assert!(prices.is_some());
    }
}
