// Copyright (c) Liyan Zhao (zly2006), 2026, All rights reserved.

//! Infeasible-start Mehrotra barrier with Gondzio centrality corrections.
//!
//! Bound slacks are independent variables until feasibility is attained. All
//! Newton right-hand sides use the signed saddle-point contract in `api`.

use super::api::{
    BarrierExit, BarrierStatus, Control, Form, Interior, IpmOptions, KktError, KktOptions,
    NewtonSystem, Reg, Tolerances,
};
use super::kkt::{CsrMatrix, PARALLEL_SPMV_NNZ, spmv_row_tasks};
use rayon::prelude::*;
use std::sync::OnceLock;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

fn barrier_profile_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("ZLP_IPM_PROFILE").is_some())
}

const MAX_FACTOR_RETRIES: usize = 6;
const RECENTER_AFTER: usize = 5;

struct Bounds {
    lower: Vec<usize>,
    upper: Vec<usize>,
}

impl Bounds {
    fn new(f: Form<'_>) -> Self {
        Self {
            lower: (0..f.num_vars())
                .filter(|&j| f.lower[j].is_finite())
                .collect(),
            upper: (0..f.num_vars())
                .filter(|&j| f.upper[j].is_finite())
                .collect(),
        }
    }

    fn diagonal(&self, p: &Interior, h: &mut [f64]) {
        h.fill(0.0);
        for (idx, s, z) in [(&self.lower, &p.sl, &p.zl), (&self.upper, &p.su, &p.zu)] {
            for (k, &j) in idx.iter().enumerate() {
                h[j] += z[k] / s[k];
            }
        }
    }
}

#[cfg(test)]
fn multiply(f: Form<'_>, x: &[f64], result: &mut [f64]) {
    multiply_par(f, x, result, 1);
}

fn multiply_par(f: Form<'_>, x: &[f64], result: &mut [f64], threads: usize) {
    result.fill(0.0);
    let (a, m) = (f.structural, result.len());
    let tasks = spmv_row_tasks(m, a.cols, a.row.len(), threads);
    if tasks > 1 {
        let chunk_cols = a.cols.div_ceil(tasks);
        let partials: Vec<Vec<f64>> = (0..tasks)
            .into_par_iter()
            .map(|task| {
                let start = task * chunk_cols;
                let end = (start + chunk_cols).min(a.cols);
                let mut local = vec![0.0; m];
                for j in start..end {
                    let xj = x[j];
                    for k in a.start[j]..a.start[j + 1] {
                        local[a.row[k] as usize] += a.value[k] * xj;
                    }
                }
                local
            })
            .collect();
        for local in &partials {
            add(result, local, 1.0);
        }
    } else {
        for (j, &xj) in x.iter().take(a.cols).enumerate() {
            for k in a.start[j]..a.start[j + 1] {
                result[a.row[k] as usize] += a.value[k] * xj;
            }
        }
    }
    for (k, &row) in f.logical_row.iter().enumerate() {
        result[row as usize] += x[a.cols + k];
    }
}

#[cfg(test)]
fn transpose(f: Form<'_>, y: &[f64], result: &mut [f64]) {
    transpose_par(f, y, result, 1);
}

fn transpose_par(f: Form<'_>, y: &[f64], result: &mut [f64], threads: usize) {
    let a = f.structural;
    if threads > 1 && a.row.len() >= PARALLEL_SPMV_NNZ && a.cols >= 256 {
        let chunk_cols = (a.cols / (threads.min(rayon::current_num_threads()) * 4)).clamp(64, 4096);
        result[..a.cols]
            .par_chunks_mut(chunk_cols)
            .enumerate()
            .for_each(|(ci, out)| {
                let base = ci * chunk_cols;
                for (off, val) in out.iter_mut().enumerate() {
                    let j = base + off;
                    let mut sum = 0.0;
                    for k in a.start[j]..a.start[j + 1] {
                        sum += a.value[k] * y[a.row[k] as usize];
                    }
                    *val = sum;
                }
            });
    } else {
        for (j, val) in result.iter_mut().take(a.cols).enumerate() {
            let mut sum = 0.0;
            for k in a.start[j]..a.start[j + 1] {
                sum += a.value[k] * y[a.row[k] as usize];
            }
            *val = sum;
        }
    }
    for (k, &row) in f.logical_row.iter().enumerate() {
        result[a.cols + k] = y[row as usize];
    }
}

/// Absolute dot-product scales give componentwise certificate checks. An
/// absolute epsilon alone would silently discard a small but nonzero column.
fn row_product_scales(f: Form<'_>, x: &[f64], result: &mut [f64]) {
    result.fill(0.0);
    let a = f.structural;
    for (j, &xj) in x.iter().take(a.cols).enumerate() {
        for k in a.start[j]..a.start[j + 1] {
            result[a.row[k] as usize] += (a.value[k] * xj).abs();
        }
    }
    for (k, &row) in f.logical_row.iter().enumerate() {
        result[row as usize] += x[a.cols + k].abs();
    }
}

fn column_product_scales(f: Form<'_>, y: &[f64], result: &mut [f64]) {
    let a = f.structural;
    for (j, val) in result.iter_mut().take(a.cols).enumerate() {
        let mut sum = 0.0;
        for k in a.start[j]..a.start[j + 1] {
            sum += (a.value[k] * y[a.row[k] as usize]).abs();
        }
        *val = sum;
    }
    for (k, &row) in f.logical_row.iter().enumerate() {
        result[a.cols + k] = y[row as usize].abs();
    }
}

fn componentwise_zero(residual: &[f64], scales: &[f64], tol: f64) -> bool {
    residual
        .iter()
        .zip(scales)
        .all(|(r, s)| r.is_finite() && s.is_finite() && r.abs() <= tol * s)
}

fn norm(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |a, b| a.max(b.abs()))
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn finite(v: &[f64]) -> bool {
    v.iter().all(|v| v.is_finite())
}

fn positive(v: &[f64]) -> bool {
    v.iter().all(|v| v.is_finite() && *v > 0.0)
}

fn usable(p: &Interior) -> bool {
    finite(&p.x)
        && finite(&p.y)
        && positive(&p.sl)
        && positive(&p.su)
        && positive(&p.zl)
        && positive(&p.zu)
}

fn stop_status(ctl: &Control<'_>) -> BarrierStatus {
    if ctl.cancel.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
        BarrierStatus::Cancelled
    } else {
        BarrierStatus::TimeLimit
    }
}

fn error_status(error: KktError, ctl: &Control<'_>) -> BarrierStatus {
    if error == KktError::Interrupted || ctl.is_stopped() {
        stop_status(ctl)
    } else {
        BarrierStatus::NumericalError
    }
}

/// The barrier diagonal penalizes dx in the stationarity equations, while
/// the row shift penalizes dy in the primal equations. Let each shift decay
/// with its own residual and with relative complementarity. A successful
/// retry carries over for one decade at a time to avoid repeated refactors.
fn regularization(
    r: &Residuals,
    initial_mu: f64,
    previous: Reg,
    prev_retried: bool,
    y: &[f64],
) -> Reg {
    let rel_mu = if initial_mu > 0.0 {
        r.mu / initial_mu
    } else {
        0.0
    };
    // When the previous iteration had to escalate regularization to pass
    // factorization/refinement, keep that floor for one iteration instead of
    // immediately decaying by 10x and triggering a wasted refactor+retry loop.
    let decay = if prev_retried { 1.0 } else { 0.1 };
    let shift = |base: f64, res: f64, last: f64| {
        (base * rel_mu.max(res).min(1.0))
            .max(1e-14)
            .max(decay * last)
    };
    let base = Reg::default();
    Reg {
        primal: shift(base.primal, r.dual, previous.primal),
        // Nearly dependent rows can need large multipliers. Limit the row
        // perturbation reg.dual * dy relative to the scale of the RHS.
        dual: shift(
            base.dual / (1.0 + norm(y) / r.b_scale),
            r.primal,
            previous.dual,
        ),
    }
}

fn retry_regularization(reg: &mut Reg, error: &KktError, attempt: usize) -> bool {
    if !matches!(
        error,
        KktError::FactorFailed(_) | KktError::InaccurateSolve { .. }
    ) {
        return false;
    }
    // Two conservative retries usually suffice. From the late-barrier floor
    // of 1e-14, six decade steps would stop at 1e-8, never reaching the
    // admissible 1e-4 shift even after persistent inertia or solve failures.
    let growth = if attempt < 2 { 10.0 } else { 100.0 };
    let next = Reg {
        primal: (growth * reg.primal).min(1e-4),
        dual: (growth * reg.dual).min(1e-4),
    };
    if next == *reg {
        return false;
    }
    *reg = next;
    true
}

/// Retry the whole set of right-hand sides using the new factors. Mixing
/// directions from different regularized systems invalidates Mehrotra's term.
/// Returns `(result, attempts_used)` so the caller knows whether escalation happened.
fn solve_regularized<T>(
    kkt: &mut dyn NewtonSystem,
    h: &[f64],
    reg: &mut Reg,
    ctl: &Control<'_>,
    mut solve: impl FnMut(&mut dyn NewtonSystem, Reg, Duration) -> Result<T, KktError>,
) -> Result<(T, usize), KktError> {
    for attempt in 0..=MAX_FACTOR_RETRIES {
        if ctl.is_stopped() {
            return Err(KktError::Interrupted);
        }
        let start = Instant::now();
        match kkt
            .refactor(h, *reg, ctl)
            .and_then(|_| solve(kkt, *reg, start.elapsed()))
        {
            Err(e) if attempt < MAX_FACTOR_RETRIES && retry_regularization(reg, &e, attempt) => {}
            Ok(v) => return Ok((v, attempt)),
            Err(e) => return Err(e),
        }
    }
    unreachable!()
}

/// The two identity-weight solves project onto the row space without changing
/// the matrix pattern. The same factors serve both starting-point right sides.
fn starting_point(
    f: Form<'_>,
    bounds: &Bounds,
    p: &mut Interior,
    work: &mut StepWork,
    rb: &mut [f64],
    identity: &[f64],
    kkt: &mut dyn NewtonSystem,
    ctl: &Control<'_>,
) -> Result<(), KktError> {
    multiply_par(f, &p.x, rb, ctl.threads);
    for (v, b) in rb.iter_mut().zip(f.b) {
        *v = b - *v;
    }
    let (dx, reduced, cnorm) = (&mut work.d.x, &mut work.trial.x, norm(f.c));
    solve_regularized(kkt, identity, &mut Reg::default(), ctl, |kkt, _, _| {
        kkt.solve(&work.rhs.rc, rb, dx, &mut p.y, ctl)?;
        if cnorm != 0.0 {
            kkt.solve(f.c, &work.rhs.rb, reduced, &mut p.y, ctl)?;
        }
        Ok(())
    })?;
    add(&mut p.x, dx, 1.0);
    if cnorm == 0.0 {
        p.y.fill(0.0);
        reduced.fill(0.0);
    } else {
        transpose_par(f, &p.y, reduced, ctl.threads);
        for (v, c) in reduced.iter_mut().zip(f.c) {
            *v = c - *v;
        }
        // IPX backs away from a nearly complementary dual projection when
        // feasibility still has to be restored. Keep c - A'y consistent.
        if !(bounds.lower.is_empty() && bounds.upper.is_empty()) && norm(reduced) < 0.05 * cnorm {
            for y in &mut p.y {
                *y *= 0.95;
            }
            for (v, c) in reduced.iter_mut().zip(f.c) {
                *v = 0.95 * *v + 0.05 * c;
            }
        }
    }
    // A boxed column can absorb either sign. Its reduced cost should not
    // force a large positivity shift onto every other column.
    for (k, &j) in bounds.lower.iter().enumerate() {
        p.sl[k] = p.x[j] - f.lower[j];
        p.zl[k] = if f.upper[j].is_finite() {
            reduced[j].max(0.0)
        } else {
            reduced[j]
        };
    }
    for (k, &j) in bounds.upper.iter().enumerate() {
        p.su[k] = f.upper[j] - p.x[j];
        p.zu[k] = if f.lower[j].is_finite() {
            (-reduced[j]).max(0.0)
        } else {
            -reduced[j]
        };
    }
    // Use one shift across both sides, as in HiPO/IPX.
    let primal_shift = 1.0 - 1.5 * p.sl.iter().chain(&p.su).copied().fold(0.0_f64, f64::min);
    let dual_shift = 1.0 - 1.5 * p.zl.iter().chain(&p.zu).copied().fold(0.0_f64, f64::min);
    for v in p.sl.iter_mut().chain(&mut p.su) {
        *v += primal_shift;
    }
    for v in p.zl.iter_mut().chain(&mut p.zu) {
        *v += dual_shift;
    }
    let sum_s = 1.0 + p.sl.iter().chain(&p.su).sum::<f64>();
    let sum_z = 1.0 + p.zl.iter().chain(&p.zu).sum::<f64>();
    let products = 1.0 + dot(&p.sl, &p.zl) + dot(&p.su, &p.zu);
    for v in p.sl.iter_mut().chain(&mut p.su) {
        *v += 0.5 * products / sum_z;
    }
    for v in p.zl.iter_mut().chain(&mut p.zu) {
        *v += 0.5 * products / sum_s;
    }
    if !usable(p) {
        return Err(KktError::InaccurateSolve {
            residual: f64::INFINITY,
        });
    }
    Ok(())
}

struct Residuals {
    rb: Vec<f64>,
    rc: Vec<f64>,
    rl: Vec<f64>,
    ru: Vec<f64>,
    b_scale: f64,
    c_scale: f64,
    primal: f64,
    dual: f64,
    primal_obj: f64,
    dual_obj: f64,
    gap: f64,
    mu: f64,
}

impl Residuals {
    fn new(f: Form<'_>, bounds: &Bounds) -> Self {
        Self {
            rb: vec![0.0; f.num_rows()],
            rc: vec![0.0; f.num_vars()],
            rl: vec![0.0; bounds.lower.len()],
            ru: vec![0.0; bounds.upper.len()],
            b_scale: 1.0 + norm(f.b),
            c_scale: 1.0 + norm(f.c),
            primal: 0.0,
            dual: 0.0,
            primal_obj: 0.0,
            dual_obj: 0.0,
            gap: 0.0,
            mu: 0.0,
        }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    fn evaluate(&mut self, f: Form<'_>, bounds: &Bounds, p: &Interior) {
        self.evaluate_par(f, bounds, p, 1);
    }

    fn evaluate_par(&mut self, f: Form<'_>, bounds: &Bounds, p: &Interior, threads: usize) {
        multiply_par(f, &p.x, &mut self.rb, threads);
        for (v, b) in self.rb.iter_mut().zip(f.b) {
            *v = b - *v;
        }
        transpose_par(f, &p.y, &mut self.rc, threads);
        for (v, c) in self.rc.iter_mut().zip(f.c) {
            *v = c - *v;
        }
        let mut primal = norm(&self.rb) / self.b_scale;
        let primal_obj = dot(f.c, &p.x);
        let mut dual_obj = dot(f.b, &p.y);
        for (sign, idx, bnd, s, z, r_out) in [
            (1.0_f64, &bounds.lower, f.lower, &p.sl, &p.zl, &mut self.rl),
            (-1.0_f64, &bounds.upper, f.upper, &p.su, &p.zu, &mut self.ru),
        ] {
            for (k, &j) in idx.iter().enumerate() {
                let scale = 1.0 + bnd[j].abs();
                r_out[k] = bnd[j] - p.x[j] + sign * s[k];
                primal = primal
                    .max(r_out[k].abs() / scale)
                    .max((sign * (bnd[j] - p.x[j])).max(0.0) / scale);
                self.rc[j] -= sign * z[k];
                dual_obj += sign * bnd[j] * z[k];
            }
        }
        self.dual = norm(&self.rc) / self.c_scale;
        // The offset cancels from the gap and must not make a bad gap look small.
        self.gap = (primal_obj - dual_obj).abs() / (1.0 + primal_obj.abs() + dual_obj.abs());
        let pairs = bounds.lower.len() + bounds.upper.len();
        self.mu = if pairs == 0 {
            0.0
        } else {
            (dot(&p.sl, &p.zl) + dot(&p.su, &p.zu)) / pairs as f64
        };
        self.primal = primal;
        self.primal_obj = primal_obj + f.offset;
        self.dual_obj = dual_obj + f.offset;
    }

    fn score(&self, tol: &Tolerances) -> f64 {
        self.primal / tol.primal_tol + self.dual / tol.dual_tol + self.gap / tol.gap_tol
    }

    fn is_finite(&self) -> bool {
        finite(&self.rb)
            && finite(&self.rc)
            && finite(&self.rl)
            && finite(&self.ru)
            && finite(&[
                self.primal,
                self.dual,
                self.primal_obj,
                self.dual_obj,
                self.gap,
                self.mu,
            ])
    }
}

/// The original RHS stays intact while refinement solves for six-block defects.
struct NewtonRhs {
    rb: Vec<f64>,
    rc: Vec<f64>,
    rl: Vec<f64>,
    ru: Vec<f64>,
    cl: Vec<f64>,
    cu: Vec<f64>,
}

impl NewtonRhs {
    fn new(f: Form<'_>, bounds: &Bounds) -> Self {
        Self {
            rb: vec![0.0; f.num_rows()],
            rc: vec![0.0; f.num_vars()],
            rl: vec![0.0; bounds.lower.len()],
            ru: vec![0.0; bounds.upper.len()],
            cl: vec![0.0; bounds.lower.len()],
            cu: vec![0.0; bounds.upper.len()],
        }
    }

    fn set_linear(&mut self, r: &Residuals) {
        self.rb.copy_from_slice(&r.rb);
        self.rc.copy_from_slice(&r.rc);
        self.rl.copy_from_slice(&r.rl);
        self.ru.copy_from_slice(&r.ru);
    }

    fn clear_linear(&mut self) {
        self.rb.fill(0.0);
        self.rc.fill(0.0);
        self.rl.fill(0.0);
        self.ru.fill(0.0);
    }

    /// Eliminate the two bound and two complementarity equations, then recover
    /// their directions using the same RHS. Time only the backend solve.
    fn solve(
        &self,
        bounds: &Bounds,
        p: &Interior,
        rx: &mut [f64],
        d: &mut Interior,
        kkt: &mut dyn NewtonSystem,
        ctl: &Control<'_>,
    ) -> Result<Duration, KktError> {
        rx.copy_from_slice(&self.rc);
        for (k, &j) in bounds.lower.iter().enumerate() {
            rx[j] -= p.zl[k].mul_add(self.rl[k], self.cl[k]) / p.sl[k];
        }
        for (k, &j) in bounds.upper.iter().enumerate() {
            rx[j] += (-p.zu[k]).mul_add(self.ru[k], self.cu[k]) / p.su[k];
        }
        if !finite(rx) {
            return Err(KktError::InaccurateSolve {
                residual: f64::INFINITY,
            });
        }
        let start = Instant::now();
        kkt.solve_direct(rx, &self.rb, &mut d.x, &mut d.y, ctl)?;
        let elapsed = start.elapsed();
        for (k, &j) in bounds.lower.iter().enumerate() {
            d.sl[k] = d.x[j] - self.rl[k];
            d.zl[k] = (-p.zl[k]).mul_add(d.sl[k], self.cl[k]) / p.sl[k];
        }
        for (k, &j) in bounds.upper.iter().enumerate() {
            d.su[k] = self.ru[k] - d.x[j];
            d.zu[k] = (-p.zu[k]).mul_add(d.su[k], self.cu[k]) / p.su[k];
        }
        Ok(elapsed)
    }
}

#[derive(Clone, Copy, Default)]
struct CoefficientNorms {
    sum: f64,
    max: f64,
}

impl CoefficientNorms {
    fn include(&mut self, value: f64) {
        self.sum += value.abs();
        self.max = self.max.max(value.abs());
    }
}

/// HiPO's componentwise backward error. For nearly zero equations use the
/// row norm and the direction norm instead of dividing by a tiny local scale.
#[derive(Clone, Copy, Default)]
struct BackwardError {
    local: f64,
    small: f64,
}

impl BackwardError {
    #[inline]
    fn merge(self, other: Self) -> Self {
        Self {
            local: self.local.max(other.local),
            small: self.small.max(other.small),
        }
    }

    #[inline]
    fn update(
        &mut self,
        defect: f64,
        rhs: f64,
        product: f64,
        norms: CoefficientNorms,
        direction_norm: f64,
        tau_factor: f64,
    ) {
        if !defect.is_finite() || !product.is_finite() || !rhs.is_finite() {
            self.local = f64::INFINITY;
            return;
        }
        if defect == 0.0 {
            return;
        }
        let denom = product + rhs.abs();
        if denom > tau_factor * (norms.max * direction_norm + rhs.abs()) {
            self.local = self.local.max(defect.abs() / denom);
        } else {
            self.small = self
                .small
                .max(defect.abs() / (product + norms.sum * direction_norm));
        }
    }
}

struct Refinement {
    defect: NewtonRhs,
    candidate: Interior,
    rx: Vec<f64>,
    abs_rows: Vec<f64>,
    row_norms: Vec<CoefficientNorms>,
    col_norms: Vec<CoefficientNorms>,
    csr: Option<CsrMatrix>,
    /// Reusable per-task row accumulators for parallel `NewtonRhs::residual`
    /// fallback when CSR is not materialized.
    par_rb: Vec<Vec<f64>>,
    par_ar: Vec<Vec<f64>>,
}

impl Refinement {
    fn new(f: Form<'_>, bounds: &Bounds, p: &Interior, threads: usize) -> Self {
        let mut row_norms = vec![CoefficientNorms::default(); f.num_rows()];
        let mut col_norms = vec![CoefficientNorms::default(); f.num_vars()];
        for (j, col) in col_norms.iter_mut().take(f.structural.cols).enumerate() {
            for k in f.structural.start[j]..f.structural.start[j + 1] {
                let a = f.structural.value[k];
                col.include(a);
                row_norms[f.structural.row[k] as usize].include(a);
            }
        }
        for (k, &i) in f.logical_row.iter().enumerate() {
            col_norms[f.structural.cols + k].include(1.0);
            row_norms[i as usize].include(1.0);
        }
        let csr = (threads > 1 && f.structural.row.len() >= PARALLEL_SPMV_NNZ)
            .then(|| CsrMatrix::from_csc(f.structural));
        Self {
            defect: NewtonRhs::new(f, bounds),
            candidate: p.clone(),
            rx: vec![0.0; f.num_vars()],
            abs_rows: vec![0.0; f.num_rows()],
            row_norms,
            col_norms,
            csr,
            par_rb: Vec::new(),
            par_ar: Vec::new(),
        }
    }
}

struct NewtonEquations<'a> {
    f: Form<'a>,
    bounds: &'a Bounds,
    p: &'a Interior,
    reg: Reg,
    options: &'a KktOptions,
}

#[inline(always)]
fn eval_bound_residual<const UPPER: bool>(
    idx: &[usize],
    rhs_r: &[f64],
    rhs_c: &[f64],
    dx: &[f64],
    ps: &[f64],
    pz: &[f64],
    ds: &[f64],
    dz: &[f64],
    out_r: &mut [f64],
    out_c: &mut [f64],
    rc: &mut [f64],
    abs_cols: &mut [f64],
    dir_norm: f64,
    tau: f64,
    par_workers: Option<usize>,
) -> BackwardError {
    let bound_norms = CoefficientNorms { sum: 2.0, max: 1.0 };
    let chunk_fn = |base: usize, r_ch: &mut [f64], c_ch: &mut [f64]| {
        let mut loc = BackwardError::default();
        for (off, (rv, cv)) in r_ch.iter_mut().zip(c_ch.iter_mut()).enumerate() {
            let k = base + off;
            let j = idx[k];
            let r = rhs_r[k] - if UPPER { dx[j] + ds[k] } else { dx[j] - ds[k] };
            let c = (-ps[k]).mul_add(dz[k], (-pz[k]).mul_add(ds[k], rhs_c[k]));
            (*rv, *cv) = (r, c);
            loc.update(
                r,
                rhs_r[k],
                dx[j].abs() + ds[k].abs(),
                bound_norms,
                dir_norm,
                tau,
            );
            loc.update(
                c,
                rhs_c[k],
                (pz[k] * ds[k]).abs() + (ps[k] * dz[k]).abs(),
                CoefficientNorms {
                    sum: ps[k] + pz[k],
                    max: ps[k].max(pz[k]),
                },
                dir_norm,
                tau,
            );
        }
        loc
    };
    let err = match par_workers {
        Some(w) if !idx.is_empty() => {
            let chunk = (idx.len() / (w * 4)).clamp(256, 8192);
            out_r
                .par_chunks_mut(chunk)
                .zip(out_c.par_chunks_mut(chunk))
                .enumerate()
                .map(|(ci, (r_ch, c_ch))| chunk_fn(ci * chunk, r_ch, c_ch))
                .reduce(BackwardError::default, BackwardError::merge)
        }
        _ => chunk_fn(0, out_r, out_c),
    };
    for (k, &j) in idx.iter().enumerate() {
        rc[j] += if UPPER { dz[k] } else { -dz[k] };
        abs_cols[j] += dz[k].abs();
    }
    err
}

#[inline(always)]
fn eval_linear_residual<const DUAL_COL: bool>(
    out: &mut [f64],
    rhs: &[f64],
    delta: &[f64],
    abs_prod: &[f64],
    norms: &[CoefficientNorms],
    reg: f64,
    dir_norm: f64,
    tau: f64,
    par_workers: Option<usize>,
) -> BackwardError {
    let reg_coef = if DUAL_COL { reg } else { -reg };
    let chunk_fn = |base: usize, ch: &mut [f64]| {
        let mut loc = BackwardError::default();
        for (off, val) in ch.iter_mut().enumerate() {
            let i = base + off;
            *val = reg_coef.mul_add(delta[i], *val);
            let mut n = norms[i];
            n.include(reg);
            if DUAL_COL {
                n.sum += 2.0;
                n.max = n.max.max(1.0);
            }
            loc.update(
                *val,
                rhs[i],
                abs_prod[i] + (reg * delta[i]).abs(),
                n,
                dir_norm,
                tau,
            );
        }
        loc
    };
    match par_workers {
        Some(w) => {
            let chunk = (out.len() / (w * 4)).clamp(256, 8192);
            out.par_chunks_mut(chunk)
                .enumerate()
                .map(|(ci, ch)| chunk_fn(ci * chunk, ch))
                .reduce(BackwardError::default, BackwardError::merge)
        }
        None => chunk_fn(0, out),
    }
}

impl NewtonRhs {
    /// Evaluate rhs - K*d and its backward error in the original six equations.
    /// Accumulate both sparse products and both absolute products in one CSC pass
    /// (or lock-free CSR+CSC passes when a CSR copy is materialized).
    #[allow(clippy::too_many_arguments)]
    fn residual(
        &mut self,
        equations: &NewtonEquations<'_>,
        d: &Interior,
        rhs: &Self,
        abs_rows: &mut [f64],
        abs_cols: &mut [f64],
        row_norms: &[CoefficientNorms],
        col_norms: &[CoefficientNorms],
        csr: Option<&CsrMatrix>,
        par_rb: &mut Vec<Vec<f64>>,
        par_ar: &mut Vec<Vec<f64>>,
        threads: usize,
    ) -> f64 {
        let NewtonEquations {
            f, bounds, p, reg, ..
        } = equations;
        let dir_norm = [&d.x, &d.y, &d.sl, &d.su, &d.zl, &d.zu]
            .into_iter()
            .map(|v| {
                if threads > 1 && f.num_vars() >= 250_000 && v.len() >= 250_000 {
                    v.par_chunks(8192).map(norm).reduce(|| 0.0_f64, f64::max)
                } else {
                    norm(v)
                }
            })
            .fold(0.0, f64::max);
        let tau = 1e-13 * (5.0 * f.num_vars() as f64 + f.num_rows() as f64);
        let (a, m) = (f.structural, f.num_rows());
        if threads > 1
            && let Some(csr) = csr
        {
            let w = threads.min(rayon::current_num_threads()).max(1);
            let row_chunk = (m / (w * 4)).clamp(64, 4096);
            let col_chunk = (a.cols / (w * 4)).clamp(64, 4096);
            rayon::join(
                || {
                    self.rb
                        .par_chunks_mut(row_chunk)
                        .zip(abs_rows.par_chunks_mut(row_chunk))
                        .enumerate()
                        .for_each(|(ci, (rb_ch, ar_ch))| {
                            let base = ci * row_chunk;
                            for (off, (rb_i, ar_i)) in
                                rb_ch.iter_mut().zip(ar_ch.iter_mut()).enumerate()
                            {
                                let i = base + off;
                                let (mut r, mut ar) = (rhs.rb[i], 0.0);
                                let (s, e) = (csr.row_ptr[i], csr.row_ptr[i + 1]);
                                for (&j, &val) in csr.col_idx[s..e].iter().zip(&csr.value[s..e]) {
                                    let dxj = d.x[j as usize];
                                    r = (-val).mul_add(dxj, r);
                                    ar += (val * dxj).abs();
                                }
                                (*rb_i, *ar_i) = (r, ar);
                            }
                        });
                },
                || {
                    self.rc[..a.cols]
                        .par_chunks_mut(col_chunk)
                        .zip(abs_cols[..a.cols].par_chunks_mut(col_chunk))
                        .enumerate()
                        .for_each(|(ci, (rc_ch, ac_ch))| {
                            let base = ci * col_chunk;
                            for (off, (rc_j, ac_j)) in
                                rc_ch.iter_mut().zip(ac_ch.iter_mut()).enumerate()
                            {
                                let j = base + off;
                                let (mut rc_v, mut ac_v) = (rhs.rc[j], 0.0);
                                for k in a.start[j]..a.start[j + 1] {
                                    let (i, val) = (a.row[k] as usize, a.value[k]);
                                    rc_v = (-val).mul_add(d.y[i], rc_v);
                                    ac_v += (val * d.y[i]).abs();
                                }
                                (*rc_j, *ac_j) = (rc_v, ac_v);
                            }
                        });
                },
            );
        } else {
            self.rb.copy_from_slice(&rhs.rb);
            self.rc[..a.cols].copy_from_slice(&rhs.rc[..a.cols]);
            abs_rows.fill(0.0);
            abs_cols[..a.cols].fill(0.0);
            let row_tasks = spmv_row_tasks(m, a.cols, a.row.len(), threads);
            if row_tasks > 1 {
                let chunk_cols = a.cols.div_ceil(row_tasks);
                let n_chunks = a.cols.div_ceil(chunk_cols);
                if par_rb.len() < n_chunks {
                    par_rb.resize_with(n_chunks, || vec![0.0; m]);
                    par_ar.resize_with(n_chunks, || vec![0.0; m]);
                }
                self.rc[..a.cols]
                    .par_chunks_mut(chunk_cols)
                    .zip(abs_cols[..a.cols].par_chunks_mut(chunk_cols))
                    .zip(par_rb[..n_chunks].par_iter_mut())
                    .zip(par_ar[..n_chunks].par_iter_mut())
                    .enumerate()
                    .for_each(|(ci, (((rc_ch, ac_ch), rb_loc), ar_loc))| {
                        let base = ci * chunk_cols;
                        rb_loc.fill(0.0);
                        ar_loc.fill(0.0);
                        for (off, (rc_j, ac_j)) in
                            rc_ch.iter_mut().zip(ac_ch.iter_mut()).enumerate()
                        {
                            let j = base + off;
                            let (dxj, mut rc_v, mut ac_v) = (d.x[j], *rc_j, *ac_j);
                            for k in a.start[j]..a.start[j + 1] {
                                let (i, val) = (a.row[k] as usize, a.value[k]);
                                rb_loc[i] = (-val).mul_add(dxj, rb_loc[i]);
                                rc_v = (-val).mul_add(d.y[i], rc_v);
                                ar_loc[i] += (val * dxj).abs();
                                ac_v += (val * d.y[i]).abs();
                            }
                            (*rc_j, *ac_j) = (rc_v, ac_v);
                        }
                    });
                for (rb_loc, ar_loc) in par_rb[..n_chunks].iter().zip(&par_ar[..n_chunks]) {
                    add(&mut self.rb, rb_loc, 1.0);
                    add(abs_rows, ar_loc, 1.0);
                }
            } else {
                for j in 0..a.cols {
                    let dxj = d.x[j];
                    for k in a.start[j]..a.start[j + 1] {
                        let (i, val) = (a.row[k] as usize, a.value[k]);
                        self.rb[i] = (-val).mul_add(dxj, self.rb[i]);
                        self.rc[j] = (-val).mul_add(d.y[i], self.rc[j]);
                        abs_rows[i] += (val * dxj).abs();
                        abs_cols[j] += (val * d.y[i]).abs();
                    }
                }
            }
        }
        for (k, &i) in f.logical_row.iter().enumerate() {
            let (j, i) = (a.cols + k, i as usize);
            self.rb[i] -= d.x[j];
            self.rc[j] = rhs.rc[j] - d.y[i];
            abs_rows[i] += d.x[j].abs();
            abs_cols[j] = d.y[i].abs();
        }
        let par_w = (threads > 1 && m + f.num_vars() >= 300_000)
            .then(|| threads.min(rayon::current_num_threads()).max(1));
        let e_rb = eval_linear_residual::<false>(
            &mut self.rb,
            &rhs.rb,
            &d.y,
            abs_rows,
            row_norms,
            reg.dual,
            dir_norm,
            tau,
            par_w,
        );
        let e_lo = eval_bound_residual::<false>(
            &bounds.lower,
            &rhs.rl,
            &rhs.cl,
            &d.x,
            &p.sl,
            &p.zl,
            &d.sl,
            &d.zl,
            &mut self.rl,
            &mut self.cl,
            &mut self.rc,
            abs_cols,
            dir_norm,
            tau,
            par_w,
        );
        let e_hi = eval_bound_residual::<true>(
            &bounds.upper,
            &rhs.ru,
            &rhs.cu,
            &d.x,
            &p.su,
            &p.zu,
            &d.su,
            &d.zu,
            &mut self.ru,
            &mut self.cu,
            &mut self.rc,
            abs_cols,
            dir_norm,
            tau,
            par_w,
        );
        let e_rc = eval_linear_residual::<true>(
            &mut self.rc,
            &rhs.rc,
            &d.x,
            abs_cols,
            col_norms,
            reg.primal,
            dir_norm,
            tau,
            par_w,
        );
        let err = e_rb.merge(e_lo).merge(e_hi).merge(e_rc);
        err.local + err.small
    }
}

impl Refinement {
    fn direction(
        &mut self,
        equations: &NewtonEquations<'_>,
        rhs: &NewtonRhs,
        d: &mut Interior,
        kkt: &mut dyn NewtonSystem,
        ctl: &Control<'_>,
        ref_tol: f64,
        inaccurate_tol: f64,
    ) -> Result<Duration, KktError> {
        self.direction_with_steps(
            equations,
            rhs,
            d,
            kkt,
            ctl,
            equations.options.max_refinement_steps,
            ref_tol,
            inaccurate_tol,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn direction_with_steps(
        &mut self,
        equations: &NewtonEquations<'_>,
        rhs: &NewtonRhs,
        d: &mut Interior,
        kkt: &mut dyn NewtonSystem,
        ctl: &Control<'_>,
        max_steps: usize,
        ref_tol: f64,
        inaccurate_tol: f64,
    ) -> Result<Duration, KktError> {
        let NewtonEquations { bounds, p, .. } = equations;
        let elapsed = rhs.solve(bounds, p, &mut self.rx, d, kkt, ctl)?;
        let (mut previous, mut best_omega) = (f64::INFINITY, f64::INFINITY);
        for pass in 0..=max_steps {
            if ctl.is_stopped() {
                return Err(KktError::Interrupted);
            }
            let trial = if pass == 0 { &*d } else { &self.candidate };
            let omega = self.defect.residual(
                equations,
                trial,
                rhs,
                &mut self.abs_rows,
                &mut self.rx,
                &self.row_norms,
                &self.col_norms,
                self.csr.as_ref(),
                &mut self.par_rb,
                &mut self.par_ar,
                ctl.threads,
            );
            if pass == 0 && !omega.is_finite() {
                return Err(KktError::InaccurateSolve { residual: omega });
            }
            if omega >= previous || !omega.is_finite() {
                break;
            }
            best_omega = omega;
            if pass > 0 {
                std::mem::swap(d, &mut self.candidate);
            }
            if omega <= ref_tol || pass == max_steps {
                break;
            }
            previous = omega;
            self.defect
                .solve(bounds, p, &mut self.rx, &mut self.candidate, kkt, ctl)?;
            add_interior(&mut self.candidate, d, 1.0, 1.0);
        }
        // Trigger barrier regularization retry when 6-block backward error
        // remains > inaccurate_tol after outer refinement (1e-8 for crossover,
        // scaled up to 1e-6 for pure-interior fast profiles).
        if max_steps > 0 && best_omega > inaccurate_tol {
            return Err(KktError::InaccurateSolve {
                residual: best_omega,
            });
        }
        Ok(elapsed)
    }
}

/// Keep the paired variable of the first bound hit so damping can depend on
/// the complementarity left at that bound after the opposite step.
#[derive(Clone, Copy)]
struct Blocker {
    alpha: f64,
    value: f64,
    partner: f64,
    partner_delta: f64,
}

impl Blocker {
    fn find(sides: [(&[f64], &[f64], &[f64], &[f64]); 2]) -> Self {
        let mut hit = Self {
            alpha: 1.0,
            value: 0.0,
            partner: 0.0,
            partner_delta: 0.0,
        };
        for (v, dv, partner, dp) in sides {
            for (i, (&v, &dv)) in v.iter().zip(dv).enumerate() {
                if dv < 0.0 && -hit.alpha * dv >= v {
                    hit = Self {
                        alpha: -v / dv,
                        value: v,
                        partner: partner[i],
                        partner_delta: dp[i],
                    };
                }
            }
        }
        hit
    }

    fn damped(self, other_alpha: f64, target: f64) -> f64 {
        if self.value == 0.0 {
            return 1.0;
        }
        let partner = other_alpha
            .mul_add(self.partner_delta, self.partner)
            .max(0.0);
        // Leave a small share of the predicted mean product at the blocker.
        // Limit the backoff to 10%, even if both sides hit the same bound.
        let backoff = if target == 0.0 {
            1e-8
        } else if partner == 0.0 {
            0.1
        } else {
            (target / self.value / partner).clamp(1e-8, 0.1)
        };
        self.alpha * (1.0 - backoff)
    }
}

fn blockers(p: &Interior, d: &Interior) -> (Blocker, Blocker) {
    (
        Blocker::find([(&p.sl, &d.sl, &p.zl, &d.zl), (&p.su, &d.su, &p.zu, &d.zu)]),
        Blocker::find([(&p.zl, &d.zl, &p.sl, &d.sl), (&p.zu, &d.zu, &p.su, &d.su)]),
    )
}

fn trial_mu(p: &Interior, d: &Interior, ap: f64, ad: f64) -> f64 {
    let count = p.sl.len() + p.su.len();
    if count == 0 {
        return 0.0;
    }
    p.sl.iter()
        .zip(&p.zl)
        .zip(d.sl.iter().zip(&d.zl))
        .chain(p.su.iter().zip(&p.zu).zip(d.su.iter().zip(&d.zu)))
        .map(|((s, z), (ds, dz))| ap.mul_add(*ds, *s).max(0.0) * ad.mul_add(*dz, *z).max(0.0))
        .sum::<f64>()
        / count as f64
}

fn add(a: &mut [f64], b: &[f64], weight: f64) {
    for (a, b) in a.iter_mut().zip(b) {
        *a += weight * b;
    }
}

fn add_interior(dst: &mut Interior, src: &Interior, wp: f64, wd: f64) {
    add(&mut dst.x, &src.x, wp);
    add(&mut dst.sl, &src.sl, wp);
    add(&mut dst.su, &src.su, wp);
    add(&mut dst.y, &src.y, wd);
    add(&mut dst.zl, &src.zl, wd);
    add(&mut dst.zu, &src.zu, wd);
}

fn centrality_rhs(
    s: &[f64],
    z: &[f64],
    ds: &[f64],
    dz: &[f64],
    ap: f64,
    ad: f64,
    target: f64,
    out: &mut [f64],
) {
    for (i, v) in out.iter_mut().enumerate() {
        let slack = ap.mul_add(ds[i], s[i]);
        let dual = ad.mul_add(dz[i], z[i]);
        // The lookahead can cross both boundaries. A positive product of
        // two negative components must not trigger a downward correction.
        let product = if slack < 0.0 && dual < 0.0 {
            0.0
        } else {
            slack * dual
        };
        // Limit removal of large products, following HiPO's MCC safeguard.
        *v = (product.clamp(0.1 * target, 10.0 * target) - product).max(-10.0 * target);
    }
}

/// Use elapsed backend times since NewtonSystem exposes neither factor flops
/// nor sparse operation counts. The measured ratio already includes the
/// difference in factor/solve throughput estimated by HiPO's BLAS coefficient.
fn corrector_budget(factor: Duration, solve: Duration, refinements: usize, limit: usize) -> usize {
    if limit == 0 {
        return 0;
    }
    if solve.is_zero() {
        return 1;
    }
    let ratio = factor.as_secs_f64() / solve.as_secs_f64();
    ((ratio / (1.0 + refinements as f64 / 2.0) - 1.0).floor() as usize).clamp(1, limit)
}

#[allow(clippy::too_many_arguments)]
fn correctors(
    equations: &NewtonEquations<'_>,
    refinement: &mut Refinement,
    d: &mut Interior,
    correction: &mut Interior,
    rhs: &mut NewtonRhs,
    target: f64,
    budget: usize,
    ref_tol: f64,
    inaccurate_tol: f64,
    kkt: &mut dyn NewtonSystem,
    ctl: &Control<'_>,
) -> Result<(), KktError> {
    let p = equations.p;
    rhs.clear_linear();
    let (bp, bd) = blockers(p, d);
    let (mut ap, mut ad) = (bp.alpha, bd.alpha);
    for _ in 0..budget {
        if ap >= 0.95 && ad >= 0.95 {
            break;
        }
        // A short blocked step can leave much larger products than sigma*mu.
        // Measure the neighborhood at the feasible step before looking ahead.
        let target = target.max(0.1 * trial_mu(p, d, ap, ad));
        // Probe a quarter step beyond the current blocker. Only a measured
        // improvement in the feasible boundary can accept this correction.
        let (tp, td) = ((ap + 0.25).min(1.0), (ad + 0.25).min(1.0));
        centrality_rhs(&p.sl, &p.zl, &d.sl, &d.zl, tp, td, target, &mut rhs.cl);
        centrality_rhs(&p.su, &p.zu, &d.su, &d.zu, tp, td, target, &mut rhs.cu);
        // Optional Gondzio centrality correctors are line-searched; accept pass-0
        // whenever backward error <= corr_tol and cap rescue refinement to 1 pass.
        let corr_steps = equations.options.max_refinement_steps.min(1);
        match refinement.direction_with_steps(
            equations,
            rhs,
            correction,
            kkt,
            ctl,
            corr_steps,
            ref_tol.max(1e-9),
            inaccurate_tol,
        ) {
            // This solve is optional. The accepted predictor-corrector direction
            // still uses the current factors and satisfies the linear equations.
            Err(KktError::InaccurateSolve { .. }) => break,
            result => {
                result?;
            }
        }
        // Evaluate all 5 candidate weights in a single fused scan over each vector.
        let weights = [1.0, 0.75, 0.5, 0.25, ap * ad];
        let (mut cp_all, mut cd_all) = ([1.0_f64; 5], [1.0_f64; 5]);
        let fused_scan = |v: &[f64], dv: &[f64], dc: &[f64], alphas: &mut [f64; 5]| {
            for ((&v, &dv), &dc) in v.iter().zip(dv).zip(dc) {
                for idx in 0..5 {
                    let step = weights[idx].mul_add(dc, dv);
                    if -alphas[idx] * step > v {
                        alphas[idx] = -v / step;
                    }
                }
            }
        };
        fused_scan(&p.sl, &d.sl, &correction.sl, &mut cp_all);
        fused_scan(&p.su, &d.su, &correction.su, &mut cp_all);
        fused_scan(&p.zl, &d.zl, &correction.zl, &mut cd_all);
        fused_scan(&p.zu, &d.zu, &correction.zu, &mut cd_all);
        let (mut wp, mut wd, mut best_ap, mut best_ad) = (0.0, 0.0, ap, ad);
        for (idx, &w) in weights.iter().enumerate() {
            if cp_all[idx] > best_ap && cp_all[idx] >= 1.01 * ap {
                (best_ap, wp) = (cp_all[idx], w);
            }
            if cd_all[idx] > best_ad && cd_all[idx] >= 1.01 * ad {
                (best_ad, wd) = (cd_all[idx], w);
            }
            if best_ap == 1.0 && best_ad == 1.0 {
                break;
            }
        }
        if wp == 0.0 && wd == 0.0 {
            break;
        }
        add_interior(d, correction, wp, wd);
        (ap, ad) = (best_ap, best_ad);
    }
    Ok(())
}

/// Backtrack each component before changing the accepted iterate. This also
/// checks x/y for overflow, which positivity checks on bound pairs cannot catch.
fn update(p: &mut Interior, d: &Interior, trial: &mut Interior) -> bool {
    let (bp, bd) = blockers(p, d);
    let target = if bp.value > 0.0 || bd.value > 0.0 {
        0.1 * trial_mu(p, d, bp.alpha, bd.alpha)
    } else {
        0.0
    };
    let (mut ap, mut ad) = (bp.damped(bd.alpha, target), bd.damped(bp.alpha, target));
    let stage = |out: &mut [f64], v: &[f64], d: &[f64], alpha: f64, strict: bool| {
        out.iter_mut().zip(v).zip(d).all(|((out, v), d)| {
            *out = alpha.mul_add(*d, *v);
            out.is_finite() && (!strict || *out > 0.0)
        })
    };
    for _ in 0..32 {
        let p_ok = stage(&mut trial.x, &p.x, &d.x, ap, false)
            && stage(&mut trial.sl, &p.sl, &d.sl, ap, true)
            && stage(&mut trial.su, &p.su, &d.su, ap, true);
        let d_ok = stage(&mut trial.y, &p.y, &d.y, ad, false)
            && stage(&mut trial.zl, &p.zl, &d.zl, ad, true)
            && stage(&mut trial.zu, &p.zu, &d.zu, ad, true);
        if p_ok && d_ok && ap > 0.0 && ad > 0.0 {
            std::mem::swap(p, trial);
            return true;
        }
        if !p_ok {
            ap *= 0.5;
        }
        if !d_ok {
            ad *= 0.5;
        }
    }
    false
}

/// Certificate checks borrow the spare direction's x/y buffers. Absolute
/// product scales are needed only after the objective or Farkas margin passes.
struct CertificateWork<'a> {
    x: &'a mut [f64],
    y: &'a mut [f64],
    scales: &'a mut [f64],
}

fn normalize_vec(candidate: &[f64], out: &mut [f64]) -> bool {
    let scale = norm(candidate);
    if !scale.is_finite() || scale == 0.0 {
        return false;
    }
    for (o, &v) in out.iter_mut().zip(candidate) {
        *o = v / scale;
    }
    true
}

/// Validate a Farkas multiplier in the supplied (unregularized) LP. Choosing
/// bound multipliers from -E^T y removes cancellation between large z_l/z_u.
fn primal_certificate(
    f: Form<'_>,
    bounds: &Bounds,
    candidate: &[f64],
    tol: f64,
    work: &mut CertificateWork<'_>,
    threads: usize,
) -> bool {
    if !normalize_vec(candidate, work.y) {
        return false;
    }
    let (y, st) = (&*work.y, &mut *work.x);
    transpose_par(f, y, st, threads);
    let mut margin = dot(f.b, y);
    let mut mag: f64 = f.b.iter().zip(y).map(|(b, y)| (b * y).abs()).sum();
    for (sign, idx, bnd) in [
        (1.0_f64, &bounds.lower, f.lower),
        (-1.0_f64, &bounds.upper, f.upper),
    ] {
        for &j in idx {
            let z = (-sign * st[j]).max(0.0);
            margin += sign * bnd[j] * z;
            mag += (bnd[j] * z).abs();
            st[j] += sign * z;
        }
    }
    if !margin.is_finite() || !mag.is_finite() || margin <= tol * (1.0 + mag) {
        return false;
    }
    let scales = &mut work.scales[..st.len()];
    column_product_scales(f, y, scales);
    componentwise_zero(st, scales, tol)
}

fn primal_feasible(f: Form<'_>, bounds: &Bounds, x: &[f64], rb: &[f64], tol: f64) -> bool {
    rb.iter()
        .zip(f.b)
        .all(|(r, b)| r.abs() <= tol * (1.0 + b.abs()))
        && bounds
            .lower
            .iter()
            .all(|&j| x[j] >= f.lower[j] - tol * (1.0 + f.lower[j].abs()))
        && bounds
            .upper
            .iter()
            .all(|&j| x[j] <= f.upper[j] + tol * (1.0 + f.upper[j].abs()))
}

/// Count accepted steps within a 1% band, starting only once all three
/// residuals and the mean complementarity are small enough for crossover.
#[derive(Default)]
struct CrossoverWindow {
    anchor: Option<f64>,
    steps: usize,
}

impl CrossoverWindow {
    fn stalled(&mut self, r: &Residuals, opts: &IpmOptions, score: f64) -> bool {
        if !opts.run_crossover
            || r.mu >= 1e-8
            || r.primal > crossover_tolerance(opts.tol.primal_tol)
            || r.dual > crossover_tolerance(opts.tol.dual_tol)
            || r.gap > crossover_tolerance(opts.tol.gap_tol)
        {
            (self.anchor, self.steps) = (None, 0);
            return false;
        }
        if self.anchor.is_some_and(|a| (score - a).abs() <= 0.01 * a) {
            self.steps += 1;
        } else {
            (self.anchor, self.steps) = (Some(score), 0);
        }
        self.steps >= 3
    }
}

fn crossover_tolerance(tol: f64) -> f64 {
    (10.0 * tol).min(1e-6)
}

/// Check the estimated primal and dual infeasibility after dropping to
/// complementarity. Many small bound changes can accumulate in one row.
fn ready_after_dropping(
    f: Form<'_>,
    bounds: &Bounds,
    p: &Interior,
    opts: &IpmOptions,
    trial: &mut Interior,
    threads: usize,
) -> bool {
    let primal_tol = crossover_tolerance(opts.tol.primal_tol);
    let dual_limit = crossover_tolerance(opts.tol.dual_tol) * (1.0 + norm(f.c));
    let dropped = &mut trial.x;
    transpose_par(f, &p.y, dropped, threads);
    for (j, value) in dropped.iter_mut().enumerate() {
        let reduced = f.c[j] - *value;
        if !reduced.is_finite() {
            return false;
        }
        let bound = if reduced >= 0.0 {
            f.lower[j]
        } else {
            f.upper[j]
        };
        if bound.is_finite() && (p.x[j] - bound).abs() <= reduced.abs() {
            *value = bound;
        } else if reduced.abs() <= dual_limit {
            *value = p.x[j];
        } else {
            return false;
        }
    }
    multiply_par(f, dropped, &mut trial.y, threads);
    for (act, b) in trial.y.iter_mut().zip(f.b) {
        *act -= b;
    }
    primal_feasible(f, bounds, dropped, &trial.y, primal_tol)
}

fn dual_certificate(
    f: Form<'_>,
    bounds: &Bounds,
    candidate: &[f64],
    tol: f64,
    work: &mut CertificateWork<'_>,
    threads: usize,
) -> bool {
    if !normalize_vec(candidate, work.x) {
        return false;
    }
    let ray = &mut *work.x;
    // Project out forbidden signs before checking E*d = 0. In particular a
    // boxed variable has exactly zero recession direction, however small its
    // computed direction was compared with an unbounded variable.
    for &j in &bounds.lower {
        ray[j] = ray[j].max(0.0);
    }
    for &j in &bounds.upper {
        ray[j] = ray[j].min(0.0);
    }
    if !(dot(f.c, ray) < -tol * (1.0 + norm(f.c))) {
        return false;
    }
    multiply_par(f, ray, work.y, threads);
    let scales = &mut work.scales[..work.y.len()];
    row_product_scales(f, ray, scales);
    componentwise_zero(work.y, scales, tol)
}

fn copy_iterate(out: &mut Interior, src: &Interior) {
    out.x.copy_from_slice(&src.x);
    out.y.copy_from_slice(&src.y);
    out.sl.copy_from_slice(&src.sl);
    out.su.copy_from_slice(&src.su);
    out.zl.copy_from_slice(&src.zl);
    out.zu.copy_from_slice(&src.zu);
}

struct StepWork {
    d: Interior,
    trial: Interior,
    rhs: NewtonRhs,
    refinement: Refinement,
    scales: Vec<f64>,
}

impl StepWork {
    fn new(f: Form<'_>, bounds: &Bounds, p: &Interior, threads: usize) -> Self {
        Self {
            d: p.clone(),
            trial: p.clone(),
            rhs: NewtonRhs::new(f, bounds),
            refinement: Refinement::new(f, bounds, p, threads),
            scales: vec![0.0; f.num_rows().max(f.num_vars())],
        }
    }

    fn certificates(&mut self) -> CertificateWork<'_> {
        CertificateWork {
            x: &mut self.trial.x,
            y: &mut self.trial.y,
            scales: &mut self.scales,
        }
    }

    /// Compute the Mehrotra predictor-corrector step with optional Gondzio correctors.
    /// Returns `Ok(true)` if the affine direction is a verified recession ray.
    #[allow(clippy::too_many_arguments)]
    fn compute(
        &mut self,
        equations: &NewtonEquations<'_>,
        r: &Residuals,
        factor_time: Duration,
        feasible: bool,
        cert_tol: f64,
        ref_tol: f64,
        inaccurate_tol: f64,
        stalled_steps: usize,
        max_correctors: usize,
        kkt: &mut dyn NewtonSystem,
        ctl: &Control<'_>,
    ) -> Result<bool, KktError> {
        let Self {
            d,
            trial,
            rhs,
            refinement,
            scales,
        } = self;
        let NewtonEquations {
            f,
            bounds,
            p,
            options,
            ..
        } = *equations;
        rhs.set_linear(r);
        let recenter = stalled_steps == RECENTER_AFTER;
        let center = if recenter { 0.5 * r.mu } else { 0.0 };
        for (out, s, z) in [(&mut rhs.cl, &p.sl, &p.zl), (&mut rhs.cu, &p.su, &p.zu)] {
            for (i, v) in out.iter_mut().enumerate() {
                *v = center - s[i] * z[i];
            }
        }
        let affine_time =
            refinement.direction(equations, rhs, d, kkt, ctl, ref_tol, inaccurate_tol)?;
        if feasible
            && dual_certificate(
                f,
                bounds,
                &d.x,
                cert_tol,
                &mut CertificateWork {
                    x: &mut trial.x,
                    y: &mut trial.y,
                    scales,
                },
                ctl.threads,
            )
        {
            return Ok(true);
        }
        if recenter || (rhs.cl.is_empty() && rhs.cu.is_empty()) {
            return Ok(false);
        }
        let (bp, bd) = blockers(p, d);
        // Zero mu is possible when every product underflows in a degenerate tail.
        let sigma = if r.mu > 0.0 {
            (trial_mu(p, d, bp.alpha, bd.alpha) / r.mu)
                .powi(3)
                .clamp(1e-4, 0.5)
        } else {
            0.0
        };
        let target = sigma * r.mu;
        for (out, ds, dz) in [(&mut rhs.cl, &d.sl, &d.zl), (&mut rhs.cu, &d.su, &d.zu)] {
            for (i, v) in out.iter_mut().enumerate() {
                *v += target - ds[i] * dz[i];
            }
        }
        // Keep the affine predictor in the spare direction. On a stall, the
        // quadratic correction can shorten both steps without reducing mu.
        // In that case take the undominated predictor into the MCC search.
        std::mem::swap(d, trial);
        let corrector_time =
            refinement.direction(equations, rhs, d, kkt, ctl, ref_tol, inaccurate_tol)?;
        if stalled_steps >= 2 {
            let (cp, cd) = blockers(p, d);
            if bp.alpha >= cp.alpha
                && bd.alpha >= cd.alpha
                && trial_mu(p, trial, bp.alpha, bd.alpha) < trial_mu(p, d, cp.alpha, cd.alpha)
            {
                std::mem::swap(d, trial);
            }
        }
        let mut budget = corrector_budget(
            factor_time,
            (affine_time + corrector_time) / 2,
            options.max_refinement_steps,
            max_correctors,
        );
        // A second cheap RHS can recover a blocked step before paying for
        // another factorization. Respect the caller's correction limit.
        if stalled_steps >= 2 {
            budget = budget.max(2.min(max_correctors));
        }
        if budget > 0 {
            correctors(
                equations,
                refinement,
                d,
                trial,
                rhs,
                target,
                budget,
                ref_tol,
                inaccurate_tol,
                kkt,
                ctl,
            )?;
        }
        Ok(false)
    }
}

fn finish(
    f: Form<'_>,
    bounds: &Bounds,
    p: Interior,
    status: BarrierStatus,
    iterations: usize,
    r: &mut Residuals,
    mut h: Vec<f64>,
    threads: usize,
) -> BarrierExit {
    r.evaluate_par(f, bounds, &p, threads);
    bounds.diagonal(&p, &mut h);
    BarrierExit {
        status,
        iterations,
        primal_obj: r.primal_obj,
        dual_obj: r.dual_obj,
        primal_residual: r.primal,
        dual_residual: r.dual,
        rel_gap: r.gap,
        mu: r.mu,
        barrier_diag: h,
        iterate: p,
    }
}

/// Solve a prepared bounded equality-form LP with a caller-owned Newton backend.
/// A failed or stalled solve returns its best finite, strictly positive iterate.
/// Infeasibility statuses require a checked Farkas multiplier or recession ray;
/// slow progress or a small complementarity alone never establishes either.
pub fn run_barrier(
    f: Form<'_>,
    kkt: &mut dyn NewtonSystem,
    opts: &IpmOptions,
    ctl: &Control<'_>,
) -> BarrierExit {
    let bounds = Bounds::new(f);
    let mut p = Interior {
        x: vec![0.0; f.num_vars()],
        y: vec![0.0; f.num_rows()],
        sl: vec![1.0; bounds.lower.len()],
        zl: vec![1.0; bounds.lower.len()],
        su: vec![1.0; bounds.upper.len()],
        zu: vec![1.0; bounds.upper.len()],
    };
    for &j in &bounds.lower {
        p.x[j] = p.x[j].max(f.lower[j]);
    }
    for &j in &bounds.upper {
        p.x[j] = p.x[j].min(f.upper[j]);
    }
    let mut r = Residuals::new(f, &bounds);
    let mut h = vec![1.0; f.num_vars()];
    if ctl.is_stopped() {
        return finish(f, &bounds, p, stop_status(ctl), 0, &mut r, h, ctl.threads);
    }
    // The bound-projected seed is also valid if initialization is interrupted.
    let mut best = p.clone();
    let mut work = StepWork::new(f, &bounds, &p, ctl.threads);
    let (prof, t_all, t_sp) = (barrier_profile_enabled(), Instant::now(), Instant::now());
    if let Err(err) = starting_point(f, &bounds, &mut p, &mut work, &mut r.rb, &h, kkt, ctl) {
        return finish(
            f,
            &bounds,
            best,
            error_status(err, ctl),
            0,
            &mut r,
            h,
            ctl.threads,
        );
    }
    let dt_start = t_sp.elapsed().as_secs_f64();
    let (mut dt_eval, mut dt_cert, mut dt_step, mut dt_upd) = (0.0, 0.0, 0.0, 0.0);
    let (mut best_score, mut progress_score, mut last_progress) = (f64::INFINITY, f64::INFINITY, 0);
    let mut crossover_window = CrossoverWindow::default();
    let (mut previous_reg, mut prev_retried, mut initial_mu) = (
        Reg {
            primal: 0.0,
            dual: 0.0,
        },
        false,
        0.0,
    );
    // The original-unit crossover check needs 8 digits; pure interior solves
    // (`run_crossover == false`) honor the caller's requested tolerances.
    let tol = if opts.run_crossover {
        Tolerances {
            primal_tol: opts.tol.primal_tol.min(1e-8),
            dual_tol: opts.tol.dual_tol.min(1e-8),
            gap_tol: opts.tol.gap_tol.min(1e-8),
        }
    } else {
        opts.tol
    };
    let cert_tol = tol.primal_tol.min(tol.dual_tol) * 0.1;
    let ref_tol = if opts.run_crossover {
        opts.kkt.refinement_tol
    } else {
        let t = opts
            .tol
            .primal_tol
            .min(opts.tol.dual_tol)
            .min(opts.tol.gap_tol);
        opts.kkt.refinement_tol.max((t * 1e-4).min(1e-9))
    };
    let inaccurate_tol = if opts.run_crossover {
        1e-8
    } else {
        (ref_tol * 100.0).clamp(1e-8, 1e-6)
    };
    let mut iteration = 0usize;
    let status = loop {
        let t0 = Instant::now();
        r.evaluate_par(f, &bounds, &p, ctl.threads);
        bounds.diagonal(&p, &mut h);
        dt_eval += t0.elapsed().as_secs_f64();
        if !r.is_finite() || !finite(&h) {
            break BarrierStatus::NumericalError;
        }
        if iteration == 0 {
            initial_mu = r.mu;
        }
        let score = r.score(&tol);
        if score < best_score {
            copy_iterate(&mut best, &p);
            best_score = score;
        }
        if ctl.is_stopped() {
            break stop_status(ctl);
        }
        if score < 0.99 * progress_score {
            (progress_score, last_progress) = (score, iteration);
        }
        if r.primal <= tol.primal_tol && r.dual <= tol.dual_tol && r.gap <= tol.gap_tol {
            break BarrierStatus::OptimalInterior;
        }
        let t_c = Instant::now();
        if primal_certificate(
            f,
            &bounds,
            &p.y,
            cert_tol,
            &mut work.certificates(),
            ctl.threads,
        ) {
            break BarrierStatus::PrimalInfeasible;
        }
        let mut feasible = primal_feasible(f, &bounds, &p.x, &r.rb, opts.tol.primal_tol);
        if feasible
            && dual_certificate(
                f,
                &bounds,
                &p.x,
                cert_tol,
                &mut work.certificates(),
                ctl.threads,
            )
        {
            break BarrierStatus::DualInfeasible;
        }
        dt_cert += t_c.elapsed().as_secs_f64();
        if iteration == opts.max_iter {
            break BarrierStatus::MaxIterations;
        }
        if crossover_window.stalled(&r, opts, score)
            && ready_after_dropping(f, &bounds, &p, opts, &mut work.trial, ctl.threads)
        {
            // Pass the checked iterate to the driver's verified crossover.
            // OptimalInterior remains reserved for the requested tolerances.
            return finish(
                f,
                &bounds,
                p,
                BarrierStatus::Stalled,
                iteration,
                &mut r,
                h,
                ctl.threads,
            );
        }
        let stalled = iteration - last_progress;
        if stalled >= 25 {
            break BarrierStatus::Stalled;
        }
        // Recenter from the best accepted point once per stagnant spell.
        // Dropping the second-order product avoids repeating the blocked step.
        if stalled == RECENTER_AFTER {
            crossover_window = CrossoverWindow::default();
            copy_iterate(&mut p, &best);
            r.evaluate_par(f, &bounds, &p, ctl.threads);
            bounds.diagonal(&p, &mut h);
            feasible = primal_feasible(f, &bounds, &p.x, &r.rb, opts.tol.primal_tol);
        }
        let mut reg = regularization(&r, initial_mu, previous_reg, prev_retried, &p.y);
        let t_st = Instant::now();
        let step = solve_regularized(kkt, &h, &mut reg, ctl, |kkt, reg, factor_time| {
            work.compute(
                &NewtonEquations {
                    f,
                    bounds: &bounds,
                    p: &p,
                    reg,
                    options: &opts.kkt,
                },
                &r,
                factor_time,
                feasible,
                cert_tol,
                ref_tol,
                inaccurate_tol,
                stalled,
                opts.max_correctors,
                kkt,
                ctl,
            )
        });
        dt_step += t_st.elapsed().as_secs_f64();
        match step {
            Ok((true, _)) => break BarrierStatus::DualInfeasible,
            Ok((false, attempts)) => (previous_reg, prev_retried) = (reg, attempts > 0),
            Err(e) => break error_status(e, ctl),
        }
        let t_u = Instant::now();
        if !update(&mut p, &work.d, &mut work.trial) {
            break BarrierStatus::NumericalError;
        }
        dt_upd += t_u.elapsed().as_secs_f64();
        iteration += 1;
    };
    let accepted = match status {
        BarrierStatus::OptimalInterior
        | BarrierStatus::PrimalInfeasible
        | BarrierStatus::DualInfeasible => p,
        _ => best,
    };
    if prof {
        eprintln!(
            "  [BAR prof] it={} tot={:.3}s start={:.3}s eval={:.3}s cert={:.3}s step={:.3}s upd={:.3}s (p={:.1e} d={:.1e} g={:.1e})",
            iteration,
            t_all.elapsed().as_secs_f64(),
            dt_start,
            dt_eval,
            dt_cert,
            dt_step,
            dt_upd,
            r.primal,
            r.dual,
            r.gap,
        );
    }
    finish(
        f,
        &bounds,
        accepted,
        status,
        iteration,
        &mut r,
        h,
        ctl.threads,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{Csc, FactorStats, SolveStats, Tolerances};
    use crate::test_oracle::DenseOracleNewton;
    use std::sync::atomic::AtomicBool;
    use std::time::Instant;
    use zlp_simplex::dual_row::INF;
    use zlp_simplex::mps::LpModel;
    use zlp_simplex::simplex::{self, DualSimplexOptions, LpStatus};

    fn check_certificate(f: Form<'_>, candidate: &[f64], tol: f64, primal: bool) -> bool {
        let bounds = Bounds::new(f);
        let mut work = CertificateWork {
            x: &mut vec![0.0; f.num_vars()],
            y: &mut vec![0.0; f.num_rows()],
            scales: &mut vec![0.0; f.num_vars().max(f.num_rows())],
        };
        if primal {
            primal_certificate(f, &bounds, candidate, tol, &mut work, 1)
        } else {
            dual_certificate(f, &bounds, candidate, tol, &mut work, 1)
        }
    }

    struct Problem {
        model: LpModel,
        row: Vec<u32>,
        logical: Vec<u32>,
        b: Vec<f64>,
        c: Vec<f64>,
        lower: Vec<f64>,
        upper: Vec<f64>,
    }

    impl Problem {
        fn new(a: &[&[f64]], c: &[f64], lower: &[f64], upper: &[f64], rows: &[(f64, f64)]) -> Self {
            let mut start = vec![0];
            let mut index = Vec::new();
            let mut value = Vec::new();
            for j in 0..c.len() {
                for (i, row) in a.iter().enumerate() {
                    if row[j] != 0.0 {
                        index.push(i);
                        value.push(row[j]);
                    }
                }
                start.push(index.len());
            }
            let model = LpModel {
                name: "barrier-test".into(),
                num_row: a.len(),
                num_col: c.len(),
                obj_offset: 0.0,
                col_cost: c.to_vec(),
                col_lb: lower.to_vec(),
                col_ub: upper.to_vec(),
                col_is_int: vec![false; c.len()],
                row_lb: rows.iter().map(|r| r.0).collect(),
                row_ub: rows.iter().map(|r| r.1).collect(),
                a_start: start,
                a_index: index,
                a_value: value,
            };
            let mut p = Self {
                row: model.a_index.iter().map(|&i| i as u32).collect(),
                logical: Vec::new(),
                b: Vec::new(),
                c: c.to_vec(),
                lower: lower.to_vec(),
                upper: upper.to_vec(),
                model,
            };
            for (i, &(lo, hi)) in rows.iter().enumerate() {
                if lo == hi {
                    p.b.push(lo);
                } else {
                    p.b.push(0.0);
                    p.logical.push(i as u32);
                    p.c.push(0.0);
                    p.lower.push(-hi);
                    p.upper.push(-lo);
                }
            }
            // Mirror preparation at the model boundary. The barrier receives
            // IEEE infinities even though the simplex model uses a sentinel.
            for l in &mut p.lower {
                if *l == -INF {
                    *l = f64::NEG_INFINITY;
                }
            }
            for u in &mut p.upper {
                if *u == INF {
                    *u = f64::INFINITY;
                }
            }
            p
        }

        fn form(&self) -> Form<'_> {
            Form {
                structural: Csc {
                    rows: self.model.num_row,
                    cols: self.model.num_col,
                    start: &self.model.a_start,
                    row: &self.row,
                    value: &self.model.a_value,
                },
                logical_row: &self.logical,
                b: &self.b,
                c: &self.c,
                lower: &self.lower,
                upper: &self.upper,
                offset: self.model.obj_offset,
            }
        }

        /// Eliminate the two bound and two complementarity equations, then recover
        /// their directions using the same RHS. Time only the backend solve.
        fn solve(&self) -> BarrierExit {
            let f = self.form();
            run_barrier(
                f,
                &mut DenseOracleNewton::from_form(f),
                &tight_options(),
                &Control::default(),
            )
        }

        fn compare(&self) -> BarrierExit {
            let result = self.solve();
            let reference = simplex::solve_lp(&self.model, &DualSimplexOptions::default());
            assert_eq!(reference.status, LpStatus::Optimal, "{reference:?}");
            assert_eq!(result.status, BarrierStatus::OptimalInterior, "{result:?}");
            assert!(
                (result.primal_obj - reference.objective).abs() < 1e-7,
                "{result:?}; {reference:?}"
            );
            assert!(
                result.primal_residual < 1e-7
                    && result.dual_residual < 1e-7
                    && result.rel_gap < 1e-7,
                "{result:?}"
            );
            assert!(usable(&result.iterate));
            let f = self.form();
            let bounds = Bounds::new(f);
            let mut r = Residuals::new(f, &bounds);
            r.evaluate(f, &bounds, &result.iterate);
            assert!(primal_feasible(f, &bounds, &result.iterate.x, &r.rb, 1e-7));
            let mut h = vec![0.0; f.num_vars()];
            bounds.diagonal(&result.iterate, &mut h);
            assert_eq!(result.barrier_diag, h);
            assert!(finite(&result.barrier_diag));
            // Independently check the unscaled original row activities.
            for i in 0..self.model.num_row {
                let activity: f64 = (0..self.model.num_col)
                    .map(|j| {
                        (self.model.a_start[j]..self.model.a_start[j + 1])
                            .filter(|&k| self.model.a_index[k] == i)
                            .map(|k| self.model.a_value[k] * result.iterate.x[j])
                            .sum::<f64>()
                    })
                    .sum();
                assert!(
                    activity >= self.model.row_lb[i] - 1e-7
                        && activity <= self.model.row_ub[i] + 1e-7
                );
            }
            result
        }
    }

    fn tight_options() -> IpmOptions {
        IpmOptions {
            tol: Tolerances {
                primal_tol: 1e-10,
                dual_tol: 1e-10,
                gap_tol: 1e-10,
            },
            ..Default::default()
        }
    }

    #[test]
    fn coupled_box_lp_reaches_eight_digit_accuracy() {
        use crate::kkt::analyze_kkt;
        let m = 192;
        let n = 2 * m + 3;
        let mut rows = vec![vec![0.0; n]; m];
        let mut cost = vec![0.0; n];
        let mut b = Vec::new();
        for (i, row) in rows.iter_mut().enumerate() {
            row[i] = 1.0;
            row[m + i] = 1.0;
            row[m + (i + 1) % m] = -0.75;
            row[m + (i + 13) % m] = 0.25;
            for j in 0..3 {
                row[2 * m + j] = (((i + 3) * (j + 7)) % 17) as f64 / 64.0;
            }
            // Choose a feasible interior point before assigning nonuniform costs.
            let rhs = row
                .iter()
                .enumerate()
                .map(|(j, a)| a * (0.1 + (j % 11) as f64 / 16.0))
                .sum();
            b.push((rhs, rhs));
        }
        for (j, c) in cost.iter_mut().enumerate() {
            *c = ((j * 31 % 67) as f64 - 33.0) / 16.0;
        }
        let rows: Vec<&[f64]> = rows.iter().map(Vec::as_slice).collect();
        let p = Problem::new(&rows, &cost, &vec![0.0; n], &vec![1.0; n], &b);
        let f = p.form();
        let ctl = Control::default();
        let opts = IpmOptions {
            // Fix the MCC count so the iteration bound is independent of timing.
            max_correctors: 1,
            ..Default::default()
        };
        let mut kkt = analyze_kkt(f, &opts.kkt, &ctl).unwrap();
        let result = run_barrier(f, &mut *kkt, &opts, &ctl);
        eprintln!(
            "coupled box: {:?} in {} iterations, residuals {:e} {:e} {:e}",
            result.status,
            result.iterations,
            result.primal_residual,
            result.dual_residual,
            result.rel_gap
        );
        assert_eq!(result.status, BarrierStatus::OptimalInterior);
        assert!(result.iterations <= 9);
        // Recompute stationarity, row activity and the primal-dual gap directly.
        let x = &result.iterate.x;
        let y = &result.iterate.y;
        let mut activity = vec![0.0; m];
        for j in 0..n {
            let mut reduced = cost[j] - result.iterate.zl[j] + result.iterate.zu[j];
            for k in f.structural.start[j]..f.structural.start[j + 1] {
                let i = f.structural.row[k] as usize;
                let v = f.structural.value[k];
                activity[i] += v * x[j];
                reduced -= v * y[i];
            }
            assert!(reduced.abs() <= 1e-8 && (-1e-8..=1.0 + 1e-8).contains(&x[j]));
        }
        assert!(activity.iter().zip(f.b).all(|(a, b)| (a - b).abs() <= 1e-8));
        let primal = dot(&cost, x);
        let dual = dot(f.b, y) - result.iterate.zu.iter().sum::<f64>();
        assert!((primal - dual).abs() <= 1e-8 * (1.0 + primal.abs() + dual.abs()));
        assert!(
            result.primal_residual <= 1e-8
                && result.dual_residual <= 1e-8
                && result.rel_gap <= 1e-8
        );
    }

    fn bounded_problem() -> Problem {
        Problem::new(
            &[&[1.0, 1.0], &[1.0, 0.0], &[0.0, 1.0]],
            &[-3.0, -2.0],
            &[0.0, 0.0],
            &[10.0, 10.0],
            &[(-INF, 4.0), (-INF, 2.0), (-INF, 3.0)],
        )
    }

    #[test]
    fn bounded_lp_matches_simplex() {
        let p = bounded_problem();
        let result = p.compare();
        assert!((result.iterate.x[0] - 2.0).abs() < 1e-7);
        assert!((result.iterate.x[1] - 2.0).abs() < 1e-7);
    }

    #[test]
    fn free_fixed_and_ranged_rows_match_simplex() {
        let p = Problem::new(
            &[&[1.0, 1.0, 1.0], &[1.0, -1.0, 0.0]],
            &[1.0, 0.0, 2.0],
            &[-INF, 2.0, 0.0],
            &[INF, 2.0, INF],
            &[(3.0, 5.0), (-1.0, 4.0)],
        );
        let result = p.compare();
        assert!((result.iterate.x[0] - 1.0).abs() < 1e-7);
        assert!((result.iterate.x[1] - 2.0).abs() < 1e-7);
        assert!(result.iterate.x[2].abs() < 1e-7);
        assert_eq!(result.iterate.sl.len(), 4);
        assert_eq!(result.iterate.su.len(), 3);
    }

    #[test]
    fn degenerate_lp_and_redundant_rows_match_simplex() {
        let p = Problem::new(
            &[&[1.0, 1.0], &[2.0, 2.0], &[1.0, 0.0], &[0.0, 1.0]],
            &[1.0, 1.0],
            &[0.0, 0.0],
            &[1.0, 1.0],
            &[(1.0, 1.0), (2.0, 2.0), (-INF, 1.0), (-INF, 1.0)],
        );
        p.compare();
        // A fixed optimum with no strictly feasible primal point.
        Problem::new(
            &[&[1.0, 1.0]],
            &[1.0, 2.0],
            &[0.0, 0.0],
            &[INF, INF],
            &[(0.0, 0.0)],
        )
        .compare();
    }

    #[test]
    fn nearly_parallel_rows_and_forced_active_bound_converge_quickly() {
        use crate::{api::KktFormulation, kkt::analyze_kkt};
        // The row difference fixes y = 1, and the last row pins z to its
        // lower bound. Thus x = 1 even though the rows differ by only 1e-4.
        let delta = 1e-4;
        let model = Problem::new(
            &[&[1.0, 1.0, 1.0], &[1.0, 1.0 + delta, 1.0], &[0.0, 0.0, 1.0]],
            &[1.0, 0.0, 1.0],
            &[0.0; 3],
            &[2.0; 3],
            &[(2.0, 2.0), (2.0 + delta, 2.0 + delta), (0.0, 0.0)],
        );
        let f = model.form();
        let ctl = Control::default();
        for formulation in [KktFormulation::NormalEquations, KktFormulation::Augmented] {
            let mut opts = tight_options();
            opts.kkt.formulation = formulation;
            let mut kkt = analyze_kkt(f, &opts.kkt, &ctl).unwrap();
            let result = run_barrier(f, kkt.as_mut(), &opts, &ctl);
            assert_eq!(
                result.status,
                BarrierStatus::OptimalInterior,
                "{formulation:?}: {result:?}"
            );
            assert!(result.iterations <= 15, "{formulation:?}: {result:?}");
            assert!((result.primal_obj - 1.0).abs() < 1e-6);
            assert!((result.iterate.x[1] - 1.0).abs() < 1e-6);
            assert!(result.primal_residual <= opts.tol.primal_tol);
            assert!(result.dual_residual <= opts.tol.dual_tol);
            assert!(result.rel_gap <= opts.tol.gap_tol);
            assert!(usable(&result.iterate));
        }
    }

    #[test]
    fn large_boxed_cost_does_not_delay_convergence_on_the_optimal_face() {
        // Only the first column has a large reduced cost. At the optimum
        // it sits at zero and the other two columns share one unit.
        for (cost, max_iter) in [(1e3, 5), (1e6, 6), (1e9, 7)] {
            let model = Problem::new(
                &[&[0.0, 1.0, 1.0]],
                &[cost, 1.0, 1.0],
                &[0.0; 3],
                &[2.0; 3],
                &[(1.0, 1.0)],
            );
            let result = model.solve();
            assert_eq!(
                result.status,
                BarrierStatus::OptimalInterior,
                "{cost}: {result:?}"
            );
            assert!(result.iterations <= max_iter, "{cost}: {result:?}");
            assert!((result.primal_obj - 1.0).abs() < 1e-9);
        }
    }

    #[test]
    fn zero_objective_skips_dual_projection_and_handles_dependent_rows() {
        let p = Problem::new(
            &[&[1.0, 1.0], &[2.0, 2.0]],
            &[0.0, 0.0],
            &[0.0, 0.0],
            &[1.0, 1.0],
            &[(0.0, 0.0), (0.0, 0.0)],
        );
        let mut kkt = TrackingNewton::new(p.form());
        let result = run_barrier(p.form(), &mut kkt, &tight_options(), &Control::default());
        assert_eq!(result.status, BarrierStatus::OptimalInterior, "{result:?}");
        assert!(result.iterations <= 10, "{result:?}");
        assert_eq!(kkt.factor_solves[1], 1);
        assert!(result.iterate.x.iter().all(|v| v.abs() < 1e-9));
    }

    #[test]
    fn primal_infeasible_certificate_matches_simplex() {
        let p = Problem::new(&[&[1.0]], &[1.0], &[0.0], &[1.0], &[(2.0, 2.0)]);
        let result = p.solve();
        assert_eq!(
            simplex::solve_lp(&p.model, &DualSimplexOptions::default()).status,
            LpStatus::Infeasible
        );
        assert_eq!(result.status, BarrierStatus::PrimalInfeasible, "{result:?}");
        assert!(check_certificate(p.form(), &result.iterate.y, 1e-10, true));
        assert!(usable(&result.iterate));
    }

    #[test]
    fn dual_infeasible_unbounded_ray_matches_simplex() {
        let p = Problem::new(
            &[&[1.0, -1.0]],
            &[-1.0, 0.0],
            &[0.0, 0.0],
            &[INF, INF],
            &[(0.0, 0.0)],
        );
        let result = p.solve();
        assert_eq!(
            simplex::solve_lp(&p.model, &DualSimplexOptions::default()).status,
            LpStatus::Unbounded
        );
        assert_eq!(result.status, BarrierStatus::DualInfeasible, "{result:?}");
        assert!(usable(&result.iterate));
    }

    #[test]
    fn all_free_optimal_unbounded_and_inconsistent_equalities() {
        Problem::new(
            &[&[1.0, 1.0]],
            &[2.0, 2.0],
            &[-INF, -INF],
            &[INF, INF],
            &[(3.0, 3.0)],
        )
        .compare();
        let p = Problem::new(
            &[&[1.0, -1.0]],
            &[-1.0, 0.0],
            &[-INF, -INF],
            &[INF, INF],
            &[(1.0, 1.0)],
        );
        assert_eq!(p.solve().status, BarrierStatus::DualInfeasible);
        let p = Problem::new(
            &[&[1.0], &[1.0]],
            &[0.0],
            &[-INF],
            &[INF],
            &[(1.0, 1.0), (2.0, 2.0)],
        );
        assert_eq!(p.solve().status, BarrierStatus::PrimalInfeasible);
    }

    #[test]
    fn upper_only_zero_cost_and_empty_models() {
        Problem::new(
            &[&[1.0, 1.0]],
            &[-1.0, 0.0],
            &[-INF, -INF],
            &[2.0, INF],
            &[(1.0, 1.0)],
        )
        .compare();
        Problem::new(
            &[&[1.0, 1.0]],
            &[0.0, 0.0],
            &[0.0, 0.0],
            &[INF, INF],
            &[(2.0, 2.0)],
        )
        .compare();
        assert_eq!(
            Problem::new(&[], &[], &[], &[], &[]).solve().status,
            BarrierStatus::OptimalInterior
        );
        Problem::new(&[], &[-1.0, 2.0], &[0.0, -3.0], &[2.0, 4.0], &[]).compare();
    }

    #[test]
    fn cancelled_deadline_and_iteration_limit_preserve_positive_iterates() {
        let p = bounded_problem();
        let f = p.form();
        let mut kkt = DenseOracleNewton::from_form(f);
        let cancel = AtomicBool::new(true);
        let ctl = Control {
            cancel: Some(&cancel),
            ..Default::default()
        };
        let result = run_barrier(f, &mut kkt, &tight_options(), &ctl);
        assert_eq!(result.status, BarrierStatus::Cancelled);
        assert!(usable(&result.iterate));
        let ctl = Control {
            deadline: Some(Instant::now()),
            ..Default::default()
        };
        assert_eq!(
            run_barrier(f, &mut kkt, &tight_options(), &ctl).status,
            BarrierStatus::TimeLimit
        );
        let opts = IpmOptions {
            max_iter: 0,
            ..tight_options()
        };
        let result = run_barrier(f, &mut kkt, &opts, &Control::default());
        assert_eq!(result.status, BarrierStatus::MaxIterations);
        assert_eq!(result.iterations, 0);
        assert!(usable(&result.iterate));
    }

    struct TrackingNewton {
        inner: DenseOracleNewton,
        factors: usize,
        solves: usize,
        retry_failures: usize,
        regs: Vec<Reg>,
        factor_solves: Vec<usize>,
        singular_forever: bool,
        fail_solve: Option<usize>,
        inaccurate_once: Option<usize>,
        primal_solve_bias: f64,
        last_solve: usize,
    }

    impl TrackingNewton {
        fn new(f: Form<'_>) -> Self {
            Self {
                inner: DenseOracleNewton::from_form(f),
                factors: 0,
                solves: 0,
                retry_failures: 0,
                regs: Vec::new(),
                factor_solves: Vec::new(),
                singular_forever: false,
                fail_solve: None,
                inaccurate_once: None,
                primal_solve_bias: 0.0,
                last_solve: 0,
            }
        }
    }

    impl NewtonSystem for TrackingNewton {
        fn refactor(
            &mut self,
            h: &[f64],
            reg: Reg,
            ctl: &Control<'_>,
        ) -> Result<FactorStats, KktError> {
            self.factors += 1;
            self.regs.push(reg);
            self.factor_solves.push(self.solves - self.last_solve);
            self.last_solve = self.solves;
            if self.singular_forever || self.retry_failures > 0 {
                self.retry_failures = self.retry_failures.saturating_sub(1);
                return Err(KktError::FactorFailed("injected failed factor".into()));
            }
            self.inner.refactor(h, reg, ctl)
        }
        /// Eliminate the two bound and two complementarity equations, then recover
        /// their directions using the same RHS. Time only the backend solve.
        fn solve(
            &mut self,
            rx: &[f64],
            ry: &[f64],
            dx: &mut [f64],
            dy: &mut [f64],
            ctl: &Control<'_>,
        ) -> Result<SolveStats, KktError> {
            self.solves += 1;
            if self.inaccurate_once == Some(self.solves)
                || self.fail_solve.is_some_and(|first| self.solves >= first)
            {
                return Err(KktError::InaccurateSolve { residual: 1.0 });
            }
            let stats = self.inner.solve(rx, ry, dx, dy, ctl)?;
            if self.primal_solve_bias != 0.0 {
                dx[0] += self.primal_solve_bias;
            }
            Ok(stats)
        }
    }

    #[test]
    fn stalled_ready_iterate_crosses_to_a_verified_basis() {
        use crate::{crossover::run_crossover, form::PreparedForm};

        // The first column is free and basic. Inject a reproducible solve
        // error there while the second column converges to its lower bound.
        let model = Problem::new(
            &[&[1.0, 0.0]],
            &[0.0, 1.0],
            &[-INF, 0.0],
            &[INF, INF],
            &[(1.0, 1.0)],
        );
        let ctl = Control::default();
        let prepared = PreparedForm::prepare(&model.model, false, &ctl).unwrap();
        let f = prepared.form();
        let mut opts = IpmOptions {
            max_correctors: 0,
            ..Default::default()
        };
        opts.kkt.max_refinement_steps = 0;
        let solve = |opts: &IpmOptions| {
            let mut kkt = TrackingNewton::new(f);
            kkt.primal_solve_bias = 4e-7;
            run_barrier(f, &mut kkt, opts, &ctl)
        };
        let early = solve(&opts);
        assert_eq!(early.status, BarrierStatus::Stalled, "{early:?}");
        assert!(early.primal_residual > opts.tol.primal_tol && early.mu < 1e-8);
        let basic = run_crossover(
            &model.model,
            &prepared.crossover_seed(&early),
            &opts.tol,
            &ctl,
        )
        .unwrap();
        assert_eq!(basic.col_value, [1.0, 0.0]);
        assert_eq!(basic.objective, 0.0);
        opts.run_crossover = false;
        let late = solve(&opts);
        assert!(
            early.iterations + 10 < late.iterations,
            "{early:?} {late:?}"
        );
    }

    #[test]
    fn crossover_window_restarts_after_progress_or_loss_of_readiness() {
        let model = bounded_problem();
        let f = model.form();
        let opts = IpmOptions::default();
        let mut r = Residuals::new(f, &Bounds::new(f));
        r.primal = 2e-7;
        r.mu = 1e-9;
        let mut window = CrossoverWindow::default();
        let mut observe = |r: &Residuals| window.stalled(r, &opts, r.score(&opts.tol));
        for _ in 0..3 {
            assert!(!observe(&r));
        }
        r.primal *= 0.9;
        assert!(!observe(&r));
        r.gap = 2e-6;
        assert!(!observe(&r));
        r.gap = 0.0;
        for _ in 0..3 {
            assert!(!observe(&r));
        }
        assert!(observe(&r));
    }

    #[test]
    fn small_products_can_hide_a_large_row_residual_after_dropping() {
        let model = Problem::new(
            &[&[3.0, 3.0]],
            &[1e-6; 2],
            &[0.0; 2],
            &[INF; 2],
            &[(1.5e-6, 1.5e-6)],
        );
        let p = Interior {
            x: vec![2.5e-7; 2],
            y: vec![0.0],
            sl: vec![2.5e-7; 2],
            zl: vec![1e-6; 2],
            su: vec![],
            zu: vec![],
        };
        let f = model.form();
        let bounds = Bounds::new(f);
        let mut r = Residuals::new(f, &bounds);
        r.evaluate(f, &bounds, &p);
        assert!(r.primal < 1e-15 && r.dual < 1e-15 && r.mu < 1e-12);
        assert!(!ready_after_dropping(
            f,
            &bounds,
            &p,
            &IpmOptions::default(),
            &mut p.clone(),
            1
        ));
    }

    #[test]
    fn double_boundary_crossing_requests_positive_centrality_correction() {
        let mut correction = [0.0];
        centrality_rhs(
            &[1e-5],
            &[1e-5],
            &[-3e-5],
            &[-3e-5],
            1.0,
            1.0,
            1e-12,
            &mut correction,
        );
        assert!(correction[0] > 0.0);
    }

    #[test]
    fn nearly_dependent_equalities_with_two_forced_zero_columns() {
        use crate::{api::KktFormulation, kkt::analyze_kkt};
        // Subtracting the first two rows fixes x[1] near one. The last
        // equality forces both nonnegative columns to zero.
        // At delta=1e-7 the dual objective subtracts terms of order 1e7.
        for (delta, gap_tol, budget) in [(1e-5, 1e-10, 10), (1e-6, 1e-10, 12), (1e-7, 1e-9, 40)] {
            let model = Problem::new(
                &[
                    &[1.0, 1.0, 1.0, 0.0],
                    &[1.0, 1.0 + delta, 1.0, 0.0],
                    &[0.0, 0.0, 1.0, 1.0],
                ],
                &[1.0, 0.0, 1.0, 1.0],
                &[0.0; 4],
                &[2.0; 4],
                &[(2.0, 2.0), (2.0 + delta, 2.0 + delta), (0.0, 0.0)],
            );
            for form in [KktFormulation::NormalEquations, KktFormulation::Augmented] {
                let mut opts = tight_options();
                opts.kkt.formulation = form;
                opts.max_iter = budget;
                opts.tol.gap_tol = gap_tol;
                opts.max_correctors = 1;
                opts.run_crossover = false;
                let ctl = Control::default();
                let f = model.form();
                let mut kkt = analyze_kkt(f, &opts.kkt, &ctl).unwrap();
                let result = run_barrier(f, kkt.as_mut(), &opts, &ctl);
                assert_eq!(
                    result.status,
                    BarrierStatus::OptimalInterior,
                    "{delta} {form:?}: {result:?}"
                );
                assert!(result.primal_residual <= opts.tol.primal_tol);
                assert!(result.dual_residual <= opts.tol.dual_tol);
                assert!(result.rel_gap <= opts.tol.gap_tol);
                assert!((result.primal_obj - 1.0).abs() < 1e-8);
                assert!(result.iterate.x[2..].iter().all(|x| x.abs() < 1e-9));
            }
        }
    }

    #[test]
    fn factor_failures_retry_with_bounded_regularization() {
        let p = bounded_problem();
        let f = p.form();
        let mut kkt = TrackingNewton::new(f);
        kkt.retry_failures = 2;
        let result = run_barrier(f, &mut kkt, &tight_options(), &Control::default());
        assert_eq!(result.status, BarrierStatus::OptimalInterior, "{result:?}");
        assert_eq!(kkt.regs[0], Reg::default());
        assert_eq!(kkt.regs[1].primal, kkt.regs[0].primal * 10.0);
        assert_eq!(kkt.regs[2].dual, kkt.regs[1].dual * 10.0);
        let mut kkt = TrackingNewton::new(f);
        kkt.singular_forever = true;
        let result = run_barrier(f, &mut kkt, &tight_options(), &Control::default());
        assert_eq!(result.status, BarrierStatus::NumericalError);
        assert_eq!(kkt.factors, MAX_FACTOR_RETRIES + 1);
        assert!(usable(&result.iterate));
    }

    #[test]
    fn predictor_corrector_and_mcc_reuse_one_factorization() {
        let p = bounded_problem();
        let f = p.form();
        let mut kkt = TrackingNewton::new(f);
        let result = run_barrier(f, &mut kkt, &tight_options(), &Control::default());
        assert_eq!(result.status, BarrierStatus::OptimalInterior);
        assert_eq!(kkt.factors, result.iterations + 1);
        assert!(kkt.solves >= 2 + 2 * result.iterations);
        assert!(
            kkt.factor_solves.iter().any(|&solves| solves > 2),
            "MCC path was not exercised"
        );
    }

    #[test]
    fn late_barrier_retry_reaches_stronger_shifts_within_the_factor_budget() {
        let mut reg = Reg {
            primal: 1e-14,
            dual: 1e-14,
        };
        let error = KktError::InaccurateSolve { residual: 1e-7 };
        for attempt in 0..MAX_FACTOR_RETRIES {
            assert!(retry_regularization(&mut reg, &error, attempt));
            assert!(reg.primal <= 1e-4 && reg.dual <= 1e-4);
        }
        assert!(reg.primal >= 0.999 * 1e-4 && reg.dual >= 0.999 * 1e-4);
    }

    #[test]
    fn inaccurate_predictor_retries_then_releases_both_shifts() {
        let p = bounded_problem();
        let mut kkt = TrackingNewton::new(p.form());
        kkt.inaccurate_once = Some(3);
        let result = run_barrier(p.form(), &mut kkt, &tight_options(), &Control::default());
        assert_eq!(result.status, BarrierStatus::OptimalInterior, "{result:?}");
        assert_eq!(kkt.factors, result.iterations + 2);
        assert_eq!(kkt.regs[2].primal, kkt.regs[1].primal * 10.0);
        assert_eq!(kkt.regs[2].dual, kkt.regs[1].dual * 10.0);
        let last = kkt.regs.last().unwrap();
        assert!(last.primal < kkt.regs[1].primal && last.dual < kkt.regs[1].dual);
        assert!(result.iterations <= 10, "{result:?}");
    }

    #[test]
    fn gondzio_budget_uses_factor_solve_ratio_and_refinement_allowance() {
        let solve = Duration::from_millis(2);
        let budget = |millis, refinement, cap| {
            corrector_budget(Duration::from_millis(millis), solve, refinement, cap)
        };
        assert_eq!(budget(100, 3, 0), 0);
        assert_eq!(budget(1, 3, 5), 1);
        assert_eq!(budget(20, 3, 5), 3);
        assert_eq!(budget(20, 0, 5), 5);
        assert_eq!(budget(100, 3, 5), 5);
    }

    #[test]
    fn numerical_failure_returns_best_accepted_seed() {
        let p = bounded_problem();
        let f = p.form();
        // Both runs must take the same first step even if timing samples differ.
        let opts = IpmOptions {
            max_correctors: 1,
            ..tight_options()
        };
        let short_opts = IpmOptions {
            max_iter: 1,
            ..opts.clone()
        };
        let short = run_barrier(
            f,
            &mut DenseOracleNewton::from_form(f),
            &short_opts,
            &Control::default(),
        );
        let mut kkt = TrackingNewton::new(f);
        // Two initialization solves, predictor/corrector/MCC in the first
        // iteration, then inject a failure at the next factor's first solve.
        let _ = run_barrier(f, &mut kkt, &short_opts, &Control::default());
        kkt = TrackingNewton {
            fail_solve: Some(kkt.solves + 1),
            ..TrackingNewton::new(f)
        };
        let result = run_barrier(f, &mut kkt, &opts, &Control::default());
        assert_eq!(result.status, BarrierStatus::NumericalError);
        assert_eq!(result.iterate.x, short.iterate.x);
        assert_eq!(result.barrier_diag, short.barrier_diag);
        assert!(usable(&result.iterate));
    }

    #[test]
    fn six_block_newton_direction_has_the_correct_signs() {
        let p = bounded_problem();
        let f = p.form();
        let bounds = Bounds::new(f);
        let initial = run_barrier(
            f,
            &mut DenseOracleNewton::from_form(f),
            &IpmOptions {
                max_iter: 0,
                ..tight_options()
            },
            &Control::default(),
        )
        .iterate;
        let mut r = Residuals::new(f, &bounds);
        r.evaluate(f, &bounds, &initial);
        let mut h = vec![0.0; f.num_vars()];
        bounds.diagonal(&initial, &mut h);
        let ctl = Control::default();
        let mut kkt = DenseOracleNewton::from_form(f);
        kkt.refactor(
            &h,
            Reg {
                primal: 0.0,
                dual: 0.0,
            },
            &ctl,
        )
        .unwrap();
        let cl: Vec<_> = initial
            .sl
            .iter()
            .zip(&initial.zl)
            .map(|(s, z)| 0.3 - s * z)
            .collect();
        let cu: Vec<_> = initial
            .su
            .iter()
            .zip(&initial.zu)
            .map(|(s, z)| 0.3 - s * z)
            .collect();
        let mut d = initial.clone();
        let mut rhs = NewtonRhs::new(f, &bounds);
        rhs.cl.copy_from_slice(&cl);
        rhs.cu.copy_from_slice(&cu);
        rhs.set_linear(&r);
        Refinement::new(f, &bounds, &initial, 1)
            .direction(
                &NewtonEquations {
                    f,
                    bounds: &bounds,
                    p: &initial,
                    reg: Reg {
                        primal: 0.0,
                        dual: 0.0,
                    },
                    options: &KktOptions::default(),
                },
                &rhs,
                &mut d,
                &mut kkt,
                &ctl,
                KktOptions::default().refinement_tol,
                1e-8,
            )
            .unwrap();
        let mut edx = vec![0.0; f.num_rows()];
        multiply(f, &d.x, &mut edx);
        for (a, b) in edx.iter().zip(&r.rb) {
            assert!((a - b).abs() < 1e-12);
        }
        let mut dual = vec![0.0; f.num_vars()];
        transpose(f, &d.y, &mut dual);
        for (k, &j) in bounds.lower.iter().enumerate() {
            dual[j] += d.zl[k];
            assert!((d.x[j] - d.sl[k] - r.rl[k]).abs() < 1e-12);
            assert!((initial.zl[k] * d.sl[k] + initial.sl[k] * d.zl[k] - cl[k]).abs() < 1e-12);
        }
        for (k, &j) in bounds.upper.iter().enumerate() {
            dual[j] -= d.zu[k];
            assert!((d.x[j] + d.su[k] - r.ru[k]).abs() < 1e-12);
            assert!((initial.zu[k] * d.su[k] + initial.su[k] * d.zu[k] - cu[k]).abs() < 1e-12);
        }
        for (a, b) in dual.iter().zip(&r.rc) {
            assert!((a - b).abs() < 1e-12);
        }
    }

    #[test]
    fn six_block_refinement_recovers_multiplier_lost_in_elimination() {
        // Mirror the example across a lower and an upper bound in the same solve.
        let problem = Problem::new(&[], &[0.0; 2], &[0.0, -INF], &[INF, 0.0], &[]);
        let f = problem.form();
        let bounds = Bounds::new(f);
        let p = Interior {
            x: vec![0.0; 2],
            y: vec![],
            sl: vec![1e-16],
            su: vec![1e-16],
            zl: vec![1.0],
            zu: vec![1.0],
        };
        let mut rhs = NewtonRhs::new(f, &bounds);
        rhs.rc.copy_from_slice(&[1.0, -1.0]);
        rhs.cl[0] = 1.0;
        rhs.cu[0] = 1.0;
        let reg = Reg {
            primal: 0.0,
            dual: 0.0,
        };
        let ctl = Control::default();
        let mut kkt = TrackingNewton::new(f);
        let mut h = vec![0.0; 2];
        bounds.diagonal(&p, &mut h);
        kkt.refactor(&h, reg, &ctl).unwrap();

        let mut d = p.clone();
        let mut rx = [0.0; 2];
        rhs.solve(&bounds, &p, &mut rx, &mut d, &mut kkt, &ctl)
            .unwrap();
        assert_eq!(rx, [-1e16, 1e16]);
        assert_eq!(d.x, [1.0, -1.0]);
        assert_eq!((d.zl[0], d.zu[0]), (0.0, 0.0));

        Refinement::new(f, &bounds, &p, 1)
            .direction(
                &NewtonEquations {
                    f,
                    bounds: &bounds,
                    p: &p,
                    reg,
                    options: &KktOptions::default(),
                },
                &rhs,
                &mut d,
                &mut kkt,
                &ctl,
                KktOptions::default().refinement_tol,
                1e-8,
            )
            .unwrap();
        assert_eq!(kkt.factors, 1);
        assert_eq!(kkt.solves, 3); // raw demonstration, initial solve, one correction
        assert_eq!(d.sl[0], d.x[0]);
        assert_eq!(d.su[0], -d.x[1]);
        assert_eq!(d.zl[0], rhs.rc[0]);
        assert_eq!(-d.zu[0], rhs.rc[1]);
        assert_eq!(p.zl[0] * d.sl[0] + p.sl[0] * d.zl[0], rhs.cl[0]);
        assert_eq!(p.zu[0] * d.su[0] + p.su[0] * d.zu[0], rhs.cu[0]);
    }

    #[test]
    fn objective_offset_preserves_the_relative_gap() {
        let problem = Problem::new(&[], &[1.0], &[1.0], &[INF], &[]);
        let f = Form {
            offset: 1e20,
            ..problem.form()
        };
        let bounds = Bounds::new(f);
        let p = Interior {
            x: vec![2.0],
            y: vec![],
            sl: vec![1.0],
            su: vec![],
            zl: vec![1.0],
            zu: vec![],
        };
        let mut r = Residuals::new(f, &bounds);
        r.evaluate(f, &bounds, &p);
        assert_eq!(r.primal, 0.0);
        assert_eq!(r.dual, 0.0);
        assert_eq!(r.primal_obj, r.dual_obj); // both reported objectives round to the offset
        assert_eq!(r.gap, 0.25);
    }

    #[test]
    fn scaled_large_finite_bounds_survive_barrier_initialization() {
        let problem = Problem::new(&[], &[-8.0, 8.0], &[-1.0; 2], &[1.0; 2], &[]);
        // Supply the prepared form directly. A finite input side of INF/4
        // divided by a column scale of 1/4 equals the old input sentinel.
        let scaled = (INF * 0.25) / 0.25;
        let f = Form {
            lower: &[-scaled; 2],
            upper: &[scaled; 2],
            ..problem.form()
        };
        let result = run_barrier(
            f,
            &mut DenseOracleNewton::from_form(f),
            &IpmOptions {
                max_iter: 0,
                ..tight_options()
            },
            &Control::default(),
        );
        assert_eq!(result.status, BarrierStatus::MaxIterations);
        let p = result.iterate;
        assert_eq!(p.sl.len(), 2);
        assert_eq!(p.su.len(), 2);
        assert!(
            p.sl.iter()
                .chain(&p.su)
                .all(|&s| s >= scaled && s.is_finite())
        );
        // Boxed initialization clips the wrong-sign reduced cost before the
        // common positivity shifts. The resulting spread is exactly |c_j|.
        assert!((p.zu[0] - p.zl[0] - 8.0).abs() < 1e-12);
        assert!((p.zl[1] - p.zu[1] - 8.0).abs() < 1e-12);
        assert!(
            result
                .barrier_diag
                .iter()
                .all(|&h| h > 0.0 && h.is_finite())
        );
    }

    #[test]
    fn tiny_nonzero_coefficients_cannot_be_dropped_from_certificates() {
        let p = Problem::new(&[&[1e-12]], &[0.0], &[-INF], &[INF], &[(1.0, 1.0)]);
        let f = p.form();
        assert!(!check_certificate(f, &[1.0], 1e-9, true));
        let p = Problem::new(&[&[1e-12]], &[-1.0], &[0.0], &[INF], &[(1.0, 1.0)]);
        let f = p.form();
        assert!(!check_certificate(f, &[1.0], 1e-9, false));
        // A large free component cannot conceal motion in a boxed variable.
        let p = Problem::new(
            &[&[1.0, -1e-12]],
            &[-1.0, 0.0],
            &[0.0, -INF],
            &[1.0, INF],
            &[(0.0, 0.0)],
        );
        let f = p.form();
        assert!(!check_certificate(f, &[1e-12, 1.0], 1e-9, false));
    }

    #[test]
    fn step_selection_uses_independent_primal_dual_blockers_and_stays_positive() {
        let mut p = Interior {
            x: vec![0.0],
            y: vec![0.0],
            sl: vec![2.0],
            su: vec![4.0],
            zl: vec![3.0],
            zu: vec![5.0],
        };
        let d = Interior {
            x: vec![1.0],
            y: vec![-1.0],
            sl: vec![-8.0],
            su: vec![1.0],
            zl: vec![1.0],
            zu: vec![-10.0],
        };
        let (bp, bd) = blockers(&p, &d);
        assert_eq!((bp.alpha, bd.alpha), (0.25, 0.5));
        let mut trial = p.clone();
        assert!(update(&mut p, &d, &mut trial));
        assert_eq!(p.x[0], 0.25 * (1.0 - 1e-8));
        assert_eq!(p.y[0], -0.5 * (1.0 - 1e-8));
        assert!(usable(&p));
        let before = p.clone();
        let mut bad = d;
        bad.x[0] = f64::NAN;
        assert!(!update(&mut p, &bad, &mut trial));
        assert_eq!(p.x, before.x);
        assert_eq!(p.sl, before.sl);
        assert_eq!(p.zl, before.zl);
    }

    #[test]
    fn parallel_spmv_and_residual_match_serial_on_large_matrix() {
        let m = 300usize;
        let cols = 6_000usize;
        let mut start = Vec::with_capacity(cols + 1);
        let mut row = Vec::with_capacity(cols * 20);
        let mut value = Vec::with_capacity(cols * 20);
        start.push(0);
        for j in 0..cols {
            let mut rlist: Vec<u32> = (0..20).map(|k| ((j * 13 + k * 17) % m) as u32).collect();
            rlist.sort_unstable();
            rlist.dedup();
            for (idx, r) in rlist.into_iter().enumerate() {
                row.push(r);
                value.push(if (j + idx) % 2 == 0 { 1.25 } else { -0.75 });
            }
            start.push(row.len());
        }
        assert!(row.len() >= PARALLEL_SPMV_NNZ);
        let logical = vec![0u32, 1, (m - 1) as u32];
        let n = cols + logical.len();
        let b = vec![1.0; m];
        let c = vec![0.5; n];
        let lower = vec![0.0; n];
        let upper = vec![10.0; n];
        let f = Form {
            structural: Csc {
                rows: m,
                cols,
                start: &start,
                row: &row,
                value: &value,
            },
            logical_row: &logical,
            b: &b,
            c: &c,
            lower: &lower,
            upper: &upper,
            offset: 0.0,
        };
        let x: Vec<f64> = (0..n).map(|j| ((j * 7) % 19) as f64 * 0.1 - 0.5).collect();
        let y: Vec<f64> = (0..m).map(|i| ((i * 5) % 17) as f64 * 0.2 - 1.0).collect();

        let mut ax_seq = vec![0.0; m];
        let mut ax_par = vec![0.0; m];
        let mut aty_seq = vec![0.0; n];
        let mut aty_par = vec![0.0; n];

        let workers = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        multiply_par(f, &x, &mut ax_seq, 1);
        transpose_par(f, &y, &mut aty_seq, 1);
        workers.install(|| {
            multiply_par(f, &x, &mut ax_par, 4);
            transpose_par(f, &y, &mut aty_par, 4);
        });
        for (a, b) in ax_seq.iter().zip(&ax_par) {
            assert!(
                (a - b).abs() <= 1e-11 * (1.0 + a.abs()),
                "Ax mismatch: {a} vs {b}"
            );
        }
        for (a, b) in aty_seq.iter().zip(&aty_par) {
            assert_eq!(a.to_bits(), b.to_bits(), "A^T y not bitwise equal");
        }

        let bounds = Bounds::new(f);
        let p = Interior {
            x: vec![1.0; n],
            y: vec![0.5; m],
            sl: vec![1.0; bounds.lower.len()],
            zl: vec![1.0; bounds.lower.len()],
            su: vec![1.0; bounds.upper.len()],
            zu: vec![1.0; bounds.upper.len()],
        };
        let d = Interior {
            x: x.clone(),
            y: y.clone(),
            sl: vec![0.1; bounds.lower.len()],
            zl: vec![-0.2; bounds.lower.len()],
            su: vec![0.15; bounds.upper.len()],
            zu: vec![-0.05; bounds.upper.len()],
        };
        let rhs = NewtonRhs::new(f, &bounds);
        let rf = Refinement::new(f, &bounds, &p, 4);
        let eq = NewtonEquations {
            f,
            bounds: &bounds,
            p: &p,
            reg: Reg::default(),
            options: &KktOptions::default(),
        };
        let mut def_seq = NewtonRhs::new(f, &bounds);
        let mut def_par = NewtonRhs::new(f, &bounds);
        let mut ar_seq = vec![0.0; m];
        let mut ac_seq = vec![0.0; n];
        let mut ar_par = vec![0.0; m];
        let mut ac_par = vec![0.0; n];
        let mut par_rb = Vec::new();
        let mut par_ar = Vec::new();
        let w_seq = def_seq.residual(
            &eq,
            &d,
            &rhs,
            &mut ar_seq,
            &mut ac_seq,
            &rf.row_norms,
            &rf.col_norms,
            None,
            &mut par_rb,
            &mut par_ar,
            1,
        );
        let w_par = workers.install(|| {
            def_par.residual(
                &eq,
                &d,
                &rhs,
                &mut ar_par,
                &mut ac_par,
                &rf.row_norms,
                &rf.col_norms,
                rf.csr.as_ref(),
                &mut par_rb,
                &mut par_ar,
                4,
            )
        });
        assert!(
            (w_seq - w_par).abs() <= 1e-11 * (1.0 + w_seq.abs()),
            "omega mismatch: {w_seq} vs {w_par}"
        );
        for (a, b) in def_seq.rb.iter().zip(&def_par.rb) {
            assert!((a - b).abs() <= 1e-11 * (1.0 + a.abs()));
        }
        for (a, b) in def_seq.rc.iter().zip(&def_par.rc) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }
}
