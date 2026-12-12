//! Stateful incremental Dual Simplex LP solver with warm-start, basis snapshots,
//! objective cutoff early exit, tableau row extraction (for GMI cuts), and row cut addition.

mod certificate;
pub use certificate::FarkasRay;
pub(crate) use certificate::certifies_infeasibility;
pub use certificate::certifies_primal_ray;

use self::certificate::{
    Bounds, CertMatrix, CertificateBounds, multiplier_bound, multiplier_bound_with_all_residuals,
    multiplier_bound_with_residuals, repair_unbounded_residuals,
};
use crate::dual_rhs::DualRhs;
use crate::dual_row::{DualRow, INF, NONBASIC_MOVE_FREE};
use crate::factor::LuFactor;
use crate::matrix::SparseMatrix;
use crate::mps::LpModel;
use crate::scaling::Scaling;
use crate::simplex::{DualStall, PrimalStep, ReinversionWork, dual_infeasibility, primal_ratio_test};
use crate::vector::{SparseVec, TINY};

const LARGE_SPARSE_ROWS: usize = 5000;

#[derive(Clone, Copy, PartialEq, Eq, Debug, serde::Serialize, serde::Deserialize)]
pub enum IncLpStatus {
    Optimal,
    Infeasible,
    Unbounded,
    Cutoff, // Dual objective exceeded primal cutoff -> node can be pruned immediately!
    MaxIterations,
    NumericalError,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct BasisSnapshot {
    pub num_row: usize,
    pub base_index: Vec<usize>,
    pub nonbase_index: Vec<usize>,
    pub nonbasic_move: Vec<i8>,
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct IncSolveResult {
    pub status: IncLpStatus,
    pub objective: f64,
    pub dual_bound: f64,
    pub iterations: usize,
}

pub struct IncrementalDualSimplex {
    num_row: usize,
    model_rows: usize,
    num_col: usize,
    obj_offset: f64,
    unscaled_col_cost: Vec<f64>,
    constant_cost: bool,
    unscaled_col_lb: Vec<f64>,
    unscaled_col_ub: Vec<f64>,
    unscaled_row_lb: Vec<f64>,
    unscaled_row_ub: Vec<f64>,
    scaling: Scaling,

    // Scaled CSC column entries (allows O(nnz(cut)) row appending before lazy matrix rebuild).
    col_entries: Vec<Vec<(usize, f64)>>,

    // Unified scaled variable bounds & costs (0..num_col structural, num_col..tot_num logical).
    orig_lb: Vec<f64>,
    orig_ub: Vec<f64>,
    orig_cost: Vec<f64>,
    work_lb: Vec<f64>,
    work_ub: Vec<f64>,
    work_cost: Vec<f64>,
    cost_pert: Vec<f64>,
    certificate_entries: Vec<Vec<(usize, f64)>>,
    cert_start: Vec<usize>,
    cert_row: Vec<u32>,
    cert_val: Vec<f64>,
    cert_pi: Vec<f64>,
    farkas_pi: Vec<f64>,
    farkas_valid: bool,
    row_scratch: Vec<f64>,
    implied_bounds: Option<CertificateBounds>,

    // Basis & nonbasic state.
    base_index: Vec<usize>,
    nonbase_index: Vec<usize>,
    inverse_nonbase: Vec<i32>,
    nonbasic_move: Vec<i8>,
    nonbasic_val: Vec<f64>,
    basic_primal: Vec<f64>,
    work_dual: Vec<f64>,

    // Structural column -> basis row, consulted only for basic columns.
    basic_row: Vec<usize>,
    invalid_intervals: usize,
    unboxed_columns: usize,

    // Linear algebra & pricing engines.
    matrix: SparseMatrix,
    factor: CutBasisFactor,
    dual_row: DualRow,
    dual_rhs: DualRhs,

    // Reusable scratch vectors.
    pi_vec: SparseVec,
    dse_btran: SparseVec,
    rho_vec: SparseVec,
    btran_u_ep: SparseVec,
    aq_vec: SparseVec,
    aq_mid: SparseVec,
    dse_vec: SparseVec,
    alphar: SparseVec,
    flip_rhs: SparseVec,
    dense_buf: Vec<f64>,

    // Tolerances & algorithm state.
    primal_tol: f64,
    dual_tol: f64,
    refactor_freq: usize,
    updates_since_refactor: usize,
    refactor_count: usize,
    // Same work-balance reinversion scheduling as the command line's dual
    // route: FT chains may grow to the triangular factor size and reinversion
    // is driven by accumulated solve work instead of a fixed small entry cap.
    reinversion: ReinversionWork,
    // Same evidence-based degeneracy tracking as the command line's dual
    // route, so cold starts escalate cost perturbations identically.
    stall: DualStall,
    // Same DSE drift guards as the command line's dual route: the selected
    // row's exact norm re-prices its weight and rejects bad selections, and a
    // rotating nonpivot row sample re-prices recursively updated weights.
    drift_next_check: usize,
    drift_watch_until: usize,
    drift_sample: usize,
    history_density_ftran: f64,
    history_density_btran: f64,
    history_density_dse: f64,
    rng_state: u64,
    tie_priority: Vec<u32>,

    // Validity flags for zero-overhead warm starts.
    matrix_dirty: bool,
    factor_valid: bool,
    primal_valid: bool,
    dual_valid: bool,
    original_dual_cached: bool,
    nonbasics_aligned: bool,
    // Pricing describes the stored basic values, even while a moved nonbasic
    // endpoint is waiting for an exact primal solve.
    pricing_valid: bool,
    #[cfg(test)]
    pricing_rebuilds: usize,
    cold_start: bool,
    in_phase1: bool,
    is_perturbed: bool,
}

/// For a basic cut slack, deleting its equation and its basis slot projects
/// the old inverse onto the surviving slots and equations. Appending basic
/// slacks borders that projected basis with [C I] below [B 0].
struct CutBasisFactor {
    lu: LuFactor,
    edits: Option<CutBasisEdits>,
}

struct CutBasisEdits {
    equations: Vec<usize>,
    slots: Vec<usize>,
    // O(1) inverse maps from physical LU row/slot -> logical index, or `u32::MAX` if deleted.
    inv_equations: Vec<u32>,
    inv_slots: Vec<u32>,
    // One sparse row of C per appended slack, indexed by current basis slot.
    border: Vec<Vec<(usize, f64)>>,
    rhs: SparseVec,
}

impl CutBasisFactor {
    fn edits(&mut self) -> &mut CutBasisEdits {
        self.edits.get_or_insert_with(|| {
            let n = self.lu.num_row;
            CutBasisEdits {
                equations: (0..n).collect(),
                slots: (0..n).collect(),
                inv_equations: (0..n as u32).collect(),
                inv_slots: (0..n as u32).collect(),
                border: Vec::new(),
                rhs: SparseVec::new(n),
            }
        })
    }

    fn solve(
        &mut self,
        rhs: &mut SparseVec,
        saved: Option<&mut SparseVec>,
        density: f64,
        transpose: bool,
    ) {
        let work = if let Some(edit) = &mut self.edits {
            let core = edit.equations.len();
            let mut has_border_rhs = false;
            if transpose && !edit.border.is_empty() {
                for &i in &rhs.index[..rhs.count] {
                    if i >= core && rhs.array[i] != 0.0 {
                        has_border_rhs = true;
                        break;
                    }
                }
            }
            let input = if transpose {
                &edit.slots
            } else {
                &edit.equations
            };
            edit.rhs.clear();
            if has_border_rhs {
                // B^T y = b_core - C^T b_border. Track exact touched core slots
                // via `rhs.marks` so sparse border BTRAN never scans `0..core`.
                let orig_count = rhs.count;
                for &i in &rhs.index[..orig_count] {
                    if i < core {
                        rhs.marks[i] = 1;
                    }
                }
                for k in 0..orig_count {
                    let i = rhs.index[k];
                    if i >= core {
                        let y = rhs.array[i];
                        if y != 0.0 {
                            for &(slot, coefficient) in &edit.border[i - core] {
                                rhs.array[slot] -= coefficient * y;
                                if rhs.marks[slot] == 0 {
                                    rhs.marks[slot] = 1;
                                    rhs.index[rhs.count] = slot;
                                    rhs.count += 1;
                                }
                            }
                        }
                    }
                }
                for &i in &rhs.index[..rhs.count] {
                    if i < core {
                        rhs.marks[i] = 0;
                        let value = rhs.array[i];
                        if value != 0.0 {
                            let physical = input[i];
                            edit.rhs.array[physical] = value;
                            edit.rhs.index[edit.rhs.count] = physical;
                            edit.rhs.count += 1;
                        }
                    }
                }
            } else {
                for &i in &rhs.index[..rhs.count] {
                    if i < core {
                        let value = rhs.array[i];
                        if value != 0.0 {
                            let physical = input[i];
                            edit.rhs.array[physical] = value;
                            edit.rhs.index[edit.rhs.count] = physical;
                            edit.rhs.count += 1;
                        }
                    }
                }
            }
            &mut edit.rhs
        } else {
            &mut *rhs
        };

        match (transpose, saved) {
            (false, None) => self.lu.ftran(work, density),
            (true, None) => self.lu.btran(work, density),
            (false, Some(mid)) => self.lu.ftran_save_mid(work, mid, density),
            (true, Some(u)) => self.lu.btran_save_u(work, u, density),
        }

        if let Some(edit) = &self.edits {
            let (output, inv_output) = if transpose {
                (&edit.equations, &edit.inv_equations)
            } else {
                (&edit.slots, &edit.inv_slots)
            };
            let core = output.len();
            // For a sparse solve, clear only the touched core support and scatter
            // surviving LU output via the O(1) inverse map.
            if edit.rhs.count < core / 16 {
                for &i in &rhs.index[..rhs.count] {
                    if i < core {
                        rhs.array[i] = 0.0;
                    }
                }
                rhs.count = 0;
                for &physical in &edit.rhs.index[..edit.rhs.count] {
                    let slot = inv_output[physical];
                    if slot != u32::MAX {
                        let i = slot as usize;
                        rhs.array[i] = edit.rhs.array[physical];
                        rhs.index[rhs.count] = i;
                        rhs.count += 1;
                    }
                }
            } else {
                rhs.count = 0;
                for (i, &physical) in output.iter().enumerate() {
                    let value = edit.rhs.array[physical];
                    rhs.array[i] = value;
                    if value != 0.0 {
                        rhs.index[rhs.count] = i;
                        rhs.count += 1;
                    }
                }
            }
            for (r, terms) in edit.border.iter().enumerate() {
                let i = core + r;
                if !transpose {
                    for &(slot, coefficient) in terms {
                        rhs.array[i] -= coefficient * rhs.array[slot];
                    }
                }
                // Tableau extraction needs every nonzero, even below TINY.
                if rhs.array[i] != 0.0 {
                    rhs.index[rhs.count] = i;
                    rhs.count += 1;
                }
            }
            rhs.packed = false;
        }
    }

    fn ftran(&mut self, rhs: &mut SparseVec, density: f64) {
        self.solve(rhs, None, density, false);
    }

    fn btran(&mut self, rhs: &mut SparseVec, density: f64) {
        self.solve(rhs, None, density, true);
    }
}

impl IncrementalDualSimplex {
    pub fn new(orig: &LpModel, enable_scaling: bool) -> Self {
        let num_row = orig.num_row;
        let num_col = orig.num_col;
        let tot_num = num_row + num_col;

        let mut a_value = orig.a_value.clone();
        let mut col_cost = orig.col_cost.clone();
        let mut col_lb = orig.col_lb.clone();
        let mut col_ub = orig.col_ub.clone();
        let mut row_lb = orig.row_lb.clone();
        let mut row_ub = orig.row_ub.clone();

        let scaling = if enable_scaling && num_row > 0 && num_col > 0 {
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

        let mut col_entries = Vec::with_capacity(num_col);
        let mut certificate_entries = Vec::with_capacity(num_col);
        for c in 0..num_col {
            let start = orig.a_start[c];
            let end = orig.a_start[c + 1];
            let mut entries = Vec::with_capacity(end - start);
            for k in start..end {
                entries.push((orig.a_index[k], a_value[k]));
            }
            col_entries.push(entries);
            certificate_entries.push(
                (start..end)
                    .map(|k| (orig.a_index[k], orig.a_value[k]))
                    .collect(),
            );
        }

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

        let mut matrix = SparseMatrix::from_csc(
            num_row,
            num_col,
            orig.a_start.clone(),
            orig.a_index.clone(),
            a_value,
        );

        let mut nonbase_index: Vec<usize> = (0..num_col).collect();
        let mut base_index: Vec<usize> = (num_col..tot_num).collect();
        let mut inverse_nonbase = vec![-1i32; tot_num];
        for i in 0..num_col {
            inverse_nonbase[i] = i as i32;
        }
        if num_row > 0 && num_col > 0 {
            matrix.rebuild_partition(&inverse_nonbase);
        }

        let mut nonbasic_move = vec![0i8; num_col];
        let mut nonbasic_val = vec![0.0f64; num_col];
        for i in 0..num_col {
            let lb = orig_lb[i];
            let ub = orig_ub[i];
            let c = orig_cost[i];
            if (lb - ub).abs() <= 1e-12 {
                nonbasic_move[i] = 0;
                nonbasic_val[i] = lb;
            } else if lb > -INF * 0.5 && ub < INF * 0.5 {
                if c >= 0.0 {
                    nonbasic_move[i] = 1;
                    nonbasic_val[i] = lb;
                } else {
                    nonbasic_move[i] = -1;
                    nonbasic_val[i] = ub;
                }
            } else if lb > -INF * 0.5 {
                nonbasic_move[i] = 1;
                nonbasic_val[i] = lb;
            } else if ub < INF * 0.5 {
                nonbasic_move[i] = -1;
                nonbasic_val[i] = ub;
            } else {
                nonbasic_move[i] = NONBASIC_MOVE_FREE;
                nonbasic_val[i] = 0.0;
            }
        }

        let seed = 2022u64;
        let mut rng_state = seed.max(1);
        let mut next_u64 = || -> u64 {
            rng_state ^= rng_state >> 12;
            rng_state ^= rng_state << 25;
            rng_state ^= rng_state >> 27;
            rng_state.wrapping_mul(0x2545F4914F6CDD1D)
        };
        let mut tie_priority = vec![0u32; tot_num];
        for p in tie_priority.iter_mut() {
            *p = (next_u64() >> 32) as u32;
        }
        // Prefer cheaper pivots among ties when many logical columns can
        // preserve the sparse basis.
        let large_boxed = num_row >= LARGE_SPARSE_ROWS
            && orig_lb[..num_col]
                .iter()
                .zip(&orig_ub)
                .all(|(&lo, &hi)| lo > -INF * 0.5 && hi < INF * 0.5);
        if large_boxed || (num_row >= LARGE_SPARSE_ROWS && num_row > num_col) {
            for (c, priority) in tie_priority.iter_mut().enumerate() {
                let nnz = if c < num_col { col_entries[c].len() } else { 1 };
                *priority = ((nnz.min(255) as u32) << 24) | (*priority >> 8);
            }
        }
        let mut cost_pert = vec![0.0f64; tot_num];
        for j in 0..num_col {
            let r = ((next_u64() & 0xFFFF) as f64) / 65536.0;
            let mag = 1e-9 * (1.0 + orig_cost[j].abs()).min(1e3) * (0.5 + r);
            cost_pert[j] = if orig_cost[j] >= 0.0 { mag } else { -mag };
        }

        let mut factor = LuFactor::new(num_row);
        if large_boxed {
            factor.hyper_history_density = 0.15;
        }
        let refactor_freq = {
            let adaptive = if num_row >= LARGE_SPARSE_ROWS {
                (num_row / 100).clamp(100, 750)
            } else {
                100
            };
            if large_boxed {
                adaptive.max(320)
            } else {
                adaptive
            }
        };
        let stall = DualStall::new(num_row);
        let mut refactor_count = 0usize;
        let factor_valid = if num_row > 0 && num_col > 0 {
            refactor_count += 1;
            match factor.build(
                &matrix,
                &mut base_index,
                &mut nonbase_index,
                &mut inverse_nonbase,
            ) {
                Ok(singular_count) => {
                    if singular_count > 0 {
                        matrix.rebuild_partition(&inverse_nonbase);
                        for i in 0..num_col {
                            let col = nonbase_index[i];
                            let lb = orig_lb[col];
                            let ub = orig_ub[col];
                            let c = orig_cost[col];
                            if (lb - ub).abs() <= 1e-12 {
                                nonbasic_move[i] = 0;
                                nonbasic_val[i] = lb;
                            } else if lb > -INF * 0.5 && ub < INF * 0.5 {
                                if c >= 0.0 {
                                    nonbasic_move[i] = 1;
                                    nonbasic_val[i] = lb;
                                } else {
                                    nonbasic_move[i] = -1;
                                    nonbasic_val[i] = ub;
                                }
                            } else if lb > -INF * 0.5 {
                                nonbasic_move[i] = 1;
                                nonbasic_val[i] = lb;
                            } else if ub < INF * 0.5 {
                                nonbasic_move[i] = -1;
                                nonbasic_val[i] = ub;
                            } else {
                                nonbasic_move[i] = NONBASIC_MOVE_FREE;
                                nonbasic_val[i] = 0.0;
                            }
                        }
                    }
                    true
                }
                Err(_) => false,
            }
        } else {
            true
        };
        // Built from the actual initial factorization, matching the command
        // line route's ReinversionWork placement after build_simplex_basis.
        let reinversion = ReinversionWork::new(&factor, refactor_freq);

        let mut dual_row = DualRow::new(num_col);
        dual_row.dual_tol = 1e-7;
        let mut dual_rhs = DualRhs::new(num_row, num_col, seed);
        dual_rhs.primal_tol = 1e-7;

        let work_lb = orig_lb.clone();
        let work_ub = orig_ub.clone();
        let work_cost = orig_cost.clone();

        let mut basic_row = vec![0; num_col];
        for (row, &col) in base_index.iter().enumerate() {
            if col < num_col {
                basic_row[col] = row;
            }
        }
        let invalid_intervals = orig
            .col_lb
            .iter()
            .zip(&orig.col_ub)
            .chain(orig.row_lb.iter().zip(&orig.row_ub))
            .filter(|(lo, hi)| lo > hi)
            .count();
        let unboxed_columns = (0..num_col)
            .filter(|&col| !boxed(orig_lb[col], orig_ub[col]))
            .count();

        Self {
            num_row,
            model_rows: num_row,
            num_col,
            obj_offset: orig.obj_offset,
            unscaled_col_cost: orig.col_cost.clone(),
            constant_cost: orig.col_cost.iter().all(|&c| c == 0.0),
            unscaled_col_lb: orig.col_lb.clone(),
            unscaled_col_ub: orig.col_ub.clone(),
            unscaled_row_lb: orig.row_lb.clone(),
            unscaled_row_ub: orig.row_ub.clone(),
            scaling,
            col_entries,
            orig_lb,
            orig_ub,
            orig_cost,
            work_lb,
            work_ub,
            work_cost,
            cost_pert,
            certificate_entries,
            cert_start: orig.a_start.clone(),
            cert_row: orig.a_index.iter().map(|&r| r as u32).collect(),
            cert_val: orig.a_value.clone(),
            cert_pi: vec![0.0; num_row],
            farkas_pi: vec![0.0; num_row],
            farkas_valid: false,
            row_scratch: Vec::with_capacity(num_row),
            implied_bounds: None,
            base_index,
            nonbase_index,
            inverse_nonbase,
            nonbasic_move,
            nonbasic_val,
            basic_primal: vec![0.0; num_row],
            basic_row,
            invalid_intervals,
            unboxed_columns,
            work_dual: vec![0.0; num_col],
            matrix,
            factor: CutBasisFactor {
                lu: factor,
                edits: None,
            },
            dual_row,
            dual_rhs,
            pi_vec: SparseVec::new(num_row),
            dse_btran: SparseVec::new(num_row),
            rho_vec: SparseVec::new(num_row),
            btran_u_ep: SparseVec::new(num_row),
            aq_vec: SparseVec::new(num_row),
            aq_mid: SparseVec::new(num_row),
            dse_vec: SparseVec::new(num_row),
            alphar: SparseVec::new(num_col),
            flip_rhs: SparseVec::new(num_row),
            dense_buf: vec![0.0; num_row],
            primal_tol: 1e-7,
            dual_tol: 1e-7,
            refactor_freq,
            updates_since_refactor: 0,
            refactor_count,
            reinversion,
            stall,
            drift_next_check: 256,
            drift_watch_until: 0,
            drift_sample: 0,
            history_density_ftran: 0.05,
            history_density_btran: 0.05,
            history_density_dse: 0.05,
            rng_state,
            tie_priority,
            matrix_dirty: false,
            factor_valid,
            primal_valid: false,
            dual_valid: false,
            original_dual_cached: false,
            nonbasics_aligned: false,
            pricing_valid: false,
            #[cfg(test)]
            pricing_rebuilds: 0,
            cold_start: true,
            in_phase1: false,
            is_perturbed: false,
        }
    }

    #[inline]
    pub fn num_rows(&self) -> usize {
        self.num_row
    }

    #[inline]
    pub fn num_cols(&self) -> usize {
        self.num_col
    }

    #[inline]
    pub fn refactor_count(&self) -> usize {
        self.refactor_count
    }

    #[inline]
    pub fn has_valid_duals(&self) -> bool {
        !self.matrix_dirty && self.dual_valid && !self.is_perturbed && !self.in_phase1
    }

    #[inline]
    pub fn certified_dual_bound(&self) -> f64 {
        self.compute_certified_dual_bound()
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.rng_state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng_state = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }

    #[inline]
    fn var_scale(&self, orig_var: usize) -> f64 {
        if orig_var < self.num_col {
            self.scaling.col_scale[orig_var]
        } else {
            1.0 / self.scaling.row_scale[orig_var - self.num_col]
        }
    }

    /// Update working bounds & nonbasic state of structural column `col`.
    /// Never invalidates `dual_valid` since duals depend only on `(B, c)` and not on bounds.
    #[inline]
    fn update_col_bound_state(&mut self, col: usize, lb: f64, ub: f64) {
        assert!(
            col < self.num_col,
            "col {} out of bounds {}",
            col,
            self.num_col
        );
        self.invalid_intervals -=
            usize::from(self.unscaled_col_lb[col] > self.unscaled_col_ub[col]);
        self.invalid_intervals += usize::from(lb > ub);
        self.unscaled_col_lb[col] = lb;
        self.unscaled_col_ub[col] = ub;

        let cs = self.scaling.col_scale[col];
        let slb = if lb <= -INF * 0.5 { -INF } else { lb / cs };
        let sub = if ub >= INF * 0.5 { INF } else { ub / cs };

        if self
            .implied_bounds
            .as_ref()
            .is_some_and(|bounds| !bounds.covers(col, lb, ub))
        {
            self.implied_bounds = None;
        }
        self.unboxed_columns -= usize::from(!boxed(self.orig_lb[col], self.orig_ub[col]));
        self.unboxed_columns += usize::from(!boxed(slb, sub));
        self.orig_lb[col] = slb;
        self.orig_ub[col] = sub;
        self.work_lb[col] = slb;
        self.work_ub[col] = sub;

        let nb = self.inverse_nonbase[col];
        if nb >= 0 {
            let nb = nb as usize;
            let old_val = self.nonbasic_val[nb];
            let old_move = self.nonbasic_move[nb];
            let d = if self.dual_valid || self.original_dual_cached {
                self.work_dual[nb]
            } else {
                self.orig_cost[col]
            };
            let (new_move, new_val) = if (slb - sub).abs() <= 1e-12 {
                (0i8, slb)
            } else if slb > -INF * 0.5 && sub < INF * 0.5 {
                let eff_tol = self.dual_tol.min(1e-7 / (sub - slb).max(1.0));
                if d > eff_tol {
                    (1, slb)
                } else if d < -eff_tol || old_move == -1 {
                    (-1, sub)
                } else {
                    (1, slb)
                }
            } else if slb > -INF * 0.5 {
                (1, slb)
            } else if sub < INF * 0.5 {
                (-1, sub)
            } else {
                (NONBASIC_MOVE_FREE, 0.0)
            };
            self.nonbasic_move[nb] = new_move;
            self.nonbasic_val[nb] = new_val;
            self.nonbasics_aligned &= dual_infeasibility(new_move, d) <= self.cleanup_dual_tol();
            if new_val != old_val {
                // Reassemble from the current endpoints to avoid cancellation
                // and cumulative delta-FTRAN error when visiting siblings.
                self.primal_valid = false;
            }
        } else if self.pricing_valid {
            let row = self.basic_row[col];
            self.flip_rhs.index[self.flip_rhs.count] = row;
            self.flip_rhs.count += 1;
        }
    }

    fn reprice_bound_edits(&mut self) {
        if self.flip_rhs.count != 0 {
            self.dual_rhs.update_infeas_and_list(
                &self.flip_rhs,
                &self.basic_primal,
                &self.base_index,
                &self.work_lb,
                &self.work_ub,
            );
        }
    }

    /// Update working bounds of structural column `col`, preserving dual feasibility if nonbasic.
    pub fn set_col_bounds(&mut self, col: usize, lb: f64, ub: f64) {
        self.farkas_valid = false;
        self.flip_rhs.clear();
        self.update_col_bound_state(col, lb, ub);
        self.reprice_bound_edits();
    }

    /// Bulk update of all structural column bounds (used when switching B&B nodes).
    pub fn set_all_col_bounds(&mut self, lbs: &[f64], ubs: &[f64]) {
        self.farkas_valid = false;
        assert_eq!(lbs.len(), self.num_col);
        assert_eq!(ubs.len(), self.num_col);
        self.flip_rhs.clear();
        // Sibling domains typically differ in just a few columns. Compare
        // contiguous lanes before gathering or updating any solver state.
        for start in (0..self.num_col).step_by(8) {
            let end = (start + 8).min(self.num_col);
            if end - start == 8 {
                let equal = (0..8).fold(true, |same, i| {
                    same & (lbs[start + i] == self.unscaled_col_lb[start + i])
                        & (ubs[start + i] == self.unscaled_col_ub[start + i])
                });
                if equal {
                    continue;
                }
            }
            for c in start..end {
                if lbs[c] != self.unscaled_col_lb[c] || ubs[c] != self.unscaled_col_ub[c] {
                    self.update_col_bound_state(c, lbs[c], ubs[c]);
                }
            }
        }
        self.reprice_bound_edits();
    }

    /// Whether every proposed column interval lies in the current LP domain.
    pub fn contains_col_bounds(&self, lb: &[f64], ub: &[f64]) -> bool {
        lb.len() == self.num_col
            && ub.len() == self.num_col
            && lb.iter().zip(ub).enumerate().all(|(c, (&lo, &hi))| {
                lo >= self.unscaled_col_lb[c] && hi <= self.unscaled_col_ub[c]
            })
    }

    pub fn save_basis(&self) -> BasisSnapshot {
        BasisSnapshot {
            num_row: self.num_row,
            base_index: self.base_index.clone(),
            nonbase_index: self.nonbase_index.clone(),
            nonbasic_move: self.nonbasic_move.clone(),
        }
    }

    pub fn load_basis(&mut self, snap: &BasisSnapshot) -> Result<(), String> {
        self.load_basis_with_deadline(snap, None)
    }

    pub fn load_basis_with_deadline(
        &mut self,
        snap: &BasisSnapshot,
        deadline: Option<std::time::Instant>,
    ) -> Result<(), String> {
        if deadline.is_some_and(|end| std::time::Instant::now() >= end) {
            return Err("basis load deadline exceeded".into());
        }
        if snap.nonbase_index.len() != self.num_col || snap.nonbasic_move.len() != self.num_col {
            return Err(format!(
                "BasisSnapshot column count mismatch: expected {}, got {}",
                self.num_col,
                snap.nonbase_index.len()
            ));
        }

        // The factor update policy already limits the length and size of a valid LU chain.
        let same_basis = self.factor_valid
            && snap.num_row <= self.num_row
            && self.base_index[..snap.num_row] == snap.base_index
            && self.base_index[snap.num_row..]
                .iter()
                .enumerate()
                .all(|(i, &col)| col == self.num_col + snap.num_row + i)
            && self.nonbase_index == snap.nonbase_index;

        if same_basis {
            let was_phase1_or_perturbed = self.in_phase1 || self.is_perturbed;
            if was_phase1_or_perturbed {
                self.restore_original_problem();
            }
            if was_phase1_or_perturbed || self.nonbasic_move != snap.nonbasic_move {
                let cleanup_dual_tol = self.cleanup_dual_tol();
                let mut still_aligned =
                    !was_phase1_or_perturbed && self.original_dual_cached && self.nonbasics_aligned;
                for (block, moves) in snap.nonbasic_move.chunks(32).enumerate() {
                    let start = block * 32;
                    let slots = start..start + moves.len();
                    // Phase I changes the bounds themselves. Fixed moves can
                    // refer to either endpoint of a nearly fixed interval.
                    if !was_phase1_or_perturbed
                        && self.original_dual_cached
                        && self.nonbasic_move[slots.clone()] == *moves
                        && !moves.contains(&0)
                    {
                        continue;
                    }
                    self.nonbasic_move[slots.clone()].copy_from_slice(moves);
                    if self.align_nonbasic_range(slots.clone()) {
                        self.primal_valid = false;
                    }
                    if still_aligned {
                        for i in slots {
                            let mv = self.nonbasic_move[i];
                            let d = self.work_dual[i];
                            if dual_infeasibility(mv, d) > cleanup_dual_tol {
                                still_aligned = false;
                                break;
                            }
                        }
                    }
                }
                self.nonbasics_aligned = still_aligned;
            }
            self.dual_valid = self.original_dual_cached;
            return Ok(());
        }

        if self.restore_one_exchange(snap, deadline)? {
            return Ok(());
        }

        let tot_num = self.num_col + self.num_row;
        if snap.num_row <= self.num_row && snap.base_index.len() == snap.num_row {
            // Valid snapshot from same row count or before additional cuts were added.
            self.base_index.clear();
            self.base_index.extend_from_slice(&snap.base_index);
            for r in snap.num_row..self.num_row {
                self.base_index.push(self.num_col + r);
            }
            self.nonbase_index.copy_from_slice(&snap.nonbase_index);
            self.nonbasic_move.copy_from_slice(&snap.nonbasic_move);

            self.inverse_nonbase.fill(-1);
            let snapshot_total = self.num_col + snap.num_row;
            let mut valid = true;
            for (i, &col) in self.nonbase_index.iter().enumerate() {
                if col >= snapshot_total || self.inverse_nonbase[col] != -1 {
                    valid = false;
                    break;
                }
                self.inverse_nonbase[col] = i as i32;
            }
            if valid {
                for (row, &col) in self.base_index.iter().enumerate() {
                    let limit = if row < snap.num_row {
                        snapshot_total
                    } else {
                        tot_num
                    };
                    if col >= limit || self.inverse_nonbase[col] != -1 {
                        valid = false;
                        break;
                    }
                    self.inverse_nonbase[col] = -2;
                }
            }
            if valid {
                for &col in &self.base_index {
                    self.inverse_nonbase[col] = -1;
                }
            } else {
                self.reset_to_slack_basis();
            }
        } else {
            // Snapshot had more rows than current LP: fall back cleanly to slack basis.
            self.reset_to_slack_basis();
        }

        if self.in_phase1 || self.is_perturbed {
            self.restore_original_problem();
        }
        self.align_nonbasic_vals_to_bounds();

        self.factor_valid = false;
        self.primal_valid = false;
        self.pricing_valid = false;
        self.dual_valid = false;
        self.original_dual_cached = false;
        self.nonbasics_aligned = false;
        self.dual_rhs.reset_weights();

        if self.num_row > 0 && self.num_col > 0 {
            if !self.matrix_dirty && self.num_row >= LARGE_SPARSE_ROWS {
                self.matrix.rebuild_partition(&self.inverse_nonbase);
            }
            self.ensure_matrix_and_factor(deadline)?;
        }
        Ok(())
    }

    /// A one-pivot probe often returns straight to its parent's basis. Reverse
    /// the column exchange with the normal LU and edge-weight updates. Values
    /// and duals must be recomputed for the restored basis and current bounds.
    fn restore_one_exchange(
        &mut self,
        snap: &BasisSnapshot,
        deadline: Option<std::time::Instant>,
    ) -> Result<bool, String> {
        if self.matrix_dirty
            || !self.factor_valid
            || snap.num_row != self.num_row
            || snap.base_index.len() != self.num_row
        {
            return Ok(false);
        }
        let Some(row) = self
            .base_index
            .iter()
            .zip(&snap.base_index)
            .position(|(a, b)| a != b)
        else {
            return Ok(false);
        };
        let leaving = self.base_index[row];
        let entering = snap.base_index[row];
        if self.base_index[row + 1..] != snap.base_index[row + 1..] {
            return Ok(false);
        }
        let Some(nb) = self
            .inverse_nonbase
            .get(entering)
            .and_then(|&i| usize::try_from(i).ok())
        else {
            return Ok(false);
        };
        if snap.nonbase_index[nb] != leaving
            || snap.nonbase_index[..nb] != self.nonbase_index[..nb]
            || snap.nonbase_index[nb + 1..] != self.nonbase_index[nb + 1..]
        {
            return Ok(false);
        }

        self.collect_inverse_row(row);
        self.collect_pivot_column(entering);
        let row_pivot = column_dot(&self.matrix, entering, &self.rho_vec.array);
        let weight = self.rho_vec.norm2();
        if !weight.is_finite() || !self.column_pivot_agrees(row, row_pivot, 1e-8) {
            return Ok(false);
        }
        self.update_dse_weights(row, weight.max(1e-4), self.updates_since_refactor);
        self.exchange_columns(row, nb);
        if self.in_phase1 || self.is_perturbed {
            self.restore_original_problem();
        }
        self.nonbasic_move.copy_from_slice(&snap.nonbasic_move);
        self.align_nonbasic_vals_to_bounds();
        self.primal_valid = false;
        self.pricing_valid = false;
        self.dual_valid = false;
        self.original_dual_cached = false;
        self.nonbasics_aligned = false;
        self.update_factor(row, deadline)?;
        Ok(true)
    }

    fn align_nonbasic_vals_to_bounds(&mut self) -> bool {
        self.align_nonbasic_range(0..self.num_col)
    }

    fn align_nonbasic_range(&mut self, slots: std::ops::Range<usize>) -> bool {
        let mut val_changed = false;
        for i in slots {
            let col = self.nonbase_index[i];
            let lb = self.work_lb[col];
            let ub = self.work_ub[col];
            let old_val = self.nonbasic_val[i];
            let (new_move, new_val) = if (lb - ub).abs() <= 1e-12 {
                (0i8, lb)
            } else if self.nonbasic_move[i] == 1 && lb > -INF * 0.5 {
                (1, lb)
            } else if self.nonbasic_move[i] == -1 && ub < INF * 0.5 {
                (-1, ub)
            } else if lb > -INF * 0.5 {
                (1, lb)
            } else if ub < INF * 0.5 {
                (-1, ub)
            } else {
                (NONBASIC_MOVE_FREE, 0.0)
            };
            self.nonbasic_move[i] = new_move;
            self.nonbasic_val[i] = new_val;
            if new_val != old_val {
                val_changed = true;
            }
        }
        val_changed
    }

    fn sync_nonbasic_state_after_singularity(&mut self) {
        for i in 0..self.num_col {
            let col = self.nonbase_index[i];
            let lb = self.work_lb[col];
            let ub = self.work_ub[col];
            let c = self.work_cost[col];
            if (lb - ub).abs() <= 1e-12 {
                self.nonbasic_move[i] = 0;
                self.nonbasic_val[i] = lb;
            } else if lb > -INF * 0.5 && ub < INF * 0.5 {
                if c >= 0.0 {
                    self.nonbasic_move[i] = 1;
                    self.nonbasic_val[i] = lb;
                } else {
                    self.nonbasic_move[i] = -1;
                    self.nonbasic_val[i] = ub;
                }
            } else if lb > -INF * 0.5 {
                self.nonbasic_move[i] = 1;
                self.nonbasic_val[i] = lb;
            } else if ub < INF * 0.5 {
                self.nonbasic_move[i] = -1;
                self.nonbasic_val[i] = ub;
            } else {
                self.nonbasic_move[i] = NONBASIC_MOVE_FREE;
                self.nonbasic_val[i] = 0.0;
            }
        }
        self.primal_valid = false;
        self.pricing_valid = false;
        self.dual_valid = false;
        self.original_dual_cached = false;
        self.nonbasics_aligned = false;
    }

    fn reset_to_slack_basis(&mut self) {
        let tot_num = self.num_col + self.num_row;
        self.nonbase_index = (0..self.num_col).collect();
        self.base_index = (self.num_col..tot_num).collect();
        self.inverse_nonbase = vec![-1i32; tot_num];
        for i in 0..self.num_col {
            self.inverse_nonbase[i] = i as i32;
            let lb = self.orig_lb[i];
            let ub = self.orig_ub[i];
            if (lb - ub).abs() <= 1e-12 {
                self.nonbasic_move[i] = 0;
            } else if lb > -INF * 0.5 && ub < INF * 0.5 {
                self.nonbasic_move[i] = if self.orig_cost[i] >= 0.0 { 1 } else { -1 };
            } else if lb > -INF * 0.5 {
                self.nonbasic_move[i] = 1;
            } else if ub < INF * 0.5 {
                self.nonbasic_move[i] = -1;
            } else {
                self.nonbasic_move[i] = NONBASIC_MOVE_FREE;
            }
        }
    }

    /// Add a new linear constraint `lb <= sum vals[k] * x[cols[k]] <= ub` to the LP.
    /// Appends a new logical slack variable as basic at `new_row`, preserving existing basis & dual feasibility.
    pub fn add_row_cut(
        &mut self,
        cols: &[usize],
        vals: &[f64],
        lb: f64,
        ub: f64,
    ) -> Result<usize, String> {
        if cols.len() != vals.len() {
            return Err(format!(
                "add_row_cut length mismatch: cols={}, vals={}",
                cols.len(),
                vals.len()
            ));
        }

        // Merge duplicates & validate column indices.
        let mut pairs: Vec<(usize, f64)> = Vec::with_capacity(cols.len());
        for (&c, &v) in cols.iter().zip(vals.iter()) {
            if c >= self.num_col {
                return Err(format!(
                    "add_row_cut column {} out of bounds (num_col={})",
                    c, self.num_col
                ));
            }
            if v != 0.0 && v.is_finite() {
                pairs.push((c, v));
            }
        }
        pairs.sort_unstable_by_key(|&(c, _)| c);
        let mut merged: Vec<(usize, f64)> = Vec::with_capacity(pairs.len());
        let mut k = 0;
        while k < pairs.len() {
            let c = pairs[k].0;
            let mut sum = pairs[k].1;
            k += 1;
            while k < pairs.len() && pairs[k].0 == c {
                sum += pairs[k].1;
                k += 1;
            }
            // Future tableau rows also depend on the full installed cut.
            if sum != 0.0 {
                merged.push((c, sum));
            }
        }

        // Compute power-of-two row equilibration factor in scaled column space.
        let mut max_abs = 0.0f64;
        for &(c, v) in &merged {
            let sv = (v * self.scaling.col_scale[c]).abs();
            if sv > max_abs {
                max_abs = sv;
            }
        }
        let row_scale = if max_abs > 1e-12 {
            round_pow2(1.0 / max_abs).clamp(1e-6, 1e6)
        } else {
            1.0
        };

        let new_row = self.num_row;
        let new_log_var = self.num_col + new_row;
        self.farkas_valid = false;
        self.num_row += 1;
        self.stall.ensure_rows(self.num_row);
        self.invalid_intervals += usize::from(lb > ub);

        self.scaling.row_scale.push(row_scale);
        self.scaling.scaled |= row_scale != 1.0;
        self.unscaled_row_lb.push(lb);
        self.unscaled_row_ub.push(ub);

        let mut border = Vec::new();
        for &(c, v) in &merged {
            let scaled_v = v * self.scaling.col_scale[c] * row_scale;
            self.col_entries[c].push((new_row, scaled_v));
            if self.factor_valid && self.inverse_nonbase[c] < 0 {
                border.push((self.basic_row[c], scaled_v));
            }
        }
        if self.factor_valid {
            self.factor.edits().border.push(border);
        }
        // Keep the defining coefficients for certification, including terms
        // dropped or rounded when the numerical matrix merges duplicates.
        for (c, v) in pairs {
            self.certificate_entries[c].push((new_row, v));
        }

        let s_lb = if ub >= INF * 0.5 {
            -INF
        } else {
            -ub * row_scale
        };
        let s_ub = if lb <= -INF * 0.5 {
            INF
        } else {
            -lb * row_scale
        };
        self.orig_lb.push(s_lb);
        self.orig_ub.push(s_ub);
        self.orig_cost.push(0.0);
        self.work_lb.push(s_lb);
        self.work_ub.push(s_ub);
        self.work_cost.push(0.0);
        self.cost_pert.push(0.0);

        let prio = (self.next_u64() >> 32) as u32;
        self.tie_priority.push(prio);

        // Append new logical slack variable as basic at `new_row` -> preserves dual feasibility!
        self.base_index.push(new_log_var);
        self.inverse_nonbase.push(-1);
        self.basic_primal.push(0.0);

        self.implied_bounds = None;
        self.matrix_dirty = true;
        self.primal_valid = false;
        self.pricing_valid = false;
        self.dual_valid = false;
        // The new basic slack has zero cost. Its row multiplier is zero
        // and every existing reduced cost keeps its original value.

        Ok(new_row)
    }

    /// Delete appended cuts whose logical slacks are basic. Indices refer to
    /// the LP before this call. Surviving rows retain their relative order.
    /// Invalid indices, duplicates and nonbasic slacks leave the LP untouched.
    pub fn remove_inactive_cut_rows(&mut self, rows: &[usize]) -> Result<(), String> {
        if rows.is_empty() {
            return Ok(());
        }
        let mut removed = vec![false; self.num_row];
        for &r in rows {
            if r < self.model_rows || r >= self.num_row || removed[r] || !self.is_row_slack_basic(r)
            {
                return Err(format!("row {r} is not a distinct cut with a basic slack"));
            }
            removed[r] = true;
        }

        // Equations and basis slots may have different permutations.
        let row_map = compact_indices(&removed);
        let drop_slot: Vec<_> = self
            .base_index
            .iter()
            .map(|&c| c >= self.num_col && removed[c - self.num_col])
            .collect();
        if self.factor_valid {
            let edit = self.factor.edits();
            let core = edit.slots.len();
            let slot_map = compact_indices(&drop_slot[..core]);
            retain_survivors(&mut edit.equations, &removed[..core]);
            retain_survivors(&mut edit.slots, &drop_slot[..core]);
            edit.inv_equations.fill(u32::MAX);
            for (i, &phys) in edit.equations.iter().enumerate() {
                edit.inv_equations[phys] = i as u32;
            }
            edit.inv_slots.fill(u32::MAX);
            for (i, &phys) in edit.slots.iter().enumerate() {
                edit.inv_slots[phys] = i as u32;
            }
            retain_survivors(&mut edit.border, &removed[core..]);
            for terms in &mut edit.border {
                terms.retain_mut(|(slot, _)| {
                    let keep = !drop_slot[*slot];
                    *slot = slot_map[*slot];
                    keep
                });
            }
        }

        if self.factor.edits.as_ref().is_some_and(|edit| {
            edit.border.is_empty() && edit.slots.len() == self.factor.lu.num_row
        }) {
            self.factor.edits = None;
        }

        for entries in self
            .col_entries
            .iter_mut()
            .chain(&mut self.certificate_entries)
        {
            entries.retain_mut(|(row, _)| {
                let keep = !removed[*row];
                *row = row_map[*row];
                keep
            });
        }
        for &r in rows {
            self.invalid_intervals -=
                usize::from(self.unscaled_row_lb[r] > self.unscaled_row_ub[r]);
        }
        for values in [
            &mut self.unscaled_row_lb,
            &mut self.unscaled_row_ub,
            &mut self.scaling.row_scale,
        ] {
            retain_survivors(values, &removed);
        }
        retain_survivors(&mut self.base_index, &drop_slot);
        retain_survivors(&mut self.basic_primal, &drop_slot);
        for col in self.base_index.iter_mut().chain(&mut self.nonbase_index) {
            if *col >= self.num_col {
                *col = self.num_col + row_map[*col - self.num_col];
            }
        }
        for (r, &col) in self.base_index.iter().enumerate() {
            if col < self.num_col {
                self.basic_row[col] = r;
            }
        }
        let mut drop_var = vec![false; self.num_col];
        drop_var.extend_from_slice(&removed);
        for values in [
            &mut self.orig_lb,
            &mut self.orig_ub,
            &mut self.orig_cost,
            &mut self.work_lb,
            &mut self.work_ub,
            &mut self.work_cost,
            &mut self.cost_pert,
        ] {
            retain_survivors(values, &drop_var);
        }
        retain_survivors(&mut self.inverse_nonbase, &drop_var);
        retain_survivors(&mut self.tie_priority, &drop_var);

        self.num_row -= rows.len();
        self.matrix_dirty = true;
        self.pricing_valid = false;
        self.primal_valid = false;
        self.dual_valid = false;
        self.original_dual_cached = false;
        self.nonbasics_aligned = false;
        self.farkas_valid = false;
        self.implied_bounds = None;
        self.cert_pi.clear();
        // The old DSE norms included the dropped equation coordinates.
        self.dual_rhs.reset_weights();
        Ok(())
    }

    fn rebuild_matrix_from_entries(&mut self) {
        let mut a_start = Vec::with_capacity(self.num_col + 1);
        let total_nnz: usize = self.col_entries.iter().map(|v| v.len()).sum();
        let mut a_index = Vec::with_capacity(total_nnz);
        let mut a_value = Vec::with_capacity(total_nnz);
        a_start.push(0);
        for c in 0..self.num_col {
            for &(r, v) in &self.col_entries[c] {
                a_index.push(r);
                a_value.push(v);
            }
            a_start.push(a_index.len());
        }
        self.matrix = SparseMatrix::from_csc(self.num_row, self.num_col, a_start, a_index, a_value);
        self.matrix.rebuild_partition(&self.inverse_nonbase);

        // Rebuild flat CSC certificate matrix to stay in sync with added cuts.
        let cert_nnz: usize = self.certificate_entries.iter().map(|v| v.len()).sum();
        self.cert_start.clear();
        self.cert_start.reserve(self.num_col + 1);
        self.cert_row.clear();
        self.cert_row.reserve(cert_nnz);
        self.cert_val.clear();
        self.cert_val.reserve(cert_nnz);
        self.cert_start.push(0);
        for c in 0..self.num_col {
            for &(r, v) in &self.certificate_entries[c] {
                self.cert_row.push(r as u32);
                self.cert_val.push(v);
            }
            self.cert_start.push(self.cert_row.len());
        }
        self.cert_pi.resize(self.num_row, 0.0);
        self.farkas_pi.resize(self.num_row, 0.0);

        // Resize row-sized structures while preserving existing DSE weights.
        if self.dual_rhs.num_row != self.num_row {
            let old_weights = &self.dual_rhs.work_weight;
            let mut new_rhs = DualRhs::new(self.num_row, self.num_col, 2022);
            new_rhs.primal_tol = self.primal_tol;
            let copy_len = old_weights.len().min(self.num_row);
            new_rhs.work_weight[..copy_len].copy_from_slice(&old_weights[..copy_len]);
            self.dual_rhs = new_rhs;
        }
        self.basic_primal.resize(self.num_row, 0.0);
        if self.pi_vec.size != self.num_row {
            let mut pi = SparseVec::new(self.num_row);
            if self.original_dual_cached {
                for &r in &self.pi_vec.index[..self.pi_vec.count] {
                    pi.array[r] = self.pi_vec.array[r];
                    pi.index[pi.count] = r;
                    pi.count += 1;
                }
            }
            self.pi_vec = pi;
            self.dse_btran = SparseVec::new(self.num_row);
            self.rho_vec = SparseVec::new(self.num_row);
            self.aq_vec = SparseVec::new(self.num_row);
            self.dse_vec = SparseVec::new(self.num_row);
            self.flip_rhs = SparseVec::new(self.num_row);
            self.dense_buf.resize(self.num_row, 0.0);
        }
        self.matrix_dirty = false;
    }

    fn ensure_matrix_and_factor(
        &mut self,
        deadline: Option<std::time::Instant>,
    ) -> Result<(), String> {
        if self.matrix_dirty {
            self.rebuild_matrix_from_entries();
            self.primal_valid = false;
            self.pricing_valid = false;
            self.dual_valid = false;
        }
        if !self.factor_valid {
            self.refactor(deadline)?;
        }
        Ok(())
    }

    fn refactor(&mut self, deadline: Option<std::time::Instant>) -> Result<(), String> {
        self.refactor_count += 1;
        self.factor_valid = false;
        self.primal_valid = false;
        self.pricing_valid = false;
        self.dual_valid = false;
        self.original_dual_cached = false;
        self.nonbasics_aligned = false;
        self.factor.edits = None;
        if self.factor.lu.num_row != self.num_row {
            let density = self.factor.lu.hyper_history_density;
            self.factor.lu = LuFactor::new(self.num_row);
            self.factor.lu.hyper_history_density = density;
            self.aq_mid = SparseVec::new(self.num_row);
            self.btran_u_ep = SparseVec::new(self.num_row);
        }
        let result = self.factor.lu.build_with_deadline(
            &self.matrix,
            &mut self.base_index,
            &mut self.nonbase_index,
            &mut self.inverse_nonbase,
            deadline,
        );
        // Keep the established summation order on smaller LPs. On large LPs
        // the partition is already maintained by pivots and snapshot loads.
        if self.num_row < LARGE_SPARSE_ROWS || !matches!(result, Ok(0)) {
            self.matrix.rebuild_partition(&self.inverse_nonbase);
        }
        if !matches!(result, Ok(0)) {
            self.sync_nonbasic_state_after_singularity();
            self.dual_rhs.reset_weights();
        }
        for (row, &col) in self.base_index.iter().enumerate() {
            if col < self.num_col {
                self.basic_row[col] = row;
            }
        }
        result?;
        self.updates_since_refactor = 0;
        self.reinversion = ReinversionWork::new(&self.factor.lu, self.refactor_freq);
        self.factor_valid = true;
        Ok(())
    }

    /// Charge one triangular solve to the reinversion work balance, mirroring
    /// the command line route's ReinversionWork::record_solve accounting.
    #[inline]
    fn record_solve_work(&mut self, input: usize, output: usize) {
        self.reinversion.record_solve(&self.factor.lu, input, output);
    }

    fn solve_basic_values(&mut self) {
        let arr = &mut self.aq_vec.array[..self.num_row];
        arr.fill(0.0);
        for (&col, &v) in self.nonbase_index.iter().zip(&self.nonbasic_val) {
            if v.abs() > TINY {
                self.matrix.axpy_col(col, -v, arr);
            }
        }
        let idx = &mut self.aq_vec.index[..self.num_row];
        let mut cnt = 0usize;
        let (chunks, rem) = arr.as_chunks_mut::<8>();
        for (group, chunk) in chunks.iter_mut().enumerate() {
            if chunk.iter().fold(0u64, |acc, v| acc | v.to_bits()) == 0 {
                continue;
            }
            let base = group * 8;
            for (j, v) in chunk.iter_mut().enumerate() {
                if v.abs() > TINY {
                    idx[cnt] = base + j;
                    cnt += 1;
                } else if *v != 0.0 {
                    *v = 0.0;
                }
            }
        }
        let tail_base = chunks.len() * 8;
        for (j, v) in rem.iter_mut().enumerate() {
            if v.abs() > TINY {
                idx[cnt] = tail_base + j;
                cnt += 1;
            } else if *v != 0.0 {
                *v = 0.0;
            }
        }
        self.aq_vec.count = cnt;
        self.aq_vec.packed = false;
        let expected_density = self.aq_vec.density().max(self.history_density_ftran);
        let input = self.aq_vec.count;
        self.factor.ftran(&mut self.aq_vec, expected_density);
        self.record_solve_work(input, self.aq_vec.count);
    }

    fn recompute_primal(&mut self) {
        self.solve_basic_values();
        self.basic_primal.copy_from_slice(&self.aq_vec.array);
        self.primal_valid = true;
        self.pricing_valid = false;
    }

    fn recompute_dual(&mut self) {
        compute_dual(
            &self.matrix,
            &mut self.factor,
            &self.base_index,
            &self.nonbase_index,
            &self.work_cost,
            &mut self.work_dual,
            &mut self.pi_vec,
        );
        self.dual_valid = true;
        self.original_dual_cached = !self.in_phase1 && !self.is_perturbed;
        self.nonbasics_aligned = false;
    }

    fn cleanup_dual_tol(&self) -> f64 {
        self.dual_tol * 0.01
    }

    fn align_nonbasics_to_dual(&mut self) -> f64 {
        let num_col = self.num_col;
        let dual_tol = self.dual_tol;
        let neg_half_inf = -INF * 0.5;
        let pos_half_inf = INF * 0.5;
        let nonbase = &self.nonbase_index[..num_col];
        let work_lb = &self.work_lb;
        let work_ub = &self.work_ub;
        let work_dual = &self.work_dual[..num_col];
        let nonbasic_val = &mut self.nonbasic_val[..num_col];
        let nonbasic_move = &mut self.nonbasic_move[..num_col];

        let mut violation = 0.0_f64;
        let mut primal_changed = false;
        for i in 0..num_col {
            let col = nonbase[i];
            let lb = work_lb[col];
            let ub = work_ub[col];
            let d = work_dual[i];
            let old_val = nonbasic_val[i];
            let old_move = nonbasic_move[i];

            let (new_move, new_val) = if (lb - ub).abs() <= 1e-12 {
                (0i8, lb)
            } else if lb > neg_half_inf && ub < pos_half_inf {
                // Avoid division for the common cases where |d| > dual_tol or span <= 1.
                if d > dual_tol {
                    (1, lb)
                } else if d < -dual_tol {
                    (-1, ub)
                } else {
                    let span = ub - lb;
                    let eff_tol = if span <= 1.0 {
                        dual_tol
                    } else {
                        dual_tol.min(1e-7 / span)
                    };
                    if d > eff_tol {
                        (1, lb)
                    } else if d < -eff_tol || old_move == -1 {
                        (-1, ub)
                    } else {
                        (1, lb)
                    }
                }
            } else if lb > neg_half_inf {
                (1, lb)
            } else if ub < pos_half_inf {
                (-1, ub)
            } else {
                (NONBASIC_MOVE_FREE, 0.0)
            };

            nonbasic_move[i] = new_move;
            nonbasic_val[i] = new_val;
            violation = violation.max(dual_infeasibility(new_move, d));
            if new_val != old_val {
                primal_changed = true;
            }
        }
        if primal_changed {
            self.primal_valid = false;
        }

        self.nonbasics_aligned = self.original_dual_cached && violation <= self.cleanup_dual_tol();
        violation
    }

    fn refresh_primal_pricing(&mut self) {
        if !self.primal_valid {
            self.solve_basic_values();
            self.primal_valid = true;
            if self.pricing_valid {
                // Compare while installing the exact FTRAN result. Keep the
                // existing candidate list when only a few basic values moved.
                self.flip_rhs.clear();
                let limit = self.num_row.div_ceil(8);
                for (row, (old, &new)) in self
                    .basic_primal
                    .iter_mut()
                    .zip(&self.aq_vec.array)
                    .enumerate()
                {
                    if *old != new {
                        if self.flip_rhs.count == limit {
                            self.pricing_valid = false;
                            break;
                        }
                        *old = new;
                        self.flip_rhs.index[self.flip_rhs.count] = row;
                        self.flip_rhs.count += 1;
                    }
                }
                if self.pricing_valid {
                    self.dual_rhs.update_infeas_and_list(
                        &self.flip_rhs,
                        &self.basic_primal,
                        &self.base_index,
                        &self.work_lb,
                        &self.work_ub,
                    );
                    return;
                }
            }
            self.basic_primal.copy_from_slice(&self.aq_vec.array);
        }
        self.dual_rhs.recompute_infeas(
            &self.basic_primal,
            &self.base_index,
            &self.work_lb,
            &self.work_ub,
        );
        self.dual_rhs.set_infeas_list(self.history_density_ftran);
        self.dual_rhs.use_complete_list_if_sparse();
        self.pricing_valid = true;
        #[cfg(test)]
        {
            self.pricing_rebuilds += 1;
        }
    }

    fn restore_original_problem(&mut self) {
        self.work_lb.copy_from_slice(&self.orig_lb);
        self.work_ub.copy_from_slice(&self.orig_ub);
        self.work_cost.copy_from_slice(&self.orig_cost);
        self.in_phase1 = false;
        self.is_perturbed = false;
        self.dual_valid = false;
        self.original_dual_cached = false;
        self.nonbasics_aligned = false;
        self.primal_valid = false;
        self.pricing_valid = false;
    }

    fn shift_dual_infeasibilities(&mut self) {
        for (i, &col) in self.nonbase_index.iter().enumerate() {
            let movement = self.nonbasic_move[i];
            let cost = self.work_dual[i];
            if !cost.is_finite() || dual_infeasibility(movement, cost) <= self.dual_tol {
                continue;
            }
            let target = if movement == NONBASIC_MOVE_FREE {
                0.0
            } else {
                f64::from(movement) * self.dual_tol * 1.5
            };
            self.work_cost[col] += target - cost;
            self.work_dual[i] = target;
            self.is_perturbed = true;
            self.original_dual_cached = false;
        }
    }

    fn refresh_dual_phase(&mut self) {
        self.recompute_dual();
        self.align_nonbasics_to_dual();
        self.shift_dual_infeasibilities();
        self.refresh_primal_pricing();
    }

    fn refresh_after_pivot_refactor(&mut self) {
        if self.in_phase1 || self.is_perturbed || self.num_row >= LARGE_SPARSE_ROWS {
            self.refresh_dual_phase();
            return;
        }
        self.recompute_dual();
        if self
            .nonbasic_move
            .iter()
            .zip(&self.work_dual)
            .any(|(&movement, &cost)| dual_infeasibility(movement, cost) > self.dual_tol)
        {
            self.align_nonbasics_to_dual();
            self.shift_dual_infeasibilities();
        }
        self.refresh_primal_pricing();
    }

    fn perturb_nonbasic_costs(&mut self, base: f64) {
        // HiGHS compresses very large objective ranges before perturbing
        // costs; scale in the same units as the factorization costs. A large
        // cost in an unrelated column must not overwhelm the local objective.
        let largest = self.orig_cost.iter().fold(0.0_f64, |m, c| m.max(c.abs()));
        let magnitude = if largest == 0.0 {
            1.0
        } else if largest > 100.0 {
            largest.sqrt().sqrt()
        } else {
            largest
        };
        let salt = self.next_rand_u32();
        let relative = (base * magnitude).min(1e-3);
        for (i, &col) in self.nonbase_index.iter().enumerate() {
            if matches!(self.nonbasic_move[i], -1 | 1) {
                let draw = (self.tie_priority[col] ^ salt).wrapping_mul(0x9e37_79b9);
                let jitter = 1.0 + f64::from(draw) / f64::from(u32::MAX);
                let shift =
                    f64::from(self.nonbasic_move[i]) * jitter * relative * (1.0 + self.orig_cost[col].abs());
                let shifted = self.work_cost[col] + shift;
                if shifted.is_finite() {
                    // Only nonbasic costs change, so B^-T c_B is still valid.
                    self.work_dual[i] += shifted - self.work_cost[col];
                    self.work_cost[col] = shifted;
                }
            }
        }
        self.is_perturbed = true;
        self.original_dual_cached = false;
        self.nonbasics_aligned = false;
    }

    /// Deterministic xorshift draw for perturbation jitter, seeded from the
    /// constructor's `rng_state` exactly like the command line route's seed.
    fn next_rand_u32(&mut self) -> u32 {
        self.rng_state ^= self.rng_state >> 12;
        self.rng_state ^= self.rng_state << 25;
        self.rng_state ^= self.rng_state >> 27;
        self.rng_state.wrapping_mul(0x2545F4914F6CDD1D) as u32
    }

    /// HiGHS-style DSE drift guard, matching the command line route: store the
    /// exact squared norm of the priced row and reject the selection when the
    /// recursively updated weight made the row look over-attractive.
    fn drift_correct(&mut self, row: usize, norm2: f64, iteration: usize) -> bool {
        let exact = norm2.max(1e-4);
        let updated = self.dual_rhs.work_weight[row];
        self.dual_rhs.work_weight[row] = exact;
        let underestimated = updated < 0.25 * exact;
        if underestimated || updated * 0.25 > exact || !updated.is_finite() {
            self.drift_watch_until = iteration.saturating_add(256);
            self.drift_next_check = self.drift_next_check.min(iteration.saturating_add(16));
        }
        if updated != exact {
            self.dual_rhs.mark_row_dirty(row);
        }
        underestimated || !updated.is_finite()
    }

    /// Check a rotating nonpivot row whose weight was updated recursively.
    /// Singleton columns change only the pivot weight, already known exactly.
    fn sample_drift_row(&mut self, iteration: usize, pivot: usize) -> Option<usize> {
        if iteration < self.drift_next_check || self.aq_vec.count < 2 {
            return None;
        }
        let interval = if iteration < self.drift_watch_until {
            16
        } else {
            256
        };
        self.drift_next_check = iteration.saturating_add(interval);
        let mut slot = self.drift_sample % self.aq_vec.count;
        if self.aq_vec.index[slot] == pivot {
            slot = (slot + 1) % self.aq_vec.count;
        }
        self.drift_sample = slot + 1;
        Some(self.aq_vec.index[slot])
    }

    fn choose_entering(&mut self, pivot_tol: f64) -> Option<usize> {
        self.dual_row.choose_possible(
            &self.alphar,
            &self.nonbasic_move,
            &self.work_dual,
            pivot_tol,
        );
        self.dual_row.choose_final(
            &self.alphar,
            &self.nonbasic_move,
            &self.nonbase_index,
            &self.work_dual,
            &self.work_lb,
            &self.work_ub,
            &self.tie_priority,
        )
    }

    fn leaving_bound_is_unreachable(&mut self) -> bool {
        let mut reachable = 0.0;
        // Pricing drops tiny coefficients. Include them here because even a
        // tiny pivot can matter when the corresponding variable has wide bounds.
        for (i, &col) in self.nonbase_index.iter().enumerate() {
            let coefficient = column_dot(&self.matrix, col, &self.rho_vec.array)
                * f64::from(self.dual_row.move_dir);
            let (bound, distance) = if coefficient > 0.0 {
                (self.work_ub[col], self.work_ub[col] - self.nonbasic_val[i])
            } else if coefficient < 0.0 {
                (-self.work_lb[col], self.nonbasic_val[i] - self.work_lb[col])
            } else if coefficient == 0.0 {
                continue;
            } else {
                return false;
            };
            if bound >= INF * 0.5 {
                return false;
            }
            reachable += coefficient.abs() * distance.max(0.0);
        }
        if reachable + self.primal_tol >= self.dual_row.work_delta {
            return false;
        }

        // The tableau reachability test is a screen. A strictly positive lower
        // bound on the identically zero objective proves the domain empty.
        let direction = f64::from(self.dual_row.move_dir);
        for ((dst, &rho), &scale) in self
            .farkas_pi
            .iter_mut()
            .zip(&self.rho_vec.array)
            .zip(&self.scaling.row_scale)
        {
            *dst = direction * rho * scale;
        }
        let verified = multiplier_bound(
            self.cert_matrix(),
            &[],
            0.0,
            self.original_bounds(),
            self.implied_bounds.as_ref(),
            &self.farkas_pi,
            1.0,
        )
        .is_some_and(|bound| bound > 0.0);
        self.farkas_valid = verified;
        verified
    }

    /// Borrow the last verified infeasibility ray. A new solve or a domain
    /// change invalidates it. Trivial bound contradictions need no ray.
    pub fn certified_farkas_ray(&self) -> Option<FarkasRay<'_>> {
        self.farkas_valid.then(|| FarkasRay {
            multipliers: &self.farkas_pi,
            matrix: self.cert_matrix(),
            row_lower: &self.unscaled_row_lb,
            row_upper: &self.unscaled_row_ub,
        })
    }

    fn verifies_primal_ray(&mut self, entering: usize, direction: f64) -> bool {
        let residual = &mut self.dense_buf;
        residual.fill(0.0);
        let magnitude = &mut self.row_scratch;
        magnitude.resize(self.num_row, 0.0);
        magnitude.fill(0.0);
        let mut add_column = |col: usize, scale: f64| {
            if col < self.num_col {
                for &(row, coefficient) in &self.col_entries[col] {
                    let value = coefficient * scale;
                    residual[row] += value;
                    magnitude[row] += value.abs();
                }
            } else {
                let row = col - self.num_col;
                residual[row] += scale;
                magnitude[row] += scale.abs();
            }
        };
        add_column(entering, direction);
        for &row in &self.aq_vec.index[..self.aq_vec.count] {
            add_column(self.base_index[row], -direction * self.aq_vec.array[row]);
        }
        residual
            .iter()
            .zip(magnitude.iter())
            .all(|(&value, &scale)| {
                value.is_finite() && scale.is_finite() && value.abs() <= 1e-12 * scale
            })
    }

    fn collect_inverse_row(&mut self, row: usize) {
        self.rho_vec.set_unit(row);
        self.factor.solve(
            &mut self.rho_vec,
            Some(&mut self.btran_u_ep),
            self.history_density_btran,
            true,
        );
        self.record_solve_work(1, self.rho_vec.count);
        self.history_density_btran =
            0.95 * self.history_density_btran + 0.05 * self.rho_vec.density();
    }

    fn collect_pivot_row(&mut self, row: usize) {
        self.collect_inverse_row(row);
        let force_dense = self.matrix.should_collect_dense(&self.rho_vec);
        self.matrix.collect_nonbasic_row(
            &self.rho_vec,
            &self.inverse_nonbase,
            &mut self.alphar,
            force_dense,
        );
    }

    fn collect_pivot_column(&mut self, col: usize) {
        self.matrix.collect_col(col, &mut self.aq_vec);
        let input = self.aq_vec.count;
        self.factor.solve(
            &mut self.aq_vec,
            Some(&mut self.aq_mid),
            self.history_density_ftran,
            false,
        );
        self.record_solve_work(input, self.aq_vec.count);
        self.history_density_ftran =
            0.95 * self.history_density_ftran + 0.05 * self.aq_vec.density();
    }

    fn pivot_is_stable(&self, row: usize, nb: usize, tolerance: f64) -> bool {
        self.column_pivot_agrees(row, self.alphar.array[nb], tolerance)
    }

    fn column_pivot_agrees(&self, row: usize, row_pivot: f64, tolerance: f64) -> bool {
        let column_pivot = self.aq_vec.array[row];
        column_pivot.is_finite()
            && row_pivot.is_finite()
            && column_pivot.abs() >= tolerance
            && (column_pivot - row_pivot).abs() <= 1e-6 * column_pivot.abs().max(row_pivot.abs())
    }

    fn update_dse_weights(&mut self, row: usize, weight: f64, iteration: usize) {
        let inverse_pivot = 1.0 / self.aq_vec.array[row];
        if self.aq_vec.count > 1 {
            let update = |old: &mut f64, alpha: f64, cross: f64| {
                let ratio = alpha * inverse_pivot;
                *old = (*old - 2.0 * ratio * cross + ratio * ratio * weight).max(1e-4);
            };
            let use_partial = self.num_row >= LARGE_SPARSE_ROWS
                && self.aq_vec.count <= 16
                && (self.aq_vec.count - 1) as f64 * self.history_density_btran
                    < 0.35 * self.history_density_dse
                && iteration % 32 != 0;
            if use_partial {
                // Only entries touched by the pivot need a DSE cross term.
                for &r in &self.aq_vec.index[..self.aq_vec.count] {
                    if r == row {
                        continue;
                    }
                    self.dse_btran.set_unit(r);
                    self.factor
                        .btran(&mut self.dse_btran, self.history_density_btran);
                    let output = self.dse_btran.count;
                    self.reinversion
                        .record_solve(&self.factor.lu, 1, output);
                    let cross = if self.dse_btran.count <= self.rho_vec.count {
                        self.dse_btran.index[..self.dse_btran.count]
                            .iter()
                            .map(|&i| self.rho_vec.array[i] * self.dse_btran.array[i])
                            .sum()
                    } else {
                        self.rho_vec.index[..self.rho_vec.count]
                            .iter()
                            .map(|&i| self.rho_vec.array[i] * self.dse_btran.array[i])
                            .sum()
                    };
                    update(
                        &mut self.dual_rhs.work_weight[r],
                        self.aq_vec.array[r],
                        cross,
                    );
                }
            } else {
                self.dse_vec.clear();
                for &r in &self.rho_vec.index[..self.rho_vec.count] {
                    self.dse_vec.array[r] = self.rho_vec.array[r];
                }
                self.dse_vec.index[..self.rho_vec.count]
                    .copy_from_slice(&self.rho_vec.index[..self.rho_vec.count]);
                self.dse_vec.count = self.rho_vec.count;
                let input = self.dse_vec.count;
                self.factor
                    .ftran(&mut self.dse_vec, self.history_density_dse);
                self.record_solve_work(input, self.dse_vec.count);
                self.history_density_dse =
                    0.95 * self.history_density_dse + 0.05 * self.dse_vec.density();
                for &r in &self.aq_vec.index[..self.aq_vec.count] {
                    if r != row {
                        update(
                            &mut self.dual_rhs.work_weight[r],
                            self.aq_vec.array[r],
                            self.dse_vec.array[r],
                        );
                    }
                }
            }
        }
        self.dual_rhs.work_weight[row] = (weight * inverse_pivot * inverse_pivot).max(1e-4);
    }

    fn apply_pivot(&mut self, row: usize, nb: usize, bound: f64, movement: i8, theta: f64) {
        self.original_dual_cached = false;
        self.nonbasics_aligned = false;
        let alpha = self.aq_vec.array[row];
        if theta != 0.0 {
            let num_col = self.num_col;
            let work_dual = &mut self.work_dual[..num_col];
            let alphar_arr = &self.alphar.array[..num_col];
            if self.alphar.count * 2 >= num_col {
                for (d, &a) in work_dual.iter_mut().zip(alphar_arr) {
                    *d -= theta * a;
                }
            } else {
                let (chunks, rem) = self.alphar.index[..self.alphar.count].as_chunks::<4>();
                for c in chunks {
                    let i0 = c[0];
                    let i1 = c[1];
                    let i2 = c[2];
                    let i3 = c[3];
                    work_dual[i0] -= theta * alphar_arr[i0];
                    work_dual[i1] -= theta * alphar_arr[i1];
                    work_dual[i2] -= theta * alphar_arr[i2];
                    work_dual[i3] -= theta * alphar_arr[i3];
                }
                for &i in rem {
                    work_dual[i] -= theta * alphar_arr[i];
                }
            }
        }
        self.work_dual[nb] = -theta;

        let step = (self.basic_primal[row] - bound) / alpha;
        {
            let num_row = self.num_row;
            let basic_primal = &mut self.basic_primal[..num_row];
            let aq_arr = &self.aq_vec.array[..num_row];
            if self.aq_vec.count * 2 >= num_row {
                for (p, &a) in basic_primal.iter_mut().zip(aq_arr) {
                    *p -= step * a;
                }
            } else {
                let (chunks, rem) = self.aq_vec.index[..self.aq_vec.count].as_chunks::<4>();
                for c in chunks {
                    let r0 = c[0];
                    let r1 = c[1];
                    let r2 = c[2];
                    let r3 = c[3];
                    basic_primal[r0] -= step * aq_arr[r0];
                    basic_primal[r1] -= step * aq_arr[r1];
                    basic_primal[r2] -= step * aq_arr[r2];
                    basic_primal[r3] -= step * aq_arr[r3];
                }
                for &r in rem {
                    basic_primal[r] -= step * aq_arr[r];
                }
            }
        }
        self.basic_primal[row] = self.nonbasic_val[nb] + step;

        let leaving = self.base_index[row];
        self.exchange_columns(row, nb);
        self.nonbasic_val[nb] = bound;
        self.nonbasic_move[nb] = if (self.work_lb[leaving] - self.work_ub[leaving]).abs() <= 1e-12 {
            0
        } else {
            movement
        };
        self.dual_rhs.update_infeas_and_list(
            &self.aq_vec,
            &self.basic_primal,
            &self.base_index,
            &self.work_lb,
            &self.work_ub,
        );
    }

    fn exchange_columns(&mut self, row: usize, nb: usize) {
        let entering = self.nonbase_index[nb];
        let leaving = self.base_index[row];
        if entering < self.num_col {
            self.basic_row[entering] = row;
        }
        self.base_index[row] = entering;
        self.nonbase_index[nb] = leaving;
        self.inverse_nonbase[entering] = -1;
        self.inverse_nonbase[leaving] = nb as i32;
        self.matrix.update_partition(nb, entering, leaving);
    }

    /// Returns true when the new basis was rebuilt instead of updated.
    fn update_factor(
        &mut self,
        row: usize,
        deadline: Option<std::time::Instant>,
    ) -> Result<bool, String> {
        self.updates_since_refactor += 1;
        // A pivot out of an appended slack changes the triangular border.
        // Fold the active cut into the LU once. Core pivots still use FT.
        let physical = self
            .factor
            .edits
            .as_ref()
            .map_or(Some(row), |edit| edit.slots.get(row).copied());
        // Reinversion policy parity with the command line's dual route: FT
        // chains may grow to the triangular factor size, and on large models
        // reinversion is driven by accumulated solve work (not by the fixed
        // small entry cap that forced a refactor every few pivots there).
        let lu = &self.factor.lu;
        let pf_limit = (lu.l_index.len() + lu.u_index.len()).max(4096);
        let rebuild = self.updates_since_refactor >= self.refactor_freq
            || lu.pf_index.len() > pf_limit
            || (self.num_row >= LARGE_SPARSE_ROWS
                && self.updates_since_refactor >= 50
                && self.reinversion.solve_ticks_due())
            || physical.is_none_or(|slot| {
                self.factor.lu.update_precomputed(&self.aq_mid, &self.btran_u_ep, slot)
                    .is_err()
            });
        if !rebuild
            && let Some(edit) = &mut self.factor.edits
            && !edit.border.is_empty()
        {
            for terms in &mut edit.border {
                terms.retain(|&(slot, _)| slot != row);
            }
            let col = self.base_index[row];
            if col < self.num_col {
                let core = edit.slots.len();
                // Appended cut entries follow the original model entries.
                for &(r, value) in self.col_entries[col]
                    .iter()
                    .rev()
                    .take_while(|&&(r, _)| r >= core)
                {
                    edit.border[r - core].push((row, value));
                }
            }
        }
        if rebuild {
            self.refactor(deadline)?;
        }
        Ok(rebuild)
    }

    #[inline]
    fn current_objective_with_abs(&self) -> (f64, f64) {
        let mut obj = self.obj_offset;
        let mut abs_sum = self.obj_offset.abs();
        for i in 0..self.num_col {
            let col = self.nonbase_index[i];
            if col < self.num_col {
                let term = self.orig_cost[col] * self.nonbasic_val[i];
                obj += term;
                abs_sum += term.abs();
            }
        }
        for r in 0..self.num_row {
            let col = self.base_index[r];
            if col < self.num_col {
                let term = self.orig_cost[col] * self.basic_primal[r];
                obj += term;
                abs_sum += term.abs();
            }
        }
        (obj, abs_sum)
    }

    /// Compute exact unscaled objective from current basic + nonbasic values.
    /// Since `orig_cost[c] = c_unscaled * col_scale` and `x_scaled = x_unscaled / col_scale`,
    /// `orig_cost[c] * x_scaled == c_unscaled * x_unscaled`.
    #[inline]
    fn current_objective(&self) -> f64 {
        let mut obj = self.obj_offset;
        for i in 0..self.num_col {
            let col = self.nonbase_index[i];
            if col < self.num_col {
                obj += self.orig_cost[col] * self.nonbasic_val[i];
            }
        }
        for r in 0..self.num_row {
            let col = self.base_index[r];
            if col < self.num_col {
                obj += self.orig_cost[col] * self.basic_primal[r];
            }
        }
        obj
    }

    /// A cutoff needs only a proposed row multiplier and its verification on
    /// the original LP. Computing every reduced cost or rebuilding primal
    /// pricing first adds no strength to this certificate.
    fn cutoff_witness(&mut self) -> f64 {
        if !self.original_dual_cached && !self.constant_cost {
            compute_multipliers(
                &mut self.factor,
                &self.base_index,
                &self.orig_cost,
                &mut self.pi_vec,
            );
        }
        self.check_dual_witness_mut()
    }

    #[inline]
    fn cert_matrix(&self) -> CertMatrix<'_> {
        CertMatrix {
            col_start: &self.cert_start,
            row_index: &self.cert_row,
            value: &self.cert_val,
        }
    }

    fn original_bounds(&self) -> Bounds<'_> {
        Bounds {
            col_lower: &self.unscaled_col_lb,
            col_upper: &self.unscaled_col_ub,
            row_lower: &self.unscaled_row_lb,
            row_upper: &self.unscaled_row_ub,
        }
    }

    fn verify_multipliers(&self, pi: &[f64], denominator: f64) -> f64 {
        multiplier_bound(
            self.cert_matrix(),
            &self.unscaled_col_cost,
            self.obj_offset,
            self.original_bounds(),
            self.implied_bounds.as_ref(),
            pi,
            denominator,
        )
        .unwrap_or(f64::NEG_INFINITY)
    }

    fn check_dual_witness_fallback(&self, pi: &mut [f64], numerators: &mut Vec<f64>) -> f64 {
        // Project out wrong-sign multipliers on one-sided rows. Move slightly
        // towards zero to give positive-cost unbounded columns room for rounding.
        for (row, y) in pi.iter_mut().enumerate() {
            if (*y < 0.0 && self.unscaled_row_ub[row] >= INF * 0.5)
                || (*y > 0.0 && self.unscaled_row_lb[row] <= -INF * 0.5)
            {
                *y = 0.0;
            }
        }
        let bound = self.verify_multipliers(pi, 1.0);
        if bound.is_finite() {
            return bound;
        }
        for y in pi.iter_mut() {
            *y *= 1.0 - 1e-10;
        }
        let bound = self.verify_multipliers(pi, 1.0);
        if bound.is_finite() {
            return bound;
        }
        // Recover small common denominators for active zero-cost columns.
        // Verify the integer numerators with the objective in the same units,
        // so dividing each multiplier cannot reopen an exact cancellation.
        for denominator in 1..=64 {
            let denominator = f64::from(denominator);
            if !pi.iter().all(|&y| {
                let scaled = y * denominator;
                (scaled - scaled.round()).abs() <= 1e-8 * scaled.abs().max(1.0)
            }) {
                continue;
            }
            numerators.clear();
            numerators.extend(pi.iter().map(|&y| (y * denominator).round()));
            let bound = self.verify_multipliers(numerators, denominator);
            if bound.is_finite() {
                return bound;
            }
        }
        for _ in 0..8 {
            if !repair_unbounded_residuals(
                self.cert_matrix(),
                &self.unscaled_col_cost,
                self.original_bounds(),
                self.implied_bounds.as_ref(),
                pi,
            ) {
                break;
            }
            let bound = self.verify_multipliers(pi, 1.0);
            if bound.is_finite() {
                return bound;
            }
        }
        pi.fill(0.0);
        self.verify_multipliers(pi, 1.0)
    }

    fn check_dual_witness_mut(&mut self) -> f64 {
        if self.constant_cost && self.obj_offset.is_finite() {
            return self.obj_offset;
        }
        // Zero-allocation common path: write unscaled multipliers into self.cert_pi.
        if self.scaling.scaled {
            self.cert_pi.resize(self.num_row, 0.0);
            for ((dst, &y), &scale) in self
                .cert_pi
                .iter_mut()
                .zip(&self.pi_vec.array)
                .zip(&self.scaling.row_scale)
            {
                *dst = y * scale;
            }
        } else {
            self.cert_pi.resize(self.num_row, 0.0);
            self.cert_pi.copy_from_slice(&self.pi_vec.array);
        }
        let bound = multiplier_bound(
            self.cert_matrix(),
            &self.unscaled_col_cost,
            self.obj_offset,
            self.original_bounds(),
            self.implied_bounds.as_ref(),
            &self.cert_pi,
            1.0,
        )
        .unwrap_or(f64::NEG_INFINITY);
        if bound.is_finite() {
            return bound;
        }
        // Lazily build implied bounds only when direct certification fails.
        if self.implied_bounds.is_none() {
            self.implied_bounds = Some(CertificateBounds::new(
                self.cert_matrix(),
                self.original_bounds(),
            ));
            let bound = multiplier_bound(
                self.cert_matrix(),
                &self.unscaled_col_cost,
                self.obj_offset,
                self.original_bounds(),
                self.implied_bounds.as_ref(),
                &self.cert_pi,
                1.0,
            )
            .unwrap_or(f64::NEG_INFINITY);
            if bound.is_finite() {
                return bound;
            }
        }
        let mut pi = std::mem::take(&mut self.cert_pi);
        let mut numerators = std::mem::take(&mut self.row_scratch);
        let bound = self.check_dual_witness_fallback(&mut pi, &mut numerators);
        self.row_scratch = numerators;
        self.cert_pi = pi;
        bound
    }

    fn check_dual_witness(&self) -> f64 {
        if self.constant_cost && self.obj_offset.is_finite() {
            return self.obj_offset;
        }
        // The numerical basis only proposes a witness. Check it against the
        // original coefficients and bounds, including the original cut rows.
        let pi: std::borrow::Cow<'_, [f64]> = if self.scaling.scaled {
            self.pi_vec
                .array
                .iter()
                .zip(&self.scaling.row_scale)
                .map(|(&y, &scale)| y * scale)
                .collect::<Vec<_>>()
                .into()
        } else {
            self.pi_vec.array.as_slice().into()
        };
        let bound = self.verify_multipliers(&pi, 1.0);
        if bound.is_finite() {
            return bound;
        }
        let mut pi = pi.into_owned();
        self.check_dual_witness_fallback(&mut pi, &mut Vec::new())
    }

    pub fn compute_certified_dual_bound(&self) -> f64 {
        if self.has_valid_duals() {
            self.check_dual_witness()
        } else {
            f64::NEG_INFINITY
        }
    }

    pub fn solve(&mut self, max_iter: usize, cutoff: Option<f64>) -> IncSolveResult {
        self.solve_with_deadline(max_iter, cutoff, None)
    }

    pub fn solve_with_deadline(
        &mut self,
        max_iter: usize,
        cutoff: Option<f64>,
        deadline: Option<std::time::Instant>,
    ) -> IncSolveResult {
        self.solve_internal(max_iter, cutoff, deadline, true)
    }

    /// Fast strong-branching solve. Infeasibility and early cutoff require the
    /// same certificates as a full solve. An optimal probe may skip its bound
    /// certificate and return negative infinity. Its objective is a score only.
    pub fn solve_probe_with_deadline(
        &mut self,
        max_iter: usize,
        cutoff: Option<f64>,
        deadline: Option<std::time::Instant>,
    ) -> IncSolveResult {
        self.solve_internal(max_iter, cutoff, deadline, false)
    }

    fn solve_internal(
        &mut self,
        max_iter: usize,
        cutoff: Option<f64>,
        deadline: Option<std::time::Instant>,
        certify_optimal: bool,
    ) -> IncSolveResult {
        self.farkas_valid = false;
        // The caller supplies its pruning tolerance. The witness already
        // rounds outwards, including at exact equality.
        let cutoff = cutoff.filter(|cut| cut.is_finite());
        let reaches_cutoff =
            |bound: f64| bound.is_finite() && cutoff.is_some_and(|cut| bound >= cut);
        if deadline.is_some_and(|end| std::time::Instant::now() >= end) {
            return IncSolveResult {
                status: IncLpStatus::MaxIterations,
                objective: 0.0,
                dual_bound: f64::NEG_INFINITY,
                iterations: 0,
            };
        }
        if self.invalid_intervals != 0 {
            self.dual_valid = false;
            return IncSolveResult {
                status: IncLpStatus::Infeasible,
                objective: f64::INFINITY,
                dual_bound: f64::INFINITY,
                iterations: 0,
            };
        }

        // Degenerate 0-row or 0-col LP.
        if self.num_row == 0 || self.num_col == 0 {
            if self.matrix_dirty {
                self.rebuild_matrix_from_entries();
            }
            let mut obj = self.obj_offset;
            for c in 0..self.num_col {
                let lb = self.unscaled_col_lb[c];
                let ub = self.unscaled_col_ub[c];
                let cost = self.unscaled_col_cost[c];
                let (v, mv) = if cost > 0.0 {
                    if lb <= -INF * 0.5 {
                        self.dual_valid = false;
                        return IncSolveResult {
                            status: IncLpStatus::Unbounded,
                            objective: f64::NEG_INFINITY,
                            dual_bound: f64::NEG_INFINITY,
                            iterations: 0,
                        };
                    }
                    (lb, if (lb - ub).abs() <= 1e-12 { 0 } else { 1 })
                } else if cost < 0.0 {
                    if ub >= INF * 0.5 {
                        self.dual_valid = false;
                        return IncSolveResult {
                            status: IncLpStatus::Unbounded,
                            objective: f64::NEG_INFINITY,
                            dual_bound: f64::NEG_INFINITY,
                            iterations: 0,
                        };
                    }
                    (ub, if (lb - ub).abs() <= 1e-12 { 0 } else { -1 })
                } else {
                    let v = 0.0f64.clamp(lb, ub);
                    let mv = if (lb - ub).abs() <= 1e-12 {
                        0
                    } else if lb > -INF * 0.5 {
                        1
                    } else if ub < INF * 0.5 {
                        -1
                    } else {
                        NONBASIC_MOVE_FREE
                    };
                    (v, mv)
                };
                let nb = self.inverse_nonbase[c] as usize;
                self.nonbasic_move[nb] = mv;
                self.nonbasic_val[nb] = v / self.scaling.col_scale[c];
                self.work_dual[nb] = self.orig_cost[c];
                obj += cost * v;
            }
            let bound = if certify_optimal || cutoff.is_some() {
                self.check_dual_witness_mut()
            } else {
                f64::NEG_INFINITY
            };
            if reaches_cutoff(bound) {
                self.dual_valid = false;
                return IncSolveResult {
                    status: IncLpStatus::Cutoff,
                    objective: obj,
                    dual_bound: bound,
                    iterations: 0,
                };
            }
            self.dual_valid = true;
            return IncSolveResult {
                status: IncLpStatus::Optimal,
                objective: obj,
                dual_bound: bound,
                iterations: 0,
            };
        }

        // A cold root solve uses a large iteration budget as a deadline-driven solve.
        // Smaller budgets, including strong branching and heuristics, remain hard caps.
        let max_iter =
            if self.cold_start && cutoff.is_none() && max_iter >= 100_000 && deadline.is_some() {
                usize::MAX
            } else {
                max_iter
            };
        let cold_entry = self.cold_start;
        // The perturbation escalation ladder is per solve call, matching the
        // command line route's per-attempt DualStall.
        self.stall.reset();
        self.cold_start = false;

        if self.in_phase1 || self.is_perturbed {
            self.restore_original_problem();
            self.align_nonbasic_vals_to_bounds();
        }
        if self.ensure_matrix_and_factor(deadline).is_err() {
            return IncSolveResult {
                status: IncLpStatus::NumericalError,
                objective: 0.0,
                dual_bound: f64::NEG_INFINITY,
                iterations: 0,
            };
        }

        if self.original_dual_cached {
            // Bounds and nonbasic positions do not change B^-T c_B.
            self.dual_valid = true;
        } else if !self.dual_valid {
            self.recompute_dual();
        }
        if !self.nonbasics_aligned && self.align_nonbasics_to_dual() > self.dual_tol {
            // Optimize over a bounded section of the recession cone first.
            self.in_phase1 = true;
            self.is_perturbed = true;
            for j in 0..self.orig_lb.len() {
                self.work_lb[j] = if self.orig_lb[j] > -INF * 0.5 {
                    0.0
                } else {
                    -1.0
                };
                self.work_ub[j] = if self.orig_ub[j] < INF * 0.5 {
                    0.0
                } else {
                    1.0
                };
                self.work_cost[j] = self.orig_cost[j] + self.cost_pert[j];
            }
            self.primal_valid = false;
            self.pricing_valid = false;
            self.refresh_dual_phase();
        } else if !self.primal_valid || !self.pricing_valid {
            self.refresh_primal_pricing();
        }

        let mut iterations = 0usize;
        let mut cutoff_bound = None;
        let mut checked_witness: Option<(usize, f64)> = None;
        let mut phase1_cleaned = false;
        let mut primal_cleanup = false;
        let mut retried_perturbed_basis = false;
        let cleanup_dual_tol = self.cleanup_dual_tol();
        let boxed_columns = self.unboxed_columns == 0;
        let large_boxed = self.num_row >= LARGE_SPARSE_ROWS && boxed_columns;
        let mut zero_steps = 0usize;
        let mut consecutive_drift_rejects = 0usize;
        let warm_solve = !cold_entry;

        let mut status = loop {
            if deadline.is_some_and(|dl| std::time::Instant::now() >= dl) {
                break IncLpStatus::MaxIterations;
            }
            // A floating-point objective (even freshly summed) may round
            // below the cutoff. Check the original-model witness once the
            // Phase II dual objective (plus cancellation error bound) approaches
            // the cutoff.
            if let Some(cut) = cutoff
                && !self.in_phase1
                && checked_witness.is_none_or(|(step, _)| step != iterations)
            {
                let (approx_obj, abs_sum) = self.current_objective_with_abs();
                let margin = 1e-4 * (1.0 + cut.abs()) + 1e-12 * abs_sum;
                if approx_obj + margin >= cut {
                    let bound = self.cutoff_witness();
                    checked_witness = Some((iterations, bound));
                    // Preserve the cold root's strict pre-pivot screen. A warm
                    // basis or the first completed pivot can prune at equality.
                    let at_cutoff = if cold_entry && iterations == 0 {
                        bound > (cut + 1e-9).next_up()
                    } else {
                        reaches_cutoff(bound)
                    };
                    if at_cutoff {
                        cutoff_bound = Some(bound);
                        break IncLpStatus::Cutoff;
                    }
                }
            }
            // A completed pivot may certify the cutoff on the final allowed
            // iteration of a strong-branching probe.
            if iterations >= max_iter {
                break IncLpStatus::MaxIterations;
            }

            if primal_cleanup {
                if self.dual_rhs.choose_out().is_some() {
                    // Harris can tolerate small violations. Check the basis before
                    // leaving primal cleanup if roundoff has grown beyond that margin.
                    if self.updates_since_refactor > 0 {
                        if self.refactor(deadline).is_err() {
                            break IncLpStatus::NumericalError;
                        }
                        self.recompute_dual();
                        self.refresh_primal_pricing();
                        continue;
                    }
                    primal_cleanup = false;
                    self.shift_dual_infeasibilities();
                    continue;
                }
                let entering = self
                    .work_dual
                    .iter()
                    .zip(&self.nonbasic_move)
                    .enumerate()
                    .map(|(i, (&d, &movement))| (i, d, dual_infeasibility(movement, d)))
                    .filter(|&(_, _, violation)| violation > cleanup_dual_tol)
                    .max_by(|a, b| a.2.total_cmp(&b.2));
                let Some((nb, reduced_cost, _)) = entering else {
                    if self.updates_since_refactor == 0 {
                        break IncLpStatus::Optimal;
                    }
                    if self.refactor(deadline).is_err() {
                        break IncLpStatus::NumericalError;
                    }
                    self.recompute_dual();
                    self.refresh_primal_pricing();
                    continue;
                };
                if !reduced_cost.is_finite() {
                    break IncLpStatus::NumericalError;
                }

                let col = self.nonbase_index[nb];
                self.collect_pivot_column(col);
                let direction = -reduced_cost.signum();
                let entering_bound = if direction > 0.0 {
                    self.work_ub[col]
                } else {
                    self.work_lb[col]
                };
                let entering_step = direction * (entering_bound - self.nonbasic_val[nb]);
                let step = primal_ratio_test(
                    &self.aq_vec,
                    direction,
                    entering_step,
                    &self.basic_primal,
                    &self.base_index,
                    &self.work_lb,
                    &self.work_ub,
                    self.primal_tol,
                    1e-9,
                );
                let retry = match step {
                    PrimalStep::Pivot { row, .. } => {
                        self.collect_pivot_row(row);
                        !self.pivot_is_stable(row, nb, 1e-9)
                    }
                    PrimalStep::Ray | PrimalStep::Unstable => true,
                    PrimalStep::Flip => false,
                };
                if retry {
                    if self.updates_since_refactor == 0 {
                        break if matches!(step, PrimalStep::Ray)
                            && self.verifies_primal_ray(col, direction)
                        {
                            IncLpStatus::Unbounded
                        } else {
                            IncLpStatus::NumericalError
                        };
                    }
                    if self.refactor(deadline).is_err() {
                        break IncLpStatus::NumericalError;
                    }
                    self.recompute_dual();
                    self.refresh_primal_pricing();
                    continue;
                }
                match step {
                    PrimalStep::Pivot {
                        row,
                        bound,
                        movement,
                    } => {
                        let theta = reduced_cost / self.aq_vec.array[row];
                        self.apply_pivot(row, nb, bound, movement, theta);
                        match self.update_factor(row, deadline) {
                            Ok(true) => {
                                self.recompute_dual();
                                self.refresh_primal_pricing();
                            }
                            Ok(false) => {}
                            Err(_) => break IncLpStatus::NumericalError,
                        }
                    }
                    PrimalStep::Flip => {
                        self.nonbasics_aligned = false;
                        self.nonbasic_val[nb] = entering_bound;
                        self.nonbasic_move[nb] = -self.nonbasic_move[nb];
                        // Fast sparse update is accurate only when FTRAN drop tolerance
                        // (~1e-13) * entering_step stays well below primal tolerance (1e-7).
                        if entering_step.abs() <= 1e3 {
                            for &r in &self.aq_vec.index[..self.aq_vec.count] {
                                self.basic_primal[r] -=
                                    direction * entering_step * self.aq_vec.array[r];
                            }
                            self.dual_rhs.update_infeas_and_list(
                                &self.aq_vec,
                                &self.basic_primal,
                                &self.base_index,
                                &self.work_lb,
                                &self.work_ub,
                            );
                        } else {
                            self.recompute_primal();
                            self.refresh_primal_pricing();
                        }
                    }
                    PrimalStep::Ray | PrimalStep::Unstable => unreachable!(),
                }
                iterations += 1;
                continue;
            }

            let Some(row_out) = self.dual_rhs.choose_out() else {
                if self.is_perturbed && !self.in_phase1 {
                    if retried_perturbed_basis || self.stall.level >= 2 {
                        // A repeated or heavily perturbed optimum can flip many
                        // nonbasics if realigned to unperturbed duals. Keep its
                        // primal-feasible bound positions while restoring the
                        // real objective, then clean up dual violations.
                        if self.updates_since_refactor > 0 {
                            if self.refactor(deadline).is_err() {
                                break IncLpStatus::NumericalError;
                            }
                            self.recompute_primal();
                            self.recompute_dual();
                            self.refresh_primal_pricing();
                            if self.dual_rhs.choose_out().is_some() {
                                self.shift_dual_infeasibilities();
                                continue;
                            }
                        }
                        self.restore_original_problem();
                        self.recompute_dual();
                        self.refresh_primal_pricing();
                        if !self.basic_primal.iter().all(|v| v.is_finite()) {
                            break IncLpStatus::NumericalError;
                        }
                        if self.dual_rhs.choose_out().is_some() {
                            self.shift_dual_infeasibilities();
                            continue;
                        }
                        let violation = self
                            .work_dual
                            .iter()
                            .zip(&self.nonbasic_move)
                            .map(|(&d, &m)| dual_infeasibility(m, d))
                            .fold(0.0f64, f64::max);
                        if !violation.is_finite() {
                            break IncLpStatus::NumericalError;
                        }
                        if violation > cleanup_dual_tol {
                            self.dual_rhs.reset_weights();
                            primal_cleanup = true;
                            continue;
                        }
                    }
                    retried_perturbed_basis = true;
                }
                if self.updates_since_refactor > 0 && (self.in_phase1 || self.is_perturbed) {
                    if self.refactor(deadline).is_err() {
                        break IncLpStatus::NumericalError;
                    }
                    self.refresh_dual_phase();
                    continue;
                }
                if self.in_phase1 {
                    if !phase1_cleaned {
                        // Reoptimize with the true cost while all Phase 1 bounds
                        // are still finite, so reduced-cost violations can be flipped.
                        phase1_cleaned = true;
                        self.stall.disable();
                        self.work_cost.copy_from_slice(&self.orig_cost);
                        self.is_perturbed = false;
                        self.refresh_dual_phase();
                        continue;
                    }
                    self.restore_original_problem();
                    self.stall.reset();
                    self.refresh_dual_phase();
                    continue;
                }
                if self.is_perturbed {
                    self.restore_original_problem();
                } else if self.updates_since_refactor > 0 && iterations > 0 {
                    // Incremental primal updates drift, and one wide bound
                    // flip can move a row by more than the tolerance. The
                    // terminal check needs exact basic values, matching the
                    // command line route's rebuild at its final stop.
                    self.primal_valid = false;
                    self.dual_valid = false;
                }
                if !self.dual_valid {
                    self.recompute_dual();
                }
                let violation = if self.nonbasics_aligned {
                    0.0
                } else {
                    self.align_nonbasics_to_dual()
                };
                let primal_changed = !self.primal_valid;
                if primal_changed {
                    self.refresh_primal_pricing();
                }
                if !violation.is_finite()
                    || self.basic_primal.iter().any(|value| !value.is_finite())
                {
                    break IncLpStatus::NumericalError;
                }
                if primal_changed && self.dual_rhs.choose_out().is_some() {
                    self.shift_dual_infeasibilities();
                    continue;
                }
                if violation > cleanup_dual_tol {
                    primal_cleanup = true;
                    self.stall.disable();
                    // Primal cleanup can replace basic columns without DSE updates.
                    self.dual_rhs.reset_weights();
                    continue;
                }
                if let Some(cut) = cutoff {
                    let objective = self.current_objective();
                    if certify_optimal || objective > cut - 1e-5 {
                        let target = objective - 1e-8 * objective.abs().max(1.0);
                        let bound = checked_witness
                            .filter(|&(step, bound)| step == iterations && bound >= target)
                            .map_or_else(|| self.check_dual_witness_mut(), |(_, bound)| bound);
                        if reaches_cutoff(bound) {
                            cutoff_bound = Some(bound);
                            break IncLpStatus::Cutoff;
                        }
                        cutoff_bound = (!certify_optimal || bound >= target).then_some(bound);
                    }
                }
                break IncLpStatus::Optimal;
            };

            self.collect_pivot_row(row_out);
            let weight = self.rho_vec.norm2();
            if !weight.is_finite() {
                if self.updates_since_refactor == 0 || self.refactor(deadline).is_err() {
                    break IncLpStatus::NumericalError;
                }
                self.refresh_dual_phase();
                continue;
            }
            // Reject a row whose underestimated DSE weight made it look far
            // more attractive than its exact pricing merit (max 8 in a row so
            // a fresh unit-weight basis cannot stall). The exact norm stays
            // stored either way.
            const MAX_DRIFT_REJECTIONS: usize = 8;
            if weight > 0.0
                && self.drift_correct(row_out, weight, iterations)
                && consecutive_drift_rejects < MAX_DRIFT_REJECTIONS
            {
                consecutive_drift_rejects += 1;
                continue;
            }
            consecutive_drift_rejects = 0;
            let weight = weight.max(1e-4);

            let out_col = self.base_index[row_out];
            let pivot_primal = self.basic_primal[row_out];
            let (out_bound, movement) = if pivot_primal < self.work_lb[out_col] {
                (self.work_lb[out_col], 1)
            } else if pivot_primal > self.work_ub[out_col] {
                (self.work_ub[out_col], -1)
            } else {
                self.dual_rhs.work_infeas[row_out] = 0.0;
                self.dual_rhs.mark_row_dirty(row_out);
                continue;
            };
            self.dual_row.move_dir = -movement;
            self.dual_row.work_delta = (out_bound - pivot_primal).abs();

            // Adaptive perturbation on repeated degenerate plateaus, with the
            // same evidence criteria and escalation ladder as the command
            // line's dual route. A repricing pass restores the true costs
            // between escalations so shifts never accumulate on stale prices.
            if let Some(multiplier) = self.stall.take_multiplier() {
                let refactor = self.stall.level > 1 && self.updates_since_refactor >= 24;
                if refactor && self.refactor(deadline).is_err() {
                    break IncLpStatus::NumericalError;
                }
                let reprice = self.is_perturbed || refactor;
                if reprice {
                    // Earlier shifts may now belong to basic variables. Restore
                    // the original costs, realign the nonbasics, and reprice
                    // before perturbing anew.
                    self.work_cost.copy_from_slice(&self.orig_cost);
                    self.recompute_dual();
                    self.align_nonbasics_to_dual();
                    self.shift_dual_infeasibilities();
                    self.refresh_primal_pricing();
                }
                self.perturb_nonbasic_costs(self.dual_tol * multiplier);
                if reprice {
                    continue;
                }
            }

            let mut pivot_tol = 1e-8;
            let mut entering = self.choose_entering(pivot_tol);
            if entering.is_none() && self.updates_since_refactor == 0 {
                pivot_tol = 1e-10;
                entering = self.choose_entering(pivot_tol);
            }
            let Some(nb) = entering else {
                if self.updates_since_refactor == 0 {
                    break if !self.in_phase1 && self.leaving_bound_is_unreachable() {
                        IncLpStatus::Infeasible
                    } else {
                        IncLpStatus::NumericalError
                    };
                }
                if self.refactor(deadline).is_err() {
                    break IncLpStatus::NumericalError;
                }
                self.refresh_dual_phase();
                continue;
            };

            self.collect_pivot_column(self.nonbase_index[nb]);
            if !self.pivot_is_stable(row_out, nb, pivot_tol) {
                if self.updates_since_refactor == 0 || self.refactor(deadline).is_err() {
                    break IncLpStatus::NumericalError;
                }
                self.refresh_dual_phase();
                continue;
            }

            self.update_dse_weights(row_out, weight, iterations);

            // 6a. Bound flips.
            if !self.dual_row.flip_vars.is_empty() {
                self.flip_rhs.clear();
                let mut touched = 0usize;
                for &nb_pos in &self.dual_row.flip_vars {
                    let mv = self.nonbasic_move[nb_pos];
                    if mv != 1 && mv != -1 {
                        continue;
                    }
                    let col = self.nonbase_index[nb_pos];
                    let old_val = self.nonbasic_val[nb_pos];
                    let new_val = if mv == 1 {
                        self.nonbasic_move[nb_pos] = -1;
                        self.work_ub[col]
                    } else {
                        self.nonbasic_move[nb_pos] = 1;
                        self.work_lb[col]
                    };
                    self.nonbasic_val[nb_pos] = new_val;
                    let delta_x = new_val - old_val;
                    if col < self.matrix.num_col {
                        for k in self.matrix.a_start[col]..self.matrix.a_start[col + 1] {
                            let r = self.matrix.a_index[k] as usize;
                            if self.flip_rhs.marks[r] == 0 {
                                self.flip_rhs.marks[r] = 1;
                                self.flip_rhs.index[touched] = r;
                                touched += 1;
                            }
                            self.flip_rhs.array[r] += delta_x * self.matrix.a_value[k];
                        }
                    } else {
                        let r = col - self.matrix.num_col;
                        if self.flip_rhs.marks[r] == 0 {
                            self.flip_rhs.marks[r] = 1;
                            self.flip_rhs.index[touched] = r;
                            touched += 1;
                        }
                        self.flip_rhs.array[r] += delta_x;
                    }
                }
                let mut cnt = 0usize;
                for k in 0..touched {
                    let r = self.flip_rhs.index[k];
                    self.flip_rhs.marks[r] = 0;
                    if self.flip_rhs.array[r].abs() > TINY {
                        self.flip_rhs.index[cnt] = r;
                        cnt += 1;
                    } else {
                        self.flip_rhs.array[r] = 0.0;
                    }
                }
                self.flip_rhs.count = cnt;
                let input = self.flip_rhs.count;
                self.factor
                    .ftran(&mut self.flip_rhs, self.history_density_ftran);
                self.record_solve_work(input, self.flip_rhs.count);
                for k in 0..self.flip_rhs.count {
                    let r = self.flip_rhs.index[k];
                    self.basic_primal[r] -= self.flip_rhs.array[r];
                }
                self.dual_rhs.update_infeas_and_list(
                    &self.flip_rhs,
                    &self.basic_primal,
                    &self.base_index,
                    &self.work_lb,
                    &self.work_ub,
                );
            }

            let theta = self.dual_row.work_theta;
            self.apply_pivot(row_out, nb, out_bound, movement, theta);
            if large_boxed && !self.in_phase1 && !self.is_perturbed && self.stall.level == 0 {
                zero_steps = if theta.abs() <= 1e-12 {
                    zero_steps + 1
                } else {
                    0
                };
                if zero_steps == 40 {
                    for (i, &col) in self.nonbase_index.iter().enumerate() {
                        let movement = self.nonbasic_move[i];
                        if movement == 1 || movement == -1 {
                            let shift = f64::from(movement) * self.cost_pert[col].abs().max(1e-9);
                            self.work_cost[col] += shift;
                            self.work_dual[i] += shift;
                        }
                    }
                    self.is_perturbed = true;
                    self.original_dual_cached = false;
                    self.stall.level = 1;
                }
            }
            iterations += 1;
            // |theta| * initial violation bounds the dual objective gain:
            // each preceding BFRT flip reduces the remaining violation.
            let stationary = theta.abs() * self.dual_row.work_delta.max(1.0) <= self.dual_tol;
            self.stall.record(iterations, row_out, stationary, warm_solve);
            match self.update_factor(row_out, deadline) {
                Ok(true) => {
                    self.refresh_after_pivot_refactor();
                }
                Ok(false) => {}
                Err(_) => break IncLpStatus::NumericalError,
            }
            // Re-price one recursively updated nonpivot weight on a rotating
            // schedule, exactly like the command line route's DseDrift sample.
            if let Some(row) = self.sample_drift_row(iterations, row_out) {
                self.pi_vec.set_unit(row);
                self.factor
                    .btran(&mut self.pi_vec, self.history_density_btran);
                self.record_solve_work(1, self.pi_vec.count);
                let exact = self.pi_vec.norm2();
                if !exact.is_finite() || exact == 0.0 {
                    if self.refactor(deadline).is_err() {
                        break IncLpStatus::NumericalError;
                    }
                    self.refresh_dual_phase();
                    continue;
                }
                self.drift_correct(row, exact, iterations);
            }
        };

        // Strong-branching probes can return a bound at their iteration limit.
        // Restore the original objective before evaluating that bound.
        let timed_out = status == IncLpStatus::MaxIterations
            && deadline.is_some_and(|end| std::time::Instant::now() >= end);
        if status == IncLpStatus::MaxIterations
            && !timed_out
            && !self.in_phase1
            && self.factor_valid
        {
            if self.is_perturbed {
                self.work_cost.copy_from_slice(&self.orig_cost);
                self.is_perturbed = false;
                self.recompute_primal();
            }
            if certify_optimal && !self.original_dual_cached {
                self.recompute_dual();
            }
        }
        let clean_unperturbed_phase2 = self.factor_valid && self.has_valid_duals();
        let objective = match status {
            IncLpStatus::Infeasible => f64::INFINITY,
            IncLpStatus::Unbounded => f64::NEG_INFINITY,
            _ => self.current_objective(),
        };
        let dual_bound = match status {
            IncLpStatus::Infeasible => f64::INFINITY,
            IncLpStatus::Unbounded | IncLpStatus::NumericalError => f64::NEG_INFINITY,
            IncLpStatus::Optimal => {
                if let Some(bound) = cutoff_bound {
                    bound
                } else if clean_unperturbed_phase2
                    && (certify_optimal || cutoff.is_some_and(|cut| objective >= cut))
                {
                    // Primal cleanup can reach Optimal without the phase-two cutoff screen.
                    self.check_dual_witness_mut()
                } else {
                    f64::NEG_INFINITY
                }
            }
            IncLpStatus::Cutoff => cutoff_bound.expect("cutoff requires a certified bound"),
            IncLpStatus::MaxIterations => {
                if !timed_out && certify_optimal && clean_unperturbed_phase2 {
                    self.check_dual_witness_mut()
                } else {
                    f64::NEG_INFINITY
                }
            }
        };
        if matches!(status, IncLpStatus::Optimal | IncLpStatus::MaxIterations)
            && reaches_cutoff(dual_bound)
        {
            status = IncLpStatus::Cutoff;
        }
        self.dual_valid = status == IncLpStatus::Optimal && clean_unperturbed_phase2;

        IncSolveResult {
            status,
            objective,
            dual_bound,
            iterations,
        }
    }

    /// Returns unscaled primal values of all structural columns `0..num_col`.
    pub fn col_values(&self) -> Vec<f64> {
        let mut vals = vec![0.0f64; self.num_col];
        for i in 0..self.num_col {
            let col = self.nonbase_index[i];
            if col < self.num_col {
                vals[col] = self.nonbasic_val[i] * self.scaling.col_scale[col];
            }
        }
        for r in 0..self.num_row {
            let col = self.base_index[r];
            if col < self.num_col {
                vals[col] = self.basic_primal[r] * self.scaling.col_scale[col];
            }
        }
        vals
    }

    /// Returns unscaled reduced costs of all structural columns `0..num_col`
    /// (`0.0` for basic columns, `work_dual[nb] / col_scale[c]` for nonbasic columns).
    pub fn reduced_costs(&self) -> Vec<f64> {
        let mut rc = vec![0.0f64; self.num_col];
        for c in 0..self.num_col {
            let nb = self.inverse_nonbase[c];
            if nb >= 0 {
                rc[c] = self.work_dual[nb as usize] / self.scaling.col_scale[c];
            }
        }
        rc
    }

    /// Returns the unscaled dual multiplier for `row` from the latest certified dual witness.
    pub fn row_dual(&self, row: usize) -> f64 {
        self.cert_pi.get(row).copied().unwrap_or(0.0)
    }

    /// Returns `true` if the logical slack variable for `row` is currently basic.
    pub fn is_row_slack_basic(&self, row: usize) -> bool {
        let log_var = self.num_col + row;
        log_var < self.inverse_nonbase.len() && self.inverse_nonbase[log_var] < 0
    }

    /// Computes an independently certified lower bound and per-column outward
    /// reduced-cost intervals `(rc_lo, rc_hi)` in original unscaled space from
    /// the solver's dual witness (`cert_pi`).
    ///
    /// Re-verifies `cert_pi` directly against the unscaled original costs and
    /// current unscaled bounds with outward interval arithmetic, so it remains
    /// sound even after simplex cost perturbation or scaling.
    pub fn certified_reduced_costs_into(&self, out: &mut Vec<(f64, f64)>) -> Option<f64> {
        if self.matrix_dirty || self.constant_cost || self.cert_pi.len() != self.num_row {
            out.clear();
            return None;
        }
        let bound = multiplier_bound_with_residuals(
            self.cert_matrix(),
            &self.unscaled_col_cost,
            self.obj_offset,
            self.original_bounds(),
            self.implied_bounds.as_ref(),
            &self.cert_pi,
            out,
        );
        if bound.is_none() {
            out.clear();
        }
        bound
    }

    /// Certify a lower bound over an arbitrary column box `[col_lb, col_ub]`
    /// using the latest dual witness `cert_pi`, and write exact outward
    /// reduced-cost intervals `(rc_lo, rc_hi)` for all `num_col` structural
    /// columns into `out` (never skipping columns fixed at 0 and never using
    /// node-implied bounds).
    pub fn certified_dual_proof_over_box(
        &self,
        col_lb: &[f64],
        col_ub: &[f64],
        out: &mut Vec<(f64, f64)>,
    ) -> Option<f64> {
        if self.matrix_dirty
            || self.constant_cost
            || self.cert_pi.len() != self.num_row
            || col_lb.len() != self.num_col
            || col_ub.len() != self.num_col
        {
            out.clear();
            return None;
        }
        let bounds = Bounds {
            col_lower: col_lb,
            col_upper: col_ub,
            row_lower: &self.unscaled_row_lb,
            row_upper: &self.unscaled_row_ub,
        };
        let bound = multiplier_bound_with_all_residuals(
            self.cert_matrix(),
            &self.unscaled_col_cost,
            self.obj_offset,
            bounds,
            &self.cert_pi,
            out,
        );
        if bound.is_none() {
            out.clear();
        }
        bound
    }

    /// Returns basic row index `r` if structural column `col` is currently basic.
    pub fn get_basic_row_of_col(&self, col: usize) -> Option<usize> {
        if col >= self.num_col || self.inverse_nonbase[col] >= 0 {
            return None;
        }
        if self.factor_valid {
            Some(self.basic_row[col])
        } else {
            self.base_index.iter().position(|&v| v == col)
        }
    }

    /// Computes simplex tableau row for `basic_row` in unscaled variable space:
    ///   `x_{B[basic_row]} + sum_{(orig_var, alpha)} alpha * x_{orig_var} = 0`
    /// where `orig_var < num_col` is structural and `orig_var >= num_col` is logical (`s_r = -(Ax)_r`).
    pub fn get_tableau_row(&mut self, basic_row: usize) -> Vec<(usize, f64)> {
        if basic_row >= self.num_row || self.num_col == 0 {
            return Vec::new();
        }
        if self.ensure_matrix_and_factor(None).is_err() {
            return Vec::new();
        }

        self.rho_vec.set_unit(basic_row);
        self.factor
            .btran(&mut self.rho_vec, self.history_density_btran);
        // Pricing discards small scaled entries. A cut needs the full row:
        // even a tiny coefficient can contribute arbitrarily far from the LP point.
        let s_b = self.var_scale(self.base_index[basic_row]);
        if self.matrix.collect_nonbasic_row_exact(
            &self.rho_vec,
            &self.inverse_nonbase,
            &mut self.alphar,
        ) {
            let cnt = self.alphar.count;
            self.alphar.index[..cnt].sort_unstable();
            let mut row = Vec::with_capacity(cnt);
            for k in 0..cnt {
                let nb = self.alphar.index[k];
                let orig_var = self.nonbase_index[nb];
                let alpha_scaled = self.alphar.array[nb];
                let alpha = alpha_scaled * (s_b / self.var_scale(orig_var));
                if !alpha.is_finite() || alpha == 0.0 {
                    // Overflow or underflow on unscaling makes this row unusable.
                    return Vec::new();
                }
                row.push((orig_var, alpha));
            }
            return row;
        }
        let mut row = Vec::new();
        for &orig_var in &self.nonbase_index {
            let alpha_scaled = column_dot(&self.matrix, orig_var, &self.rho_vec.array);
            if alpha_scaled == 0.0 {
                continue;
            }
            let alpha = alpha_scaled * (s_b / self.var_scale(orig_var));
            if !alpha.is_finite() || alpha == 0.0 {
                // Overflow or underflow on unscaling makes this row unusable.
                return Vec::new();
            }
            row.push((orig_var, alpha));
        }
        row
    }

    /// Returns `true` if variable `orig_var` (structural `< num_col` or logical `>= num_col`)
    /// is currently nonbasic at its lower bound (including fixed nonbasic variables).
    pub fn is_var_at_lower(&self, orig_var: usize) -> bool {
        if orig_var >= self.num_col + self.num_row {
            return false;
        }
        let nb = self.inverse_nonbase[orig_var];
        if nb < 0 {
            return false;
        }
        let m = self.nonbasic_move[nb as usize];
        m == 1 || (m == 0 && (self.orig_ub[orig_var] - self.orig_lb[orig_var]).abs() <= 1e-12)
    }

    /// Returns `true` if variable `orig_var` (structural `< num_col` or logical `>= num_col`)
    /// is currently nonbasic at its upper bound (including fixed nonbasic variables).
    pub fn is_var_at_upper(&self, orig_var: usize) -> bool {
        if orig_var >= self.num_col + self.num_row {
            return false;
        }
        let nb = self.inverse_nonbase[orig_var];
        if nb < 0 {
            return false;
        }
        let m = self.nonbasic_move[nb as usize];
        m == -1 || (m == 0 && (self.orig_ub[orig_var] - self.orig_lb[orig_var]).abs() <= 1e-12)
    }

    /// Returns unscaled `(lb, ub)` of variable `orig_var`
    /// (for structural `< num_col`: `[col_lb, col_ub]`; for logical `num_col + r`: `[-row_ub[r], -row_lb[r]]`).
    pub fn var_bounds(&self, orig_var: usize) -> (f64, f64) {
        if orig_var < self.num_col {
            (
                self.unscaled_col_lb[orig_var],
                self.unscaled_col_ub[orig_var],
            )
        } else {
            let r = orig_var - self.num_col;
            let rlb = self.unscaled_row_lb[r];
            let rub = self.unscaled_row_ub[r];
            let lb = if rub >= INF * 0.5 { -INF } else { -rub };
            let ub = if rlb <= -INF * 0.5 { INF } else { -rlb };
            (lb, ub)
        }
    }
}

fn compact_indices(removed: &[bool]) -> Vec<usize> {
    let mut next = 0;
    removed
        .iter()
        .map(|&drop| {
            let index = next;
            next += usize::from(!drop);
            index
        })
        .collect()
}

fn retain_survivors<T>(values: &mut Vec<T>, removed: &[bool]) {
    debug_assert_eq!(values.len(), removed.len());
    let mut flags = removed.iter();
    values.retain(|_| !flags.next().unwrap());
}

#[inline]
fn boxed(lb: f64, ub: f64) -> bool {
    lb > -INF * 0.5 && ub < INF * 0.5
}

#[inline]
fn round_pow2(x: f64) -> f64 {
    if !x.is_finite() || x <= 0.0 {
        return 1.0;
    }
    let exp = x.log2().round() as i32;
    2.0f64.powi(exp.clamp(-20, 20))
}

fn compute_dual(
    matrix: &SparseMatrix,
    factor: &mut CutBasisFactor,
    base_index: &[usize],
    nonbase_index: &[usize],
    work_cost: &[f64],
    work_dual: &mut [f64],
    pi: &mut SparseVec,
) {
    compute_multipliers(factor, base_index, work_cost, pi);
    if pi.count == 0 {
        for (dst, &col) in work_dual.iter_mut().zip(nonbase_index) {
            *dst = work_cost[col];
        }
        return;
    }
    let pi_arr = &pi.array[..matrix.num_row];
    for (dst, &col) in work_dual.iter_mut().zip(nonbase_index) {
        *dst = work_cost[col] - column_dot(matrix, col, pi_arr);
    }
}

fn compute_multipliers(
    factor: &mut CutBasisFactor,
    base_index: &[usize],
    work_cost: &[f64],
    pi: &mut SparseVec,
) {
    // Gather and pack c_B in row order, using SparseVec's drop rule.
    pi.count = 0;
    pi.packed = false;
    for (r, (&col, dst)) in base_index.iter().zip(&mut pi.array).enumerate() {
        let cost = work_cost[col];
        if cost.abs() > TINY {
            *dst = cost;
            pi.index[pi.count] = r;
            pi.count += 1;
        } else {
            *dst = 0.0;
        }
    }
    factor.btran(pi, 1.0);
}

#[inline]
fn column_dot(matrix: &SparseMatrix, col: usize, vector: &[f64]) -> f64 {
    if col >= matrix.num_col {
        return vector[col - matrix.num_col];
    }
    let start = matrix.a_start[col];
    let end = matrix.a_start[col + 1];
    let (idx_chunks, idx_rem) = matrix.a_index[start..end].as_chunks::<4>();
    let (val_chunks, val_rem) = matrix.a_value[start..end].as_chunks::<4>();
    let (mut s0, mut s1, mut s2, mut s3) = (0.0, 0.0, 0.0, 0.0);
    for (ic, vc) in idx_chunks.iter().zip(val_chunks) {
        s0 += vc[0] * vector[ic[0] as usize];
        s1 += vc[1] * vector[ic[1] as usize];
        s2 += vc[2] * vector[ic[2] as usize];
        s3 += vc[3] * vector[ic[3] as usize];
    }
    let mut dot = (s0 + s1) + (s2 + s3);
    for (&r, &v) in idx_rem.iter().zip(val_rem) {
        dot += v * vector[r as usize];
    }
    dot
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simplex::{DualSimplexOptions, LpStatus, solve_lp};

    #[test]
    #[ignore = "local warm-start timing"]
    fn bench_warm_node() {
        use std::{hint::black_box, time::Instant};
        let n = 8192;
        let model = make_model(
            vec![1.0; n],
            vec![0.0; n],
            vec![1.0; n],
            vec![-INF],
            vec![1.0],
            &[(0, 0, 1.0)],
        );
        let mut lp = IncrementalDualSimplex::new(&model, false);
        assert_eq!(lp.solve(10, None).status, IncLpStatus::Optimal);
        let parent = lp.save_basis();
        let mut sibling = parent.clone();
        sibling.nonbasic_move[n / 2] = -1;
        let mut upper = model.col_ub.clone();
        let start = Instant::now();
        for step in 0..4000 {
            upper[n / 3] = (step % 2) as f64;
            lp.set_all_col_bounds(black_box(&model.col_lb), &upper);
            lp.load_basis(black_box(if step % 2 == 0 { &sibling } else { &parent }))
                .unwrap();
        }
        eprintln!(
            "bulk bounds and sibling restore: {:.1} ns",
            start.elapsed().as_nanos() as f64 / 4000.0
        );
        let model = make_bb_test_model();
        let mut lp = IncrementalDualSimplex::new(&model, false);
        let root = lp.solve(100, None);
        let basis = lp.save_basis();
        let col = basis
            .base_index
            .iter()
            .copied()
            .find(|&c| c < model.num_col)
            .unwrap();
        let start = Instant::now();
        for _ in 0..12000 {
            lp.set_col_bounds(col, 0.0, 0.0);
            black_box(lp.solve_probe_with_deadline(100, Some(root.objective + 0.25), None));
            lp.set_col_bounds(col, 0.0, 1.0);
            lp.load_basis(&basis).unwrap();
            assert_eq!(
                lp.solve(100, None).objective.to_bits(),
                root.objective.to_bits()
            );
        }
        eprintln!(
            "knapsack child probe and parent solve: {:.1} ns",
            start.elapsed().as_nanos() as f64 / 12000.0
        );
    }

    #[test]
    fn refactor_and_solve_respect_expired_deadlines_and_recover() {
        let model = make_bb_test_model();
        let mut inc = IncrementalDualSimplex::new(&model, false);
        let deadline = Some(std::time::Instant::now());
        assert!(inc.refactor(deadline).is_err());
        assert!(!inc.factor_valid);
        let refactors = inc.refactor_count();
        let interrupted = inc.solve_with_deadline(100, None, deadline);
        assert_eq!(interrupted.status, IncLpStatus::MaxIterations);
        assert_eq!(interrupted.iterations, 0);
        assert_eq!(inc.refactor_count(), refactors);
        let resumed = inc.solve_with_deadline(
            1000,
            None,
            Some(std::time::Instant::now() + std::time::Duration::from_secs(2)),
        );
        assert_eq!(resumed.status, IncLpStatus::Optimal);
        assert!(inc.factor_valid);
        assert!(inc.refactor_count() > refactors);
    }

    fn make_model(
        col_cost: Vec<f64>,
        col_lb: Vec<f64>,
        col_ub: Vec<f64>,
        row_lb: Vec<f64>,
        row_ub: Vec<f64>,
        triplets: &[(usize, usize, f64)],
    ) -> LpModel {
        let num_row = row_lb.len();
        let num_col = col_cost.len();
        let mut cols: Vec<Vec<(usize, f64)>> = vec![Vec::new(); num_col];
        for &(r, c, v) in triplets {
            cols[c].push((r, v));
        }
        let mut a_start = Vec::with_capacity(num_col + 1);
        let mut a_index = Vec::new();
        let mut a_value = Vec::new();
        a_start.push(0);
        for mut col in cols {
            col.sort_unstable_by_key(|&(r, _)| r);
            for (r, v) in col {
                a_index.push(r);
                a_value.push(v);
            }
            a_start.push(a_index.len());
        }
        LpModel {
            name: "inc_test".to_string(),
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

    /// Multi-item knapsack / MILP relaxation with fractional root optimum to test B&B warm-start.
    fn make_bb_test_model() -> LpModel {
        // Minimize -10 x0 - 12 x1 - 7 x2 - 9 x3 - 11 x4 - 8 x5
        // s.t.
        //   4 x0 + 5 x1 + 3 x2 + 4 x3 + 6 x4 + 3 x5 <= 11
        //   2 x0 + 3 x1 + 4 x2 + 2 x3 + 1 x4 + 5 x5 <= 9
        //   3 x0 + 1 x1 + 2 x2 + 5 x3 + 4 x4 + 2 x5 <= 10
        //   0 <= x_i <= 1
        make_model(
            vec![-10.0, -12.0, -7.0, -9.0, -11.0, -8.0],
            vec![0.0; 6],
            vec![1.0; 6],
            vec![-INF, -INF, -INF],
            vec![11.0, 9.0, 10.0],
            &[
                (0, 0, 4.0),
                (0, 1, 5.0),
                (0, 2, 3.0),
                (0, 3, 4.0),
                (0, 4, 6.0),
                (0, 5, 3.0),
                (1, 0, 2.0),
                (1, 1, 3.0),
                (1, 2, 4.0),
                (1, 3, 2.0),
                (1, 4, 1.0),
                (1, 5, 5.0),
                (2, 0, 3.0),
                (2, 1, 1.0),
                (2, 2, 2.0),
                (2, 3, 5.0),
                (2, 4, 4.0),
                (2, 5, 2.0),
            ],
        )
    }

    #[test]
    fn basic_bound_edits_reuse_pricing_and_an_updated_factor() {
        // More than 80 independent nondegenerate pivots exercise both former
        // snapshot/resolve refactor thresholds on a genuinely updated LU.
        let n = 84;
        let entries: Vec<_> = (0..n).map(|r| (r, r, 1.0)).collect();
        let model = make_model(
            vec![1.0; n],
            vec![0.0; n],
            vec![3.0; n],
            vec![1.0; n],
            vec![INF; n],
            &entries,
        );
        let mut lp = IncrementalDualSimplex::new(&model, false);
        let root = lp.solve(1000, None);
        assert_eq!(root.status, IncLpStatus::Optimal);
        assert_eq!(root.iterations, n);
        assert_eq!(lp.updates_since_refactor, n);
        let basis = lp.save_basis();
        let refactors = lp.refactor_count();
        let rebuilds = lp.pricing_rebuilds;
        let weights = lp.dual_rhs.work_weight.clone();

        for col in [13, 2, 83, 0] {
            lp.load_basis(&basis).unwrap();
            lp.set_col_bounds(col, 0.5, 2.0);
            let child = lp.solve_probe_with_deadline(1, None, None);
            assert_eq!(child.status, IncLpStatus::Optimal);
            assert_eq!(child.objective, n as f64);
            assert_eq!(child.iterations, 0);
            assert_eq!(lp.refactor_count(), refactors);
            assert_eq!(lp.pricing_rebuilds, rebuilds);
            assert_eq!(lp.dual_rhs.work_weight, weights);
        }
        lp.set_col_bounds(83, 1.5, 2.0);
        lp.set_col_bounds(2, 0.0, 0.75);
        let first_row = lp.get_basic_row_of_col(83).unwrap();
        let second_row = lp.get_basic_row_of_col(2).unwrap();
        assert_eq!(lp.dual_rhs.choose_out(), Some(first_row));
        lp.set_col_bounds(83, 1.0, 2.0);
        assert_eq!(lp.dual_rhs.choose_out(), Some(second_row));
        assert_eq!(lp.pricing_rebuilds, rebuilds);
        assert_eq!(lp.solve(100, None).status, IncLpStatus::Infeasible);
    }

    #[test]
    fn moved_endpoint_reprices_sparse_rows_from_an_exact_primal_solve() {
        // The unit term vanishes beside 2^54. Subtracting a delta from the
        // old rounded activity would lose it when the large endpoint moves.
        let mut lower = vec![-INF; 32];
        lower[1] = 1.0;
        let huge = 2.0_f64.powi(54);
        let model = make_model(
            vec![0.0, 0.0, 1.0],
            vec![huge, 1.0, 0.0],
            vec![huge, 1.0, 3.0],
            lower,
            vec![INF; 32],
            &[(0, 0, 1.0), (0, 1, 1.0), (1, 2, 1.0)],
        );
        let mut lp = IncrementalDualSimplex::new(&model, false);
        assert_eq!(lp.solve(100, None).status, IncLpStatus::Optimal);
        let rebuilds = lp.pricing_rebuilds;
        lp.set_col_bounds(0, 0.0, 0.0);
        lp.set_col_bounds(2, 0.0, 0.5);
        let probe = lp.solve_probe_with_deadline(0, None, None);
        assert_eq!(probe.status, IncLpStatus::MaxIterations);
        assert_eq!(lp.basic_primal[0], -1.0);
        assert_eq!(lp.dual_rhs.choose_out(), lp.get_basic_row_of_col(2));
        lp.set_col_bounds(2, 0.0, 3.0);
        let result = lp.solve(100, None);
        assert_eq!(result.status, IncLpStatus::Optimal);
        assert_eq!(result.objective, 1.0);
        assert_eq!(lp.pricing_rebuilds, rebuilds);
    }

    #[test]
    fn sibling_probes_restore_one_exchange_without_refactoring() {
        let model = make_model(
            vec![1.0, 2.0],
            vec![0.0; 2],
            vec![4.0; 2],
            vec![4.0],
            vec![INF],
            &[(0, 0, 2.0), (0, 1, 4.0)],
        );
        let mut lp = IncrementalDualSimplex::new(&model, false);
        assert_eq!(lp.solve(100, None).status, IncLpStatus::Optimal);
        let parent = lp.save_basis();
        let col = parent.base_index[0];
        let refactors = lp.refactor_count();
        let weight = lp.dual_rhs.work_weight[0];
        assert!(weight < 1.0);
        for upper in [0.0, 0.5, 0.25] {
            lp.set_col_bounds(col, 0.0, upper);
            let probe = lp.solve_probe_with_deadline(10, None, None);
            assert_eq!(probe.status, IncLpStatus::Optimal);
            assert_eq!(probe.iterations, 1);
            let mut fresh_model = model.clone();
            fresh_model.col_ub[col] = upper;
            let fresh = IncrementalDualSimplex::new(&fresh_model, false).solve(100, None);
            assert_eq!(probe.objective, fresh.objective);
            assert!(lp.col_values()[col] <= upper);
            let expired = Some(std::time::Instant::now());
            assert!(lp.load_basis_with_deadline(&parent, expired).is_err());
            assert_ne!(lp.base_index, parent.base_index);
            lp.load_basis(&parent).unwrap();
            assert!((lp.dual_rhs.work_weight[0] - weight).abs() < 1e-12);
            lp.set_col_bounds(col, 0.0, 4.0);
            let restored = lp.solve(100, None);
            assert_eq!(restored.status, IncLpStatus::Optimal);
            assert_eq!(restored.iterations, 0);
            assert_eq!(restored.objective, 2.0);
            assert!(restored.dual_bound <= 2.0 && restored.dual_bound > 1.999999);
            assert_eq!(lp.refactor_count(), refactors);
        }
    }

    #[test]
    fn final_probe_pivot_can_certify_a_cutoff_before_optimality() {
        let model = make_model(
            vec![1.0; 2],
            vec![0.0; 2],
            vec![4.0; 2],
            vec![1.0, 2.0],
            vec![INF; 2],
            &[(0, 0, 1.0), (1, 1, 1.0)],
        );
        for (cut, expected) in [
            (1.5, IncLpStatus::Cutoff),
            (2.0 - 5e-10, IncLpStatus::Cutoff),
            (2.0, IncLpStatus::MaxIterations),
            (3.0, IncLpStatus::MaxIterations),
        ] {
            let mut lp = IncrementalDualSimplex::new(&model, false);
            let probe = lp.solve_probe_with_deadline(1, Some(cut), None);
            assert_eq!(probe.iterations, 1);
            assert_eq!(probe.status, expected);
            if expected == IncLpStatus::Cutoff {
                assert!(probe.dual_bound > cut && probe.dual_bound <= 2.0);
                assert_eq!(lp.col_values()[0], 0.0);
            }
            assert_eq!(lp.solve(10, None).objective, 3.0);
        }
    }

    #[test]
    fn cutoff_at_the_certified_endpoint_and_one_ulp_above() {
        let model = make_model(
            vec![1.0; 2],
            vec![0.0; 2],
            vec![4.0; 2],
            vec![1.0, 2.0],
            vec![INF; 2],
            &[(0, 0, 1.0), (1, 1, 1.0)],
        );
        let first = IncrementalDualSimplex::new(&model, false).solve_probe_with_deadline(
            1,
            Some(1.5),
            None,
        );
        assert_eq!(first.status, IncLpStatus::Cutoff);
        assert!(first.dual_bound <= 2.0);
        for (cut, status) in [
            (first.dual_bound, IncLpStatus::Cutoff),
            (first.dual_bound.next_up(), IncLpStatus::MaxIterations),
        ] {
            for probe in [true, false] {
                let mut lp = IncrementalDualSimplex::new(&model, false);
                let r = if probe {
                    lp.solve_probe_with_deadline(1, Some(cut), None)
                } else {
                    lp.solve(1, Some(cut))
                };
                assert_eq!((r.status, r.iterations), (status, 1));
                assert_eq!(r.objective.to_bits(), first.objective.to_bits());
                if status == IncLpStatus::Cutoff {
                    assert_eq!(r.dual_bound.to_bits(), cut.to_bits());
                }
            }
        }
    }

    #[test]
    fn bulk_sibling_bounds_and_restored_moves_match_scalar_updates() {
        // Cross both chunk boundaries and leave a tail. The old snapshot
        // includes moves that are no longer valid on a one-sided or fixed box.
        for n in [7, 8, 31, 32, 33, 97] {
            let model = make_model(
                vec![1.0; n],
                vec![0.0; n],
                vec![4.0; n],
                vec![-INF],
                vec![4.0],
                &[(0, 0, 1.0)],
            );
            let mut lp = IncrementalDualSimplex::new(&model, false);
            let mut reference = IncrementalDualSimplex::new(&model, false);
            assert_eq!(lp.solve(8, None).status, IncLpStatus::Optimal);
            reference.solve(8, None);
            let mut snap = lp.save_basis();
            for i in (1..n).step_by(17) {
                snap.nonbasic_move[i] = -1;
            }
            let mut lo = model.col_lb.clone();
            let mut hi = model.col_ub.clone();
            for c in (0..n).step_by(7) {
                (lo[c], hi[c]) = match c % 3 {
                    0 => (-INF, 2.0),
                    1 => (2.0, 2.0 + 5e-13),
                    _ => (1.0, INF),
                };
                reference.set_col_bounds(c, lo[c], hi[c]);
            }
            lp.set_all_col_bounds(&lo, &hi);
            lp.load_basis(&snap).unwrap();
            reference.nonbasic_move.copy_from_slice(&snap.nonbasic_move);
            reference.align_nonbasic_vals_to_bounds();
            assert_eq!(lp.nonbasic_move, reference.nonbasic_move);
            for (&v, &want) in lp.nonbasic_val.iter().zip(&reference.nonbasic_val) {
                assert_eq!(v.to_bits(), want.to_bits());
            }
            assert_eq!(lp.work_lb, reference.work_lb);
            assert_eq!(lp.work_ub, reference.work_ub);
        }
    }

    #[test]
    fn first_certified_pivot_prunes_even_when_objective_rounds_below_cutoff() {
        let huge = 2.0_f64.powi(54);
        let model = make_model(
            vec![huge, -huge, 1.0, 1.0, 1.0],
            vec![1.0, 1.0, 1.0, 0.0, 0.0],
            vec![1.0, 1.0, 1.0, 4.0, 4.0],
            vec![2.0, 1.0],
            vec![INF; 2],
            &[(0, 3, 1.0), (1, 4, 1.0)],
        );
        for probe in [false, true] {
            let mut lp = IncrementalDualSimplex::new(&model, false);
            // A legal nonbasic order sums huge + 1 - huge to zero. After
            // one pivot the numerical objective is 2, the certified bound 3.
            let mut basis = lp.save_basis();
            basis.nonbase_index.swap(1, 2);
            lp.load_basis(&basis).unwrap();
            let result = if probe {
                lp.solve_probe_with_deadline(1, Some(2.5), None)
            } else {
                lp.solve(100, Some(2.5))
            };
            assert_eq!(result.status, IncLpStatus::Cutoff);
            assert_eq!(result.iterations, 1);
            assert_eq!(result.objective, 2.0);
            assert!(result.dual_bound > 2.5 && result.dual_bound <= 3.0);
            assert_eq!(lp.col_values()[4], 0.0);
        }
    }

    #[test]
    fn purge_projects_the_updated_factor_and_retains_the_cut_tableau() {
        // Exercise both dense and sparse projection with the same active LP.
        for (scaling, model_rows) in [(false, 1), (true, 64)] {
            let mut lower = vec![-INF; model_rows];
            lower[0] = 1.0;
            let model = make_model(
                vec![1.0, 3.0, 0.0],
                vec![0.0; 3],
                vec![8.0, 8.0, INF],
                lower,
                vec![INF; model_rows],
                &[(0, 0, 1.0), (0, 1, 1.0)],
            );
            let mut lp = IncrementalDualSimplex::new(&model, scaling);
            assert_eq!(lp.solve(50, None).objective, 1.0);
            let parent = lp.save_basis();
            let original_count = lp.refactor_count();
            let loose = lp.add_row_cut(&[0], &[1.0], -INF, 7.0).unwrap();
            lp.load_basis(&parent).unwrap();
            assert_eq!(lp.solve(50, None).iterations, 0);
            assert_eq!(lp.refactor_count(), original_count);

            let active = lp.add_row_cut(&[0, 1], &[1.0, 1.0], 2.0, INF).unwrap();
            assert_eq!(lp.solve(50, None).objective, 2.0);
            // Put the loose slack in another basis slot to exercise distinct
            // row and slot projections, then make a real FT update.
            let mut permuted = lp.save_basis();
            let slack_slot = permuted
                .base_index
                .iter()
                .position(|&c| c == lp.num_col + loose)
                .unwrap();
            permuted.base_index.swap(slack_slot, 0);
            lp.load_basis(&permuted).unwrap();
            lp.set_all_col_bounds(&model.col_lb, &[1.5, 8.0, INF]);
            assert_eq!(lp.solve(50, None).objective, 3.0);
            assert!(lp.updates_since_refactor > 0);
            let refactors = lp.refactor_count();
            let tiny = 2.0_f64.powi(-56);
            let kept = lp
                .add_row_cut(&[0, 1, 2], &[2.0, 1.0, -tiny], -INF, 12.0)
                .unwrap();
            let tail = lp.add_row_cut(&[1], &[1.0], -INF, 6.0).unwrap();
            for invalid in [&[loose, active][..], &[0], &[loose, loose], &[tail + 1]] {
                assert!(lp.remove_inactive_cut_rows(invalid).is_err());
                assert_eq!(lp.num_rows(), tail + 1);
            }
            lp.remove_inactive_cut_rows(&[tail, loose]).unwrap();
            let result = lp.solve(50, None);
            assert_eq!(result.status, IncLpStatus::Optimal);
            assert_eq!(result.iterations, 0);
            assert_eq!(lp.num_rows(), model_rows + 2);
            assert_eq!(lp.col_values(), [1.5, 0.5, 0.0]);
            assert!((result.dual_bound - 3.0).abs() < 1e-10);
            assert!(lp.get_tableau_row(kept - 1).contains(&(2, -tiny)));

            // Relax the branch again. The core FT exchange also changes C
            // in the still-bordered cut. Compare its tableau to a fresh LU.
            lp.set_all_col_bounds(&model.col_lb, &model.col_ub);
            let child = lp.solve(50, None);
            assert_eq!(child.status, IncLpStatus::Optimal);
            assert_eq!(child.objective, 2.0);
            assert_eq!(child.iterations, 1);
            assert_eq!(lp.refactor_count(), refactors);
            let tableau = lp.get_tableau_row(kept - 1);
            lp.refactor(None).unwrap();
            assert_eq!(tableau, lp.get_tableau_row(kept - 1));
        }
    }

    #[test]
    fn deleting_all_cuts_from_a_box_lp_refreshes_its_certificate() {
        let model = make_model(vec![-1.0], vec![0.0], vec![5.0], vec![], vec![], &[]);
        let mut lp = IncrementalDualSimplex::new(&model, false);
        let cut = lp.add_row_cut(&[0], &[1.0], -INF, 6.0).unwrap();
        assert_eq!(lp.solve(20, None).objective, -5.0);
        let refactors = lp.refactor_count();
        lp.remove_inactive_cut_rows(&[cut]).unwrap();
        assert_eq!(lp.num_rows(), 0);
        let result = lp.solve(20, Some(-6.0));
        assert_eq!(result.status, IncLpStatus::Cutoff);
        assert_eq!(result.dual_bound, -5.0);
        assert_eq!(lp.refactor_count(), refactors);
    }

    #[test]
    fn warm_probe_rejects_a_cutoff_from_an_upward_rounded_objective() {
        let value = (1.0 + 3.0 * 2.0f64.powi(-28)) * 2.0f64.powi(30);
        let mut model = make_model(
            vec![value],
            vec![value],
            vec![value],
            vec![-1.0],
            vec![1.0],
            &[],
        );
        model.obj_offset = -(value * value);
        let exact = value.mul_add(value, model.obj_offset);
        let cutoff = exact * 0.5;
        assert!(cutoff < -1e-9);
        let mut lp = IncrementalDualSimplex::new(&model, false);
        let root = lp.solve(100, None);
        assert_eq!(root.status, IncLpStatus::Optimal);
        assert_eq!(root.objective, 0.0);
        let result = lp.solve_probe_with_deadline(1, Some(cutoff), None);
        assert_eq!(result.status, IncLpStatus::Optimal);
        assert!(result.dual_bound.is_finite() && result.dual_bound <= exact);
    }

    #[test]
    fn warm_farkas_witness_excludes_only_the_infeasible_box() {
        let model = make_model(
            vec![1.0, 2.0],
            vec![0.0; 2],
            vec![2.0; 2],
            vec![12.0],
            vec![INF],
            &[(0, 0, 4.0), (0, 1, 4.0)],
        );
        let mut lp = IncrementalDualSimplex::new(&model, true);
        assert_eq!(lp.solve(100, None).status, IncLpStatus::Optimal);
        let storage = lp.farkas_pi.as_ptr();
        for upper in [[1.0, 1.0], [0.5, 2.0]] {
            lp.set_all_col_bounds(&model.col_lb, &upper);
            assert_eq!(lp.solve(100, None).status, IncLpStatus::Infeasible);
            let ray = lp.certified_farkas_ray().unwrap();
            assert_eq!(ray.multipliers().as_ptr(), storage);
            assert!(ray.lower_bound(&model.col_lb, &upper).unwrap() > 0.0);
            assert!(ray.lower_bound(&model.col_lb, &model.col_ub).unwrap() <= 0.0);
            lp.set_all_col_bounds(&model.col_lb, &model.col_ub);
            assert!(lp.certified_farkas_ray().is_none());
            assert_eq!(lp.solve(100, None).status, IncLpStatus::Optimal);
        }
    }

    #[test]
    fn test_warm_start_bb_matches_fresh_solve() {
        let model = make_bb_test_model();
        let opts = DualSimplexOptions::default();
        let fresh_root = solve_lp(&model, &opts);
        assert_eq!(fresh_root.status, LpStatus::Optimal);

        let mut inc = IncrementalDualSimplex::new(&model, true);
        let inc_root = inc.solve(10_000, None);
        assert_eq!(inc_root.status, IncLpStatus::Optimal);
        assert!(
            (inc_root.objective - fresh_root.objective).abs() < 1e-9,
            "root obj mismatch: inc={} vs fresh={}",
            inc_root.objective,
            fresh_root.objective
        );

        let root_basis = inc.save_basis();
        let root_x = inc.col_values();
        // Find a fractional variable to branch on.
        let branch_col = (0..model.num_col)
            .find(|&c| {
                let f = root_x[c] - root_x[c].floor();
                f > 1e-4 && f < 1.0 - 1e-4
            })
            .expect("expected a fractional variable at root");

        // Left child: x[branch_col] <= 0.0
        let mut left_model = model.clone();
        left_model.col_ub[branch_col] = 0.0;
        let fresh_left = solve_lp(&left_model, &opts);
        assert_eq!(fresh_left.status, LpStatus::Optimal);

        inc.set_col_bounds(branch_col, 0.0, 0.0);
        let inc_left = inc.solve(10_000, None);
        assert_eq!(inc_left.status, IncLpStatus::Optimal);
        assert!(
            (inc_left.objective - fresh_left.objective).abs() < 1e-9,
            "left child obj mismatch: inc={} vs fresh={}",
            inc_left.objective,
            fresh_left.objective
        );
        assert!(
            inc_left.iterations <= fresh_left.iterations,
            "warm-start left child should not take more iterations: {} vs {}",
            inc_left.iterations,
            fresh_left.iterations
        );

        // Right child: restore root basis, then set x[branch_col] >= 1.0
        inc.load_basis(&root_basis).unwrap();
        inc.set_all_col_bounds(&model.col_lb, &model.col_ub);
        inc.set_col_bounds(branch_col, 1.0, 1.0);
        let inc_right = inc.solve(10_000, None);

        let mut right_model = model.clone();
        right_model.col_lb[branch_col] = 1.0;
        let fresh_right = solve_lp(&right_model, &opts);
        assert_eq!(fresh_right.status, LpStatus::Optimal);
        assert_eq!(inc_right.status, IncLpStatus::Optimal);
        assert!(
            (inc_right.objective - fresh_right.objective).abs() < 1e-9,
            "right child obj mismatch: inc={} vs fresh={}",
            inc_right.objective,
            fresh_right.objective
        );
        assert!(
            inc_right.iterations <= fresh_right.iterations,
            "warm-start right child should not take more iterations: {} vs {}",
            inc_right.iterations,
            fresh_right.iterations
        );
    }

    #[test]
    fn test_cutoff_early_exit() {
        let model = make_bb_test_model();
        let mut inc = IncrementalDualSimplex::new(&model, true);
        let root = inc.solve(10_000, None);
        assert_eq!(root.status, IncLpStatus::Optimal);

        // Tighten a variable so objective worsens (increases), and pass a cutoff below new optimum.
        let root_x = inc.col_values();
        let branch_col = (0..model.num_col).find(|&c| root_x[c] > 0.1).unwrap();
        let snap = inc.save_basis();

        inc.set_col_bounds(branch_col, 0.0, 0.0);
        let exact = inc.solve(10_000, None);
        assert_eq!(exact.status, IncLpStatus::Optimal);
        assert!(exact.objective > root.objective + 1e-3);

        // Re-solve from root basis with cutoff strictly below exact.objective.
        inc.load_basis(&snap).unwrap();
        inc.set_all_col_bounds(&model.col_lb, &model.col_ub);
        inc.set_col_bounds(branch_col, 0.0, 0.0);
        let cutoff_val = exact.objective - 0.1;
        let cut_res = inc.solve(10_000, Some(cutoff_val));
        assert_eq!(
            cut_res.status,
            IncLpStatus::Cutoff,
            "expected Cutoff when cutoff={} < opt={}",
            cutoff_val,
            exact.objective
        );
        assert!(cut_res.objective > cutoff_val);
    }

    #[test]
    fn test_add_row_cut_tightens_relaxation() {
        // Minimize -x0 - x1
        // s.t. 2 x0 + 2 x1 <= 3, 0 <= x0, x1 <= 1
        // LP opt: x0 + x1 = 1.5 -> obj = -1.5.
        // Adding Chvatal-Gomory cut: x0 + x1 <= 1 -> new LP opt: obj = -1.0!
        let model = make_model(
            vec![-1.0, -1.0],
            vec![0.0, 0.0],
            vec![1.0, 1.0],
            vec![-INF],
            vec![3.0],
            &[(0, 0, 2.0), (0, 1, 2.0)],
        );
        let mut inc = IncrementalDualSimplex::new(&model, true);
        let r0 = inc.solve(1000, None);
        assert_eq!(r0.status, IncLpStatus::Optimal);
        assert!((r0.objective - (-1.5)).abs() < 1e-9);

        let new_row = inc.add_row_cut(&[0, 1], &[1.0, 1.0], -INF, 1.0).unwrap();
        assert_eq!(new_row, 1);
        assert_eq!(inc.num_rows(), 2);

        let r1 = inc.solve(1000, None);
        assert_eq!(r1.status, IncLpStatus::Optimal);
        assert!(
            (r1.objective - (-1.0)).abs() < 1e-9,
            "expected obj -1.0 after cut, got {}",
            r1.objective
        );
        let x = inc.col_values();
        assert!(x[0] + x[1] <= 1.0 + 1e-9);
    }

    #[test]
    fn tableau_export_preserves_tiny_unbounded_columns_before_and_after_scaling() {
        let tiny = 2.0_f64.powi(-48);
        let model = make_model(
            vec![0.0; 3],
            vec![0.0; 3],
            vec![INF; 3],
            vec![0.0],
            vec![0.0],
            &[(0, 0, 1.0), (0, 1, -tiny), (0, 2, tiny)],
        );
        for scaling in [false, true] {
            let mut solver = IncrementalDualSimplex::new(&model, scaling);
            // With the slack basic, its tableau row is the original matrix row.
            let row = solver.get_tableau_row(0);
            assert!(row.contains(&(1, -tiny)) && row.contains(&(2, tiny)));

            let smaller = 2.0_f64.powi(-60);
            let added = solver
                .add_row_cut(&[0, 1], &[1.0, -smaller], 0.0, 0.0)
                .unwrap();
            assert!(solver.get_tableau_row(added).contains(&(1, -smaller)));
        }
    }

    #[test]
    fn test_get_tableau_row_identity() {
        // Test with non-trivial scaling (coefficients spanning 1e-3 to 1e3) so scaling math is verified!
        let model = make_model(
            vec![-100.0, -120.0, -70.0, -90.0],
            vec![0.0; 4],
            vec![1.0; 4],
            vec![-INF, -INF],
            vec![1500.0, 0.009],
            &[
                (0, 0, 400.0),
                (0, 1, 500.0),
                (0, 2, 300.0),
                (0, 3, 400.0),
                (1, 0, 0.002),
                (1, 1, 0.003),
                (1, 2, 0.004),
                (1, 3, 0.002),
            ],
        );

        let mut inc = IncrementalDualSimplex::new(&model, true);
        let res = inc.solve(10_000, None);
        assert_eq!(res.status, IncLpStatus::Optimal);

        let x = inc.col_values();
        // Compute unscaled slacks s_r = -(A x)_r.
        let mut s = vec![0.0; model.num_row];
        for c in 0..model.num_col {
            for k in model.a_start[c]..model.a_start[c + 1] {
                s[model.a_index[k]] -= model.a_value[k] * x[c];
            }
        }
        let all_var = |v: usize| -> f64 {
            if v < model.num_col {
                x[v]
            } else {
                s[v - model.num_col]
            }
        };

        // Also verify tableau identity holds for an arbitrary feasible/infeasible vector (x', s') satisfying A x' + s' = 0!
        let x_test = [0.3, 0.7, 0.2, 0.9];
        let mut s_test = vec![0.0; model.num_row];
        for c in 0..model.num_col {
            for k in model.a_start[c]..model.a_start[c + 1] {
                s_test[model.a_index[k]] -= model.a_value[k] * x_test[c];
            }
        }
        let all_var_test = |v: usize| -> f64 {
            if v < model.num_col {
                x_test[v]
            } else {
                s_test[v - model.num_col]
            }
        };

        let mut checked_any = false;
        for c in 0..model.num_col {
            if let Some(r) = inc.get_basic_row_of_col(c) {
                checked_any = true;
                let trow = inc.get_tableau_row(r);
                let mut lhs_opt = all_var(c);
                let mut lhs_test = all_var_test(c);
                for &(orig_var, alpha) in &trow {
                    lhs_opt += alpha * all_var(orig_var);
                    lhs_test += alpha * all_var_test(orig_var);
                    // Nonbasic variables in tableau row must be at lower or upper bound (since all vars are bounded here).
                    assert!(
                        inc.is_var_at_lower(orig_var) || inc.is_var_at_upper(orig_var),
                        "nonbasic var {} should be at a bound",
                        orig_var
                    );
                    let (vlb, vub) = inc.var_bounds(orig_var);
                    if inc.is_var_at_lower(orig_var) {
                        assert!((all_var(orig_var) - vlb).abs() < 1e-7);
                    } else if inc.is_var_at_upper(orig_var) {
                        assert!((all_var(orig_var) - vub).abs() < 1e-7);
                    }
                }
                assert!(
                    lhs_opt.abs() < 1e-9,
                    "tableau row for basic col {} failed at opt: residual={}",
                    c,
                    lhs_opt
                );
                assert!(
                    lhs_test.abs() < 1e-9,
                    "tableau row for basic col {} failed at arbitrary point: residual={}",
                    c,
                    lhs_test
                );
            }
        }
        assert!(checked_any, "expected at least one basic structural column");
    }

    #[test]
    fn test_certified_dual_bound_small_cost_huge_range() {
        // Counterexample: min -5e-8 x s.t. x <= 1e9, 0 <= x <= 1e9.
        // True optimum is x = 1e9, obj = -50.0. Dual bound must NEVER falsely certify 0.0!
        let model = make_model(
            vec![-5e-8],
            vec![0.0],
            vec![1e9],
            vec![-INF],
            vec![1e9],
            &[(0, 0, 1.0)],
        );
        let mut inc = IncrementalDualSimplex::new(&model, false);
        // Start from x fixed at [0, 0], solve, then widen to [0, 1e9] so x begins nonbasic at LB=0.
        inc.set_col_bounds(0, 0.0, 0.0);
        let r0 = inc.solve(1000, None);
        assert_eq!(r0.status, IncLpStatus::Optimal);
        assert!((r0.objective - 0.0).abs() < 1e-12);

        inc.set_col_bounds(0, 0.0, 1e9);
        // Passing cutoff = -10.0 must NOT falsely prune with Cutoff (true opt is -50.0)!
        let r1 = inc.solve(1000, Some(-10.0));
        assert_eq!(r1.status, IncLpStatus::Optimal);
        assert!(
            r1.objective <= -50.0 + 1e-6,
            "expected obj <= -50.0, got {}",
            r1.objective
        );
        assert!(
            r1.dual_bound <= -50.0 + 1e-6,
            "expected dual_bound <= -50.0, got {}",
            r1.dual_bound
        );
        assert!(
            inc.certified_dual_bound() <= -50.0 + 1e-6,
            "expected certified_dual_bound <= -50.0, got {}",
            inc.certified_dual_bound()
        );

        // Even if x is manually parked at LB=0 with reduced cost -5e-8, certified_dual_bound
        // must conservatively subtract (-d) * (ub - lb) = 50.0 -> -50.0 (never 0.0).
        let mut inc2 = IncrementalDualSimplex::new(&model, false);
        inc2.nonbasic_move[0] = 1;
        inc2.nonbasic_val[0] = 0.0;
        inc2.recompute_primal();
        inc2.recompute_dual();
        let db = inc2.compute_certified_dual_bound();
        assert!(
            db <= -50.0 + 1e-6,
            "conservative certified_dual_bound must be <= -50.0 when x=0, got {}",
            db
        );
    }

    #[test]
    fn solves_phase_one_with_original_cost_and_small_pivot() {
        let model = make_model(
            vec![-1.0],
            vec![0.0],
            vec![INF],
            vec![1.0],
            vec![1.0],
            &[(0, 0, 1e-9)],
        );
        let mut inc = IncrementalDualSimplex::new(&model, false);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        let result = inc.solve_with_deadline(1000, None, Some(deadline));

        assert_eq!(result.status, IncLpStatus::Optimal);
        assert!((result.objective + 1e9).abs() < 1e-6);
        assert!((1e-9 * inc.col_values()[0] - 1.0).abs() < 1e-12);
        assert!(result.dual_bound.is_finite() && result.dual_bound <= -1e9 + 1e-6);
        assert_eq!(result.dual_bound, inc.certified_dual_bound());
        assert_eq!(inc.work_cost, inc.orig_cost);
    }

    #[test]
    fn small_one_sided_dual_violation_cannot_trigger_cutoff() {
        let model = make_model(
            vec![-5e-8],
            vec![0.0],
            vec![INF],
            vec![-INF],
            vec![1e9],
            &[(0, 0, 1.0)],
        );
        let mut inc = IncrementalDualSimplex::new(&model, false);
        let result = inc.solve(100, Some(-10.0));

        assert_eq!(result.status, IncLpStatus::Optimal);
        assert!((result.objective + 50.0).abs() < 1e-9);
        assert!(result.dual_bound.is_finite() && result.dual_bound <= -50.0 + 1e-9);
    }

    #[test]
    fn rounded_objective_is_not_a_certificate_for_a_fixed_column() {
        let value = 1.0 + 3.0 * 2.0f64.powi(-28);
        let model = make_model(vec![value], vec![value], vec![value], vec![], vec![], &[]);
        let mut inc = IncrementalDualSimplex::new(&model, false);
        let result = inc.solve(100, None);
        assert_eq!(result.status, IncLpStatus::Optimal);
        // Add a negative offset so the product rounding error dominates the objective.
        let mut model = model;
        model.obj_offset = -result.objective;
        let true_objective = value.mul_add(value, model.obj_offset);
        assert!(true_objective < 0.0);
        let mut inc = IncrementalDualSimplex::new(&model, false);
        let result = inc.solve(100, None);
        assert_eq!(result.objective, 0.0);
        assert!(result.dual_bound <= true_objective);
    }

    #[test]
    fn geometric_scaling_keeps_the_original_one_sided_dual_bound() {
        let coefficient = 5.0 * 2.0f64.powi(30);
        let mut row_lower = vec![-INF; 1000];
        row_lower[0] = 2.0 * coefficient;
        let model = make_model(
            vec![1.0],
            vec![0.0],
            vec![INF],
            row_lower,
            vec![INF; 1000],
            &[(0, 0, coefficient)],
        );
        let mut inc = IncrementalDualSimplex::new(&model, true);
        assert!(inc.scaling.scaled);
        let result = inc.solve(100, None);
        assert_eq!(result.status, IncLpStatus::Optimal);
        assert!((result.objective - 2.0).abs() < 1e-9);
        assert!(result.dual_bound > 2.0 - 1e-8 && result.dual_bound <= 2.0);
    }

    #[test]
    fn a_rejected_pivot_does_not_prove_infeasibility() {
        let model = make_model(
            vec![1.0],
            vec![0.0],
            vec![INF],
            vec![1.0],
            vec![1.0],
            &[(0, 0, 1e-15)],
        );
        let mut inc = IncrementalDualSimplex::new(&model, false);
        assert_eq!(inc.solve(100, None).status, IncLpStatus::NumericalError);
    }

    #[test]
    fn degenerate_warm_starts_keep_original_certificates_after_bound_changes_and_a_cut() {
        const ROWS: usize = 56;
        let fixed_col = 2 * ROWS;
        let mut cost = vec![0.0; fixed_col + 1];
        cost[fixed_col] = 2.0;
        let mut low = vec![0.0; fixed_col + 1];
        let mut high = vec![2.0; fixed_col + 1];
        low[fixed_col] = 3.0;
        high[fixed_col] = 3.0;
        let entries: Vec<_> = (0..ROWS)
            .flat_map(|r| [(r, 2 * r, 1.0), (r, 2 * r + 1, 1.0)])
            .collect();
        let model = make_model(cost, low, high, vec![1.0; ROWS], vec![INF; ROWS], &entries);
        let mut inc = IncrementalDualSimplex::new(&model, false);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);

        let root = inc.solve_with_deadline(1000, None, Some(deadline));
        assert_eq!(root.status, IncLpStatus::Optimal);
        assert_eq!(root.objective, 6.0);
        let snapshot = inc.save_basis();
        let root_values = inc.col_values();
        let refactors = inc.refactor_count();
        let weights = inc.dual_rhs.work_weight.clone();

        let mut alternatives = Vec::new();
        for r in 0..ROWS {
            let selected = 2 * r + usize::from(root_values[2 * r + 1] > 0.5);
            alternatives.push(2 * r + usize::from(selected == 2 * r));
            inc.set_col_bounds(selected, 0.0, 0.0);
        }
        inc.load_basis(&snapshot).unwrap();
        assert_eq!(inc.refactor_count(), refactors);
        assert_eq!(inc.dual_rhs.work_weight, weights);

        let branched = inc.solve_with_deadline(1000, None, Some(deadline));
        assert_eq!(branched.status, IncLpStatus::Optimal);
        assert_eq!(branched.objective, 6.0);
        assert!(branched.dual_bound.is_finite() && branched.dual_bound <= 6.0);
        assert!(branched.iterations >= ROWS);
        // The zero-cost pivots activate perturbation and force clean refactorization.
        assert!(inc.refactor_count() > refactors && branched.iterations < inc.refactor_freq);
        assert!(!inc.is_perturbed);
        assert_eq!(inc.work_cost, inc.orig_cost);

        inc.add_row_cut(&[alternatives[0]], &[1.0], 1.5, INF)
            .unwrap();
        inc.load_basis(&snapshot).unwrap();
        let cut = inc.solve_with_deadline(1000, None, Some(deadline));
        assert_eq!(cut.status, IncLpStatus::Optimal);
        assert_eq!(cut.objective, 6.0);
        assert!(cut.dual_bound.is_finite() && cut.dual_bound <= 6.0);
        assert_eq!(inc.certified_dual_bound(), cut.dual_bound);
        let values = inc.col_values();
        assert!(values[alternatives[0]] >= 1.5 - 1e-9);
        for r in 0..ROWS {
            assert!(values[2 * r] + values[2 * r + 1] >= 1.0 - 1e-9);
        }
    }

    #[test]
    fn partial_dse_cross_terms_match_the_full_ftran() {
        let rows = 5000;
        let model = make_model(
            vec![0.0],
            vec![0.0],
            vec![2.0],
            vec![0.0; rows],
            vec![INF; rows],
            &[(0, 0, 2.0), (1, 0, 3.0)],
        );
        let mut inc = IncrementalDualSimplex::new(&model, false);
        inc.collect_pivot_row(0);
        inc.collect_pivot_column(0);
        inc.history_density_btran = 0.001;
        let density = inc.history_density_dse;
        inc.update_dse_weights(0, 1.0, 1);
        let partial = inc.dual_rhs.work_weight.clone();
        assert_eq!(inc.history_density_dse, density);

        inc.dual_rhs.work_weight.fill(1.0);
        inc.update_dse_weights(0, 1.0, 32);
        assert_eq!(inc.dual_rhs.work_weight, partial);
        assert_eq!(&partial[..2], &[0.25, 3.25]);
    }

    #[test]
    fn test_free_variables_ratio_test() {
        // min 0 s.t. x - y = 1, x free, y free.
        // Previously falsely returned Infeasible because free nonbasic vars had nonbasic_move = 0.
        let model = make_model(
            vec![0.0, 0.0],
            vec![-INF, -INF],
            vec![INF, INF],
            vec![1.0],
            vec![1.0],
            &[(0, 0, 1.0), (0, 1, -1.0)],
        );
        let mut inc = IncrementalDualSimplex::new(&model, true);
        let res = inc.solve(1000, None);
        assert_eq!(
            res.status,
            IncLpStatus::Optimal,
            "free variable LP x - y = 1 must solve to Optimal, got {:?}",
            res.status
        );
        let x = inc.col_values();
        assert!(
            ((x[0] - x[1]) - 1.0).abs() < 1e-8,
            "expected x - y = 1, got x={}, y={}",
            x[0],
            x[1]
        );

        // Also verify standalone simplex solver handles free variables.
        let standalone = solve_lp(&model, &DualSimplexOptions::default());
        assert_eq!(standalone.status, LpStatus::Optimal);
        assert!(((standalone.col_value[0] - standalone.col_value[1]) - 1.0).abs() < 1e-8);
    }

    #[test]
    fn test_load_basis_same_basis_fast_path() {
        let model = make_bb_test_model();
        let mut inc = IncrementalDualSimplex::new(&model, true);
        let root = inc.solve(10_000, None);
        assert_eq!(root.status, IncLpStatus::Optimal);
        assert!(inc.has_valid_duals());

        let snap = inc.save_basis();
        let refactors_before = inc.refactor_count();
        let root_rc = inc.reduced_costs();
        let root_db = inc.certified_dual_bound();

        // Reloading the exact same clean unperturbed basis hits the fast path with
        // 0 extra factorizations AND preserves valid cached duals & reduced costs.
        inc.load_basis(&snap).unwrap();
        assert_eq!(
            inc.refactor_count(),
            refactors_before,
            "same-basis load_basis must not trigger extra factorization"
        );
        assert!(inc.has_valid_duals());
        assert_eq!(inc.reduced_costs(), root_rc);
        assert!((inc.certified_dual_bound() - root_db).abs() < 1e-12);

        // Re-solving should immediately succeed in 0 iterations with bit-exact objective.
        let again = inc.solve(10_000, None);
        assert_eq!(again.status, IncLpStatus::Optimal);
        assert_eq!(again.iterations, 0);
        assert!(inc.has_valid_duals());
        assert!((again.objective - root.objective).abs() < 1e-12);
        assert!((again.dual_bound - root.dual_bound).abs() < 1e-12);
    }

    #[test]
    fn test_same_basis_fast_path_transitions_and_incremental_bounds() {
        let model = make_bb_test_model();
        let mut inc = IncrementalDualSimplex::new(&model, true);
        let root = inc.solve(10_000, None);
        assert_eq!(root.status, IncLpStatus::Optimal);
        let snap = inc.save_basis();
        let root_rc = inc.reduced_costs();
        let root_work_dual = inc.work_dual.clone();

        // 1. Nonbasic move flip in snapshot preserves exact duals (duals depend only on B and c),
        //    while invalidating primal when nonbasic_val changes.
        let mut flipped_snap = snap.clone();
        let flip_nb = (0..model.num_col)
            .find(|&i| flipped_snap.nonbasic_move[i] == 1 || flipped_snap.nonbasic_move[i] == -1)
            .expect("expected a bounded nonbasic variable");
        flipped_snap.nonbasic_move[flip_nb] = -flipped_snap.nonbasic_move[flip_nb];
        inc.load_basis(&flipped_snap).unwrap();
        assert!(inc.has_valid_duals());
        assert!(!inc.primal_valid);
        assert_eq!(inc.work_dual, root_work_dual);
        assert_eq!(inc.reduced_costs(), root_rc);
        let after_flip = inc.solve(10_000, None);
        assert_eq!(after_flip.status, IncLpStatus::Optimal);
        assert!((after_flip.objective - root.objective).abs() < 1e-12);
        assert!((after_flip.dual_bound - root.dual_bound).abs() < 1e-12);

        // 2. Transition from perturbed state on same_basis MUST invalidate duals and restore orig_cost.
        inc.perturb_nonbasic_costs(1e-5);
        assert!(inc.is_perturbed);
        assert!(!inc.has_valid_duals());
        inc.load_basis(&snap).unwrap();
        assert!(!inc.is_perturbed);
        assert!(!inc.has_valid_duals());
        assert_eq!(inc.work_cost, inc.orig_cost);
        let after_pert = inc.solve(10_000, None);
        assert_eq!(after_pert.status, IncLpStatus::Optimal);
        assert!((after_pert.objective - root.objective).abs() < 1e-12);
        assert!((after_pert.dual_bound - root.dual_bound).abs() < 1e-12);
        for (a, b) in inc.reduced_costs().iter().zip(&root_rc) {
            assert!((a - b).abs() < 1e-12, "rc mismatch after pert: {a} vs {b}");
        }

        // 3. Transition from Phase 1 on same_basis MUST invalidate duals and restore orig bounds/cost.
        inc.in_phase1 = true;
        inc.is_perturbed = true;
        inc.original_dual_cached = false;
        inc.work_cost[0] += 1.0;
        inc.load_basis(&snap).unwrap();
        assert!(!inc.in_phase1);
        assert!(!inc.is_perturbed);
        assert!(!inc.has_valid_duals());
        assert_eq!(inc.work_cost, inc.orig_cost);
        let after_p1 = inc.solve(10_000, None);
        assert_eq!(after_p1.status, IncLpStatus::Optimal);
        assert!((after_p1.objective - root.objective).abs() < 1e-12);
        assert!((after_p1.dual_bound - root.dual_bound).abs() < 1e-12);

        // 4. Incremental nonbasic bound change preserves duals AND updates basic_primal
        //    to match a fresh recompute_primal() and fresh solve to 1e-12.
        let nb_col = (0..model.num_col)
            .find(|&c| inc.inverse_nonbase[c] >= 0)
            .expect("expected a structural nonbasic column");
        let nb_pos = inc.inverse_nonbase[nb_col] as usize;
        let target_val = if inc.nonbasic_move[nb_pos] == 1 {
            1.0
        } else {
            0.0
        };
        inc.set_col_bounds(nb_col, target_val, target_val);
        assert!(inc.has_valid_duals());
        assert!(!inc.primal_valid);
        let inc_solved = inc.solve(10_000, None);
        let mut fresh_model = model.clone();
        fresh_model.col_lb[nb_col] = target_val;
        fresh_model.col_ub[nb_col] = target_val;
        let mut fresh = IncrementalDualSimplex::new(&fresh_model, true);
        let fresh_solved = fresh.solve(10_000, None);
        assert_eq!(inc_solved.status, fresh_solved.status);
        assert!((inc_solved.objective - fresh_solved.objective).abs() < 1e-12);
        assert!((inc_solved.dual_bound - fresh_solved.dual_bound).abs() < 1e-12);
    }

    #[test]
    fn test_mps_intorg_and_li_bounds_semantics() {
        let mps = "\
NAME          INTORG_LI
ROWS
 N  OBJ
 L  R1
COLUMNS
    MARKER    'MARKER'                 'INTORG'
    X0        OBJ                 1.0
    X0        R1                  1.0
    X1        OBJ                 1.0
    X1        R1                  1.0
    X2        OBJ                 1.0
    X2        R1                  1.0
    MARKER    'MARKER'                 'INTEND'
    X3        OBJ                 1.0
    X3        R1                  1.0
RHS
    RHS1      R1                 10.0
BOUNDS
 LO BND1      X1                  0.0
 FR BND1      X2
 LI BND1      X3                  0.0
ENDATA
";
        let model = LpModel::from_mps_reader(mps.as_bytes()).expect("MPS parse failed");
        assert_eq!(model.num_col, 4);
        // X0: INTORG with NO explicit BOUNDS entry -> binary [0, 1]
        assert!(model.col_is_int[0]);
        assert!((model.col_lb[0] - 0.0).abs() < 1e-12);
        assert!((model.col_ub[0] - 1.0).abs() < 1e-12);
        // X1: INTORG with explicit LO and no UP -> general integer [0, +INF]
        assert!(model.col_is_int[1]);
        assert!((model.col_lb[1] - 0.0).abs() < 1e-12);
        assert!(model.col_ub[1] >= INF * 0.5);
        // X2: INTORG with FR -> free integer (-INF, +INF)
        assert!(model.col_is_int[2]);
        assert!(model.col_lb[2] <= -INF * 0.5);
        assert!(model.col_ub[2] >= INF * 0.5);
        // X3: LI bound outside INTORG -> general integer [0, +INF]
        assert!(model.col_is_int[3]);
        assert!((model.col_lb[3] - 0.0).abs() < 1e-12);
        assert!(model.col_ub[3] >= INF * 0.5);
    }

    #[test]
    fn test_primal_cleanup_wide_bound_flip_preserves_primal_feasibility() {
        // 101-row chain with 2^-1 coupling across 50 rows produces a 2^-50 FTRAN entry
        // that gets dropped below FTRAN's 1e-13 threshold. Multiplying by a 1e10 bound
        // flip would drift row 50 by ~8.88e-6 (> 1e-7) unless recompute_primal() runs.
        let n_chain = 51usize;
        let num_row = 101usize;
        let num_col = 201usize;
        let mut col_cost = vec![0.0; num_col];
        let mut col_lb = vec![0.0; num_col];
        let mut col_ub = vec![1.0; num_col];
        let mut row_lb = vec![0.0; num_row];
        let mut row_ub = vec![0.0; num_row];
        let mut a_start = vec![0usize; num_col + 1];
        let mut a_index = Vec::new();
        let mut a_value = Vec::new();

        for j in 0..num_col {
            if j < n_chain {
                col_lb[j] = -1e10;
                col_ub[j] = 1e10;
                a_index.push(j);
                a_value.push(1.0);
                if j + 1 < n_chain {
                    a_index.push(j + 1);
                    a_value.push(-0.5);
                }
            } else if j == n_chain {
                col_lb[j] = 0.0;
                col_ub[j] = 1e10;
                col_cost[j] = -1e-6;
                a_index.push(0);
                a_value.push(1.0);
            } else {
                let r = (j - n_chain - 1) % num_row;
                col_lb[j] = 0.0;
                col_ub[j] = 1.0;
                col_cost[j] = 1.0;
                a_index.push(r);
                a_value.push(1.0);
            }
            a_start[j + 1] = a_index.len();
        }
        for i in 0..n_chain {
            row_lb[i] = 0.0;
            row_ub[i] = 0.0;
        }
        for i in n_chain..num_row {
            row_lb[i] = -INF;
            row_ub[i] = 10.0;
        }
        let model = LpModel {
            name: "wide_bound_flip".to_string(),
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
        };
        let mut solver = IncrementalDualSimplex::new(&model, false);
        let res = solver.solve(50_000, None);
        assert_eq!(res.status, IncLpStatus::Optimal);
        assert!(res.dual_bound.is_finite());
        assert!((res.objective - (-1e4)).abs() < 1e-4);
        let x = solver.col_values();
        assert_eq!(x.len(), num_col);
        for j in 0..num_col {
            assert!(
                x[j] >= model.col_lb[j] - 1e-7 && x[j] <= model.col_ub[j] + 1e-7,
                "col {j} bound violation: {} not in [{}, {}]",
                x[j],
                model.col_lb[j],
                model.col_ub[j]
            );
        }
        let mut row_act = vec![0.0; num_row];
        for j in 0..num_col {
            let xj = x[j];
            for k in model.a_start[j]..model.a_start[j + 1] {
                row_act[model.a_index[k]] += model.a_value[k] * xj;
            }
        }
        for i in 0..num_row {
            assert!(
                row_act[i] >= model.row_lb[i] - 1e-7 && row_act[i] <= model.row_ub[i] + 1e-7,
                "row {i} violation: {} not in [{}, {}]",
                row_act[i],
                model.row_lb[i],
                model.row_ub[i]
            );
        }
    }

    #[test]
    fn large_boxed_escalates_perturbation_after_sustained_degeneracy() {
        // Construct a large_boxed LP (num_row == LARGE_SPARSE_ROWS, all columns bounded)
        // with >256 zero-cost degenerate pivots so perturbation_level must escalate
        // well before `2 * num_row` iterations.
        const ROWS: usize = LARGE_SPARSE_ROWS;
        const ACTIVE: usize = 320;
        let fixed_col = 2 * ACTIVE;
        let mut cost = vec![0.0; fixed_col + 1];
        cost[fixed_col] = 2.0;
        let mut low = vec![0.0; fixed_col + 1];
        let mut high = vec![2.0; fixed_col + 1];
        low[fixed_col] = 3.0;
        high[fixed_col] = 3.0;
        let mut entries = Vec::with_capacity(2 * ACTIVE + 1);
        let mut row_lb = vec![-INF; ROWS];
        let row_ub = vec![INF; ROWS];
        for r in 0..ACTIVE {
            entries.push((r, 2 * r, 1.0));
            entries.push((r, 2 * r + 1, 1.0));
            row_lb[r] = 1.0;
        }
        entries.push((ACTIVE, fixed_col, 1.0));
        row_lb[ACTIVE] = 0.0;

        let model = make_model(cost, low, high, row_lb, row_ub, &entries);
        let mut inc = IncrementalDualSimplex::new(&model, false);
        let root = inc.solve(5_000, None);
        assert_eq!(root.status, IncLpStatus::Optimal);
        assert!((root.objective - 6.0).abs() < 1e-9);

        let root_vals = inc.col_values();
        for r in 0..ACTIVE {
            let selected = 2 * r + usize::from(root_vals[2 * r + 1] > 0.5);
            inc.set_col_bounds(selected, 0.0, 0.0);
        }
        inc.add_row_cut(&[0, 1], &[1.0, 1.0], 1.5, INF).unwrap();
        let res = inc.solve(2_000, None);
        assert_eq!(res.status, IncLpStatus::Optimal);
        assert!((res.objective - 6.0).abs() < 1e-9);
        assert!(res.dual_bound.is_finite() && res.dual_bound <= 6.0 + 1e-9);
    }

    /// Deterministic degenerate transportation LP (the shape where the cold
    /// incremental path used to diverge from the command line's dual route).
    /// The cold incremental solve must land on the same optimum, must keep its
    /// reinversion chains long on average (the Forrest-Tomlin storage cap may
    /// not force refactoring every few pivots), and must not need many more
    /// pivots than the command line route on the same model.
    fn degenerate_transport_model(sources: usize) -> LpModel {
        let sinks = sources;
        let rows = sources + sinks;
        let mut cost = Vec::with_capacity(sources * sinks);
        let mut low = Vec::with_capacity(sources * sinks);
        let mut high = Vec::with_capacity(sources * sinks);
        let mut entries = Vec::with_capacity(2 * sources * sinks);
        for i in 0..sources {
            for j in 0..sinks {
                let col = i * sinks + j;
                cost.push((((i * 7 + j * 13) % 21) as f64) * 0.25);
                low.push(0.0);
                high.push(1.0);
                entries.push((i, col, 1.0));
                entries.push((sources + j, col, 1.0));
            }
        }
        let mut row_lb = vec![-INF; rows];
        let mut row_ub = vec![INF; rows];
        for i in 0..sources {
            row_ub[i] = 1.0; // supply <= 1
        }
        for j in 0..sinks {
            row_lb[sources + j] = 1.0; // demand >= 1
        }
        make_model(cost, low, high, row_lb, row_ub, &entries)
    }

    #[test]
    fn cold_incremental_matches_command_line_dual_route() {
        let model = degenerate_transport_model(40);
        let opts = DualSimplexOptions::default();
        let cli = solve_lp(&model, &opts);
        assert_eq!(cli.status, LpStatus::Optimal);

        let mut inc = IncrementalDualSimplex::new(&model, true);
        let cold = inc.solve(100_000, None);
        assert_eq!(cold.status, IncLpStatus::Optimal);
        let scale = cli.objective.abs().max(1.0);
        assert!(
            (cold.objective - cli.objective).abs() <= 1e-7 * scale,
            "cold incremental objective {} vs command line {}",
            cold.objective,
            cli.objective
        );
        // Reinversion cadence parity: the work-balance policy keeps Forrest-
        // Tomlin chains long instead of refactorizing every few pivots.
        assert!(
            inc.refactor_count() * 25 <= cold.iterations + 25,
            "refactors {} for {} iterations",
            inc.refactor_count(),
            cold.iterations
        );
        // Pivot-count parity with the command line route on this model.
        assert!(
            cold.iterations * 3 <= cli.iterations.max(1) * 4,
            "cold incremental {} iterations vs command line {}",
            cold.iterations,
            cli.iterations
        );
    }

    #[test]
    fn warm_bound_and_cut_sequence_stays_cheap_after_cold_solve() {
        let model = degenerate_transport_model(40);
        let mut inc = IncrementalDualSimplex::new(&model, true);
        let cold = inc.solve(100_000, None);
        assert_eq!(cold.status, IncLpStatus::Optimal);

        // A series of sibling-style bound changes and appended rows: each
        // re-solve must reuse the loaded basis instead of re-exploring.
        let mut total_warm = 0usize;
        for round in 1..=4usize {
            for col in (0..model.num_col).step_by(round * 37 + 1) {
                let (lb, ub) = inc.var_bounds(col);
                if lb < ub {
                    inc.set_col_bounds(col, lb, ub - 0.25);
                }
            }
            let res = inc.solve(100_000, None);
            assert_eq!(res.status, IncLpStatus::Optimal, "round {round}");
            assert!(res.objective >= cold.objective - 1e-9 * cold.objective.abs().max(1.0));
            total_warm += res.iterations;

            let row = model.num_row + round - 1;
            let cols: Vec<usize> = (0..model.num_col).filter(|&c| c % (round * 11 + 3) == 0).collect();
            let vals: Vec<f64> = cols.iter().map(|&c| 1.0 + (c % 5) as f64 * 0.125).collect();
            inc.add_row_cut(&cols, &vals, -INF, 1.0e4 + row as f64).unwrap();
            let res = inc.solve(100_000, None);
            assert_eq!(res.status, IncLpStatus::Optimal, "cut round {round}");
            total_warm += res.iterations;
        }
        assert!(
            total_warm * 4 <= cold.iterations,
            "warm sequence took {total_warm} iterations after a cold solve of {}",
            cold.iterations
        );
    }
}
