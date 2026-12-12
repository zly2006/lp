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

use super::{LoopOutcome, ParallelAxis, Presolver, expired};
use zlp_pass::PassManager;
pub use zlp_pass::{
    PassConfig as PresolveConfig, PassMetrics, PassOutcome as PassStatus, PassPolicy, PassRecord,
    PassTier, PresolveContext, PresolvePass, RoundStopPolicy,
};

/// Environment variable prefix for LP presolve configuration:
/// `ZLP_PRESOLVE_DISABLE`, `ZLP_PRESOLVE_ONLY`, `ZLP_PRESOLVE_TRACE`.
pub const ENV_PREFIX: &str = "ZLP_PRESOLVE";

/// Identifiers for all built-in LP presolve passes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum PresolvePassId {
    DualFixing,
    LocalQueue,
    ParallelRows,
    ParallelCols,
    Aggregator,
    DependentEquations,
}

impl PresolvePassId {
    pub const ALL: [Self; 6] = [
        Self::DualFixing,
        Self::LocalQueue,
        Self::ParallelRows,
        Self::ParallelCols,
        Self::Aggregator,
        Self::DependentEquations,
    ];

    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Self::DualFixing => "dual_fixing",
            Self::LocalQueue => "local_queue",
            Self::ParallelRows => "parallel_rows",
            Self::ParallelCols => "parallel_cols",
            Self::Aggregator => "aggregator",
            Self::DependentEquations => "dependent_eq",
        }
    }

    #[inline]
    pub const fn tier(self) -> PassTier {
        match self {
            Self::DualFixing | Self::LocalQueue => PassTier::Fast,
            Self::ParallelRows | Self::ParallelCols | Self::Aggregator => PassTier::Medium,
            Self::DependentEquations => PassTier::Heavy,
        }
    }

    #[inline]
    pub const fn default_policy(self) -> PassPolicy {
        match self {
            Self::DualFixing | Self::LocalQueue => PassPolicy::fast(),
            Self::ParallelRows | Self::ParallelCols | Self::Aggregator => {
                PassPolicy::medium().with_cooldown(1)
            }
            Self::DependentEquations => PassPolicy::heavy().with_skip_if_unchanged(true),
        }
    }
}

#[inline]
fn to_pass_status(out: LoopOutcome, changed: bool) -> PassStatus {
    match out {
        LoopOutcome::Continue => {
            if changed {
                PassStatus::Changed
            } else {
                PassStatus::Unchanged
            }
        }
        LoopOutcome::Infeasible => PassStatus::Infeasible,
        LoopOutcome::Unbounded => PassStatus::Unbounded,
        LoopOutcome::TimeLimit => PassStatus::TimeLimit,
    }
}

#[inline]
pub(super) fn to_loop_outcome(status: PassStatus) -> LoopOutcome {
    match status {
        PassStatus::Changed | PassStatus::Unchanged => LoopOutcome::Continue,
        PassStatus::Infeasible => LoopOutcome::Infeasible,
        PassStatus::Unbounded => LoopOutcome::Unbounded,
        PassStatus::TimeLimit => LoopOutcome::TimeLimit,
    }
}

struct LpPass {
    id: PresolvePassId,
    policy: PassPolicy,
}

impl LpPass {
    const fn new(id: PresolvePassId) -> Self {
        Self {
            id,
            policy: id.default_policy(),
        }
    }
}

impl PresolvePass<Presolver> for LpPass {
    fn name(&self) -> &'static str {
        self.id.name()
    }

    fn tier(&self) -> PassTier {
        self.id.tier()
    }

    fn policy(&self) -> PassPolicy {
        self.policy
    }

    fn run(&self, ctx: &mut Presolver) -> PassStatus {
        let (out, changed) = match self.id {
            PresolvePassId::DualFixing => ctx.run_dual_fixing(),
            PresolvePassId::LocalQueue => ctx.drain_queues(),
            PresolvePassId::ParallelRows => ctx.run_parallel(ParallelAxis::Row),
            PresolvePassId::ParallelCols => ctx.run_parallel(ParallelAxis::Column),
            PresolvePassId::Aggregator => ctx.run_aggregator(),
            PresolvePassId::DependentEquations => ctx.run_dependent_equations(),
        };
        to_pass_status(out, changed)
    }
}

impl PresolveContext for Presolver {
    fn metrics(&self) -> PassMetrics {
        PassMetrics {
            active_rows: self.active_rows,
            active_cols: self.active_cols,
            active_nnz: self.entries.len() - self.free_entries.len(),
        }
    }

    fn is_deadline_exceeded(&self) -> bool {
        expired(self.deadline)
    }

    fn on_round_start(&mut self, round: usize, before: PassMetrics) {
        if round > 0 {
            // Revisit optional local proofs on the smaller matrix. Each
            // round still has a linear coefficient-visit budget.
            self.substitution_scan_budget = if before.active_nnz > 1_000_000 {
                before.active_nnz.saturating_mul(4).min(8_000_000)
            } else {
                before.active_nnz.saturating_mul(4)
            };
        }
    }

    fn on_pass_changed(&mut self, pass_name: &'static str, _tier: PassTier) -> PassStatus {
        if self.local_queue_enabled
            && (pass_name == PresolvePassId::ParallelRows.name()
                || pass_name == PresolvePassId::ParallelCols.name())
        {
            let (out, changed) = self.drain_queues();
            return to_pass_status(out, changed);
        }
        PassStatus::Unchanged
    }

    fn on_round_end(&mut self, _round: usize, _round_changed: bool) -> PassStatus {
        if self.local_queue_enabled {
            // Count the local reductions exposed by aggregation / structural passes
            // before deciding whether the next global scan will pay for itself.
            let (out, changed) = self.drain_queues();
            return to_pass_status(out, changed);
        }
        PassStatus::Unchanged
    }

    fn on_finish(&mut self) -> PassStatus {
        if self.local_queue_enabled {
            let (out, changed) = self.drain_queues();
            return to_pass_status(out, changed);
        }
        PassStatus::Unchanged
    }
}

/// LP presolve pass manager wrapping [`zlp_pass::PassManager`].
pub struct PresolvePassManager {
    inner: PassManager<'static, Presolver>,
}

impl PresolvePassManager {
    pub fn new(config: PresolveConfig) -> Self {
        let mut inner = PassManager::new(config)
            .with_round_stop(RoundStopPolicy::lp_default())
            .with_stop_on_empty_nnz(true)
            .with_deadline_returns_time_limit(true);
        for id in PresolvePassId::ALL {
            inner.add_pass(LpPass::new(id));
        }
        Self { inner }
    }

    pub(super) fn reduce(&mut self, ctx: &mut Presolver) -> LoopOutcome {
        if !ctx.initial_bound_check() {
            return LoopOutcome::Infeasible;
        }
        ctx.local_queue_enabled = self
            .inner
            .config()
            .is_enabled(PresolvePassId::LocalQueue.name());
        let status = self.inner.run(ctx);
        ctx.stats.pass_stats = self.inner.records();
        self.inner.emit_trace_if_enabled("ZLP_PRESOLVE");
        to_loop_outcome(status)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dual_row::INF;
    use crate::mps::LpModel;
    use crate::presolve::presolve_with_config;

    fn make_lp(
        num_row: usize,
        num_col: usize,
        col_cost: Vec<f64>,
        col_lb: Vec<f64>,
        col_ub: Vec<f64>,
        row_lb: Vec<f64>,
        row_ub: Vec<f64>,
        cols: &[&[(usize, f64)]],
    ) -> LpModel {
        let mut a_start = vec![0usize];
        let mut a_index = Vec::new();
        let mut a_value = Vec::new();
        for col in cols {
            for &(r, v) in *col {
                a_index.push(r);
                a_value.push(v);
            }
            a_start.push(a_index.len());
        }
        LpModel {
            name: "pass_manager_test".to_string(),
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

    fn find_record(records: &[PassRecord], id: PresolvePassId) -> &PassRecord {
        records
            .iter()
            .find(|r| r.name == id.name())
            .expect("pass record present")
    }

    #[test]
    fn disabling_parallel_rows_leaves_duplicate_row_intact() {
        // min -x0 - 2*x1 s.t. x0 + x1 <= 4, 2*x0 + 2*x1 <= 10, x0, x1 >= 0
        let lp = make_lp(
            2,
            2,
            vec![-1.0, -2.0],
            vec![0.0, 0.0],
            vec![INF, INF],
            vec![-INF, -INF],
            vec![4.0, 10.0],
            &[&[(0, 1.0), (1, 2.0)], &[(0, 1.0), (1, 2.0)]],
        );

        let disabled = PresolveConfig::new().disable("parallel_rows");
        let res_off = presolve_with_config(&lp, &disabled, None).unwrap();
        assert_eq!(res_off.stats.parallel_rows, 0);
        assert_eq!(res_off.stats.red_rows, 2);
        let rec_off = find_record(&res_off.stats.pass_stats, PresolvePassId::ParallelRows);
        assert_eq!(rec_off.runs, 0);
        assert!(rec_off.skips >= 1);

        let res_on = presolve_with_config(&lp, &PresolveConfig::new(), None).unwrap();
        assert_eq!(res_on.stats.parallel_rows, 1);
        assert_eq!(res_on.stats.red_rows, 1);
        let rec_on = find_record(&res_on.stats.pass_stats, PresolvePassId::ParallelRows);
        assert!(rec_on.runs >= 1);
        assert_eq!(rec_on.rows_removed, 1);
        assert_eq!(rec_on.nnz_removed, 2);
    }

    #[test]
    fn disabling_dependent_eq_leaves_linearly_dependent_equation_intact() {
        // run_dependent_equations triggers when eq_count >= 16.
        // Build 16 independent 3-variable equalities on 18 variables plus row 16 = row 0 + row 1.
        let n_indep = 16usize;
        let num_row = n_indep + 1;
        let num_col = n_indep + 2;
        let mut col_entries: Vec<Vec<(usize, f64)>> = vec![Vec::new(); num_col];
        let mut row_rhs = Vec::with_capacity(num_row);
        for r in 0..n_indep {
            col_entries[r].push((r, 1.0));
            col_entries[r + 1].push((r, 1.0));
            col_entries[r + 2].push((r, 1.0));
            row_rhs.push(3.0);
        }
        // Row 16 = Row 0 + Row 1 = x0 + 2*x1 + 2*x2 + x3 = 6.
        col_entries[0].push((n_indep, 1.0));
        col_entries[1].push((n_indep, 2.0));
        col_entries[2].push((n_indep, 2.0));
        col_entries[3].push((n_indep, 1.0));
        row_rhs.push(6.0);

        let col_slices: Vec<&[(usize, f64)]> = col_entries.iter().map(Vec::as_slice).collect();
        let lp = make_lp(
            num_row,
            num_col,
            (1..=num_col).map(|i| i as f64).collect(),
            vec![0.0; num_col],
            vec![10.0; num_col],
            row_rhs.clone(),
            row_rhs,
            &col_slices,
        );

        let cfg_off = PresolveConfig::new()
            .disable("aggregator")
            .disable("dependent_eq");
        let res_off = presolve_with_config(&lp, &cfg_off, None).unwrap();
        assert_eq!(res_off.stats.red_rows, num_row);
        let rec_off = find_record(
            &res_off.stats.pass_stats,
            PresolvePassId::DependentEquations,
        );
        assert_eq!(rec_off.runs, 0);
        assert!(rec_off.skips >= 1);

        let cfg_on = PresolveConfig::new().disable("aggregator");
        let res_on = presolve_with_config(&lp, &cfg_on, None).unwrap();
        assert_eq!(res_on.stats.red_rows, n_indep);
        let rec_on = find_record(&res_on.stats.pass_stats, PresolvePassId::DependentEquations);
        assert!(rec_on.runs >= 1);
        assert_eq!(rec_on.rows_removed, 1);
        assert!(rec_on.nnz_removed > 0);
    }

    #[test]
    fn unproductive_medium_and_heavy_passes_deterministically_skip_next_round() {
        // An LP where round 0 makes progress via aggregator (substituting x4 from x4 + x0 = 5),
        // triggering round 1, while parallel_rows and dependent_eq find 0 reductions in round 0.
        // r0: x0 + x1 <= 6
        // r1: x0 + 2*x1 + x2 <= 10
        // r2: x1 + x2 + x3 <= 9
        // r3: x0 + x4 = 5 (doubleton/free substitution target for aggregator)
        let lp = make_lp(
            4,
            5,
            vec![-1.0, -2.0, -1.5, -1.0, 0.0],
            vec![0.0, 0.0, 0.0, 0.0, -INF],
            vec![INF, INF, INF, 4.0, INF],
            vec![-INF, -INF, -INF, 5.0],
            vec![6.0, 10.0, 9.0, 5.0],
            &[
                &[(0, 1.0), (1, 1.0), (3, 1.0)],
                &[(0, 1.0), (1, 2.0), (2, 1.0)],
                &[(1, 1.0), (2, 1.0)],
                &[(2, 1.0)],
                &[(3, 1.0)],
            ],
        );

        let res = presolve_with_config(&lp, &PresolveConfig::new(), None).unwrap();
        let dep = find_record(&res.stats.pass_stats, PresolvePassId::DependentEquations);
        let par = find_record(&res.stats.pass_stats, PresolvePassId::ParallelRows);
        let agg = find_record(&res.stats.pass_stats, PresolvePassId::Aggregator);

        // Aggregator made progress in round 0, causing a second round.
        assert!(agg.runs >= 1);
        // DependentEquations made 0 progress in round 0 -> heavy disable-on-no-progress skipped round 1.
        assert_eq!(dep.runs, 1);
        assert!(dep.skips >= 1);
        // ParallelRows made 0 progress in round 0 -> medium cooldown skipped round 1.
        assert_eq!(par.runs, 1);
        assert!(par.skips >= 1);
    }

    #[test]
    fn env_config_parsing_supports_only_disable_and_trace() {
        let cfg = PresolveConfig::from_parts(
            Some("dual_fixing, local_queue, dependent_eq"),
            Some("dependent_eq, parallel_cols"),
            true,
        );
        assert!(cfg.trace);
        assert!(cfg.is_enabled(PresolvePassId::DualFixing.name()));
        assert!(cfg.is_enabled(PresolvePassId::LocalQueue.name()));
        assert!(!cfg.is_enabled(PresolvePassId::DependentEquations.name()));
        assert!(!cfg.is_enabled(PresolvePassId::ParallelCols.name()));
        assert!(!cfg.is_enabled(PresolvePassId::ParallelRows.name()));
        assert!(!cfg.is_enabled(PresolvePassId::Aggregator.name()));
    }
}
