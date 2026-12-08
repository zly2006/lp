//! Shared LLVM-style presolve pass manager with deterministic pass gating,
//! cooldowns, per-pass statistics, and environment-variable toggling.
//!
//! Design invariant: individual passes are NEVER skipped or aborted based on
//! non-deterministic wall-clock timeouts. Only deterministic rules (`max_runs`,
//! `cooldown_on_no_progress`, `disable_on_no_progress`, integer reduction
//! thresholds) and an optional caller-supplied outer deadline are permitted.

use std::fmt::Write as _;
use std::time::Instant;

/// Cost tier of a presolve pass.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PassTier {
    #[default]
    Fast,
    Medium,
    Heavy,
}

impl PassTier {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Fast => "fast",
            Self::Medium => "medium",
            Self::Heavy => "heavy",
        }
    }
}

/// Outcome of running a single presolve pass or a full pass pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PassOutcome {
    Changed,
    Unchanged,
    Infeasible,
    Unbounded,
    TimeLimit,
}

impl PassOutcome {
    #[inline]
    pub const fn is_terminal(self) -> bool {
        matches!(self, Self::Infeasible | Self::Unbounded | Self::TimeLimit)
    }
}

/// Snapshot of active problem dimensions used for deterministic accounting.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PassMetrics {
    pub active_rows: usize,
    pub active_cols: usize,
    pub active_nnz: usize,
}

/// Accumulated statistics for a single registered pass.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PassRecord {
    pub name: &'static str,
    pub tier: PassTier,
    pub runs: usize,
    pub skips: usize,
    pub rows_removed: usize,
    pub cols_removed: usize,
    pub nnz_removed: usize,
    pub elapsed_secs: f64,
}

/// Deterministic gating and cooldown policy for a pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PassPolicy {
    /// Maximum total invocations of this pass across all rounds (`None` = unlimited).
    pub max_runs: Option<usize>,
    /// Number of subsequent rounds to skip this pass after an `Unchanged` run.
    pub cooldown_on_no_progress: usize,
    /// Permanently disable this pass for the rest of the solve after an `Unchanged` run.
    pub disable_on_no_progress: bool,
    /// Whether progress made by another pass resets this pass's active cooldown.
    pub reset_cooldown_on_change: bool,
    /// Skip this pass if no other pass has mutated the model since its last run.
    pub skip_if_unchanged_since_last_run: bool,
    /// Optional deterministic minimum reduction threshold in permille (parts per 1000).
    /// If set and a run's row/col/nnz reduction is strictly below this threshold, the
    /// pass is permanently disabled for the remainder of the solve.
    pub min_reduction_permille: Option<u32>,
}

impl PassPolicy {
    pub const fn fast() -> Self {
        Self {
            max_runs: None,
            cooldown_on_no_progress: 0,
            disable_on_no_progress: false,
            reset_cooldown_on_change: false,
            skip_if_unchanged_since_last_run: false,
            min_reduction_permille: None,
        }
    }

    pub const fn medium() -> Self {
        Self {
            max_runs: None,
            cooldown_on_no_progress: 1,
            disable_on_no_progress: false,
            reset_cooldown_on_change: false,
            skip_if_unchanged_since_last_run: false,
            min_reduction_permille: None,
        }
    }

    pub const fn heavy() -> Self {
        Self {
            max_runs: Some(2),
            cooldown_on_no_progress: 0,
            disable_on_no_progress: true,
            reset_cooldown_on_change: false,
            skip_if_unchanged_since_last_run: false,
            min_reduction_permille: None,
        }
    }

    pub const fn with_max_runs(mut self, max_runs: usize) -> Self {
        self.max_runs = Some(max_runs);
        self
    }

    pub const fn with_unlimited_runs(mut self) -> Self {
        self.max_runs = None;
        self
    }

    pub const fn with_cooldown(mut self, rounds: usize) -> Self {
        self.cooldown_on_no_progress = rounds;
        self
    }

    pub const fn with_disable_on_no_progress(mut self, disable: bool) -> Self {
        self.disable_on_no_progress = disable;
        self
    }

    pub const fn with_reset_cooldown_on_change(mut self, reset: bool) -> Self {
        self.reset_cooldown_on_change = reset;
        self
    }

    pub const fn with_skip_if_unchanged(mut self, skip: bool) -> Self {
        self.skip_if_unchanged_since_last_run = skip;
        self
    }

    pub const fn with_min_reduction_permille(mut self, permille: u32) -> Self {
        self.min_reduction_permille = Some(permille);
        self
    }
}

/// Optional deterministic diminishing-returns stop rule between outer rounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RoundStopPolicy {
    pub warmup_small: usize,
    pub warmup_large: usize,
    pub large_nnz_threshold: usize,
    pub min_nnz_drop_divisor: usize,
}

impl RoundStopPolicy {
    pub const fn lp_default() -> Self {
        Self {
            warmup_small: 4,
            warmup_large: 1,
            large_nnz_threshold: 100_000,
            min_nnz_drop_divisor: 100,
        }
    }
}

fn normalize_pass_name(raw: &str) -> String {
    raw.trim().to_ascii_lowercase().replace('-', "_")
}

fn parse_pass_list(raw: &str) -> Vec<String> {
    raw.split([',', ';', ' '])
        .map(normalize_pass_name)
        .filter(|s| !s.is_empty())
        .collect()
}

fn parse_bool_env(raw: &str) -> bool {
    matches!(
        raw.trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "yes" | "on"
    )
}

/// Configuration controlling which passes are enabled and whether tracing is emitted.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PassConfig {
    pub only_passes: Option<Vec<String>>,
    pub disabled_passes: Vec<String>,
    pub trace: bool,
}

impl PassConfig {
    pub fn new() -> Self {
        Self::default()
    }

    /// Construct a config from optional raw list strings (pure, suitable for tests).
    pub fn from_parts(only: Option<&str>, disable: Option<&str>, trace: bool) -> Self {
        let only_passes = only.and_then(|s| {
            let list = parse_pass_list(s);
            (!list.is_empty()).then_some(list)
        });
        let disabled_passes = disable.map(parse_pass_list).unwrap_or_default();
        Self {
            only_passes,
            disabled_passes,
            trace,
        }
    }

    /// Read `{prefix}_ONLY`, `{prefix}_DISABLE`, and `{prefix}_TRACE` from the environment.
    pub fn from_env(prefix: &str) -> Self {
        let only = std::env::var(format!("{prefix}_ONLY")).ok();
        let disable = std::env::var(format!("{prefix}_DISABLE")).ok();
        let trace = std::env::var(format!("{prefix}_TRACE"))
            .ok()
            .is_some_and(|v| parse_bool_env(&v));
        Self::from_parts(only.as_deref(), disable.as_deref(), trace)
    }

    /// Disable a pass by name (case-insensitive, `-` and `_` are equivalent).
    pub fn disable(mut self, pass_name: impl AsRef<str>) -> Self {
        let norm = normalize_pass_name(pass_name.as_ref());
        if !norm.is_empty() && !self.disabled_passes.iter().any(|p| p == &norm) {
            self.disabled_passes.push(norm);
        }
        self
    }

    /// Restrict execution to only the specified pass names.
    pub fn only<I, S>(mut self, pass_names: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let list: Vec<String> = pass_names
            .into_iter()
            .map(|s| normalize_pass_name(s.as_ref()))
            .filter(|s| !s.is_empty())
            .collect();
        self.only_passes = Some(list);
        self
    }

    pub fn with_trace(mut self, trace: bool) -> Self {
        self.trace = trace;
        self
    }

    pub fn is_enabled(&self, pass_name: &str) -> bool {
        let norm = normalize_pass_name(pass_name);
        if self.disabled_passes.iter().any(|p| p == &norm) {
            return false;
        }
        match &self.only_passes {
            Some(only) => only.iter().any(|p| p == &norm),
            None => true,
        }
    }
}

/// A single presolve transformation pass operating on context `Ctx`.
pub trait PresolvePass<Ctx> {
    fn name(&self) -> &'static str;
    fn tier(&self) -> PassTier;
    fn policy(&self) -> PassPolicy;
    fn run(&self, ctx: &mut Ctx) -> PassOutcome;
}

/// Function-backed pass descriptor for concise pass registration.
pub struct FnPass<Ctx, F> {
    name: &'static str,
    tier: PassTier,
    policy: PassPolicy,
    runner: F,
    _marker: std::marker::PhantomData<fn(&mut Ctx) -> PassOutcome>,
}

impl<Ctx, F> FnPass<Ctx, F>
where
    F: Fn(&mut Ctx) -> PassOutcome,
{
    pub const fn new(name: &'static str, tier: PassTier, policy: PassPolicy, runner: F) -> Self {
        Self {
            name,
            tier,
            policy,
            runner,
            _marker: std::marker::PhantomData,
        }
    }
}

impl<Ctx, F> PresolvePass<Ctx> for FnPass<Ctx, F>
where
    F: Fn(&mut Ctx) -> PassOutcome,
{
    fn name(&self) -> &'static str {
        self.name
    }

    fn tier(&self) -> PassTier {
        self.tier
    }

    fn policy(&self) -> PassPolicy {
        self.policy
    }

    fn run(&self, ctx: &mut Ctx) -> PassOutcome {
        (self.runner)(ctx)
    }
}

/// Context hooks exposed by a presolver to [`PassManager`].
pub trait PresolveContext {
    fn metrics(&self) -> PassMetrics;

    /// Outer caller deadline check (never an internal per-pass wall-clock heuristic).
    fn is_deadline_exceeded(&self) -> bool {
        false
    }

    /// Called once at the start of each outer round.
    fn on_round_start(&mut self, _round: usize, _before: PassMetrics) {}

    /// Called immediately after a pass returns [`PassOutcome::Changed`].
    fn on_pass_changed(&mut self, _pass_name: &'static str, _tier: PassTier) -> PassOutcome {
        PassOutcome::Unchanged
    }

    /// Called at the end of a round when at least one pass made progress.
    fn on_round_end(&mut self, _round: usize, _round_changed: bool) -> PassOutcome {
        PassOutcome::Unchanged
    }

    /// Called once after the outer loop terminates cleanly.
    fn on_finish(&mut self) -> PassOutcome {
        PassOutcome::Unchanged
    }
}

struct PassSlot<'a, Ctx> {
    pass: Box<dyn PresolvePass<Ctx> + 'a>,
    record: PassRecord,
    cooldown_remaining: usize,
    permanently_disabled: bool,
    last_run_epoch: Option<u64>,
}

/// Ordered, deterministic presolve pass pipeline manager.
pub struct PassManager<'a, Ctx> {
    passes: Vec<PassSlot<'a, Ctx>>,
    config: PassConfig,
    max_rounds: Option<usize>,
    round_stop_policy: Option<RoundStopPolicy>,
    stop_on_empty_nnz: bool,
    deadline_returns_time_limit: bool,
    mutation_epoch: u64,
}

impl<'a, Ctx: PresolveContext> PassManager<'a, Ctx> {
    pub fn new(config: PassConfig) -> Self {
        Self {
            passes: Vec::new(),
            config,
            max_rounds: None,
            round_stop_policy: None,
            stop_on_empty_nnz: false,
            deadline_returns_time_limit: true,
            mutation_epoch: 0,
        }
    }

    pub fn with_max_rounds(mut self, max_rounds: usize) -> Self {
        self.max_rounds = Some(max_rounds);
        self
    }

    pub fn with_round_stop(mut self, policy: RoundStopPolicy) -> Self {
        self.round_stop_policy = Some(policy);
        self
    }

    pub fn with_stop_on_empty_nnz(mut self, stop: bool) -> Self {
        self.stop_on_empty_nnz = stop;
        self
    }

    pub fn with_deadline_returns_time_limit(mut self, as_time_limit: bool) -> Self {
        self.deadline_returns_time_limit = as_time_limit;
        self
    }

    pub fn config(&self) -> &PassConfig {
        &self.config
    }

    pub fn add_pass<P: PresolvePass<Ctx> + 'a>(&mut self, pass: P) {
        let record = PassRecord {
            name: pass.name(),
            tier: pass.tier(),
            ..Default::default()
        };
        self.passes.push(PassSlot {
            pass: Box::new(pass),
            record,
            cooldown_remaining: 0,
            permanently_disabled: false,
            last_run_epoch: None,
        });
    }

    pub fn add_fn_pass<F>(
        &mut self,
        name: &'static str,
        tier: PassTier,
        policy: PassPolicy,
        runner: F,
    ) where
        F: Fn(&mut Ctx) -> PassOutcome + 'a,
        Ctx: 'a,
    {
        self.add_pass(FnPass::new(name, tier, policy, runner));
    }

    pub fn records(&self) -> Vec<PassRecord> {
        self.passes.iter().map(|slot| slot.record.clone()).collect()
    }

    pub fn format_trace(&self, label: &str) -> String {
        let mut out = String::new();
        let _ = writeln!(
            out,
            "[{label}] {:<24} {:<7} {:>5} {:>5} {:>8} {:>8} {:>10} {:>9}",
            "pass", "tier", "runs", "skips", "rows-", "cols-", "nnz-", "time_ms"
        );
        for slot in &self.passes {
            let r = &slot.record;
            let _ = writeln!(
                out,
                "[{label}] {:<24} {:<7} {:>5} {:>5} {:>8} {:>8} {:>10} {:>9.3}",
                r.name,
                r.tier.as_str(),
                r.runs,
                r.skips,
                r.rows_removed,
                r.cols_removed,
                r.nnz_removed,
                r.elapsed_secs * 1000.0
            );
        }
        out
    }

    pub fn emit_trace_if_enabled(&self, label: &str) {
        if self.config.trace {
            eprint!("{}", self.format_trace(label));
        }
    }

    pub fn run(&mut self, ctx: &mut Ctx) -> PassOutcome {
        let mut any_changed = false;
        let max_rounds = self.max_rounds.unwrap_or(usize::MAX);

        for round in 0..max_rounds {
            if round > 0 && ctx.is_deadline_exceeded() {
                if self.deadline_returns_time_limit {
                    return PassOutcome::TimeLimit;
                }
                break;
            }

            let before_round = ctx.metrics();
            ctx.on_round_start(round, before_round);
            let mut round_changed = false;
            let mut stopped_early = false;

            for idx in 0..self.passes.len() {
                if round > 0 && ctx.is_deadline_exceeded() {
                    if self.deadline_returns_time_limit {
                        return PassOutcome::TimeLimit;
                    }
                    stopped_early = true;
                    break;
                }

                let name = self.passes[idx].pass.name();
                let tier = self.passes[idx].pass.tier();
                let policy = self.passes[idx].pass.policy();

                if !self.config.is_enabled(name) || self.passes[idx].permanently_disabled {
                    self.passes[idx].record.skips += 1;
                    continue;
                }
                if policy
                    .max_runs
                    .is_some_and(|max| self.passes[idx].record.runs >= max)
                {
                    self.passes[idx].record.skips += 1;
                    continue;
                }
                if self.passes[idx].cooldown_remaining > 0 {
                    self.passes[idx].cooldown_remaining -= 1;
                    self.passes[idx].record.skips += 1;
                    continue;
                }
                if policy.skip_if_unchanged_since_last_run
                    && self.passes[idx].last_run_epoch == Some(self.mutation_epoch)
                {
                    self.passes[idx].record.skips += 1;
                    continue;
                }

                let before = ctx.metrics();
                let t0 = Instant::now();
                let outcome = self.passes[idx].pass.run(ctx);
                let elapsed = t0.elapsed().as_secs_f64();
                let after = ctx.metrics();

                let rows_removed = before.active_rows.saturating_sub(after.active_rows);
                let cols_removed = before.active_cols.saturating_sub(after.active_cols);
                let nnz_removed = before.active_nnz.saturating_sub(after.active_nnz);
                let mutated = outcome == PassOutcome::Changed
                    || rows_removed > 0
                    || cols_removed > 0
                    || nnz_removed > 0;
                if mutated {
                    self.mutation_epoch = self.mutation_epoch.wrapping_add(1);
                }

                let slot = &mut self.passes[idx];
                slot.record.runs += 1;
                slot.record.elapsed_secs += elapsed;
                slot.record.rows_removed += rows_removed;
                slot.record.cols_removed += cols_removed;
                slot.record.nnz_removed += nnz_removed;
                slot.last_run_epoch = Some(self.mutation_epoch);

                match outcome {
                    PassOutcome::Infeasible | PassOutcome::Unbounded => return outcome,
                    PassOutcome::TimeLimit => {
                        if self.deadline_returns_time_limit {
                            return PassOutcome::TimeLimit;
                        }
                        stopped_early = true;
                        break;
                    }
                    PassOutcome::Changed => {
                        round_changed = true;
                        any_changed = true;
                        if let Some(permille) = policy.min_reduction_permille {
                            let denom = 1000u64;
                            let threshold = u64::from(permille);
                            let row_ok = before.active_rows > 0
                                && (rows_removed as u64).saturating_mul(denom)
                                    >= (before.active_rows as u64).saturating_mul(threshold);
                            let col_ok = before.active_cols > 0
                                && (cols_removed as u64).saturating_mul(denom)
                                    >= (before.active_cols as u64).saturating_mul(threshold);
                            let nnz_ok = before.active_nnz > 0
                                && (nnz_removed as u64).saturating_mul(denom)
                                    >= (before.active_nnz as u64).saturating_mul(threshold);
                            if !row_ok && !col_ok && !nnz_ok {
                                self.passes[idx].permanently_disabled = true;
                            }
                        }

                        for (other_idx, other) in self.passes.iter_mut().enumerate() {
                            if other_idx != idx && other.pass.policy().reset_cooldown_on_change {
                                other.cooldown_remaining = 0;
                            }
                        }

                        let hook = ctx.on_pass_changed(name, tier);
                        if hook == PassOutcome::Changed {
                            self.mutation_epoch = self.mutation_epoch.wrapping_add(1);
                        }
                        if hook.is_terminal() {
                            if hook == PassOutcome::TimeLimit && !self.deadline_returns_time_limit {
                                stopped_early = true;
                                break;
                            }
                            return hook;
                        }

                        if self.stop_on_empty_nnz && ctx.metrics().active_nnz == 0 {
                            stopped_early = true;
                            break;
                        }
                    }
                    PassOutcome::Unchanged => {
                        if policy.disable_on_no_progress {
                            self.passes[idx].permanently_disabled = true;
                        } else if policy.cooldown_on_no_progress > 0 {
                            self.passes[idx].cooldown_remaining = policy.cooldown_on_no_progress;
                        }
                    }
                }
            }

            if stopped_early || !round_changed {
                break;
            }

            let end_hook = ctx.on_round_end(round, round_changed);
            if end_hook == PassOutcome::Changed {
                self.mutation_epoch = self.mutation_epoch.wrapping_add(1);
            }
            if end_hook.is_terminal() {
                if end_hook == PassOutcome::TimeLimit && !self.deadline_returns_time_limit {
                    break;
                }
                return end_hook;
            }

            let after_round = ctx.metrics();
            if self.stop_on_empty_nnz && after_round.active_nnz == 0 {
                break;
            }
            if let Some(stop) = self.round_stop_policy {
                let warmup = if before_round.active_nnz >= stop.large_nnz_threshold {
                    stop.warmup_large
                } else {
                    stop.warmup_small
                };
                if round >= warmup
                    && before_round.active_nnz.saturating_sub(after_round.active_nnz)
                        < before_round.active_nnz.div_ceil(stop.min_nnz_drop_divisor)
                {
                    break;
                }
            }
        }

        let finish = ctx.on_finish();
        if finish.is_terminal() {
            if finish == PassOutcome::TimeLimit && !self.deadline_returns_time_limit {
                return if any_changed {
                    PassOutcome::Changed
                } else {
                    PassOutcome::Unchanged
                };
            }
            return finish;
        }

        if any_changed {
            PassOutcome::Changed
        } else {
            PassOutcome::Unchanged
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct DummyCtx {
        rows: usize,
        cols: usize,
        nnz: usize,
        log: Vec<&'static str>,
        fast_steps_left: usize,
    }

    impl PresolveContext for DummyCtx {
        fn metrics(&self) -> PassMetrics {
            PassMetrics {
                active_rows: self.rows,
                active_cols: self.cols,
                active_nnz: self.nnz,
            }
        }
    }

    #[test]
    fn pass_config_parses_only_disable_and_normalizes_names() {
        let cfg = PassConfig::from_parts(
            Some("dual_fixing, parallel-rows, dependent_eq"),
            Some("DEPENDENT-EQ"),
            true,
        );
        assert!(cfg.trace);
        assert!(cfg.is_enabled("dual_fixing"));
        assert!(cfg.is_enabled("parallel_rows"));
        assert!(cfg.is_enabled("parallel-rows"));
        assert!(!cfg.is_enabled("dependent_eq"));
        assert!(!cfg.is_enabled("aggregator"));
    }

    #[test]
    fn deterministic_cooldown_and_max_runs_skip_unproductive_passes() {
        let mut ctx = DummyCtx {
            rows: 100,
            cols: 100,
            nnz: 1000,
            log: Vec::new(),
            fast_steps_left: 4,
        };
        let mut pm: PassManager<'_, DummyCtx> =
            PassManager::new(PassConfig::new()).with_max_rounds(5);
        pm.add_fn_pass("fast_pass", PassTier::Fast, PassPolicy::fast(), |c| {
            c.log.push("fast_pass");
            if c.fast_steps_left > 0 {
                c.fast_steps_left -= 1;
                c.rows -= 1;
                c.nnz -= 10;
                PassOutcome::Changed
            } else {
                PassOutcome::Unchanged
            }
        });
        pm.add_fn_pass(
            "medium_noop",
            PassTier::Medium,
            PassPolicy::medium().with_cooldown(2),
            |c| {
                c.log.push("medium_noop");
                PassOutcome::Unchanged
            },
        );
        pm.add_fn_pass("heavy_noop", PassTier::Heavy, PassPolicy::heavy(), |c| {
            c.log.push("heavy_noop");
            PassOutcome::Unchanged
        });

        let out = pm.run(&mut ctx);
        assert_eq!(out, PassOutcome::Changed);

        let records = pm.records();
        // 5 rounds executed (rounds 0..3 changed, round 4 unchanged -> break).
        assert_eq!(records[0].name, "fast_pass");
        assert_eq!(records[0].runs, 5);
        assert_eq!(records[0].skips, 0);
        assert_eq!(records[0].rows_removed, 4);
        assert_eq!(records[0].nnz_removed, 40);

        // medium_noop ran in round 0, cooled down in rounds 1 & 2, ran in round 3, cooled down in round 4.
        assert_eq!(records[1].name, "medium_noop");
        assert_eq!(records[1].runs, 2);
        assert_eq!(records[1].skips, 3);

        // heavy_noop ran in round 0, permanently disabled after 0 progress -> skipped in rounds 1..4.
        assert_eq!(records[2].name, "heavy_noop");
        assert_eq!(records[2].runs, 1);
        assert_eq!(records[2].skips, 4);
    }

    #[test]
    fn disabled_pass_is_never_run_and_counts_skips() {
        let mut ctx = DummyCtx {
            rows: 10,
            cols: 10,
            nnz: 50,
            log: Vec::new(),
            fast_steps_left: 1,
        };
        let cfg = PassConfig::new().disable("blocked");
        let mut pm: PassManager<'_, DummyCtx> = PassManager::new(cfg);
        pm.add_fn_pass("blocked", PassTier::Medium, PassPolicy::medium(), |c| {
            c.log.push("blocked");
            c.rows -= 5;
            PassOutcome::Changed
        });

        let out = pm.run(&mut ctx);
        assert_eq!(out, PassOutcome::Unchanged);
        assert!(ctx.log.is_empty());
        assert_eq!(ctx.rows, 10);
        let recs = pm.records();
        assert_eq!(recs[0].runs, 0);
        assert_eq!(recs[0].skips, 1);
    }

    #[test]
    fn trace_table_formats_cleanly() {
        let mut ctx = DummyCtx {
            rows: 10,
            cols: 10,
            nnz: 50,
            log: Vec::new(),
            fast_steps_left: 1,
        };
        let mut pm: PassManager<'_, DummyCtx> = PassManager::new(PassConfig::new().with_trace(false));
        pm.add_fn_pass("demo", PassTier::Fast, PassPolicy::fast(), |c| {
            if c.fast_steps_left > 0 {
                c.fast_steps_left -= 1;
                c.rows -= 2;
                c.nnz -= 8;
                PassOutcome::Changed
            } else {
                PassOutcome::Unchanged
            }
        });
        pm.run(&mut ctx);
        let table = pm.format_trace("TEST");
        assert!(table.contains("[TEST] pass"));
        assert!(table.contains("demo"));
        assert!(table.contains("fast"));
    }

    #[test]
    fn idempotency_guard_skips_pass_when_no_other_pass_mutated_model() {
        let mut ctx = DummyCtx {
            rows: 50,
            cols: 50,
            nnz: 500,
            log: Vec::new(),
            fast_steps_left: 0,
        };
        let mut pm: PassManager<'_, DummyCtx> =
            PassManager::new(PassConfig::new()).with_max_rounds(4);
        // Fast pass makes no changes.
        pm.add_fn_pass("noop_fast", PassTier::Fast, PassPolicy::fast(), |c| {
            c.log.push("noop_fast");
            PassOutcome::Unchanged
        });
        // Idempotent heavy pass removes 10 rows on its first run (returning Changed),
        // triggering round 1. Since no other pass mutates the model between round 0's
        // heavy pass and round 1's heavy pass, round 1 must skip it!
        pm.add_fn_pass(
            "idempotent_lu",
            PassTier::Heavy,
            PassPolicy::heavy().with_skip_if_unchanged(true),
            |c| {
                c.log.push("idempotent_lu");
                c.rows = c.rows.saturating_sub(10);
                c.nnz = c.nnz.saturating_sub(100);
                PassOutcome::Changed
            },
        );

        let out = pm.run(&mut ctx);
        assert_eq!(out, PassOutcome::Changed);
        let recs = pm.records();
        assert_eq!(recs[1].name, "idempotent_lu");
        assert_eq!(recs[1].runs, 1);
        assert_eq!(recs[1].skips, 1);
        assert_eq!(ctx.rows, 40);
    }
}
