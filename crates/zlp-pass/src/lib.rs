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

//! Shared LLVM-style deterministic presolve pass manager with gating,
//! cooldowns, per-pass telemetry, and environment-variable toggling.

use std::fmt::Write as _;
use std::time::Instant;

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

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PassMetrics {
    pub active_rows: usize,
    pub active_cols: usize,
    pub active_nnz: usize,
}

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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PassPolicy {
    pub max_runs: Option<usize>,
    pub cooldown_on_no_progress: usize,
    pub disable_on_no_progress: bool,
    pub reset_cooldown_on_change: bool,
    pub skip_if_unchanged_since_last_run: bool,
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
            cooldown_on_no_progress: 1,
            ..Self::fast()
        }
    }
    pub const fn heavy() -> Self {
        Self {
            max_runs: Some(2),
            disable_on_no_progress: true,
            ..Self::fast()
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

fn normalize_name(raw: &str) -> String {
    raw.trim().to_ascii_lowercase().replace('-', "_")
}

fn parse_pass_list(raw: &str) -> Vec<String> {
    raw.split([',', ';', ' '])
        .map(normalize_name)
        .filter(|s| !s.is_empty())
        .collect()
}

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

    pub fn from_parts(only: Option<&str>, disable: Option<&str>, trace: bool) -> Self {
        let only_passes = only.map(parse_pass_list).filter(|v| !v.is_empty());
        Self {
            only_passes,
            disabled_passes: disable.map(parse_pass_list).unwrap_or_default(),
            trace,
        }
    }

    pub fn from_env(prefix: &str) -> Self {
        let only = std::env::var(format!("{prefix}_ONLY")).ok();
        let disable = std::env::var(format!("{prefix}_DISABLE")).ok();
        let trace = std::env::var(format!("{prefix}_TRACE"))
            .ok()
            .is_some_and(|v| {
                matches!(
                    v.trim().to_ascii_lowercase().as_str(),
                    "1" | "true" | "yes" | "on"
                )
            });
        Self::from_parts(only.as_deref(), disable.as_deref(), trace)
    }

    pub fn disable(mut self, pass_name: impl AsRef<str>) -> Self {
        let norm = normalize_name(pass_name.as_ref());
        if !norm.is_empty() && !self.disabled_passes.contains(&norm) {
            self.disabled_passes.push(norm);
        }
        self
    }

    pub fn only<I: IntoIterator<Item = S>, S: AsRef<str>>(mut self, pass_names: I) -> Self {
        self.only_passes = Some(
            pass_names
                .into_iter()
                .map(|s| normalize_name(s.as_ref()))
                .filter(|s| !s.is_empty())
                .collect(),
        );
        self
    }

    pub fn with_trace(mut self, trace: bool) -> Self {
        self.trace = trace;
        self
    }

    pub fn is_enabled(&self, pass_name: &str) -> bool {
        let norm = normalize_name(pass_name);
        !self.disabled_passes.contains(&norm)
            && self
                .only_passes
                .as_ref()
                .is_none_or(|only| only.contains(&norm))
    }
}

pub trait PresolvePass<Ctx> {
    fn name(&self) -> &'static str;
    fn tier(&self) -> PassTier;
    fn policy(&self) -> PassPolicy;
    fn run(&self, ctx: &mut Ctx) -> PassOutcome;
}

pub struct FnPass<Ctx, F> {
    name: &'static str,
    tier: PassTier,
    policy: PassPolicy,
    runner: F,
    _marker: std::marker::PhantomData<fn(&mut Ctx) -> PassOutcome>,
}

impl<Ctx, F: Fn(&mut Ctx) -> PassOutcome> FnPass<Ctx, F> {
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

impl<Ctx, F: Fn(&mut Ctx) -> PassOutcome> PresolvePass<Ctx> for FnPass<Ctx, F> {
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

pub trait PresolveContext {
    fn metrics(&self) -> PassMetrics;
    fn is_deadline_exceeded(&self) -> bool {
        false
    }
    fn on_round_start(&mut self, _round: usize, _before: PassMetrics) {}
    fn on_pass_changed(&mut self, _pass_name: &'static str, _tier: PassTier) -> PassOutcome {
        PassOutcome::Unchanged
    }
    fn on_round_end(&mut self, _round: usize, _round_changed: bool) -> PassOutcome {
        PassOutcome::Unchanged
    }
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

    pub fn add_fn_pass<F: Fn(&mut Ctx) -> PassOutcome + 'a>(
        &mut self,
        name: &'static str,
        tier: PassTier,
        policy: PassPolicy,
        runner: F,
    ) where
        Ctx: 'a,
    {
        self.add_pass(FnPass::new(name, tier, policy, runner));
    }

    pub fn records(&self) -> Vec<PassRecord> {
        self.passes.iter().map(|s| s.record.clone()).collect()
    }

    pub fn format_trace(&self, label: &str) -> String {
        let mut out = format!(
            "[{label}] {:<24} {:<7} {:>5} {:>5} {:>8} {:>8} {:>10} {:>9}\n",
            "pass", "tier", "runs", "skips", "rows-", "cols-", "nnz-", "time_ms"
        );
        for s in &self.passes {
            let r = &s.record;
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

    fn resolve_hook(&mut self, hook: PassOutcome) -> Result<bool, PassOutcome> {
        if hook == PassOutcome::Changed {
            self.mutation_epoch = self.mutation_epoch.wrapping_add(1);
        }
        if hook.is_terminal() {
            if hook == PassOutcome::TimeLimit && !self.deadline_returns_time_limit {
                return Ok(true);
            }
            return Err(hook);
        }
        Ok(false)
    }

    pub fn run(&mut self, ctx: &mut Ctx) -> PassOutcome {
        let mut any_changed = false;
        let max_rounds = self.max_rounds.unwrap_or(usize::MAX);
        for round in 0..max_rounds {
            if round > 0 && ctx.is_deadline_exceeded() {
                return if self.deadline_returns_time_limit {
                    PassOutcome::TimeLimit
                } else {
                    break;
                };
            }
            let before_round = ctx.metrics();
            ctx.on_round_start(round, before_round);
            let (mut round_changed, mut stopped_early) = (false, false);

            for idx in 0..self.passes.len() {
                if round > 0 && ctx.is_deadline_exceeded() {
                    if self.deadline_returns_time_limit {
                        return PassOutcome::TimeLimit;
                    }
                    stopped_early = true;
                    break;
                }
                let (name, tier, policy) = {
                    let p = &self.passes[idx].pass;
                    (p.name(), p.tier(), p.policy())
                };
                let skip = !self.config.is_enabled(name)
                    || self.passes[idx].permanently_disabled
                    || policy
                        .max_runs
                        .is_some_and(|m| self.passes[idx].record.runs >= m)
                    || (self.passes[idx].cooldown_remaining > 0 && {
                        self.passes[idx].cooldown_remaining -= 1;
                        true
                    })
                    || (policy.skip_if_unchanged_since_last_run
                        && self.passes[idx].last_run_epoch == Some(self.mutation_epoch));
                if skip {
                    self.passes[idx].record.skips += 1;
                    continue;
                }

                let before = ctx.metrics();
                let t0 = Instant::now();
                let outcome = self.passes[idx].pass.run(ctx);
                let elapsed = t0.elapsed().as_secs_f64();
                let after = ctx.metrics();
                let dr = before.active_rows.saturating_sub(after.active_rows);
                let dc = before.active_cols.saturating_sub(after.active_cols);
                let dn = before.active_nnz.saturating_sub(after.active_nnz);
                if outcome == PassOutcome::Changed || dr > 0 || dc > 0 || dn > 0 {
                    self.mutation_epoch = self.mutation_epoch.wrapping_add(1);
                }
                let slot = &mut self.passes[idx];
                slot.record.runs += 1;
                slot.record.elapsed_secs += elapsed;
                slot.record.rows_removed += dr;
                slot.record.cols_removed += dc;
                slot.record.nnz_removed += dn;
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
                        if let Some(pm) = policy.min_reduction_permille {
                            let ok = |rem: usize, orig: usize| {
                                orig > 0
                                    && (rem as u64).saturating_mul(1000)
                                        >= (orig as u64).saturating_mul(u64::from(pm))
                            };
                            if !ok(dr, before.active_rows)
                                && !ok(dc, before.active_cols)
                                && !ok(dn, before.active_nnz)
                            {
                                self.passes[idx].permanently_disabled = true;
                            }
                        }
                        for (j, other) in self.passes.iter_mut().enumerate() {
                            if j != idx && other.pass.policy().reset_cooldown_on_change {
                                other.cooldown_remaining = 0;
                            }
                        }
                        match self.resolve_hook(ctx.on_pass_changed(name, tier)) {
                            Err(term) => return term,
                            Ok(true) => {
                                stopped_early = true;
                                break;
                            }
                            Ok(false) => {}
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
            match self.resolve_hook(ctx.on_round_end(round, round_changed)) {
                Err(term) => return term,
                Ok(true) => break,
                Ok(false) => {}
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
                    && before_round
                        .active_nnz
                        .saturating_sub(after_round.active_nnz)
                        < before_round.active_nnz.div_ceil(stop.min_nnz_drop_divisor)
                {
                    break;
                }
            }
        }
        let default_out = if any_changed {
            PassOutcome::Changed
        } else {
            PassOutcome::Unchanged
        };
        match self.resolve_hook(ctx.on_finish()) {
            Err(term) => term,
            Ok(_) => default_out,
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
        deadline_exceeded: bool,
    }

    impl PresolveContext for DummyCtx {
        fn metrics(&self) -> PassMetrics {
            PassMetrics {
                active_rows: self.rows,
                active_cols: self.cols,
                active_nnz: self.nnz,
            }
        }
        fn is_deadline_exceeded(&self) -> bool {
            self.deadline_exceeded
        }
    }

    #[test]
    fn env_config_normalizes_and_filters_passes() {
        let cfg = PassConfig::from_parts(
            Some("Singleton-Rows, probing, doubleton_eq"),
            Some("PROBING"),
            true,
        );
        assert!(cfg.trace);
        assert!(cfg.is_enabled("singleton_rows"));
        assert!(cfg.is_enabled("doubleton-eq"));
        assert!(!cfg.is_enabled("probing"));
        assert!(!cfg.is_enabled("symmetry_folding"));
    }

    #[test]
    fn cooldown_and_disable_on_no_progress_are_deterministic() {
        let mut ctx = DummyCtx {
            rows: 100,
            cols: 100,
            nnz: 1000,
            log: Vec::new(),
            fast_steps_left: 3,
            deadline_exceeded: false,
        };
        let mut pm = PassManager::<DummyCtx>::new(PassConfig::new()).with_max_rounds(5);
        pm.add_fn_pass("fast_pass", PassTier::Fast, PassPolicy::fast(), |c| {
            c.log.push("fast");
            if c.fast_steps_left > 0 {
                c.fast_steps_left -= 1;
                c.nnz = c.nnz.saturating_sub(10);
                PassOutcome::Changed
            } else {
                PassOutcome::Unchanged
            }
        });
        pm.add_fn_pass("medium_pass", PassTier::Medium, PassPolicy::medium(), |c| {
            c.log.push("medium");
            PassOutcome::Unchanged
        });
        pm.add_fn_pass("heavy_pass", PassTier::Heavy, PassPolicy::heavy(), |c| {
            c.log.push("heavy");
            PassOutcome::Unchanged
        });
        assert_eq!(pm.run(&mut ctx), PassOutcome::Changed);
        assert_eq!(ctx.log.iter().filter(|&&s| s == "heavy").count(), 1);
        assert_eq!(ctx.log.iter().filter(|&&s| s == "medium").count(), 2);
        let recs = pm.records();
        assert_eq!(recs[0].runs, 4);
        assert_eq!(recs[0].nnz_removed, 30);
        assert_eq!(recs[1].runs, 2);
        assert_eq!(recs[1].skips, 2);
        assert_eq!(recs[2].runs, 1);
        assert_eq!(recs[2].skips, 3);
    }

    #[test]
    fn skip_if_unchanged_and_permille_threshold_work() {
        let mut ctx = DummyCtx {
            rows: 1000,
            cols: 1000,
            nnz: 10_000,
            log: Vec::new(),
            fast_steps_left: 0,
            deadline_exceeded: false,
        };
        let mut pm = PassManager::<DummyCtx>::new(PassConfig::new()).with_max_rounds(4);
        pm.add_fn_pass(
            "tiny_gain",
            PassTier::Heavy,
            PassPolicy::fast()
                .with_skip_if_unchanged(true)
                .with_min_reduction_permille(10),
            |c| {
                c.log.push("tiny");
                c.nnz -= 5;
                PassOutcome::Changed
            },
        );
        pm.add_fn_pass("noop", PassTier::Fast, PassPolicy::fast(), |c| {
            c.log.push("noop");
            PassOutcome::Unchanged
        });
        assert_eq!(pm.run(&mut ctx), PassOutcome::Changed);
        assert_eq!(ctx.log.iter().filter(|&&s| s == "tiny").count(), 1);
    }

    #[test]
    fn round_zero_never_aborts_before_first_round_on_deadline() {
        let mut ctx = DummyCtx {
            rows: 10,
            cols: 10,
            nnz: 100,
            log: Vec::new(),
            fast_steps_left: 2,
            deadline_exceeded: true,
        };
        let mut pm = PassManager::<DummyCtx>::new(PassConfig::new())
            .with_max_rounds(5)
            .with_deadline_returns_time_limit(true);
        pm.add_fn_pass("fast", PassTier::Fast, PassPolicy::fast(), |c| {
            c.log.push("fast");
            c.nnz -= 10;
            PassOutcome::Changed
        });
        assert_eq!(pm.run(&mut ctx), PassOutcome::TimeLimit);
        assert_eq!(ctx.log, vec!["fast"]);
    }

    #[test]
    fn trace_formatting_renders_table() {
        let mut ctx = DummyCtx {
            rows: 10,
            cols: 10,
            nnz: 100,
            log: Vec::new(),
            fast_steps_left: 1,
            deadline_exceeded: false,
        };
        let mut pm =
            PassManager::<DummyCtx>::new(PassConfig::new().with_trace(true)).with_max_rounds(2);
        pm.add_fn_pass("demo", PassTier::Fast, PassPolicy::fast(), |c| {
            if c.fast_steps_left > 0 {
                c.fast_steps_left -= 1;
                c.rows -= 2;
                PassOutcome::Changed
            } else {
                PassOutcome::Unchanged
            }
        });
        let _ = pm.run(&mut ctx);
        let trace = pm.format_trace("lp-pre");
        assert!(trace.contains("[lp-pre] demo"));
        assert!(trace.contains("fast"));
    }
}
