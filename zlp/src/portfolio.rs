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

//! Production-grade adaptive parallel portfolio & cached thread-pool runtime.
//!
//! Generalized from the contest `OpPortfolio` (exponentially-decayed UCB1 with
//! starvation guards and diminishing-returns marginal slot allocation) so both
//! `zlp`'s concurrent LP portfolio and downstream MIP/LNS callers (e.g. `cmip-rs`)
//! can share one hardened, deterministic, NaN-safe scheduler.

use std::collections::BTreeMap;
use std::sync::{Arc, LazyLock, Mutex};

/// Configuration for [`AdaptivePortfolio`].
#[derive(Clone, Copy, Debug)]
pub struct PortfolioConfig {
    /// Exponential decay applied to prior tries & rewards each round (`0.0..=1.0`).
    pub decay: f64,
    /// Prior reward pseudo-count smoothing numerator.
    pub prior_reward: f64,
    /// UCB1 exploration coefficient `c`.
    pub ucb_c: f64,
    /// Winner bonus added when an arm delivers a verified net improvement.
    pub winner_bonus: f64,
    /// Marginal diminishing-returns factor `d`: slot `k` scores `base / (1 + d * k)`.
    pub diminishing: f64,
    /// Minimum rounds untouched before an eligible arm receives a starvation-guard slot.
    pub starvation_rounds: usize,
}

impl Default for PortfolioConfig {
    fn default() -> Self {
        Self {
            decay: 0.80,
            prior_reward: 0.04,
            ucb_c: 0.12,
            winner_bonus: 0.25,
            diminishing: 0.35,
            starvation_rounds: 2,
        }
    }
}

/// Exponentially-decayed UCB1 parallel operator/solver portfolio (`N` arms).
#[derive(Clone, Debug)]
pub struct AdaptivePortfolio<const N: usize> {
    cfg: PortfolioConfig,
    tries: [f64; N],
    reward: [f64; N],
    last_round: [usize; N],
    completed_rounds: usize,
}

impl<const N: usize> Default for AdaptivePortfolio<N> {
    fn default() -> Self {
        Self::new(PortfolioConfig::default())
    }
}

impl<const N: usize> AdaptivePortfolio<N> {
    /// Create a new adaptive portfolio with clamped, safe hyperparameters.
    pub fn new(cfg: PortfolioConfig) -> Self {
        Self {
            cfg: PortfolioConfig {
                decay: cfg.decay.clamp(0.05, 1.0),
                prior_reward: cfg.prior_reward.max(0.0),
                ucb_c: cfg.ucb_c.max(0.0),
                winner_bonus: cfg.winner_bonus.max(0.0),
                diminishing: cfg.diminishing.max(0.0),
                starvation_rounds: cfg.starvation_rounds.max(1),
            },
            tries: [0.0; N],
            reward: [0.0; N],
            last_round: [0; N],
            completed_rounds: 0,
        }
    }

    /// Record one completed parallel round. Non-finite rewards are ignored safely.
    pub fn record_round(
        &mut self,
        round: usize,
        launched: &[usize],
        arm_rewards: &[(usize, f64)],
        winner: Option<(usize, f64)>,
    ) {
        self.completed_rounds = self.completed_rounds.saturating_add(1);
        for i in 0..N {
            self.tries[i] *= self.cfg.decay;
            self.reward[i] *= self.cfg.decay;
        }
        for &arm in launched {
            if arm < N {
                self.tries[arm] += 1.0;
                self.last_round[arm] = round;
            }
        }
        for &(arm, r) in arm_rewards {
            if arm < N && r.is_finite() && r > 0.0 {
                self.reward[arm] += r.clamp(0.0, 2.0);
            }
        }
        if let Some((arm, cut)) = winner
            && arm < N
            && cut.is_finite()
            && cut > 0.0
        {
            self.reward[arm] += self.cfg.winner_bonus + cut.clamp(0.0, 2.0);
        }
    }

    /// Compute current UCB1 score per arm (plus optional domain-specific boosts).
    pub fn scores(&self, caps: &[usize; N], boosts: &[f64; N]) -> [f64; N] {
        let total = self.tries.iter().sum::<f64>().max(1.0);
        let ln_total = (total + 2.0).ln();
        let mut out = [0.0; N];
        for i in 0..N {
            if caps[i] == 0 {
                continue;
            }
            let mean = (self.reward[i] + self.cfg.prior_reward) / (self.tries[i] + 1.0);
            let ucb = self.cfg.ucb_c * (ln_total / (self.tries[i] + 0.5)).sqrt();
            let boost = if boosts[i].is_finite() {
                boosts[i]
            } else {
                0.0
            };
            out[i] = mean + ucb + boost;
        }
        out
    }

    /// Allocate `total_slots` across `N` arms respecting `[mins[i], caps[i]]`,
    /// starvation-guard exploration, and diminishing-returns marginal UCB1 value.
    pub fn allocate(
        &self,
        round: usize,
        total_slots: usize,
        mins: &[usize; N],
        caps: &[usize; N],
        boosts: &[f64; N],
    ) -> [usize; N] {
        let mut slots = [0usize; N];
        let mut rem = total_slots;
        let give = |i: usize, k: usize, slots: &mut [usize; N], rem: &mut usize| {
            let add = k.min(caps[i].saturating_sub(slots[i])).min(*rem);
            slots[i] += add;
            *rem -= add;
        };
        for i in 0..N {
            give(i, mins[i], &mut slots, &mut rem);
        }
        if round > 1 {
            for i in 0..N {
                if caps[i] > 0
                    && slots[i] == 0
                    && round.saturating_sub(self.last_round[i]) >= self.cfg.starvation_rounds
                {
                    give(i, 1, &mut slots, &mut rem);
                }
            }
        }
        let base = self.scores(caps, boosts);
        while rem > 0 {
            let mut best = None;
            let mut best_val = f64::NEG_INFINITY;
            for i in 0..N {
                if slots[i] >= caps[i] {
                    continue;
                }
                let marginal = base[i] / (1.0 + self.cfg.diminishing * (slots[i] as f64));
                if marginal > best_val {
                    best_val = marginal;
                    best = Some(i);
                }
            }
            let Some(i) = best else { break };
            slots[i] += 1;
            rem -= 1;
        }
        slots
    }

    /// Number of completed rounds recorded so far.
    pub fn completed_rounds(&self) -> usize {
        self.completed_rounds
    }

    /// Next 1-based round index for [`Self::allocate`] and [`Self::record_round`].
    pub fn next_round(&self) -> usize {
        self.completed_rounds.saturating_add(1)
    }

    /// Exponentially-decayed launch count per arm.
    pub fn tries(&self) -> &[f64; N] {
        &self.tries
    }

    /// Exponentially-decayed cumulative reward per arm.
    pub fn rewards(&self) -> &[f64; N] {
        &self.reward
    }
}

/// LP portfolio arms used by `zlp`'s multi-thread solver.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LpArm {
    DualSimplex = 0,
    PrimalSimplex = 1,
    ParallelIpm = 2,
    DualSimplexAlt = 3,
}

impl LpArm {
    pub const COUNT: usize = 4;
}

/// Global adaptive LP portfolio state that learns across repeated LP solves
/// within a process (e.g. root + node LP streams inside MIP/LNS), with
/// zero-cost fallback on single-shot CLI invocations.
static GLOBAL_LP_PORTFOLIO: LazyLock<Mutex<AdaptivePortfolio<{ LpArm::COUNT }>>> =
    LazyLock::new(|| Mutex::new(AdaptivePortfolio::default()));

/// Return the process-wide adaptive LP portfolio lock.
pub fn global_lp_portfolio() -> &'static Mutex<AdaptivePortfolio<{ LpArm::COUNT }>> {
    &GLOBAL_LP_PORTFOLIO
}

/// Execute `f` inside a cached Rayon thread pool of size `threads` (avoids
/// repeated OS thread creation/teardown overhead across solves).
pub fn run_in_cached_pool<R: Send>(threads: usize, f: impl FnOnce() -> R + Send) -> R {
    if threads <= 1 {
        return f();
    }
    static POOLS: LazyLock<Mutex<BTreeMap<usize, Arc<rayon::ThreadPool>>>> =
        LazyLock::new(|| Mutex::new(BTreeMap::new()));
    let pool = {
        let mut guard = POOLS.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = guard.get(&threads) {
            Some(Arc::clone(existing))
        } else {
            match rayon::ThreadPoolBuilder::new().num_threads(threads).build() {
                Ok(p) => {
                    let arc = Arc::new(p);
                    guard.insert(threads, Arc::clone(&arc));
                    Some(arc)
                }
                Err(_) => None,
            }
        }
    };
    match pool {
        Some(p) => p.install(f),
        None => f(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn portfolio_shifts_slots_toward_winning_arm_with_starvation_guard() {
        let mut p = AdaptivePortfolio::<4>::default();
        let mins = [1, 0, 1, 0];
        let caps = [2, 2, 12, 2];
        let boosts = [0.0; 4];

        for r in 1..=4 {
            p.record_round(r, &[0, 2], &[(2, 0.8)], Some((2, 0.5)));
        }
        assert_eq!(p.completed_rounds(), 4);
        assert_eq!(p.next_round(), 5);
        let alloc = p.allocate(p.next_round(), 16, &mins, &caps, &boosts);
        assert_eq!(alloc.iter().sum::<usize>(), 16);
        assert!(alloc[2] >= 8, "winning arm should dominate: {alloc:?}");
        // Untouched arms 1 and 3 get starvation-guard exploration slots.
        assert!(
            alloc[1] >= 1 && alloc[3] >= 1,
            "starvation guard: {alloc:?}"
        );
    }

    #[test]
    fn portfolio_ignores_nan_and_respects_caps() {
        let mut p = AdaptivePortfolio::<3>::default();
        p.record_round(
            1,
            &[0, 1, 99],
            &[(0, f64::NAN), (1, -5.0)],
            Some((2, f64::INFINITY)),
        );
        let alloc = p.allocate(2, 10, &[1, 0, 0], &[2, 3, 1], &[f64::NAN, 0.0, 0.0]);
        assert_eq!(alloc, [2, 3, 1]);
    }

    #[test]
    fn cached_pool_reuses_threads_cleanly() {
        let sum: usize = run_in_cached_pool(2, || {
            use rayon::prelude::*;
            (0usize..1000).into_par_iter().sum()
        });
        assert_eq!(sum, 499_500);
    }
}
