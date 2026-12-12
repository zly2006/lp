# Repository Maintenance Guidelines

## 1. Public Repository Hygiene & Privacy (Hard Rule)
- **Never commit or push anything tied to personal accounts, credentials, local machine paths, private SSH host aliases, internal cluster/HPC node names, private benchmark runners, or raw per-host logs/CSVs** to GitHub.
- Keep all local/cluster automation scripts (e.g. rsync/LSF/Slurm/SSH wrappers) and raw benchmark tables strictly under `.local/` or `.tmp/` (which are gitignored and must never be force-added to Git).
- Before pushing to `main`, verify with `git status` and `git diff` that no personal usernames, absolute home directories, internal IPs, or private hostnames appear in tracked files or commit messages.

## 2. Build, Formatting & Testing
- Run `cargo fmt --all -- --check`, `cargo clippy --workspace --profile dev-rel --tests -- -D warnings`, and `RUSTFLAGS="-D warnings" cargo test --workspace --profile dev-rel` before committing or pushing.
- Keep local workstation runs strictly to compilation, unit tests, and quick smoke checks finishing within 15 seconds; run all A/B performance benchmarks and longer solver experiments on a dedicated benchmark server.
- For developer hardware PMU profiling (`--features mem-telemetry`, disabled in default/production builds), Linux runs unprivileged under `perf_event_paranoid <= 2`; on macOS use `scripts/macos_pmu.sh` and follow [`docs/macos-pmu-profiling.md`](docs/macos-pmu-profiling.md) (single `sudo bash` stdin session).
- Preserve informative comments and use `///` doc comments on public and internal items/fields rather than plain `//`.
- Keep all internal solver algorithm transitions (Simplex, IPM Barrier, Crossover, Presolve) 100% deterministic; never use wall-clock elapsed time as an internal state-machine trigger outside explicit user time-limit / Step-0 trial deadlines.

## 3. Git Conventions
- Keep history clean and linear on `main` (group related changes into cohesive, well-scoped commits rather than fragmented WIP commits).
- Always create commits with standard `git commit` (never low-level `git commit-tree`).
- For every change verified by experiments to improve performance or behavior, document the root cause, key design summary, and concise before/after benchmark numbers in the commit message (without violating Section 1 privacy rules) so future agents and contributors can reuse the findings.
- For parallel worktrees under `.worktrees/`, use `scripts/worktree_add.sh` (or `scripts/target_seed.sh`) to give each worktree its own CoW-seeded `target/` instead of creating extra `target_*` directories in the main checkout.
