# macOS Hardware PMU Profiling (`zlp-telemetry` / `kperf`)

This guide documents how to collect real CPU hardware performance counters
(`IPC`, `L1d_MPKI`, `dTLB_MPKI`, `br_MPKI`) on Apple Silicon and Intel Macs
when profiling `zlp`.

> **Default builds have zero overhead.** Hardware PMU instrumentation is
> strictly opt-in behind `--features mem-telemetry`. Production, release, and
> benchmark builds leave it disabled, compiling `zlp-telemetry` to zero-sized
> no-op stubs with zero extra dependencies.

---

## 1. How It Works on macOS vs Linux

| Platform | Backend | Privilege Required | Multi-Thread Capture |
|---|---|---|---|
| **Linux** (Intel Xeon / AMD Zen) | `perf-event2` (`perf_event_open`, `inherit=true`, `exclude_kernel=true`) | Unprivileged when `kernel.perf_event_paranoid <= 2` | Captures main + child threads spawned after `HwPmuGuard::start()` |
| **macOS** (Apple Silicon / Intel) | Dynamic `dlopen` of `kperf.framework` (`kpc_*`) + `kperfdata.framework` (`kpep_*`) | Root (`sudo`) for `kpc_force_all_ctrs_set` / `kpc_set_config` | Thread-local (`kpc_get_thread_counters(0, ...)`); ideal for `--threads 1` microarchitecture analysis |

### Why `dlopen` (`kperf` + `kperfdata`)?
- **No private framework linking at compile time**: `crates/zlp-telemetry/src/pmu_macos.rs`
  resolves `kpc_*` and `kpep_*` symbols dynamically via `libc::dlopen`, so
  `cargo build --features mem-telemetry` compiles cleanly across macOS SDKs.
- **Automatic CPU event database**: `kpep_db_create(NULL, &db)` automatically
  loads the matching plist under `/usr/share/kpep/` (e.g., `as1.plist`..`as5.plist`
  for Apple Silicon M-series, or x86 plists for Intel Macs).
- **Zero-multiplexing counter set on Apple Silicon** (2 fixed + 3 configurable,
  all fitting simultaneously in hardware with `KPEP_FLAG_USER = 1` EL0 user-mode
  filtering):
  - `FIXED_CYCLES` → `cycles`
  - `FIXED_INSTRUCTIONS` → `instructions` (`IPC = instructions / cycles`)
  - `L1D_CACHE_MISS_LD_NONSPEC` (fallback `L1D_CACHE_MISS_LD` / `L1D.REPLACEMENT`) → `L1d_MPKI`
  - `L2_TLB_MISS_DATA` (fallback `L1D_TLB_MISS_NONSPEC` / `L1D_TLB_MISS` / `DTLB_LOAD_MISSES.MISS_CAUSES_A_WALK`) → `dTLB_MPKI`
  - `BRANCH_MISPRED_NONSPEC` (fallback `BR_MISP_RETIRED.ALL_BRANCHES`) → `br_MPKI`
- **Graceful unprivileged fallback**: Running a `--features mem-telemetry` binary
  without `sudo` degrades silently to an inactive guard (`None`) without crashing
  or printing noisy errors.
- **Clean RAII teardown**: `HwPmuGuard::finish` and `Drop` always disable
  `kpc_set_thread_counting(0)`, `kpc_set_counting(0)`, and
  `kpc_force_all_ctrs_set(0)` so system PMU ownership is never leaked.

### Crucial `kpc` Ordering Note
Always call `kpc_force_all_ctrs_set(1)` **before** querying
`kpc_get_counter_count(classes)`. On Apple Silicon, forcing all counters expands
`KPC_CLASS_FIXED_MASK | KPC_CLASS_CONFIGURABLE_MASK` (`0x3`) from `8` counters
(2 fixed + 6 configurable, with 2 reserved for power counters) to `10` counters
(2 fixed + 8 configurable). Querying the count beforehand causes
`kpc_get_thread_counters` to fail with `EINVAL` because `buf_count < 10`.

---

## 2. Quick Workflow (Single Touch ID / `sudo bash` Batch)

Use [`scripts/macos_pmu.sh`](../scripts/macos_pmu.sh). It builds `zlp` with
`--features mem-telemetry` **as your normal user** first (so `target/` never
accumulates root-owned files), then opens **one single `sudo bash` session**
reading commands from `stdin` so Touch ID / password is only prompted once.

### Single Smoke Run
```bash
scripts/macos_pmu.sh path/to/model.mps --method dual --threads 1 --tl 10
```

### Batch Multiple Commands Under One `sudo` Prompt
```bash
scripts/macos_pmu.sh --batch <<'EOF'
"$ZLP_BIN" path/to/model_a.mps --method dual --threads 1 --tl 10
"$ZLP_BIN" path/to/model_b.mps --method ipm  --threads 1 --tl 10
EOF
```

### Environment Overrides
- `ZLP_PROFILE=release` — build/run `target/release/zlp` instead of `dev-rel` (default).
- `SKIP_BUILD=1` — reuse an already-built `--features mem-telemetry` binary.
- `ZLP_BIN=/custom/path/zlp` — point directly at a specific binary.

### Verified Example Output (Apple Silicon, `--threads 1`)
```text
Model: AFIRO (orig=27x32,83 -> red=9x12,32)
Status: Optimal
Objective: -4.6475314286e2
Iterations: 5
PMU: IPC=0.55 L1d_MPKI=0.71 dTLB_MPKI=0.18 br_MPKI=1.74
```
For larger instances, `zlp` emits the exact same single-line format across
Apple Silicon (`kperf`), Intel Xeon (`perf-event2`), and AMD Zen (`perf-event2`):
`PMU: IPC=1.89 L1d_MPKI=0.99 dTLB_MPKI=0.08 br_MPKI=1.52`.

---

## 3. Optional Alternative: `xcrun xctrace` (Multi-Thread / System-Wide)

If you need multi-thread Apple Silicon hardware counter flamegraphs or per-symbol
attribution across Rayon worker threads (beyond 1T thread-local `kpc`):

1. Enable Xcode Developer Mode once (interactive authorization):
   ```bash
   sudo DevToolsSecurity -enable
   ```
2. Record with Instruments `CPU Counters` template:
   ```bash
   xcrun xctrace record --template 'CPU Counters' --output /tmp/zlp.trace \
     --launch -- ./target/dev-rel/zlp path/to/model.mps --threads 4 --tl 10
   ```
3. Inspect with `open /tmp/zlp.trace` or export tables via `xcrun xctrace export --input /tmp/zlp.trace --toc`.

Note: When `Developer mode is currently disabled`, headless `xcrun xctrace record`
may hang waiting for a macOS GUI authorization dialog; prefer `scripts/macos_pmu.sh`
for CLI/automated workflows.

---

## 4. Measurement Hygiene & Caveats

1. **Keep local Mac runs strictly to `<15s` quick smoke checks.** Run all A/B
   performance comparisons and full benchmark suites on a dedicated Linux
   benchmark server where `perf-event2` captures multi-thread totals with zero
   `sudo` (`kernel.perf_event_paranoid = 2`).
2. **Thread-local scope on macOS:** `kpc_get_thread_counters(0, ...)` measures
   the calling thread only. Use `--threads 1` when reading `zlp`'s `PMU:` line
   on macOS so `IPC` and `MPKI` reflect 100% of solver work.
3. **Never compare raw macOS PMU numbers directly against x86 Linux numbers:**
   Apple Silicon uses 16 KiB pages (vs 4 KiB / 2 MiB THP on Linux x86_64),
   different L1D/L2 sizes, and `L2_TLB_MISS_DATA` vs x86 STLB walk semantics.
   Compare before/after deltas strictly on the same machine and architecture.
