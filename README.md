# `zlp` — High-Performance Pure-Rust Linear Programming Solver

> **Tier-1 pure-Rust Linear Programming (LP) solver** — achieving commercial-grade speeds close to `CPLEX 20.1` (`1.13×` on MIPLIB 2017 Benchmark-240 LP and `1.33×` on Mittelmann LPopt 49 public at 16T) and outperforming `HiGHS` (HiPO / IPX / Auto) by **2.7×–3.0×** at 16T, with **0 Bad** across all 1,486 benchmark instances.

`zlp` is a general-purpose, high-performance **Linear Programming (LP)** solver written in pure Rust. It combines a revised **Dual/Primal Simplex** engine, a **supernodal Interior-Point Method (IPM) + Crossover** engine, a deterministic **LP Presolve** pipeline with lossless symmetry folding, and a **hardware-calibrated Step-0 Strict Roofline automatic router** (`zlp --calibrate`).

## Key Features

- **Hardware-Calibrated Step-0 Strict Roofline Routing & Bounded Dual Simplex Trial**:
  - Built-in CPU-Z-style host micro-benchmark (`zlp --calibrate --save`, `< 1.5s`) measures dual-scale dense Cholesky (`64×64` & `512×512`) GFLOP/s, `1536×1536` multi-thread scaling $\gamma$, streaming DRAM bandwidth, `64 MiB` dependent random-gather latency, sparse SpMV throughput, and Dual Simplex pivot rate, calibrating the Step-0 Roofline v2 model (with supernode saturation, front-width-aware scaling, pre-trial dualization pricing, and online hyper-sparse Simplex micro-probing) to any x86\_64 or ARM64 host.
  - Allocates a bounded Dual Simplex trial budget with **Asymmetric Bailout** to IPM+Crossover, plus Step-0 KKT-gated **exact LP dualization** for tall models ($m \ge 2n$) across both single-thread and multi-thread concurrent portfolio paths.
- **Core LP Foundation & Certificates (`crates/zlp-core`)**:
  - Canonical CSC `LpModel`, cache-aligned 16-byte `Bounds`, zero-allocation nested `Cancel<'a>` / `Control<'a>` tokens, bit-exact $2^k$ geometric/Ruiz equilibration scaling, and compensated `ProductSum` original-unit KKT certificate verification.
- **Pure-LP Presolve & Lossless Symmetry Folding (`crates/zlp-presolve`, `crates/zlp-pass`)**:
  - Deterministic LLVM-style `PassManager` (`crates/zlp-pass`) with cooldown gating and per-pass telemetry.
  - Lossless pure-LP orbit identification and **flat-CSR multiset-hash symmetry folding**, plus RAM/time-bounded dependent-equation elimination and exact dual postsolve restoration.
- **Dual & Primal Revised Simplex (`crates/zlp-simplex`)**:
  - Two-level lazy Dual Steepest Edge (DSE) pricing, hypersparse FTRAN/BTRAN, scale-invariant Forrest–Tomlin LU update budgets, and two-step compensated iterative refinement for strict original-unit dual optimality certificates.
- **Supernodal IPM & Equilibrated Crossover (`crates/zlp-ipm`)**:
  - Mehrotra predictor-corrector with flop/NNZ-scaled Gondzio multiple centrality corrections, Normal Equations (with dense-column Woodbury splitting, lower-triangle Gram, and L1-cached column-major assembly) and Augmented $LDL^\top$ KKT formulations with blocked 2×2 Bunch–Kaufman pivoting and deterministic Multilevel Nested Dissection (MLND) ordering powered by `faer` + `rayon`.
  - Equilibrated crash/push crossover with parallel wide CSC `dual_push`, Higham–Relton `InverseSearch` basis repair, two-sided condition-number guards, and warm simplex cleanup.
- **Fast MPS Model I/O (`crates/zlp-io`)**:
  - Pure `.mps` and gzip-compressed `.mps.gz` parser producing `zlp_core::LpModel` with `fmix64`-finalized fast hash lookup and inline `$` comment support.

## Building & Testing

Requires Rust (2024 edition / `rustc >= 1.87`). The custom `dev-rel` profile inherits `opt-level = 3` from `release` while disabling LTO (`lto = "off"`) and enabling incremental compilation (`codegen-units = 16`), providing near-release runtime speed with fast rebuilds for development and testing.

```bash
# Fast optimized build for development & testing
cargo build --bin zlp --profile dev-rel

# Run the full workspace unit test suite
cargo test --workspace --profile dev-rel

# Full Fat-LTO release build (recommended for benchmarking)
RUSTFLAGS="-C target-cpu=native" cargo build --release --bin zlp
```

## CLI Usage

```bash
# Solve an MPS or .mps.gz LP instance with automatic routing (default)
./target/release/zlp path/to/model.mps --method auto --time-limit 120

# Explicit solver methods: auto | dual | primal | ipm | concurrent
./target/release/zlp path/to/model.mps --method dual --time-limit 120
./target/release/zlp path/to/model.mps --method ipm --threads 4 --time-limit 3600

# Calibrate host hardware (~1.5s micro-benchmark) and save profile to ~/.config/zlp/hw_profile.json
./target/release/zlp --calibrate --save

# Or load a specific hardware profile explicitly (otherwise auto-loaded from ~/.config/zlp/hw_profile.json)
./target/release/zlp path/to/model.mps --hw-profile path/to/hw_profile.json

# View version or all CLI options
./target/release/zlp --version
./target/release/zlp --help
```

For developer hardware PMU counter profiling (`IPC`, `L1d_MPKI`, `LLC_MPKI`, `dTLB_MPKI`, `br_MPKI` — strictly opt-in, compiled to zero-sized no-ops in default builds), build with `--features mem-telemetry` (on macOS, see [`docs/macos-pmu-profiling.md`](docs/macos-pmu-profiling.md) and `scripts/macos_pmu.sh`).

## Benchmark Highlights (1T & Multi-Thread, Fixed Time Limit)

Evaluated on homogeneous dual-socket x86\_64 nodes with strict single-node isolation against `HiGHS` (explicitly distinguishing **HiPO**, **IPX**, and **Auto/choose**) and `IBM CPLEX 20.1`. Each block compares solvers at the **exact same thread count** (1T and the latest complete multi-thread run per suite). All shifted geometric means (`SGM10`, `SGM1`) use the standard time-limit cap (`1× TL` for unsolved or failed instances, **without** PAR-2 penalty).

![Dolan–Moré Performance Profiles](assets/dolan_more_profile.svg)

<table>
  <thead>
    <tr>
      <th>Benchmark</th>
      <th>Threads</th>
      <th>Solver</th>
      <th align="right">Solved</th>
      <th align="right">SGM10</th>
      <th align="right">SGM1</th>
      <th align="right">SGM10 Ratio</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="9"><a href="https://plato.asu.edu/ftp/lpopt.html"><strong>Mittelmann LPopt (49 public)</strong></a><sup>*</sup><br/>(<em>N</em> = 49, 3600 s)</td>
      <td rowspan="5"><strong>1T</strong></td>
      <td><strong><code>zlp</code> (ours)</strong></td>
      <td align="right">33 / 49 (0 Bad)</td>
      <td align="right"><strong>361.31 s</strong></td>
      <td align="right"><strong>318.44 s</strong></td>
      <td align="right"><strong>1.00×</strong></td>
    </tr>
    <tr>
      <td><code>CPLEX 20.1</code></td>
      <td align="right">30 / 49 (0 Bad)</td>
      <td align="right">505.82 s</td>
      <td align="right">452.13 s</td>
      <td align="right">1.40×</td>
    </tr>
    <tr>
      <td><code>HiGHS HiPO</code></td>
      <td align="right"><strong>38 / 49 (0 Bad)</strong></td>
      <td align="right">607.18 s</td>
      <td align="right">595.24 s</td>
      <td align="right">1.68×</td>
    </tr>
    <tr>
      <td><code>HiGHS IPX</code></td>
      <td align="right">33 / 49 (1 Bad)</td>
      <td align="right">672.81 s</td>
      <td align="right">646.56 s</td>
      <td align="right">1.86×</td>
    </tr>
    <tr>
      <td><code>HiGHS Auto</code></td>
      <td align="right">28 / 49 (0 Bad)</td>
      <td align="right">1320.55 s</td>
      <td align="right">1305.17 s</td>
      <td align="right">3.65×</td>
    </tr>
    <tr>
      <td rowspan="4"><strong>16T</strong></td>
      <td><code>CPLEX 20.1</code></td>
      <td align="right">42 / 49 (1 Bad)</td>
      <td align="right">118.34 s</td>
      <td align="right">95.53 s</td>
      <td align="right">1.00×</td>
    </tr>
    <tr>
      <td><strong><code>zlp</code> (ours)</strong></td>
      <td align="right">35 / 49 (0 Bad)</td>
      <td align="right"><strong>157.66 s</strong></td>
      <td align="right"><strong>120.07 s</strong></td>
      <td align="right"><strong>1.33×</strong></td>
    </tr>
    <tr>
      <td><code>HiGHS HiPO</code></td>
      <td align="right"><strong>39 / 49 (0 Bad)</strong></td>
      <td align="right">425.29 s</td>
      <td align="right">409.86 s</td>
      <td align="right">3.59×</td>
    </tr>
    <tr>
      <td><code>HiGHS IPX</code></td>
      <td align="right">38 / 49 (0 Bad)</td>
      <td align="right">456.12 s</td>
      <td align="right">432.78 s</td>
      <td align="right">3.85×</td>
    </tr>
    <tr>
      <td rowspan="10"><a href="https://miplib.zib.de/tag_benchmark.html"><strong>MIPLIB 2017 Benchmark-240 LP Relaxation</strong></a><br/>(<em>N</em> = 240, 120 s)</td>
      <td rowspan="5"><strong>1T</strong></td>
      <td><code>CPLEX 20.1</code></td>
      <td align="right">233 / 240 (0 Bad)</td>
      <td align="right"><strong>3.09 s</strong></td>
      <td align="right"><strong>1.40 s</strong></td>
      <td align="right"><strong>1.00×</strong></td>
    </tr>
    <tr>
      <td><strong><code>zlp</code> (ours)</strong></td>
      <td align="right"><strong>234 / 240 (0 Bad)</strong></td>
      <td align="right"><strong>3.71 s</strong></td>
      <td align="right"><strong>1.71 s</strong></td>
      <td align="right"><strong>1.20×</strong></td>
    </tr>
    <tr>
      <td><code>HiGHS IPX</code></td>
      <td align="right">227 / 240 (0 Bad)</td>
      <td align="right">6.84 s</td>
      <td align="right">3.28 s</td>
      <td align="right">2.21×</td>
    </tr>
    <tr>
      <td><code>HiGHS Auto</code></td>
      <td align="right">217 / 240 (0 Bad)</td>
      <td align="right">7.16 s</td>
      <td align="right">3.11 s</td>
      <td align="right">2.32×</td>
    </tr>
    <tr>
      <td><code>HiGHS HiPO</code></td>
      <td align="right">223 / 240 (0 Bad)</td>
      <td align="right">8.12 s</td>
      <td align="right">4.20 s</td>
      <td align="right">2.63×</td>
    </tr>
    <tr>
      <td rowspan="5"><strong>16T</strong></td>
      <td><code>CPLEX 20.1</code></td>
      <td align="right"><strong>239 / 240 (0 Bad)</strong></td>
      <td align="right"><strong>1.91 s</strong></td>
      <td align="right"><strong>0.95 s</strong></td>
      <td align="right"><strong>1.00×</strong></td>
    </tr>
    <tr>
      <td><strong><code>zlp</code> (ours)</strong></td>
      <td align="right"><strong>239 / 240 (0 Bad)</strong></td>
      <td align="right"><strong>2.16 s</strong></td>
      <td align="right"><strong>1.08 s</strong></td>
      <td align="right"><strong>1.13×</strong></td>
    </tr>
    <tr>
      <td><code>HiGHS IPX</code></td>
      <td align="right">232 / 240 (0 Bad)</td>
      <td align="right">5.81 s</td>
      <td align="right">2.83 s</td>
      <td align="right">3.04×</td>
    </tr>
    <tr>
      <td><code>HiGHS Auto</code></td>
      <td align="right">223 / 240 (0 Bad)</td>
      <td align="right">6.38 s</td>
      <td align="right">2.75 s</td>
      <td align="right">3.34×</td>
    </tr>
    <tr>
      <td><code>HiGHS HiPO</code></td>
      <td align="right">227 / 240 (0 Bad)</td>
      <td align="right">6.54 s</td>
      <td align="right">3.39 s</td>
      <td align="right">3.42×</td>
    </tr>
    <tr>
      <td rowspan="4"><a href="https://miplib.zib.de/tag_collection.html"><strong>Large-Scale LP Collection</strong></a><sup>*</sup><br/>(<em>N</em> = 1,197, 120 s)</td>
      <td rowspan="4"><strong>1T</strong></td>
      <td><code>CPLEX 20.1</code></td>
      <td align="right"><strong>1,113 / 1,197 (0 Bad)</strong></td>
      <td align="right"><strong>4.37 s</strong></td>
      <td align="right"><strong>1.76 s</strong></td>
      <td align="right"><strong>1.00×</strong></td>
    </tr>
    <tr>
      <td><strong><code>zlp</code> (ours)</strong></td>
      <td align="right"><strong>1,103 / 1,197 (0 Bad)</strong></td>
      <td align="right"><strong>5.96 s</strong></td>
      <td align="right"><strong>2.61 s</strong></td>
      <td align="right"><strong>1.37×</strong></td>
    </tr>
    <tr>
      <td><code>HiGHS IPX</code></td>
      <td align="right">1,068 / 1,197 (0 Bad)</td>
      <td align="right">8.35 s</td>
      <td align="right">3.95 s</td>
      <td align="right">1.91×</td>
    </tr>
    <tr>
      <td><code>HiGHS Auto</code></td>
      <td align="right">1,033 / 1,197 (0 Bad)</td>
      <td align="right">9.25 s</td>
      <td align="right">4.08 s</td>
      <td align="right">2.12×</td>
    </tr>
  </tbody>
</table>
<sub>$^*$ Mittelmann LPopt (49 public) covers all 49 publicly available instances of the Mittelmann LPopt benchmark (excluding the 16 undisclosed instances). The Large-Scale LP Collection is a deduplicated pure-LP relaxation suite (excluding `INDICATORS` extensions): [MIPLIB 2017 Collection](https://miplib.zib.de/tag_collection.html) (1,023), UCP/UCTest (110), [MIPLIB 2010](https://miplib2010.zib.de/) (34), [MIPLIB 3.0](https://miplib2010.zib.de/miplib3/miplib.html) (18), and [MIPLIB 2003](https://miplib2010.zib.de/miplib2003/) (12). `SGM10 Ratio` is normalized to `1.00×` for the fastest solver within each `(Benchmark, Threads)` block; within each metric column, the best clean (`0 Bad`) overall cell and the best clean open-source cell are shown in **bold**.</sub>

## License

Licensed under the [MIT License](LICENSE).

## Credits

`zlp` draws engineering inspiration from leading open-source LP/MIP solvers—most notably [HiGHS](https://github.com/ERGO-Code/HiGHS) (including IPX and HiPO), [SoPlex](https://soplex.zib.de/), [PaPILO](https://github.com/scipopt/papilo), and [COIN-OR Clp](https://github.com/coin-or/Clp)—and implements foundational algorithms from the linear programming literature. See [CREDITS.md](CREDITS.md) for the full list of solver acknowledgements and academic references.

## Cite Our Work

Our accompanying technical paper describing the algorithms and experimental study behind `zlp` is currently in preparation. Once the preprint is released, we will update this section with the full BibTeX entry. In the meantime, if you use `zlp` in your research, please cite the software repository:

```bibtex
@software{zlp2026,
  author = {Zhao, Liyan},
  title  = {zlp: A High-Performance Pure-Rust Linear Programming Solver},
  year   = {2026},
  url    = {https://github.com/zly2006/lp}
}
```
