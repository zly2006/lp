# `zlp` — High-Performance Pure-Rust Linear Programming Solver

> **The fastest open-source Linear Programming (LP) solver as of 2026-12-09** (evaluated on Mittelmann LP49, MIPLIB 2017 Benchmark-240 LP relaxations, and a 1,197-instance large-scale LP benchmark, with **0 Bad** across all 1,486 instances).

`zlp` is a general-purpose, high-performance **Linear Programming (LP)** solver written in pure Rust. It combines a revised **Dual/Primal Simplex** engine, a **supernodal Interior-Point Method (IPM) + Crossover** engine, a deterministic **LP Presolve** pipeline with lossless symmetry folding, and a **hardware-calibrated Step-0 Strict Roofline automatic router** (`zlp --calibrate`).

## Key Features

- **Hardware-Calibrated Step-0 Strict Roofline Routing & Bounded Dual Simplex Trial**:
  - Built-in CPU-Z-style host micro-benchmark (`zlp --calibrate --save`, `< 1.5s`) measures dual-scale dense Cholesky (`64×64` & `512×512`) GFLOP/s, `1536×1536` multi-thread scaling $\gamma$, streaming DRAM bandwidth, `64 MiB` dependent random-gather latency, sparse SpMV throughput, and Dual Simplex pivot rate, calibrating the Step-0 Roofline v2 model (with supernode saturation, front-width-aware scaling, pre-trial dualization pricing, and online hyper-sparse Simplex micro-probing) to any x86\_64 or ARM64 host.
  - Allocates a bounded Dual Simplex trial budget with **Asymmetric Bailout** to IPM+Crossover, plus Step-0 KKT-gated **exact LP dualization** for tall models ($m \ge 2n$) across both single-thread and multi-thread concurrent portfolio paths.
- **Pure-LP Presolve & Lossless Symmetry Folding**:
  - Deterministic LLVM-style `PassManager` (`crates/zlp-pass`) with cooldown gating and per-pass telemetry.
  - Lossless pure-LP orbit identification and **flat-CSR multiset-hash symmetry folding**, plus RAM/time-bounded dependent-equation elimination and exact dual postsolve restoration.
- **Bit-Exact $2^k$ Equilibration Scaling with Plateau Early-Stop**:
  - Power-of-two geometric/Ruiz equilibration (zero mantissa rounding error) with dynamic-range plateau early stopping.
- **Dual & Primal Revised Simplex (`crates/zlp-simplex`)**:
  - Two-level lazy Dual Steepest Edge (DSE) pricing, hypersparse FTRAN/BTRAN, scale-invariant Forrest–Tomlin LU update budgets, and two-step compensated iterative refinement for strict original-unit dual optimality certificates.
- **Supernodal IPM & Equilibrated Crossover (`crates/zlp-ipm`)**:
  - Mehrotra predictor-corrector with Gondzio multiple centrality corrections, Normal Equations (with dense-column Woodbury splitting, lower-triangle Gram, and L1-cached column-major assembly) and Augmented $LDL^\top$ KKT formulations powered by `faer` + `rayon`, with automatic `NormalEquations -> Augmented` fallback on unconverged numerical errors.
  - Equilibrated crash/push crossover with two-sided condition-number guards, one-shot `SUPPORT_PRICING_TOL` repricing, and warm simplex cleanup.
- **Fast MPS Model I/O (`crates/zlp-io`)**:
  - Supports standard `.mps` and gzip-compressed `.mps.gz` formats with `fmix64`-finalized fast hash lookup, inline `$` comment support, and canonical CSC deduplication.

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

# View all options
./target/release/zlp --help
```

## Benchmark Highlights (1 Thread, Fixed Time Limit)

Evaluated on homogeneous x86\_64 nodes with strict single-node isolation against `HiGHS (ae2dc9e)` and `IBM CPLEX 20.1`. All shifted geometric means (`SGM10`, `SGM1`) use the standard time-limit cap (`1× TL` for unsolved or failed instances, **without** PAR-2 penalty).

![Dolan–Moré Performance Profiles](assets/dolan_more_profile.svg)

<table>
  <thead>
    <tr>
      <th>Benchmark</th>
      <th>Solver</th>
      <th align="right">Solved</th>
      <th align="right">SGM10</th>
      <th align="right">SGM1</th>
      <th align="right">SGM10 Ratio</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="4"><a href="https://plato.asu.edu/ftp/lpopt.html"><strong>Mittelmann LP49</strong></a><br/>(<em>N</em> = 49, 3600 s)</td>
      <td><strong><code>zlp</code> (ours, 1T)</strong></td>
      <td align="right"><strong>33 / 49 (0 Bad)</strong></td>
      <td align="right"><strong>361.31 s</strong></td>
      <td align="right"><strong>318.20 s</strong></td>
      <td align="right"><strong>1.00×</strong></td>
    </tr>
    <tr>
      <td><code>HiGHS (ae2dc9e) ipm</code></td>
      <td align="right">33 / 49 (1 Bad)</td>
      <td align="right">672.81 s</td>
      <td align="right">646.56 s</td>
      <td align="right">1.86×</td>
    </tr>
    <tr>
      <td><code>HiGHS (ae2dc9e) choose</code></td>
      <td align="right">28 / 49</td>
      <td align="right">1320.55 s</td>
      <td align="right">1305.17 s</td>
      <td align="right">3.65×</td>
    </tr>
    <tr>
      <td><code>CPLEX 20.1 (1T)</code></td>
      <td align="right">30 / 49</td>
      <td align="right">505.82 s</td>
      <td align="right">452.13 s</td>
      <td align="right">1.40×</td>
    </tr>
    <tr>
      <td rowspan="5"><a href="https://miplib.zib.de/tag_benchmark.html"><strong>MIPLIB 2017 Benchmark-240 LP Relaxation</strong></a><br/>(<em>N</em> = 240, 120 s)</td>
      <td><strong><code>zlp</code> (ours, 12T)</strong></td>
      <td align="right"><strong>235 / 240 (0 Bad)</strong></td>
      <td align="right"><strong>3.47 s</strong></td>
      <td align="right"><strong>1.61 s</strong></td>
      <td align="right"><strong>1.12×</strong></td>
    </tr>
    <tr>
      <td><strong><code>zlp</code> (ours, 1T)</strong></td>
      <td align="right"><strong>233 / 240 (0 Bad)</strong></td>
      <td align="right"><strong>4.79 s</strong></td>
      <td align="right"><strong>2.24 s</strong></td>
      <td align="right"><strong>1.55×</strong></td>
    </tr>
    <tr>
      <td><code>HiGHS (ae2dc9e) ipm</code></td>
      <td align="right">226 / 240</td>
      <td align="right">7.10 s</td>
      <td align="right">3.44 s</td>
      <td align="right">2.30×</td>
    </tr>
    <tr>
      <td><code>HiGHS (ae2dc9e) choose</code></td>
      <td align="right">216 / 240</td>
      <td align="right">7.32 s</td>
      <td align="right">3.20 s</td>
      <td align="right">2.37×</td>
    </tr>
    <tr>
      <td><code>CPLEX 20.1 (1T)</code></td>
      <td align="right"><strong>233 / 240</strong></td>
      <td align="right"><strong>3.09 s</strong></td>
      <td align="right"><strong>1.40 s</strong></td>
      <td align="right"><strong>1.00×</strong></td>
    </tr>
    <tr>
      <td rowspan="4"><a href="https://miplib.zib.de/tag_collection.html"><strong>Large-Scale LP Collection</strong></a><sup>*</sup><br/>(<em>N</em> = 1,197, 120 s)</td>
      <td><strong><code>zlp</code> (ours, 1T)</strong></td>
      <td align="right"><strong>1,103 / 1,197 (0 Bad)</strong></td>
      <td align="right"><strong>5.96 s</strong></td>
      <td align="right"><strong>2.61 s</strong></td>
      <td align="right"><strong>1.37×</strong></td>
    </tr>
    <tr>
      <td><code>HiGHS (ae2dc9e) ipm</code></td>
      <td align="right">1,068 / 1,197</td>
      <td align="right">8.35 s</td>
      <td align="right">3.95 s</td>
      <td align="right">1.91×</td>
    </tr>
    <tr>
      <td><code>HiGHS (ae2dc9e) choose</code></td>
      <td align="right">1,033 / 1,197</td>
      <td align="right">9.25 s</td>
      <td align="right">4.08 s</td>
      <td align="right">2.12×</td>
    </tr>
    <tr>
      <td><code>CPLEX 20.1 (1T)</code></td>
      <td align="right"><strong>1,113 / 1,197</strong></td>
      <td align="right"><strong>4.37 s</strong></td>
      <td align="right"><strong>1.76 s</strong></td>
      <td align="right"><strong>1.00×</strong></td>
    </tr>
  </tbody>
</table>

<sub>$^*$ Mittelmann LP49 covers all 49 public instances of the Mittelmann LPopt benchmark (excluding the 16 undisclosed instances). The Large-Scale LP Collection is a deduplicated pure-LP relaxation suite (excluding `INDICATORS` extensions): [MIPLIB 2017 Collection](https://miplib.zib.de/tag_collection.html) (1,023), UCP/UCTest (110), [MIPLIB 2010](https://miplib2010.zib.de/) (34), [MIPLIB 3.0](https://miplib2010.zib.de/miplib3/miplib.html) (18), and [MIPLIB 2003](https://miplib2010.zib.de/miplib2003/) (12). `Solved` counts all verified Optimal, Infeasible, and Unbounded terminations (e.g., `zlp` solves 1,093 Optimal + 9 Infeasible/Unbounded = 1,102 with 0 Bad). `SGM10 Ratio` is normalized to `1.00×` for the fastest solver on each benchmark; the best open-source and best overall clean results per benchmark are shown in **bold**.</sub>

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
