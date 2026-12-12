# Credits & Acknowledgements

`zlp` stands on the shoulders of decades of linear programming research and open-source optimization software. We gratefully acknowledge the open-source solvers, benchmark collections, and academic papers that inspired or informed this project.

---

## 1. Open-Source Solvers & Engineering Inspirations

- **[HiGHS](https://github.com/ERGO-Code/HiGHS)** (MIT License, ERGO-Code / University of Edinburgh):
  - Selected interior-point, KKT factorization, and crossover algorithms in `crates/zlp-ipm` (`barrier.rs`, `kkt.rs`, `crossover.rs`) are Rust ports adapted from HiGHS's **HiPO** and **IPX** engines (including blocked 2×2 Bunch–Kaufman regularization, `theta` damping, flop/nnz-scaled Gondzio MCC budgeting, `InverseSearch` basis repair, and fixed-slack dependency elimination).
  - Selected dual simplex BFRT ratio-test and control heuristics in `crates/zlp-simplex` (`dual_row.rs`, `simplex.rs`) are Rust ports adapted from HiGHS's `HEkkDualRow` / `HEkk` / `HFactor`.
  - Embedded unit-test LP fixtures (`SMALL_LP`, `AFIRO`) in `crates/zlp-ipm/src/lib.rs` are derived from HiGHS's MIT-licensed test suite (`check/instances`).
- **[SoPlex](https://soplex.zib.de/)**, **[PaPILO](https://github.com/scipopt/papilo)**, and **[COIN-OR Clp](https://github.com/coin-or/Clp)**:
  - Engineering designs from these solvers informed our presolve reductions, postsolve restoration, and simplex numerical stability checks.
- **[LLVM PassManager](https://llvm.org/docs/NewPassManager.html)**:
  - The deterministic `PresolvePass` / `PassManager` architecture in `crates/zlp-pass` (idempotent pass skipping, cooldown gating, and structured per-pass statistics) is inspired by LLVM's pass-pipeline design.

---

## 2. Academic Literature

### Revised Simplex, Pricing, Ratio Tests & Sparse LU

- **J. J. H. Forrest and J. A. Tomlin** (1972). *Updated triangular factors of the basis to maintain sparsity in the product form simplex method*. Mathematical Programming, 2(1), 263–278. DOI: `10.1007/BF01584548`.
- **P. M. J. Harris** (1973). *Pivot selection methods of the Devex LP code*. Mathematical Programming, 5(1), 1–28. DOI: `10.1007/BF01580108`.
- **R. E. Bixby** (1992). *Implementing the simplex method: The initial basis*. ORSA Journal on Computing, 4(3), 267–284. DOI: `10.1287/ijoc.4.3.267`.
- **J. J. Forrest and D. Goldfarb** (1992). *Steepest-edge simplex algorithms for linear programming*. Mathematical Programming, 57(1–3), 341–374. DOI: `10.1007/BF01581089`.
- **R. E. Bixby** (2002). *Solving real-world linear programs: A decade and more of progress*. Operations Research, 50(1), 3–15. DOI: `10.1287/opre.50.1.3.17780`.
- **N. J. Higham** (2002). *Accuracy and Stability of Numerical Algorithms* (2nd ed.). SIAM, Philadelphia, PA. (Compensated summation and iterative refinement foundations.)
- **J. A. J. Hall and K. I. M. McKinnon** (2005). *Hyper-sparsity in the revised simplex method and how to exploit it*. Computational Optimization and Applications, 32(3), 259–283. DOI: `10.1007/s10589-005-4802-0`.
- **A. Koberstein** (2008). *Progress in the dual simplex algorithm for solving large scale LP problems: techniques for a fast and stable implementation*. Computational Optimization and Applications, 41(2), 185–204. DOI: `10.1007/s10589-007-9087-z`.
- **Q. Huangfu and J. A. J. Hall** (2018). *Parallelizing the dual revised simplex method*. Mathematical Programming Computation, 10(1), 119–142. DOI: `10.1007/s12532-017-0130-5`.

### Interior-Point Methods, Sparse KKT Factorizations & Crossover

- **M. Arioli, J. W. Demmel, and I. S. Duff** (1989). *Solving sparse linear systems with sparse backward error*. SIAM Journal on Matrix Analysis and Applications, 10(2), 165–190. DOI: `10.1137/0610013`.
- **N. Megiddo** (1991). *On finding primal- and dual-optimal bases*. ORSA Journal on Computing, 3(1), 63–65. DOI: `10.1287/ijoc.3.1.63`.
- **S. Mehrotra** (1992). *On the implementation of a primal-dual interior point method*. SIAM Journal on Optimization, 2(4), 575–601. DOI: `10.1137/0802028`.
- **R. E. Bixby and M. J. Saltzman** (1994). *Recovering an optimal LP basis from an interior point solution*. Operations Research Letters, 15(4), 169–178. DOI: `10.1016/0167-6377(94)90074-4`.
- **J. Gondzio** (1996). *Multiple centrality corrections in a primal-dual method for linear programming*. Computational Optimization and Applications, 6(2), 137–156. DOI: `10.1007/BF00249643`.
- **P. R. Amestoy, T. A. Davis, and I. S. Duff** (2004). *Algorithm 837: AMD, an approximate minimum degree ordering algorithm*. ACM Transactions on Mathematical Software, 30(3), 381–388. DOI: `10.1145/1024074.1024081`.
- **O. Schenk and K. Gärtner** (2006). *On fast factorization pivoting methods for sparse symmetric indefinite systems*. Electronic Transactions on Numerical Analysis, 23, 158–179.
- **J. Gondzio** (2012). *Interior point methods 25 years later*. European Journal of Operational Research, 218(3), 587–601. DOI: `10.1016/j.ejor.2011.09.017`.
- **L. Schork and J. Gondzio** (2020). *Implementation of an interior point method with basis preconditioning*. Mathematical Programming Computation, 12(4), 603–635. DOI: `10.1007/s12532-020-00181-8`.
- **F. Zanetti and J. Gondzio** (2025). *A new parallel interior point solver for linear programming (HiPO)*. HiGHS / ERGO-Code.

### LP Presolve, Equilibration Scaling & Symmetry Folding

- **E. D. Andersen and K. D. Andersen** (1995). *Presolving in linear programming*. Mathematical Programming, 71(2), 221–245. DOI: `10.1007/BF01586000`.
- **J. Gondzio** (1997). *Presolve analysis of linear programs prior to applying an interior point method*. INFORMS Journal on Computing, 9(1), 73–91. DOI: `10.1287/ijoc.9.1.73`.
- **D. Ruiz** (2001). *A scaling algorithm to equilibrate both rows and columns norms in matrices*. Technical Report RAL-TR-2001-034, Rutherford Appleton Laboratory.
- **R. Bödi, K. Herr, and M. Joswig** (2013). *Algorithms for highly symmetric linear and integer programs*. Mathematical Programming, 137(1–2), 65–90. DOI: `10.1007/s10107-011-0487-6`.
- **M. Grohe, K. Kersting, M. Mladenov, and E. Selman** (2014). *Dimension reduction via colour refinement*. In Proceedings of ESA 2014, LNCS 8737, pp. 505–516. DOI: `10.1007/978-3-662-44777-2_42`.
- **T. Achterberg, R. E. Bixby, Z. Gu, E. Rothberg, and D. Weninger** (2020). *Presolve reductions in mixed integer programming*. INFORMS Journal on Computing, 32(2), 473–506. DOI: `10.1287/ijoc.2018.0857`.

### Benchmarks & Performance Evaluation

- **R. E. Bixby, S. Ceria, C. M. McZeal, and M. W. P. Savelsbergh** (1998). *An updated mixed integer programming library: MIPLIB 3.0*. Optima, 58, 12–15.
- **E. D. Dolan and J. J. Moré** (2002). *Benchmarking optimization software with performance profiles*. Mathematical Programming, 91(2), 201–213. DOI: `10.1007/s101070100263`.
- **T. Achterberg, T. Koch, and A. Martin** (2006). *MIPLIB 2003*. Operations Research Letters, 34(4), 361–372. DOI: `10.1016/j.orl.2005.07.009`.
- **T. Koch et al.** (2011). *MIPLIB 2010: mixed integer programming library version 5*. Mathematical Programming Computation, 3(2), 103–163. DOI: `10.1007/s12532-011-0025-9`.
- **H. D. Mittelmann** (2020). *Benchmarking optimization software—a (hi)story*. SN Operations Research Forum, 1(1), 2. DOI: `10.1007/s43069-020-0002-0`.
- **A. Gleixner et al.** (2021). *MIPLIB 2017: data-driven compilation of the 6th mixed-integer programming library*. Mathematical Programming Computation, 13(3), 443–490. DOI: `10.1007/s12532-020-00194-3`.

---

## 3. Core Numerical Linear Algebra Kernel

- **[`faer`](https://github.com/sarah-quinones/faer-rs)** (MIT License): Provides the sparse AMD ordering, simplicial/supernodal Cholesky and $LDL^\top$ factorizations, and dense BLAS-level kernels used in `zlp-ipm`.
