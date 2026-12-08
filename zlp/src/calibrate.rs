//! Built-in CPU-Z-style hardware micro-benchmarking and persistent hardware
//! profile for physically grounded Step-0 LP algorithm routing.
//!
//! Inspired by FFTW3 *wisdom* and ATLAS empirical auto-tuning, `zlp --calibrate`
//! measures five real numerical kernel rates on the host machine in ~1–2 seconds
//! (dense Cholesky GFLOP/s + multi-thread scaling, streaming memory bandwidth,
//! sparse CSC SpMV/assembly throughput, indefinite vs SPD factorization ratio,
//! and dual revised simplex pivot throughput) and maps them directly to the
//! physical throughput constants of the Step-0 cost model.

use faer::diag::Diag;
use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::cholesky::lblt::factor as dense_lblt;
use faer::linalg::cholesky::llt::factor as dense_llt;
use faer::{Mat, Par};
use std::fs;
use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use zlp::mps::LpModel;
use zlp::simplex::{DualSimplexOptions, SimplexMethod, solve_lp};

/// Reference x86_64 server micro-benchmark baseline (measured on Intel Xeon
/// Gold 6230R @ 2.10 GHz) used to map measured host kernel rates onto the
/// verified physical cost-model constants.
const REF_CHOL_GFLOPS_1T: f64 = 45.0;
const REF_CHOL_GFLOPS_SMALL: f64 = 18.0;
const REF_MEM_BW_GB_S: f64 = 24.3;
const REF_RAND_GATHER_MELEMS_S: f64 = 10.0;
const REF_SPMV_MNNZ_S: f64 = 779.0;
const REF_AUG_RATIO: f64 = 3.05;
const REF_SIMPLEX_KPIV_S: f64 = 23.4;

/// Strict Roofline sparse efficiency factors mapping host dense/streaming
/// micro-benchmark rates directly onto physical sparse solver throughputs:
/// - `EFF_SPARSE_CHOL`: narrow/mid-front supernodal sparse Cholesky floor (~10% of dense peak).
/// - `EFF_SPARSE_CHOL_PEAK`: wide-front BLAS-3 supernode saturation ceiling (~55% of dense peak).
/// - `EFF_SPARSE_BW`: indirect sparse factor traffic achieves ~1.2% of streaming DRAM f64/s.
/// - `EFF_SPARSE_RAND`: simplicial random-gather traffic achieves ~12% of 16 MiB indexed gather rate.
/// - `EFF_KKT_ASM`: KKT numerical assembly + SpMV achieves ~8% of pure CSC SpMV nnz/s.
/// - `EFF_AUG_PIVOT`: sparse augmented LDL^T pivoting overhead is ~80% of dense LBL^T/LL^T ratio.
const EFF_SPARSE_CHOL: f64 = 0.10;
const EFF_SPARSE_CHOL_PEAK: f64 = 0.55;
const EFF_SPARSE_BW: f64 = 0.012;
const EFF_SPARSE_RAND: f64 = 1.0;
const EFF_KKT_ASM: f64 = 0.08;
const EFF_AUG_PIVOT: f64 = 0.80;

/// Verified reference cost-model constants derived from the Xeon Gold 6230R
/// reference rates above (used when no hardware profile file is loaded).
const REF_KAPPA_CHOL: f64 = REF_CHOL_GFLOPS_1T * 1.0e9 * EFF_SPARSE_CHOL; // 4.50e9 FLOP/s
const REF_KAPPA_CHOL_PEAK: f64 = REF_CHOL_GFLOPS_1T * 1.0e9 * EFF_SPARSE_CHOL_PEAK; // 2.475e10 FLOP/s
const REF_KAPPA_MEM: f64 = (REF_MEM_BW_GB_S * 1.0e9 / 8.0) * EFF_SPARSE_BW; // 3.645e7 fnnz/s
const REF_KAPPA_MEM_RAND: f64 = REF_RAND_GATHER_MELEMS_S * 1.0e6 * EFF_SPARSE_RAND; // 1.00e7 fnnz/s
const REF_KAPPA_ASM: f64 = REF_SPMV_MNNZ_S * 1.0e6 * EFF_KKT_ASM; // 6.232e7 nnz/s
const REF_KAPPA_XO: f64 = 1.5e5;
const REF_OMEGA_AUG: f64 = REF_AUG_RATIO * EFF_AUG_PIVOT; // 2.44x
const REF_PARALLEL_GAMMA: f64 = 0.55;
const REF_SIMPLEX_BETA1: f64 = 0.7e-5;
const REF_SIMPLEX_BETA2: f64 = 4.0e-6;

#[derive(Clone, Debug)]
pub struct HardwareProfile {
    pub schema_version: u32,
    pub arch: String,
    pub os: String,
    pub logical_cpus: usize,
    pub calibrated_at_unix: u64,
    // Measured host micro-benchmark rates (physical units)
    pub chol_gflops_1t: f64,
    pub chol_gflops_small: f64,
    pub chol_scaling_gamma: f64,
    pub mem_bw_gb_s: f64,
    pub rand_gather_melems_s: f64,
    pub spmv_mnnz_s: f64,
    pub aug_kernel_ratio: f64,
    pub simplex_kpiv_s: f64,
    // Derived physical routing constants
    pub kappa_chol: f64,
    pub kappa_chol_peak: f64,
    pub kappa_mem: f64,
    pub kappa_mem_rand: f64,
    pub kappa_asm: f64,
    pub kappa_xo: f64,
    pub omega_aug: f64,
    pub parallel_gamma: f64,
    pub simplex_beta1: f64,
    pub simplex_beta2: f64,
}

impl HardwareProfile {
    /// Conservative x86_64 reference profile matching the verified baseline.
    pub fn default_reference() -> Self {
        Self {
            schema_version: 2,
            arch: std::env::consts::ARCH.to_string(),
            os: std::env::consts::OS.to_string(),
            logical_cpus: std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1),
            calibrated_at_unix: 0,
            chol_gflops_1t: REF_CHOL_GFLOPS_1T,
            chol_gflops_small: REF_CHOL_GFLOPS_SMALL,
            chol_scaling_gamma: REF_PARALLEL_GAMMA,
            mem_bw_gb_s: REF_MEM_BW_GB_S,
            rand_gather_melems_s: REF_RAND_GATHER_MELEMS_S,
            spmv_mnnz_s: REF_SPMV_MNNZ_S,
            aug_kernel_ratio: REF_AUG_RATIO,
            simplex_kpiv_s: REF_SIMPLEX_KPIV_S,
            kappa_chol: REF_KAPPA_CHOL,
            kappa_chol_peak: REF_KAPPA_CHOL_PEAK,
            kappa_mem: REF_KAPPA_MEM,
            kappa_mem_rand: REF_KAPPA_MEM_RAND,
            kappa_asm: REF_KAPPA_ASM,
            kappa_xo: REF_KAPPA_XO,
            omega_aug: REF_OMEGA_AUG,
            parallel_gamma: REF_PARALLEL_GAMMA,
            simplex_beta1: REF_SIMPLEX_BETA1,
            simplex_beta2: REF_SIMPLEX_BETA2,
        }
    }

    /// Derive physical cost-model parameters from raw host measurements.
    ///
    /// Every constant scales proportionally with its corresponding physical
    /// Roofline or kernel throughput ratio (clamped to safe bounds so transient
    /// OS jitter during calibration cannot produce degenerate routing).
    #[allow(clippy::too_many_arguments)]
    pub fn from_measurements(
        chol_gflops_1t: f64,
        chol_gflops_small: f64,
        chol_scaling_gamma: f64,
        mem_bw_gb_s: f64,
        rand_gather_melems_s: f64,
        spmv_mnnz_s: f64,
        aug_kernel_ratio: f64,
        simplex_kpiv_s: f64,
    ) -> Self {
        let chol_scale = (chol_gflops_1t / REF_CHOL_GFLOPS_1T).clamp(0.15, 8.0);
        let small_ratio = (chol_gflops_small / chol_gflops_1t.max(1e-6)).clamp(0.10, 1.0);
        let eta_min = (0.25 * small_ratio).clamp(0.08, 0.16);
        let mem_scale = (mem_bw_gb_s / REF_MEM_BW_GB_S).clamp(0.15, 8.0);
        let rand_scale = (rand_gather_melems_s / REF_RAND_GATHER_MELEMS_S).clamp(0.15, 8.0);
        let spmv_scale = (spmv_mnnz_s / REF_SPMV_MNNZ_S).clamp(0.15, 8.0);
        let simplex_scale = (simplex_kpiv_s / REF_SIMPLEX_KPIV_S).clamp(0.15, 8.0);
        let aug_scale = (aug_kernel_ratio / REF_AUG_RATIO).clamp(0.55, 2.0);
        let xo_scale = (spmv_scale * simplex_scale).sqrt();

        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);

        let kappa_chol = REF_CHOL_GFLOPS_1T * 1.0e9 * chol_scale * eta_min;
        let kappa_chol_peak = (REF_KAPPA_CHOL_PEAK * chol_scale).max(kappa_chol * 2.0);
        let kappa_mem = REF_KAPPA_MEM * mem_scale;
        let kappa_mem_rand = (REF_KAPPA_MEM_RAND * rand_scale).min(kappa_mem);

        Self {
            schema_version: 2,
            arch: std::env::consts::ARCH.to_string(),
            os: std::env::consts::OS.to_string(),
            logical_cpus: std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1),
            calibrated_at_unix: now,
            chol_gflops_1t,
            chol_gflops_small,
            chol_scaling_gamma: chol_scaling_gamma.clamp(0.15, 0.90),
            mem_bw_gb_s,
            rand_gather_melems_s,
            spmv_mnnz_s,
            aug_kernel_ratio,
            simplex_kpiv_s,
            kappa_chol,
            kappa_chol_peak,
            kappa_mem,
            kappa_mem_rand,
            kappa_asm: REF_KAPPA_ASM * spmv_scale,
            kappa_xo: REF_KAPPA_XO * xo_scale,
            omega_aug: (REF_OMEGA_AUG * aug_scale).clamp(1.4, 6.0),
            parallel_gamma: chol_scaling_gamma.clamp(0.15, 0.90),
            simplex_beta1: REF_SIMPLEX_BETA1 / simplex_scale,
            simplex_beta2: REF_SIMPLEX_BETA2 / (0.5 * simplex_scale + 0.5 * spmv_scale),
        }
    }

    /// Default persistent profile location: `$HOME/.config/zlp/hw_profile.json`.
    pub fn default_path() -> Option<PathBuf> {
        std::env::var_os("HOME").map(|home| {
            PathBuf::from(home)
                .join(".config")
                .join("zlp")
                .join("hw_profile.json")
        })
    }

    /// Load hardware profile with precedence:
    /// 1. Explicit `--hw-profile <path>` (hard error if unreadable)
    /// 2. `ZLP_HW_PROFILE` environment variable (soft fallback if unset)
    /// 3. Default `$HOME/.config/zlp/hw_profile.json` (if present)
    /// 4. Built-in reference profile.
    pub fn resolve(explicit_path: Option<&str>) -> Result<(Self, String), String> {
        if let Some(path) = explicit_path {
            let prof = Self::load_from_file(Path::new(path))?;
            return Ok((prof, format!("file:{path}")));
        }
        if let Ok(env_path) = std::env::var("ZLP_HW_PROFILE") {
            let trimmed = env_path.trim();
            if !trimmed.is_empty() {
                let prof = Self::load_from_file(Path::new(trimmed))?;
                return Ok((prof, format!("env:{trimmed}")));
            }
        }
        if let Some(def) = Self::default_path() {
            if def.is_file() {
                if let Ok(prof) = Self::load_from_file(&def) {
                    return Ok((prof, format!("default:{}", def.display())));
                }
            }
        }
        Ok((Self::default_reference(), "reference".to_string()))
    }

    pub fn save_to_file(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| {
                    format!("Failed to create directory {}: {e}", parent.display())
                })?;
            }
        }
        fs::write(path, self.to_json_string())
            .map_err(|e| format!("Failed to write hardware profile {}: {e}", path.display()))
    }

    pub fn load_from_file(path: &Path) -> Result<Self, String> {
        let text = fs::read_to_string(path)
            .map_err(|e| format!("Failed to read hardware profile {}: {e}", path.display()))?;
        Self::from_json_str(&text)
    }

    pub fn to_json_string(&self) -> String {
        format!(
            concat!(
                "{{\n",
                "  \"schema_version\": {},\n",
                "  \"arch\": \"{}\",\n",
                "  \"os\": \"{}\",\n",
                "  \"logical_cpus\": {},\n",
                "  \"calibrated_at_unix\": {},\n",
                "  \"chol_gflops_1t\": {:.4},\n",
                "  \"chol_gflops_small\": {:.4},\n",
                "  \"chol_scaling_gamma\": {:.4},\n",
                "  \"mem_bw_gb_s\": {:.4},\n",
                "  \"rand_gather_melems_s\": {:.4},\n",
                "  \"spmv_mnnz_s\": {:.4},\n",
                "  \"aug_kernel_ratio\": {:.4},\n",
                "  \"simplex_kpiv_s\": {:.4},\n",
                "  \"kappa_chol\": {:.6e},\n",
                "  \"kappa_chol_peak\": {:.6e},\n",
                "  \"kappa_mem\": {:.6e},\n",
                "  \"kappa_mem_rand\": {:.6e},\n",
                "  \"kappa_asm\": {:.6e},\n",
                "  \"kappa_xo\": {:.6e},\n",
                "  \"omega_aug\": {:.4},\n",
                "  \"parallel_gamma\": {:.4},\n",
                "  \"simplex_beta1\": {:.6e},\n",
                "  \"simplex_beta2\": {:.6e}\n",
                "}}\n"
            ),
            self.schema_version,
            self.arch,
            self.os,
            self.logical_cpus,
            self.calibrated_at_unix,
            self.chol_gflops_1t,
            self.chol_gflops_small,
            self.chol_scaling_gamma,
            self.mem_bw_gb_s,
            self.rand_gather_melems_s,
            self.spmv_mnnz_s,
            self.aug_kernel_ratio,
            self.simplex_kpiv_s,
            self.kappa_chol,
            self.kappa_chol_peak,
            self.kappa_mem,
            self.kappa_mem_rand,
            self.kappa_asm,
            self.kappa_xo,
            self.omega_aug,
            self.parallel_gamma,
            self.simplex_beta1,
            self.simplex_beta2,
        )
    }

    pub fn from_json_str(s: &str) -> Result<Self, String> {
        let mut p = Self::default_reference();
        let mut seen_any = false;
        let mut seen_chol_peak = false;
        let mut seen_mem_rand = false;
        for line in s.lines() {
            let trimmed = line.trim().trim_end_matches(',');
            let Some((raw_k, raw_v)) = trimmed.split_once(':') else {
                continue;
            };
            let key = raw_k.trim().trim_matches('"');
            let val = raw_v.trim().trim_matches('"');
            let parse_f64 = |v: &str| -> Result<f64, String> {
                let x = v
                    .parse::<f64>()
                    .map_err(|_| format!("Invalid float for '{key}': '{v}'"))?;
                if !x.is_finite() || x <= 0.0 {
                    return Err(format!("Non-positive or non-finite value for '{key}': '{v}'"));
                }
                Ok(x)
            };
            match key {
                "schema_version" => {
                    p.schema_version = val
                        .parse()
                        .map_err(|_| format!("Invalid schema_version: '{val}'"))?;
                    seen_any = true;
                }
                "arch" => p.arch = val.to_string(),
                "os" => p.os = val.to_string(),
                "logical_cpus" => {
                    p.logical_cpus = val
                        .parse()
                        .map_err(|_| format!("Invalid logical_cpus: '{val}'"))?;
                }
                "calibrated_at_unix" => {
                    p.calibrated_at_unix = val
                        .parse()
                        .map_err(|_| format!("Invalid calibrated_at_unix: '{val}'"))?;
                }
                "chol_gflops_1t" => {
                    p.chol_gflops_1t = parse_f64(val)?;
                    seen_any = true;
                }
                "chol_gflops_small" => p.chol_gflops_small = parse_f64(val)?,
                "chol_scaling_gamma" => p.chol_scaling_gamma = parse_f64(val)?,
                "mem_bw_gb_s" => p.mem_bw_gb_s = parse_f64(val)?,
                "rand_gather_melems_s" => p.rand_gather_melems_s = parse_f64(val)?,
                "spmv_mnnz_s" => p.spmv_mnnz_s = parse_f64(val)?,
                "aug_kernel_ratio" => p.aug_kernel_ratio = parse_f64(val)?,
                "simplex_kpiv_s" => p.simplex_kpiv_s = parse_f64(val)?,
                "kappa_chol" => {
                    p.kappa_chol = parse_f64(val)?;
                    seen_any = true;
                }
                "kappa_chol_peak" => {
                    p.kappa_chol_peak = parse_f64(val)?;
                    seen_chol_peak = true;
                }
                "kappa_mem" => p.kappa_mem = parse_f64(val)?,
                "kappa_mem_rand" => {
                    p.kappa_mem_rand = parse_f64(val)?;
                    seen_mem_rand = true;
                }
                "kappa_asm" => p.kappa_asm = parse_f64(val)?,
                "kappa_xo" => p.kappa_xo = parse_f64(val)?,
                "omega_aug" => p.omega_aug = parse_f64(val)?,
                "parallel_gamma" => p.parallel_gamma = parse_f64(val)?,
                "simplex_beta1" => p.simplex_beta1 = parse_f64(val)?,
                "simplex_beta2" => p.simplex_beta2 = parse_f64(val)?,
                _ => {}
            }
        }
        if !seen_any {
            return Err("Hardware profile JSON contained no recognized fields".into());
        }
        // Backward compatibility with v1 hardware profiles:
        if !seen_chol_peak {
            p.kappa_chol_peak = p.kappa_chol * (EFF_SPARSE_CHOL_PEAK / EFF_SPARSE_CHOL);
        }
        if !seen_mem_rand {
            p.kappa_mem_rand = p.kappa_mem * 0.30;
        }
        Ok(p)
    }

    pub fn print_report(&self, elapsed_secs: f64, saved_path: Option<&Path>) {
        println!("=== zlp Hardware Calibration Report ({elapsed_secs:.2}s) ===");
        println!(
            "Host: arch={} os={} logical_cpus={}",
            self.arch, self.os, self.logical_cpus
        );
        println!("Measured Physical Kernel Rates:");
        println!("  Dense Cholesky 512 (1T)  : {:7.2} GFLOP/s", self.chol_gflops_1t);
        println!("  Dense Cholesky  64 (1T)  : {:7.2} GFLOP/s", self.chol_gflops_small);
        println!("  Multi-thread Scaling γ   : {:7.3}", self.chol_scaling_gamma);
        println!("  Streaming Memory BW      : {:7.2} GB/s", self.mem_bw_gb_s);
        println!("  Random Gather (64 MiB)   : {:7.2} Melems/s", self.rand_gather_melems_s);
        println!("  Sparse CSC SpMV / Asm    : {:7.2} Mnnz/s", self.spmv_mnnz_s);
        println!("  Indefinite/SPD Factor    : {:7.2}x", self.aug_kernel_ratio);
        println!("  Dual Simplex Throughput  : {:7.2} kpivots/s", self.simplex_kpiv_s);
        println!("Derived Step-0 Physical Routing Constants:");
        println!(
            "  kappa_chol={:.3e}..{:.3e}  kappa_mem={:.3e} (rand={:.3e})",
            self.kappa_chol, self.kappa_chol_peak, self.kappa_mem, self.kappa_mem_rand
        );
        println!(
            "  kappa_asm={:.3e}  kappa_xo={:.3e}  omega_aug={:.2}  gamma={:.3}",
            self.kappa_asm, self.kappa_xo, self.omega_aug, self.parallel_gamma
        );
        println!(
            "  beta1={:.3e}  beta2={:.3e}",
            self.simplex_beta1, self.simplex_beta2
        );
        if let Some(p) = saved_path {
            println!("Saved hardware profile to: {}", p.display());
        }
    }
}

/// Run the full ~1.5s built-in CPU-Z-style hardware calibration suite.
pub fn run_calibration() -> (HardwareProfile, f64) {
    let total_start = Instant::now();
    let (chol_gflops_1t, chol_gflops_small, chol_scaling_gamma, aug_kernel_ratio) =
        bench_cholesky_and_lblt();
    let mem_bw_gb_s = bench_memory_bandwidth();
    let rand_gather_melems_s = bench_random_gather();
    let spmv_mnnz_s = bench_sparse_spmv();
    let simplex_kpiv_s = bench_dual_simplex();
    let profile = HardwareProfile::from_measurements(
        chol_gflops_1t,
        chol_gflops_small,
        chol_scaling_gamma,
        mem_bw_gb_s,
        rand_gather_melems_s,
        spmv_mnnz_s,
        aug_kernel_ratio,
        simplex_kpiv_s,
    );
    (profile, total_start.elapsed().as_secs_f64())
}

fn bench_cholesky_and_lblt() -> (f64, f64, f64, f64) {
    let n = 512usize;
    let base_spd = Mat::<f64>::from_fn(n, n, |i, j| {
        if i == j {
            (n as f64) + 1.0
        } else {
            let d = i.abs_diff(j) as f64;
            1.0 / (1.0 + d)
        }
    });
    let flops_per_llt = (n as f64).powi(3) / 3.0;
    let params_llt = Default::default();
    let req_llt = dense_llt::cholesky_in_place_scratch::<f64>(n, Par::Seq, params_llt);
    let mut mem = MemBuffer::new(req_llt);
    let mut work = base_spd.clone();

    // Warmup
    let _ = dense_llt::cholesky_in_place(
        work.as_mut(),
        Default::default(),
        Par::Seq,
        MemStack::new(&mut mem),
        params_llt,
    );

    let min_dur = Duration::from_millis(120);
    let mut iters = 0u64;
    let mut total_factor_secs = 0.0f64;
    while total_factor_secs < min_dur.as_secs_f64() || iters < 3 {
        work.copy_from(&base_spd);
        let t0 = Instant::now();
        let _ = dense_llt::cholesky_in_place(
            work.as_mut(),
            Default::default(),
            Par::Seq,
            MemStack::new(&mut mem),
            params_llt,
        );
        total_factor_secs += t0.elapsed().as_secs_f64();
        black_box(work[(n - 1, n - 1)]);
        iters += 1;
    }
    let t_llt_1t = total_factor_secs / (iters as f64);
    let chol_gflops_1t = (flops_per_llt / t_llt_1t) / 1e9;

    // Small-panel dense Cholesky (64x64) measuring narrow-front L1/L2 efficiency.
    let ns = 64usize;
    let base_small = Mat::<f64>::from_fn(ns, ns, |i, j| {
        if i == j {
            (ns as f64) + 1.0
        } else {
            1.0 / (1.0 + i.abs_diff(j) as f64)
        }
    });
    let flops_small = (ns as f64).powi(3) / 3.0;
    let req_small = dense_llt::cholesky_in_place_scratch::<f64>(ns, Par::Seq, params_llt);
    let mut mem_small = MemBuffer::new(req_small);
    let mut work_small = base_small.clone();
    let mut small_iters = 0u64;
    let mut small_secs = 0.0f64;
    while small_secs < 0.04 || small_iters < 50 {
        work_small.copy_from(&base_small);
        let t0 = Instant::now();
        let _ = dense_llt::cholesky_in_place(
            work_small.as_mut(),
            Default::default(),
            Par::Seq,
            MemStack::new(&mut mem_small),
            params_llt,
        );
        small_secs += t0.elapsed().as_secs_f64();
        black_box(work_small[(ns - 1, ns - 1)]);
        small_iters += 1;
    }
    let chol_gflops_small = ((flops_small * (small_iters as f64)) / small_secs.max(1e-9)) / 1e9;

    // Multi-thread scaling exponent (1T vs 4T on 1024x1024 so thread dispatch overhead is negligible)
    let cpus = std::thread::available_parallelism()
        .map(|c| c.get())
        .unwrap_or(1);
    let gamma = if cpus >= 4 {
        let np = 1536usize;
        let base_par = Mat::<f64>::from_fn(np, np, |i, j| {
            if i == j {
                (np as f64) + 1.0
            } else {
                1.0 / (1.0 + i.abs_diff(j) as f64)
            }
        });
        let p = 4usize;
        let par = Par::rayon(p);
        let req_1t = dense_llt::cholesky_in_place_scratch::<f64>(np, Par::Seq, params_llt);
        let req_par = dense_llt::cholesky_in_place_scratch::<f64>(np, par, params_llt);
        let mut mem_1t = MemBuffer::new(req_1t);
        let mut mem_par = MemBuffer::new(req_par);
        let mut work_par = base_par.clone();

        // Warmup 1T
        let _ = dense_llt::cholesky_in_place(
            work_par.as_mut(),
            Default::default(),
            Par::Seq,
            MemStack::new(&mut mem_1t),
            params_llt,
        );
        let mut seq_secs = 0.0f64;
        for _ in 0..3 {
            work_par.copy_from(&base_par);
            let t0 = Instant::now();
            let _ = dense_llt::cholesky_in_place(
                work_par.as_mut(),
                Default::default(),
                Par::Seq,
                MemStack::new(&mut mem_1t),
                params_llt,
            );
            seq_secs += t0.elapsed().as_secs_f64();
            black_box(work_par[(np - 1, np - 1)]);
        }

        let mut par_secs = 0.0f64;
        if let Ok(pool) = rayon::ThreadPoolBuilder::new().num_threads(p).build() {
            pool.install(|| {
                // Warmup 4T inside the pool so thread wake-up / NUMA faults are excluded.
                work_par.copy_from(&base_par);
                let _ = dense_llt::cholesky_in_place(
                    work_par.as_mut(),
                    Default::default(),
                    par,
                    MemStack::new(&mut mem_par),
                    params_llt,
                );
                for _ in 0..3 {
                    work_par.copy_from(&base_par);
                    let t0 = Instant::now();
                    let _ = dense_llt::cholesky_in_place(
                        work_par.as_mut(),
                        Default::default(),
                        par,
                        MemStack::new(&mut mem_par),
                        params_llt,
                    );
                    par_secs += t0.elapsed().as_secs_f64();
                    black_box(work_par[(np - 1, np - 1)]);
                }
            });
        } else {
            par_secs = seq_secs;
        }
        let speedup = (seq_secs / par_secs.max(1e-9)).max(1.0);
        (speedup.ln() / (p as f64).ln()).clamp(0.15, 0.90)
    } else {
        REF_PARALLEL_GAMMA
    };

    // Indefinite LBL^T (Bunch-Kaufman pivoting) vs SPD LL^T ratio
    let base_indef = Mat::<f64>::from_fn(n, n, |i, j| {
        if i == j {
            if i % 2 == 0 { 2.0 } else { -2.0 }
        } else {
            let d = i.abs_diff(j) as f64;
            1.0 / (1.0 + d)
        }
    });
    let params_lblt = Default::default();
    let req_lblt = dense_lblt::cholesky_in_place_scratch::<usize, f64>(n, Par::Seq, params_lblt);
    let mut mem_lblt = MemBuffer::new(req_lblt);
    let mut subdiag = Diag::<f64>::zeros(n);
    let mut perm_fwd = vec![0usize; n];
    let mut perm_inv = vec![0usize; n];
    let mut lblt_samples = Vec::with_capacity(5);
    for _ in 0..5 {
        work.copy_from(&base_indef);
        let t0 = Instant::now();
        let _ = dense_lblt::cholesky_in_place(
            work.as_mut(),
            subdiag.as_mut(),
            &mut perm_fwd,
            &mut perm_inv,
            Par::Seq,
            MemStack::new(&mut mem_lblt),
            params_lblt,
        );
        lblt_samples.push(t0.elapsed().as_secs_f64());
        black_box(work[(n - 1, n - 1)]);
    }
    lblt_samples.sort_by(|a, b| a.total_cmp(b));
    let t_lblt_1t = lblt_samples[lblt_samples.len() / 2];
    let aug_ratio = (t_lblt_1t / t_llt_1t.max(1e-9)).clamp(1.0, 10.0);

    (chol_gflops_1t, chol_gflops_small, gamma, aug_ratio)
}

fn bench_random_gather() -> f64 {
    // 64 MiB f64 table (exceeding both Xeon 35.75 MiB L3 and Apple 24 MiB SLC)
    // with light data-dependent indexing to measure true DRAM random-gather rate
    // typical of simplicial sparse Cholesky (I_front < 30).
    let table_len = 8 * 1024 * 1024usize;
    let mask = table_len - 1;
    let data: Vec<f64> = (0..table_len).map(|i| ((i % 1021) as f64) * 1e-3 + 1.0).collect();
    let idx_len = 256 * 1024usize;
    let mut idx = Vec::with_capacity(idx_len);
    let mut state = 0xA076_1D64_78BD_642Fu64;
    for _ in 0..idx_len {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        idx.push(((state >> 20) as usize) & mask);
    }
    let t0 = Instant::now();
    let mut sweeps = 0u64;
    let mut acc = 0.0f64;
    let mut dep = 0usize;
    while t0.elapsed() < Duration::from_millis(80) || sweeps < 4 {
        for &k in &idx {
            let v = data[(k ^ dep) & mask];
            acc += v;
            dep = (v.to_bits() as usize) & 0xFF;
        }
        black_box(acc);
        sweeps += 1;
    }
    let secs = t0.elapsed().as_secs_f64().max(1e-9);
    ((idx_len as f64) * (sweeps as f64)) / secs / 1e6
}

fn bench_memory_bandwidth() -> f64 {
    // Two 16 MiB f64 vectors (32 MiB working set) to measure L3/DRAM streaming BW.
    let len = 2 * 1024 * 1024;
    let x: Vec<f64> = (0..len).map(|i| (i as f64) * 1.0001e-6).collect();
    let mut y: Vec<f64> = vec![1.0; len];
    let bytes_per_sweep = (len * 8 * 3) as f64; // read x, read y, write y
    let t0 = Instant::now();
    let mut sweeps = 0u64;
    while t0.elapsed() < Duration::from_millis(120) || sweeps < 4 {
        let a = 1.000_001;
        let b = 0.999_999;
        for i in 0..len {
            y[i] = a * x[i] + b * y[i];
        }
        black_box(y[len - 1]);
        sweeps += 1;
    }
    let secs = t0.elapsed().as_secs_f64().max(1e-9);
    (bytes_per_sweep * (sweeps as f64)) / secs / 1e9
}

fn bench_sparse_spmv() -> f64 {
    // Deterministic pseudo-random CSC matrix: 20k x 40k, 10 nnz/col (400k nnz).
    let rows = 20_000usize;
    let cols = 40_000usize;
    let deg = 10usize;
    let nnz = cols * deg;
    let mut col_start = Vec::with_capacity(cols + 1);
    let mut row_idx = Vec::with_capacity(nnz);
    let mut vals = Vec::with_capacity(nnz);
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    col_start.push(0);
    for _ in 0..cols {
        for _ in 0..deg {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            row_idx.push((state as usize) % rows);
            vals.push(((state & 0xFF) as f64) * 0.01 - 1.28);
        }
        col_start.push(row_idx.len());
    }
    let x: Vec<f64> = (0..cols).map(|j| ((j % 97) as f64) * 0.01).collect();
    let mut y = vec![0.0f64; rows];

    let t0 = Instant::now();
    let mut sweeps = 0u64;
    while t0.elapsed() < Duration::from_millis(120) || sweeps < 5 {
        y.fill(0.0);
        for j in 0..cols {
            let xj = x[j];
            for k in col_start[j]..col_start[j + 1] {
                y[row_idx[k]] += vals[k] * xj;
            }
        }
        black_box(y[rows - 1]);
        sweeps += 1;
    }
    let secs = t0.elapsed().as_secs_f64().max(1e-9);
    ((nnz as f64) * (sweeps as f64)) / secs / 1e6
}

fn bench_dual_simplex() -> f64 {
    // Deterministic sparse LP (300 x 750, ~3000 nnz) exercising real Markowitz LU,
    // Forrest-Tomlin updates, hypersparse FTRAN/BTRAN, and DSE pricing.
    let rows = 300usize;
    let cols = 750usize;
    let mut col_starts = Vec::with_capacity(cols + 1);
    let mut row_indices = Vec::with_capacity(cols * 4);
    let mut values = Vec::with_capacity(cols * 4);
    let mut obj = Vec::with_capacity(cols);
    let mut state = 0xD1B5_4A32_D192_ED03u64;
    col_starts.push(0);
    for j in 0..cols {
        let mut rlist = [0usize; 4];
        for slot in &mut rlist {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            *slot = ((state >> 32) as usize) % rows;
        }
        rlist.sort_unstable();
        let mut prev = usize::MAX;
        for &r in &rlist {
            if r != prev {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                let v = 0.5 + (((state >> 40) & 0xFF) as f64) / 255.0;
                row_indices.push(r);
                values.push(v);
                prev = r;
            }
        }
        col_starts.push(row_indices.len());
        obj.push(-1.0 - ((j % 29) as f64) * 0.15);
    }
    let lp = LpModel {
        name: "zlp_cal_simplex".to_string(),
        num_row: rows,
        num_col: cols,
        obj_offset: 0.0,
        col_cost: obj,
        col_lb: vec![0.0; cols],
        col_ub: vec![10.0; cols],
        col_is_int: vec![false; cols],
        row_lb: vec![-1e30; rows],
        row_ub: vec![12.0; rows],
        a_start: col_starts,
        a_index: row_indices,
        a_value: values,
    };
    let opts = DualSimplexOptions {
        method: SimplexMethod::Dual,
        enable_scaling: true,
        max_iter: 100_000,
        ..Default::default()
    };

    let t0 = Instant::now();
    let mut total_iters = 0u64;
    let mut runs = 0u64;
    while t0.elapsed() < Duration::from_millis(150) || runs < 2 {
        let res = solve_lp(&lp, &opts);
        total_iters += res.iterations.max(1) as u64;
        black_box(res.objective);
        runs += 1;
    }
    let secs = t0.elapsed().as_secs_f64().max(1e-9);
    (total_iters as f64) / secs / 1e3
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_roundtrip_preserves_profile() {
        let p = HardwareProfile::from_measurements(22.5, 9.0, 0.58, 48.0, 95.0, 310.0, 2.4, 24.0);
        let json = p.to_json_string();
        let parsed = HardwareProfile::from_json_str(&json).unwrap();
        assert_eq!(parsed.schema_version, 2);
        assert!((parsed.kappa_chol - p.kappa_chol).abs() / p.kappa_chol < 1e-4);
        assert!((parsed.kappa_chol_peak - p.kappa_chol_peak).abs() / p.kappa_chol_peak < 1e-4);
        assert!((parsed.kappa_mem_rand - p.kappa_mem_rand).abs() / p.kappa_mem_rand < 1e-4);
        assert!((parsed.simplex_beta1 - p.simplex_beta1).abs() / p.simplex_beta1 < 1e-4);
        assert!((parsed.omega_aug - p.omega_aug).abs() < 1e-3);
    }

    #[test]
    fn reference_measurements_match_verified_constants() {
        let p = HardwareProfile::from_measurements(
            REF_CHOL_GFLOPS_1T,
            REF_CHOL_GFLOPS_SMALL,
            REF_PARALLEL_GAMMA,
            REF_MEM_BW_GB_S,
            REF_RAND_GATHER_MELEMS_S,
            REF_SPMV_MNNZ_S,
            REF_AUG_RATIO,
            REF_SIMPLEX_KPIV_S,
        );
        assert!((p.kappa_chol - REF_KAPPA_CHOL).abs() < 1e-3);
        assert!((p.kappa_chol_peak - REF_KAPPA_CHOL_PEAK).abs() < 1e-3);
        assert!((p.kappa_mem - REF_KAPPA_MEM).abs() < 1e-3);
        assert!((p.kappa_mem_rand - REF_KAPPA_MEM_RAND).abs() < 1e-3);
        assert!((p.kappa_asm - REF_KAPPA_ASM).abs() < 1e-3);
        assert!((p.kappa_xo - REF_KAPPA_XO).abs() < 1e-3);
        assert!((p.omega_aug - REF_OMEGA_AUG).abs() < 1e-6);
        assert!((p.simplex_beta1 - REF_SIMPLEX_BETA1).abs() < 1e-12);
        assert!((p.simplex_beta2 - REF_SIMPLEX_BETA2).abs() < 1e-12);
    }
}
