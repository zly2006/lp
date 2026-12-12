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

//! Built-in hardware detection (`Intel`/`AMD`/`Apple`) and micro-benchmark
//! calibration (`zlp --calibrate`) for Step-0 Roofline LP algorithm routing.

use faer::diag::Diag;
use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::cholesky::{lblt::factor as dense_lblt, llt::factor as dense_llt};
use faer::{Mat, Par};
use serde::{Deserialize, Serialize};
use std::fs;
use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::sync::{LazyLock, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use zlp_io::mps::LpModel;
use zlp_simplex::simplex::{DualSimplexOptions, SimplexMethod, solve_lp};

/// Reference x86_64 server baseline (Intel Xeon Gold 6230R @ 2.10 GHz).
const REF_CHOL_GFLOPS_1T: f64 = 45.0;
const REF_CHOL_GFLOPS_SMALL: f64 = 18.0;
const REF_MEM_BW_GB_S: f64 = 24.3;
const REF_RAND_GATHER_MELEMS_S: f64 = 10.0;
const REF_SPMV_MNNZ_S: f64 = 779.0;
const REF_AUG_RATIO: f64 = 3.05;
const REF_SIMPLEX_KPIV_S: f64 = 23.4;

const EFF_SPARSE_CHOL: f64 = 0.10;
const EFF_SPARSE_CHOL_PEAK: f64 = 0.55;
const EFF_SPARSE_BW: f64 = 0.012;
const EFF_SPARSE_RAND: f64 = 1.0;
const EFF_KKT_ASM: f64 = 0.08;
const EFF_AUG_PIVOT: f64 = 0.80;

const REF_KAPPA_CHOL: f64 = REF_CHOL_GFLOPS_1T * 1.0e9 * EFF_SPARSE_CHOL;
const REF_KAPPA_CHOL_PEAK: f64 = REF_CHOL_GFLOPS_1T * 1.0e9 * EFF_SPARSE_CHOL_PEAK;
const REF_KAPPA_MEM: f64 = (REF_MEM_BW_GB_S * 1.0e9 / 8.0) * EFF_SPARSE_BW;
const REF_KAPPA_MEM_RAND: f64 = REF_RAND_GATHER_MELEMS_S * 1.0e6 * EFF_SPARSE_RAND;
const REF_KAPPA_ASM: f64 = REF_SPMV_MNNZ_S * 1.0e6 * EFF_KKT_ASM;
const REF_KAPPA_XO: f64 = 1.5e5;
const REF_OMEGA_AUG: f64 = REF_AUG_RATIO * EFF_AUG_PIVOT;
const REF_PARALLEL_GAMMA: f64 = 0.55;
const REF_SIMPLEX_BETA1: f64 = 0.7e-5;
const REF_SIMPLEX_BETA2: f64 = 4.0e-6;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum CpuVendor {
    Intel,
    Amd,
    Apple,
    #[default]
    Other,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CpuInfo {
    pub vendor: CpuVendor,
    pub brand: String,
    pub arch: String,
    pub logical_cpus: usize,
    pub has_avx2: bool,
    pub has_avx512: bool,
    pub has_avx512_bf16: bool,
}

impl CpuInfo {
    /// Detect host CPU vendor, brand string, and SIMD capabilities via CPUID / OS probes.
    pub fn detect() -> &'static Self {
        static DETECTED: LazyLock<CpuInfo> = LazyLock::new(CpuInfo::detect_uncached);
        &DETECTED
    }

    fn detect_uncached() -> Self {
        let logical_cpus = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        #[cfg(target_arch = "x86_64")]
        {
            let (vendor, brand) = detect_x86_cpuid_strings();
            Self {
                vendor,
                brand,
                arch: std::env::consts::ARCH.to_string(),
                logical_cpus,
                has_avx2: std::is_x86_feature_detected!("avx2"),
                has_avx512: std::is_x86_feature_detected!("avx512f")
                    && std::is_x86_feature_detected!("avx512bw")
                    && std::is_x86_feature_detected!("avx512dq")
                    && std::is_x86_feature_detected!("avx512vl"),
                has_avx512_bf16: std::is_x86_feature_detected!("avx512bf16"),
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let vendor = if cfg!(target_os = "macos") && cfg!(target_arch = "aarch64") {
                CpuVendor::Apple
            } else {
                CpuVendor::Other
            };
            Self {
                vendor,
                brand: format!("{}-{}", std::env::consts::ARCH, std::env::consts::OS),
                arch: std::env::consts::ARCH.to_string(),
                logical_cpus,
                has_avx2: false,
                has_avx512: false,
                has_avx512_bf16: false,
            }
        }
    }

    /// True on AMD Zen 4 / Zen 5 processors (full AVX-512 without Intel downclock penalty).
    pub fn is_amd_avx512(&self) -> bool {
        self.vendor == CpuVendor::Amd && self.has_avx512
    }
}

#[cfg(target_arch = "x86_64")]
fn detect_x86_cpuid_strings() -> (CpuVendor, String) {
    let cpuid = raw_cpuid::CpuId::new();
    let vendor_info = cpuid.get_vendor_info();
    let vendor_str = vendor_info.as_ref().map(|v| v.as_str()).unwrap_or("");
    let vendor = match vendor_str {
        "GenuineIntel" => CpuVendor::Intel,
        "AuthenticAMD" => CpuVendor::Amd,
        _ => CpuVendor::Other,
    };
    let brand = cpuid
        .get_processor_brand_string()
        .map(|b| b.as_str().to_string())
        .unwrap_or_else(|| vendor_str.to_string());
    (vendor, brand)
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default = "HardwareProfile::default_reference")]
pub struct HardwareProfile {
    pub schema_version: u32,
    pub arch: String,
    pub os: String,
    pub cpu_vendor: CpuVendor,
    pub cpu_brand: String,
    pub has_avx512: bool,
    pub logical_cpus: usize,
    pub calibrated_at_unix: u64,
    pub chol_gflops_1t: f64,
    pub chol_gflops_small: f64,
    pub chol_scaling_gamma: f64,
    pub mem_bw_gb_s: f64,
    pub rand_gather_melems_s: f64,
    pub spmv_mnnz_s: f64,
    pub aug_kernel_ratio: f64,
    pub simplex_kpiv_s: f64,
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
    /// Conservative reference profile matching verified Xeon 6230R baseline.
    pub fn default_reference() -> Self {
        let cpu = CpuInfo::detect();
        Self {
            schema_version: 2,
            arch: cpu.arch.clone(),
            os: std::env::consts::OS.to_string(),
            cpu_vendor: cpu.vendor,
            cpu_brand: cpu.brand.clone(),
            has_avx512: cpu.has_avx512,
            logical_cpus: cpu.logical_cpus,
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

    /// Host-aware default profile using detected Intel/AMD/Apple characteristics
    /// when no calibrated JSON profile is loaded.
    pub fn detect_default() -> Self {
        let cpu = CpuInfo::detect();
        if cpu.is_amd_avx512() {
            // Verified AMD Zen 4/5 AVX-512 empirical defaults (higher 512-bit FMA,
            // DDR5 bandwidth, SpMV, parallel Cholesky scaling gamma=0.73, and
            // lower indefinite pivoting overhead).
            let mut p = Self::from_measurements(82.0, 21.0, 0.73, 62.0, 12.0, 2100.0, 1.95, 53.0);
            p.calibrated_at_unix = 0;
            p
        } else {
            Self::default_reference()
        }
    }

    /// Derive physical Step-0 cost-model constants from measured host kernel rates.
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
        let cpu = CpuInfo::detect();
        let chol_scale = (chol_gflops_1t / REF_CHOL_GFLOPS_1T).clamp(0.15, 8.0);
        let small_ratio = (chol_gflops_small / chol_gflops_1t.max(1e-6)).clamp(0.10, 1.0);
        let eta_min = (0.25 * small_ratio).clamp(0.08, 0.16);
        let mem_scale = (mem_bw_gb_s / REF_MEM_BW_GB_S).clamp(0.15, 8.0);
        let rand_scale = (rand_gather_melems_s / REF_RAND_GATHER_MELEMS_S).clamp(0.15, 8.0);
        let spmv_scale = (spmv_mnnz_s / REF_SPMV_MNNZ_S).clamp(0.15, 8.0);
        let simplex_scale = (simplex_kpiv_s / REF_SIMPLEX_KPIV_S).clamp(0.15, 8.0);
        let aug_scale = (aug_kernel_ratio / REF_AUG_RATIO).clamp(0.55, 2.0);
        let xo_scale = (spmv_scale * simplex_scale).sqrt();
        let gamma = chol_scaling_gamma.clamp(0.15, 0.90);
        let kappa_chol = REF_CHOL_GFLOPS_1T * 1.0e9 * chol_scale * eta_min;
        let kappa_chol_peak = (REF_KAPPA_CHOL_PEAK * chol_scale).max(kappa_chol * 2.0);
        let kappa_mem = REF_KAPPA_MEM * mem_scale;
        let kappa_mem_rand = (REF_KAPPA_MEM_RAND * rand_scale).min(kappa_mem);
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        Self {
            schema_version: 2,
            arch: cpu.arch.clone(),
            os: std::env::consts::OS.to_string(),
            cpu_vendor: cpu.vendor,
            cpu_brand: cpu.brand.clone(),
            has_avx512: cpu.has_avx512,
            logical_cpus: cpu.logical_cpus,
            calibrated_at_unix: now,
            chol_gflops_1t,
            chol_gflops_small,
            chol_scaling_gamma: gamma,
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
            parallel_gamma: gamma,
            simplex_beta1: REF_SIMPLEX_BETA1 / simplex_scale,
            simplex_beta2: REF_SIMPLEX_BETA2 / (0.5 * simplex_scale + 0.5 * spmv_scale),
        }
    }

    pub fn default_path() -> Option<PathBuf> {
        std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config/zlp/hw_profile.json"))
    }

    pub fn resolve(explicit_path: Option<&str>) -> Result<(Self, String), String> {
        if let Some(path) = explicit_path {
            return Ok((
                Self::load_from_file(Path::new(path))?,
                format!("file:{path}"),
            ));
        }
        if let Ok(env_path) = std::env::var("ZLP_HW_PROFILE") {
            let trimmed = env_path.trim();
            if !trimmed.is_empty() {
                return Ok((
                    Self::load_from_file(Path::new(trimmed))?,
                    format!("env:{trimmed}"),
                ));
            }
        }
        if let Some(def) = Self::default_path().filter(|p| p.is_file())
            && let Ok(prof) = Self::load_from_file(&def)
        {
            return Ok((prof, format!("default:{}", def.display())));
        }
        Ok((Self::detect_default(), "detected-default".to_string()))
    }

    pub fn save_to_file(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent)
                .map_err(|e| format!("Failed to create directory {}: {e}", parent.display()))?;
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
        let mut s = serde_json::to_string_pretty(self)
            .expect("HardwareProfile JSON serialization cannot fail");
        s.push('\n');
        s
    }

    pub fn from_json_str(s: &str) -> Result<Self, String> {
        let raw: serde_json::Value =
            serde_json::from_str(s).map_err(|e| format!("Invalid hardware profile JSON: {e}"))?;
        let obj = raw
            .as_object()
            .ok_or_else(|| "Hardware profile JSON must be a JSON object".to_string())?;
        if !["schema_version", "chol_gflops_1t", "kappa_chol"]
            .iter()
            .any(|k| obj.contains_key(*k))
        {
            return Err("Hardware profile JSON contained no recognized fields".into());
        }
        let has_peak = obj.contains_key("kappa_chol_peak");
        let has_rand = obj.contains_key("kappa_mem_rand");
        let mut p: Self = serde_json::from_value(raw)
            .map_err(|e| format!("Failed to deserialize hardware profile: {e}"))?;
        if !has_peak {
            p.kappa_chol_peak = p.kappa_chol * (EFF_SPARSE_CHOL_PEAK / EFF_SPARSE_CHOL);
        }
        if !has_rand {
            p.kappa_mem_rand = p.kappa_mem * 0.30;
        }
        p.validate()?;
        Ok(p)
    }

    fn validate(&self) -> Result<(), String> {
        for (name, val) in [
            ("chol_gflops_1t", self.chol_gflops_1t),
            ("chol_gflops_small", self.chol_gflops_small),
            ("chol_scaling_gamma", self.chol_scaling_gamma),
            ("mem_bw_gb_s", self.mem_bw_gb_s),
            ("rand_gather_melems_s", self.rand_gather_melems_s),
            ("spmv_mnnz_s", self.spmv_mnnz_s),
            ("aug_kernel_ratio", self.aug_kernel_ratio),
            ("simplex_kpiv_s", self.simplex_kpiv_s),
            ("kappa_chol", self.kappa_chol),
            ("kappa_chol_peak", self.kappa_chol_peak),
            ("kappa_mem", self.kappa_mem),
            ("kappa_mem_rand", self.kappa_mem_rand),
            ("kappa_asm", self.kappa_asm),
            ("kappa_xo", self.kappa_xo),
            ("omega_aug", self.omega_aug),
            ("parallel_gamma", self.parallel_gamma),
            ("simplex_beta1", self.simplex_beta1),
            ("simplex_beta2", self.simplex_beta2),
        ] {
            if !val.is_finite() || val <= 0.0 {
                return Err(format!(
                    "Non-positive or non-finite value for '{name}': {val}"
                ));
            }
        }
        Ok(())
    }

    pub fn print_report(&self, elapsed_secs: f64, saved_path: Option<&Path>) {
        println!(
            "=== zlp Hardware Calibration Report ({elapsed_secs:.2}s) ===\n\
             Build: {}\n\
             Host: vendor={:?} brand=\"{}\" arch={} os={} avx512={} logical_cpus={}\n\
             Measured Physical Kernel Rates:\n\
               Dense Cholesky 512 (1T)  : {:7.2} GFLOP/s\n\
               Dense Cholesky  64 (1T)  : {:7.2} GFLOP/s\n\
               Multi-thread Scaling γ   : {:7.3}\n\
               Streaming Memory BW      : {:7.2} GB/s\n\
               Random Gather (128 MiB)  : {:7.2} Melems/s\n\
               Sparse CSC SpMV / Asm    : {:7.2} Mnnz/s\n\
               Indefinite/SPD Factor    : {:7.2}x\n\
               Dual Simplex Throughput  : {:7.2} kpivots/s\n\
             Derived Step-0 Physical Routing Constants:\n\
               kappa_chol={:.3e}..{:.3e}  kappa_mem={:.3e} (rand={:.3e})\n\
               kappa_asm={:.3e}  kappa_xo={:.3e}  omega_aug={:.2}  gamma={:.3}\n\
               beta1={:.3e}  beta2={:.3e}",
            crate::VERSION_LINE,
            self.cpu_vendor,
            self.cpu_brand,
            self.arch,
            self.os,
            self.has_avx512,
            self.logical_cpus,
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
        );
        if let Some(p) = saved_path {
            println!("Saved hardware profile to: {}", p.display());
        }
    }
}

/// Process-wide active hardware profile (lazily initialized via host CPU detection).
static ACTIVE_HW_PROFILE: OnceLock<HardwareProfile> = OnceLock::new();

pub fn active_hw_profile() -> &'static HardwareProfile {
    ACTIVE_HW_PROFILE.get_or_init(HardwareProfile::detect_default)
}

pub fn set_active_hw_profile(profile: HardwareProfile) {
    let _ = ACTIVE_HW_PROFILE.set(profile);
}

/// Run the built-in ~1.5s hardware calibration micro-benchmark suite.
pub fn run_calibration() -> (HardwareProfile, f64) {
    let total_start = Instant::now();
    let (chol_1t, chol_small, gamma, aug_ratio) = bench_cholesky_and_lblt();
    let profile = HardwareProfile::from_measurements(
        chol_1t,
        chol_small,
        gamma,
        bench_memory_bandwidth(),
        bench_random_gather(),
        bench_sparse_spmv(),
        aug_ratio,
        bench_dual_simplex(),
    );
    (profile, total_start.elapsed().as_secs_f64())
}

fn make_spd_mat(n: usize) -> Mat<f64> {
    let inv: Vec<f64> = (0..n).map(|d| 1.0 / (1.0 + d as f64)).collect();
    let diag = (n as f64) + 1.0;
    Mat::from_fn(n, n, |i, j| if i == j { diag } else { inv[i.abs_diff(j)] })
}

/// Choose a dense Cholesky dimension `np` (multiple of 64 in `1536..=3584`)
/// from the measured 1T Cholesky throughput so 1T factorization takes ~100 ms,
/// keeping 4T Rayon/OS scheduling jitter negligible when measuring `gamma`.
fn adaptive_gamma_matrix_dim(chol_gflops_1t: f64) -> usize {
    let target_flops = chol_gflops_1t.max(1.0) * 1.0e9 * 0.10;
    let raw = (3.0 * target_flops).cbrt().round() as usize;
    let rounded = ((raw + 32) / 64) * 64;
    rounded.clamp(1536, 3584)
}

fn time_llt_1t(n: usize, min_secs: f64, min_iters: u64) -> (f64, f64) {
    let base = make_spd_mat(n);
    let params = Default::default();
    let mut mem = MemBuffer::new(dense_llt::cholesky_in_place_scratch::<f64>(
        n,
        Par::Seq,
        params,
    ));
    let mut work = base.clone();
    let _ = dense_llt::cholesky_in_place(
        work.as_mut(),
        Default::default(),
        Par::Seq,
        MemStack::new(&mut mem),
        params,
    );
    let (mut iters, mut secs) = (0u64, 0.0f64);
    while secs < min_secs || iters < min_iters {
        work.copy_from(&base);
        let t0 = Instant::now();
        let _ = dense_llt::cholesky_in_place(
            work.as_mut(),
            Default::default(),
            Par::Seq,
            MemStack::new(&mut mem),
            params,
        );
        secs += t0.elapsed().as_secs_f64();
        black_box(work[(n - 1, n - 1)]);
        iters += 1;
    }
    let avg = secs / iters as f64;
    (((n as f64).powi(3) / 3.0) / avg.max(1e-9) / 1e9, avg)
}

fn bench_cholesky_and_lblt() -> (f64, f64, f64, f64) {
    let (chol_1t, t_llt_1t) = time_llt_1t(512, 0.12, 3);
    let (chol_small, _) = time_llt_1t(64, 0.04, 50);

    let cpus = CpuInfo::detect().logical_cpus;
    let gamma = if cpus >= 4 {
        let np = adaptive_gamma_matrix_dim(chol_1t);
        let base = make_spd_mat(np);
        let params = Default::default();
        let t_par = |par: Par| {
            let mut mem =
                MemBuffer::new(dense_llt::cholesky_in_place_scratch::<f64>(np, par, params));
            let mut w = base.clone();
            // 1 warmup factorization to prime caches and Rayon worker pool.
            let _ = dense_llt::cholesky_in_place(
                w.as_mut(),
                Default::default(),
                par,
                MemStack::new(&mut mem),
                params,
            );
            let mut samples = [0.0f64; 3];
            for slot in &mut samples {
                w.copy_from(&base);
                let t0 = Instant::now();
                let _ = dense_llt::cholesky_in_place(
                    w.as_mut(),
                    Default::default(),
                    par,
                    MemStack::new(&mut mem),
                    params,
                );
                *slot = t0.elapsed().as_secs_f64();
                black_box(w[(np - 1, np - 1)]);
            }
            samples.sort_by(f64::total_cmp);
            samples[1]
        };
        let t1 = t_par(Par::Seq);
        let t4 = crate::portfolio::run_in_cached_pool(4, || t_par(Par::rayon(4)));
        let sp = (t1 / t4.max(1e-9)).clamp(1.05, 4.0);
        (sp.ln() / 4.0f64.ln()).clamp(0.15, 0.90)
    } else {
        REF_PARALLEL_GAMMA
    };

    let n = 512usize;
    let base_indef = Mat::<f64>::from_fn(n, n, |i, j| {
        if i == j {
            if i % 2 == 0 { 2.0 } else { -2.0 }
        } else {
            1.0 / (1.0 + i.abs_diff(j) as f64)
        }
    });
    let params = Default::default();
    let mut mem = MemBuffer::new(dense_lblt::cholesky_in_place_scratch::<usize, f64>(
        n,
        Par::Seq,
        params,
    ));
    let mut work = base_indef.clone();
    let mut subdiag = Diag::<f64>::zeros(n);
    let (mut pf, mut pi) = (vec![0usize; n], vec![0usize; n]);
    let mut samples = [0.0f64; 5];
    for slot in &mut samples {
        work.copy_from(&base_indef);
        let t0 = Instant::now();
        let _ = dense_lblt::cholesky_in_place(
            work.as_mut(),
            subdiag.as_mut(),
            &mut pf,
            &mut pi,
            Par::Seq,
            MemStack::new(&mut mem),
            params,
        );
        *slot = t0.elapsed().as_secs_f64();
        black_box(work[(n - 1, n - 1)]);
    }
    samples.sort_by(f64::total_cmp);
    let aug_ratio = (samples[2] / t_llt_1t.max(1e-9)).clamp(1.0, 10.0);
    (chol_1t, chol_small, gamma, aug_ratio)
}

const RAND_GATHER_BITS: u32 = 24;
const RAND_GATHER_LEN: usize = 1 << RAND_GATHER_BITS; // 16,777,216 u64 = 128 MiB
const RAND_GATHER_MASK: usize = RAND_GATHER_LEN - 1;
const PERM_M1: usize = 0x9E_3779; // odd 24-bit golden-ratio multiplier
const PERM_M2: usize = 0x85_EBCB; // odd 24-bit Murmur-style multiplier

/// Modular multiplicative inverse of an odd integer modulo `2^24` (Newton iteration).
const fn inv_mod_2_24(a: usize) -> usize {
    let mut inv = 1usize;
    let mut k = 0;
    while k < 5 {
        inv = inv.wrapping_mul(2usize.wrapping_sub(a.wrapping_mul(inv))) & RAND_GATHER_MASK;
        k += 1;
    }
    inv
}

const PERM_M1_INV: usize = inv_mod_2_24(PERM_M1);
const PERM_M2_INV: usize = inv_mod_2_24(PERM_M2);

const _: () = assert!((PERM_M1.wrapping_mul(PERM_M1_INV)) & RAND_GATHER_MASK == 1);
const _: () = assert!((PERM_M2.wrapping_mul(PERM_M2_INV)) & RAND_GATHER_MASK == 1);

/// Full-avalanche invertible 24-bit bijection on `0..2^24`.
#[inline]
const fn permute_24(mut x: usize) -> usize {
    x &= RAND_GATHER_MASK;
    x = (x ^ (x >> 12)) & RAND_GATHER_MASK;
    x = x.wrapping_mul(PERM_M1) & RAND_GATHER_MASK;
    x = (x ^ (x >> 12)) & RAND_GATHER_MASK;
    x = x.wrapping_mul(PERM_M2) & RAND_GATHER_MASK;
    (x ^ (x >> 12)) & RAND_GATHER_MASK
}

/// Exact inverse of [`permute_24`]: `inv_permute_24(permute_24(x)) == x` for all `x < 2^24`.
#[inline]
const fn inv_permute_24(mut x: usize) -> usize {
    x &= RAND_GATHER_MASK;
    x = (x ^ (x >> 12)) & RAND_GATHER_MASK;
    x = x.wrapping_mul(PERM_M2_INV) & RAND_GATHER_MASK;
    x = (x ^ (x >> 12)) & RAND_GATHER_MASK;
    x = x.wrapping_mul(PERM_M1_INV) & RAND_GATHER_MASK;
    (x ^ (x >> 12)) & RAND_GATHER_MASK
}

fn bench_random_gather() -> f64 {
    // 128 MiB table (16,777,216 u64 = 2^24 entries) initialized sequentially as a
    // single full-period Hamiltonian cycle: `next[i] = h((h^{-1}(i) + 1) mod 2^24)`.
    // Every slot in the 128 MiB working set is visited once before any repeat
    // (bypassing 35.75 MiB Xeon L3 and 96 MiB AMD 3D V-Cache), with zero extra
    // index-array traffic and a strict load-to-address dependency that prevents
    // out-of-order prefetching across cache misses.
    let mut next = vec![0u64; RAND_GATHER_LEN];
    for (i, slot) in next.iter_mut().enumerate() {
        let ord = inv_permute_24(i);
        *slot = permute_24(ord.wrapping_add(1)) as u64;
    }

    let mut cur = permute_24(0);
    for _ in 0..16_384 {
        cur = (next[cur] as usize) & RAND_GATHER_MASK;
    }
    black_box(cur);

    const CHUNK: usize = 65_536;
    let t0 = Instant::now();
    let mut hops = 0u64;
    while t0.elapsed() < Duration::from_millis(100) || hops < 524_288 {
        for _ in 0..(CHUNK / 8) {
            cur = (next[cur] as usize) & RAND_GATHER_MASK;
            cur = (next[cur] as usize) & RAND_GATHER_MASK;
            cur = (next[cur] as usize) & RAND_GATHER_MASK;
            cur = (next[cur] as usize) & RAND_GATHER_MASK;
            cur = (next[cur] as usize) & RAND_GATHER_MASK;
            cur = (next[cur] as usize) & RAND_GATHER_MASK;
            cur = (next[cur] as usize) & RAND_GATHER_MASK;
            cur = (next[cur] as usize) & RAND_GATHER_MASK;
        }
        hops += CHUNK as u64;
    }
    black_box(cur);
    (hops as f64) / t0.elapsed().as_secs_f64().max(1e-9) / 1e6
}

fn bench_memory_bandwidth() -> f64 {
    let len = 2 * 1024 * 1024;
    let x: Vec<f64> = (0..len).map(|i| (i as f64) * 1.0001e-6).collect();
    let mut y = vec![1.0f64; len];
    let bytes_per_sweep = (len * 8 * 3) as f64;
    let t0 = Instant::now();
    let mut sweeps = 0u64;
    while t0.elapsed() < Duration::from_millis(120) || sweeps < 4 {
        for i in 0..len {
            y[i] = 1.000_001 * x[i] + 0.999_999 * y[i];
        }
        black_box(y[len - 1]);
        sweeps += 1;
    }
    (bytes_per_sweep * sweeps as f64) / t0.elapsed().as_secs_f64().max(1e-9) / 1e9
}

fn bench_sparse_spmv() -> f64 {
    let (rows, cols, deg) = (20_000usize, 40_000usize, 10usize);
    let nnz = cols * deg;
    let (mut col_start, mut row_idx, mut vals) = (
        Vec::with_capacity(cols + 1),
        Vec::with_capacity(nnz),
        Vec::with_capacity(nnz),
    );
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
    ((nnz as f64) * sweeps as f64) / t0.elapsed().as_secs_f64().max(1e-9) / 1e6
}

fn bench_dual_simplex() -> f64 {
    let (rows, cols) = (300usize, 750usize);
    let (mut col_starts, mut row_indices, mut values, mut obj) = (
        Vec::with_capacity(cols + 1),
        Vec::with_capacity(cols * 4),
        Vec::with_capacity(cols * 4),
        Vec::with_capacity(cols),
    );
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
                row_indices.push(r);
                values.push(0.5 + (((state >> 40) & 0xFF) as f64) / 255.0);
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
    let (mut total_iters, mut runs) = (0u64, 0u64);
    while t0.elapsed() < Duration::from_millis(150) || runs < 2 {
        let res = solve_lp(&lp, &opts);
        total_iters += res.iterations.max(1) as u64;
        black_box(res.objective);
        runs += 1;
    }
    (total_iters as f64) / t0.elapsed().as_secs_f64().max(1e-9) / 1e3
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_info_detects_host() {
        let info = CpuInfo::detect();
        assert!(info.logical_cpus >= 1);
        assert!(!info.arch.is_empty());
        assert!(!info.brand.is_empty());
    }

    #[test]
    fn json_roundtrip_preserves_profile() {
        let p = HardwareProfile::from_measurements(22.5, 9.0, 0.58, 48.0, 95.0, 310.0, 2.4, 24.0);
        let parsed = HardwareProfile::from_json_str(&p.to_json_string()).unwrap();
        assert_eq!(parsed.schema_version, 2);
        assert!((parsed.kappa_chol - p.kappa_chol).abs() / p.kappa_chol < 1e-12);
        assert!((parsed.kappa_chol_peak - p.kappa_chol_peak).abs() / p.kappa_chol_peak < 1e-12);
        assert!((parsed.kappa_mem_rand - p.kappa_mem_rand).abs() / p.kappa_mem_rand < 1e-12);
        assert!((parsed.simplex_beta1 - p.simplex_beta1).abs() / p.simplex_beta1 < 1e-12);
        assert!((parsed.omega_aug - p.omega_aug).abs() < 1e-12);

        let v1 = HardwareProfile::from_json_str(
            r#"{"schema_version":1,"kappa_chol":5.0e9,"kappa_mem":4.0e7}"#,
        )
        .unwrap();
        assert!(
            (v1.kappa_chol_peak - 5.0e9 * (EFF_SPARSE_CHOL_PEAK / EFF_SPARSE_CHOL)).abs() < 1.0
        );
        assert!((v1.kappa_mem_rand - 4.0e7 * 0.30).abs() < 1.0);
        assert!(
            HardwareProfile::from_json_str(r#"{"schema_version":2,"kappa_chol":-1.0}"#).is_err()
        );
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

    #[test]
    fn adaptive_gamma_matrix_dim_scales_with_chol_speed_and_aligns_to_64() {
        for (chol_1t, min_dim, max_dim) in [
            (5.0, 1536, 1536),   // slow CPU clamped to 1536
            (25.0, 1920, 2048),  // M1 Pro / modest 1T
            (45.0, 2304, 2432),  // Xeon 6230R (~2368)
            (82.0, 2816, 3008),  // AMD Zen 5 (~2880)
            (250.0, 3584, 3584), // upper clamp
        ] {
            let np = adaptive_gamma_matrix_dim(chol_1t);
            assert_eq!(np % 64, 0, "np={np} must be a multiple of 64");
            assert!(
                (min_dim..=max_dim).contains(&np),
                "chol_1t={chol_1t} -> np={np} outside [{min_dim}, {max_dim}]"
            );
        }
    }

    #[test]
    fn random_gather_permutation_is_full_period_bijection_across_128_mib() {
        // Verify exact invertibility over the full 2^24 domain (guarantees a
        // single Hamiltonian cycle of length 16,777,216 with zero short cycles).
        for x in 0..RAND_GATHER_LEN {
            let y = permute_24(x);
            assert_eq!(inv_permute_24(y), x);
        }
        // Verify consecutive cycle hops jump across distinct 64-byte cache lines
        // and span the entire 128 MiB address range.
        let mut cur = permute_24(0);
        let (mut same_line, mut min_idx, mut max_idx) = (0usize, usize::MAX, 0usize);
        for step in 1..=10_000usize {
            let nxt = permute_24(inv_permute_24(cur).wrapping_add(1));
            assert_eq!(nxt, permute_24(step));
            if (cur >> 3) == (nxt >> 3) {
                same_line += 1;
            }
            min_idx = min_idx.min(nxt);
            max_idx = max_idx.max(nxt);
            cur = nxt;
        }
        assert!(same_line <= 2, "too many same-cacheline hops: {same_line}");
        assert!(min_idx < 10_000 && max_idx > RAND_GATHER_LEN - 10_000);
    }

    #[test]
    fn amd_zen5_defaults_produce_consistent_roofline_constants() {
        let p =
            HardwareProfile::from_measurements(82.0, 21.0, 0.73, 62.0, 12.0, 2100.0, 1.95, 53.0);
        p.validate().unwrap();
        assert!((p.chol_scaling_gamma - 0.73).abs() < 1e-12);
        assert!((p.parallel_gamma - 0.73).abs() < 1e-12);
        assert!(p.kappa_chol_peak > p.kappa_chol * 4.0);
        assert!(p.kappa_mem > p.kappa_mem_rand);
        assert!(p.omega_aug < REF_OMEGA_AUG);
    }
}
