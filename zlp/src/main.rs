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

use std::env;
use std::path::PathBuf;
use std::process;
use std::time::Instant;
use zlp::calibrate::{self, HardwareProfile, set_active_hw_profile};
use zlp::mps::LpModel;
use zlp::simplex::SimplexMethod;
use zlp::solver::{
    Method, SolveOptions, iteration_limit, parse_deadline, parse_threads, solve_model,
};

fn print_usage() {
    println!(
        "{}\n\n\
         Usage:\n\
         \x20 zlp <mps-file> [--method auto|dual|primal|ipm|concurrent] [--threads N]\n\
         \x20                [--nopresolve] [--noscale] [--maxiter|--max-iter N]\n\
         \x20                [--time-limit|--tl <secs>] [--hw-profile <path>]\n\
         \x20 zlp --calibrate [--save] [--save-hw-profile <path>]\n\
         \x20 zlp --version | -V\n\n\
         Hardware calibration:\n\
         \x20 --calibrate                 Run built-in ~1.5s hardware micro-benchmarks\n\
         \x20 --save                      Save calibrated profile to ~/.config/zlp/hw_profile.json\n\
         \x20 --save-hw-profile <path>    Save calibrated profile to a custom JSON path\n\
         \x20 --hw-profile <path>         Load hardware profile (or set ZLP_HW_PROFILE)\n\
         \x20 --version, -V               Print solver version and Git commit hash",
        zlp::VERSION_LINE
    );
}

fn die(msg: impl std::fmt::Display) -> ! {
    eprintln!("{msg}");
    process::exit(1);
}

fn run_calibrate_cli(args: &[String]) {
    let mut save_path: Option<PathBuf> = None;
    let mut j = 2;
    while j < args.len() {
        match args[j].as_str() {
            "--save" => {
                save_path = Some(HardwareProfile::default_path().unwrap_or_else(|| {
                    die("Cannot determine default path ($HOME is unset); pass --save-hw-profile <path>")
                }));
            }
            "--save-hw-profile" => {
                let p = args
                    .get(j + 1)
                    .unwrap_or_else(|| die("--save-hw-profile requires a file path"));
                save_path = Some(PathBuf::from(p));
                j += 1;
            }
            other => die(format!("Unknown calibration option '{other}'")),
        }
        j += 1;
    }
    let (profile, elapsed) = calibrate::run_calibration();
    if let Some(ref p) = save_path
        && let Err(err) = profile.save_to_file(p)
    {
        die(err);
    }
    profile.print_report(elapsed, save_path.as_deref());
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        print_usage();
        process::exit(1);
    }
    if matches!(args[1].as_str(), "--help" | "-h") {
        print_usage();
        return;
    }
    if matches!(args[1].as_str(), "--version" | "-V") {
        println!("{}", zlp::VERSION_LINE);
        return;
    }
    if args[1] == "--calibrate" {
        run_calibrate_cli(&args);
        return;
    }

    let path = &args[1];
    let mut opts = SolveOptions::default();
    let (mut time_limit, mut max_iter, mut hw_profile_path) = (None, None, None);
    let (mut flamegraph_path, mut flamegraph_hz): (Option<String>, i32) = (None, 199);
    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "--nopresolve" => opts.enable_presolve = false,
            "--noscale" => opts.simplex.enable_scaling = false,
            "--hw-profile" => {
                hw_profile_path = Some(
                    args.get(i + 1)
                        .unwrap_or_else(|| die("--hw-profile requires a file path"))
                        .clone(),
                );
                i += 1;
            }
            "--threads" => {
                opts.threads =
                    parse_threads(args.get(i + 1).map(String::as_str)).unwrap_or_else(|e| die(e));
                i += 1;
            }
            "--method" if i + 1 < args.len() => {
                opts.method = match args[i + 1].as_str() {
                    "ipm" => Method::Ipm,
                    "concurrent" => {
                        opts.simplex.method = SimplexMethod::Auto;
                        Method::Concurrent
                    }
                    "auto" => Method::Auto,
                    "dual" => {
                        opts.simplex.method = SimplexMethod::Dual;
                        Method::Simplex
                    }
                    "primal" => {
                        opts.simplex.method = SimplexMethod::Primal;
                        Method::Simplex
                    }
                    other => die(format!(
                        "Unknown --method '{other}'; expected dual|primal|auto|ipm|concurrent"
                    )),
                };
                i += 1;
            }
            "--time-limit" | "--tl" => {
                let now = Instant::now();
                let dl = parse_deadline(args.get(i + 1).map(String::as_str), now)
                    .unwrap_or_else(|e| die(e));
                time_limit = Some(dl.duration_since(now));
                i += 1;
            }
            "--maxiter" | "--max-iter" => {
                max_iter = Some(
                    args.get(i + 1)
                        .and_then(|s| s.parse().ok())
                        .unwrap_or_else(|| {
                            die(format!("{} requires a nonnegative integer", args[i]))
                        }),
                );
                i += 1;
            }
            "--flamegraph" if i + 1 < args.len() => {
                flamegraph_path = Some(args[i + 1].clone());
                i += 1;
            }
            "--flamegraph-hz" if i + 1 < args.len() => {
                flamegraph_hz = args[i + 1].parse().unwrap_or(199).clamp(10, 4000);
                i += 1;
            }
            _ => {}
        }
        i += 1;
    }

    let (hw_profile, _) =
        HardwareProfile::resolve(hw_profile_path.as_deref()).unwrap_or_else(|e| die(e));
    set_active_hw_profile(hw_profile);
    opts.simplex.max_iter = iteration_limit(max_iter, time_limit);

    let t_read = Instant::now();
    let (orig, obj_sign) = LpModel::from_mps_file_with_sense(path)
        .unwrap_or_else(|e| die(format!("Error reading {path}: {e}")));
    let read_secs = t_read.elapsed().as_secs_f64();

    let t_total = Instant::now();
    opts.simplex.deadline = time_limit.and_then(|d| t_total.checked_add(d));
    #[cfg(feature = "flamegraph")]
    let flame_guard = flamegraph_path.as_ref().map(|_| {
        pprof::ProfilerGuardBuilder::default()
            .frequency(flamegraph_hz)
            .blocklist(&["libc", "libgcc", "pthread", "vdso"])
            .build()
            .unwrap_or_else(|e| die(format!("Failed to start pprof flamegraph profiler: {e}")))
    });
    #[cfg(not(feature = "flamegraph"))]
    {
        let _ = flamegraph_hz;
        if flamegraph_path.is_some() {
            die("--flamegraph requires building zlp with --features flamegraph");
        }
    }

    #[cfg(feature = "mem-telemetry")]
    zlp_telemetry::reset_global_locality();
    #[cfg(feature = "mem-telemetry")]
    let pmu_guard = zlp_telemetry::HwPmuGuard::start();

    let outcome = solve_model(&orig, &opts);
    let total_secs = t_total.elapsed().as_secs_f64();
    #[cfg(feature = "mem-telemetry")]
    let mem_telemetry = zlp_telemetry::MemoryTelemetry {
        locality: zlp_telemetry::global_locality_snapshot(),
        pmu: pmu_guard.finish(),
    };
    #[cfg(feature = "flamegraph")]
    if let (Some(svg_path), Some(guard)) = (flamegraph_path.as_ref(), flame_guard)
        && let Ok(report) = guard.report().build()
        && let Ok(file) = std::fs::File::create(svg_path)
    {
        let _ = report.flamegraph(file);
    }

    let res = &outcome.result;
    if let Some(ps) = outcome.presolve_stats {
        println!(
            "Model: {} (orig={}x{},{} -> red={}x{},{})",
            orig.name,
            ps.orig_rows,
            ps.orig_cols,
            ps.orig_nnz,
            ps.red_rows,
            ps.red_cols,
            ps.red_nnz
        );
    } else {
        println!(
            "Model: {} (rows={}, cols={}, nnz={})",
            orig.name,
            orig.num_row,
            orig.num_col,
            orig.a_value.len()
        );
    }
    let p = &res.profile;
    println!(
        "Status: {:?}\nObjective: {:.10e}\nIterations: {}\nResiduals: primal={:.3e} dual={:.3e}\n\
         Time: total={:.6}s (read={:.6}s presolve={:.5}s solver={:.5}s post={:.5}s) | \
         factor={:.5}s ({}x) ftran={:.5}s dse={:.5}s btran={:.5}s pivot_row={:.5}s \
         dual_row={:.5}s dual_rhs={:.5}s update={:.5}s",
        res.status,
        obj_sign * res.objective,
        res.iterations,
        res.primal_residual,
        res.dual_residual,
        total_secs,
        read_secs,
        outcome.presolve_secs,
        p.total_secs,
        outcome.postsolve_secs,
        p.factor_secs,
        p.refactor_count,
        p.ftran_secs,
        p.dse_secs,
        p.btran_secs,
        p.pivot_row_secs,
        p.dual_row_secs,
        p.dual_rhs_secs,
        p.update_secs,
    );
    #[cfg(feature = "mem-telemetry")]
    if let Some(line) = mem_telemetry.format_summary() {
        println!("{line}");
    }
}
