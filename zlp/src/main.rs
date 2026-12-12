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

use std::ffi::OsString;
use std::path::PathBuf;
use std::process;
use std::time::{Duration, Instant};
use zlp::calibrate::{self, HardwareProfile, set_active_hw_profile};
use zlp::mps::LpModel;
use zlp::simplex::SimplexMethod;
use zlp::solver::{
    Method, SolveOptions, iteration_limit, parse_deadline, parse_threads, solve_model,
};

/// Parsed top-level CLI command returned by [`parse_cli_args_from`].
#[derive(Debug)]
enum CliCommand {
    /// Print usage text and exit cleanly (`--help` / `-h`).
    Help,
    /// No arguments supplied: print usage text and exit with status 1.
    UsageError,
    /// Print solver version banner and exit cleanly (`--version` / `-V`).
    Version,
    /// Run built-in hardware micro-benchmarks (`--calibrate`).
    Calibrate(CalibrateArgs),
    /// Solve an MPS model from disk.
    Solve(Box<SolveArgs>),
}

/// Destination for persisting a calibrated hardware profile.
#[derive(Debug, PartialEq, Eq)]
enum CalibrateSaveTarget {
    /// Save to `~/.config/zlp/hw_profile.json` (`--save`).
    DefaultPath,
    /// Save to an explicit JSON file path (`--save-hw-profile <path>`).
    CustomPath(PathBuf),
}

/// Arguments parsed for `zlp --calibrate`.
#[derive(Debug, PartialEq, Eq)]
struct CalibrateArgs {
    /// Optional persistence target for the calibrated hardware profile.
    save_path: Option<CalibrateSaveTarget>,
}

/// Arguments parsed for solving an LP model from an MPS file.
#[derive(Debug)]
struct SolveArgs {
    /// Path to the input MPS model.
    mps_path: String,
    /// Solver configuration flags.
    opts: SolveOptions,
    /// Optional wall-clock solve time limit (`--time-limit` / `--tl`).
    time_limit: Option<Duration>,
    /// Optional explicit simplex iteration cap (`--maxiter` / `--max-iter`).
    max_iter: Option<usize>,
    /// Optional hardware profile JSON path (`--hw-profile`).
    hw_profile_path: Option<String>,
    /// Optional output SVG path when built with `--features flamegraph`.
    flamegraph_path: Option<String>,
    /// Flamegraph sampling frequency in Hz, clamped to `10..=4000`.
    flamegraph_hz: i32,
}

/// Print CLI usage and version banner to stdout.
fn print_usage() {
    println!(
        "{}\n\n\
         Usage:\n\
         \x20 zlp <mps-file> [--method auto|simplex|dual|primal|ipm|concurrent] [--threads N]\n\
         \x20                [--presolve|--no-presolve|--nopresolve] [--noscale]\n\
         \x20                [--maxiter|--max-iter N] [--time-limit|--tl <secs>]\n\
         \x20                [--hw-profile <path>] [--flamegraph <svg>]\n\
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

/// Print an error message to stderr and terminate with exit code 1.
fn die(msg: impl std::fmt::Display) -> ! {
    eprintln!("{msg}");
    process::exit(1);
}

/// Consume the next option value as UTF-8 text, turning missing-value errors
/// into a caller-specified diagnostic message.
fn next_value_string(parser: &mut lexopt::Parser, missing_msg: &str) -> Result<String, String> {
    use lexopt::ValueExt;

    match parser.value() {
        Ok(val) => val.string().map_err(|err| err.to_string()),
        Err(lexopt::Error::MissingValue { .. }) => Err(missing_msg.to_owned()),
        Err(err) => Err(err.to_string()),
    }
}

/// Parse CLI arguments from an iterator (excluding `argv[0]`).
#[cfg_attr(not(test), allow(dead_code))]
fn parse_cli_args_from<I, S>(args: I) -> Result<CliCommand, String>
where
    I: IntoIterator<Item = S>,
    S: Into<OsString>,
{
    parse_cli_args_with_parser(lexopt::Parser::from_args(args))
}

/// Core `lexopt` argument parser shared by `main` and unit tests.
fn parse_cli_args_with_parser(mut parser: lexopt::Parser) -> Result<CliCommand, String> {
    use lexopt::prelude::*;

    let mut saw_any = false;
    let mut calibrate = false;
    let mut calibrate_save: Option<CalibrateSaveTarget> = None;
    let mut saw_solve_opt: Option<&'static str> = None;

    let mut mps_path: Option<String> = None;
    let mut opts = SolveOptions::default();
    let mut time_limit: Option<Duration> = None;
    let mut max_iter: Option<usize> = None;
    let mut hw_profile_path: Option<String> = None;
    let mut flamegraph_path: Option<String> = None;
    let mut flamegraph_hz: i32 = 199;

    while let Some(arg) = parser.next().map_err(|err| err.to_string())? {
        saw_any = true;
        match arg {
            Short('h') | Long("help") => return Ok(CliCommand::Help),
            Short('V') | Long("version") => return Ok(CliCommand::Version),
            Long("calibrate") => {
                calibrate = true;
            }
            Long("save") => {
                calibrate_save = Some(CalibrateSaveTarget::DefaultPath);
            }
            Long("save-hw-profile") => {
                let path =
                    next_value_string(&mut parser, "--save-hw-profile requires a file path")?;
                calibrate_save = Some(CalibrateSaveTarget::CustomPath(PathBuf::from(path)));
            }
            Long("presolve") => {
                saw_solve_opt.get_or_insert("--presolve");
                opts.enable_presolve = true;
            }
            Long("nopresolve" | "no-presolve") => {
                saw_solve_opt.get_or_insert("--no-presolve");
                opts.enable_presolve = false;
            }
            Long("scale") => {
                saw_solve_opt.get_or_insert("--scale");
                opts.simplex.enable_scaling = true;
            }
            Long("noscale" | "no-scale") => {
                saw_solve_opt.get_or_insert("--noscale");
                opts.simplex.enable_scaling = false;
            }
            Long("hw-profile") => {
                saw_solve_opt.get_or_insert("--hw-profile");
                hw_profile_path = Some(next_value_string(
                    &mut parser,
                    "--hw-profile requires a file path",
                )?);
            }
            Long("threads") => {
                saw_solve_opt.get_or_insert("--threads");
                let val = next_value_string(&mut parser, "--threads requires a positive integer")?;
                opts.threads = parse_threads(Some(&val)).map_err(str::to_owned)?;
            }
            Long("method") => {
                saw_solve_opt.get_or_insert("--method");
                let val = next_value_string(
                    &mut parser,
                    "--method requires a value: auto|simplex|dual|primal|ipm|concurrent",
                )?;
                match val.as_str() {
                    "auto" => {
                        opts.simplex.method = SimplexMethod::Auto;
                        opts.method = Method::Auto;
                    }
                    "simplex" => {
                        opts.simplex.method = SimplexMethod::Auto;
                        opts.method = Method::Simplex;
                    }
                    "dual" => {
                        opts.simplex.method = SimplexMethod::Dual;
                        opts.method = Method::Simplex;
                    }
                    "primal" => {
                        opts.simplex.method = SimplexMethod::Primal;
                        opts.method = Method::Simplex;
                    }
                    "ipm" => {
                        opts.simplex.method = SimplexMethod::Auto;
                        opts.method = Method::Ipm;
                    }
                    "concurrent" => {
                        opts.simplex.method = SimplexMethod::Auto;
                        opts.method = Method::Concurrent;
                    }
                    other => {
                        return Err(format!(
                            "Unknown --method '{other}'; expected auto|simplex|dual|primal|ipm|concurrent"
                        ));
                    }
                }
            }
            Long("time-limit" | "tl") => {
                saw_solve_opt.get_or_insert("--time-limit");
                let val =
                    next_value_string(&mut parser, "--time-limit requires a value in seconds")?;
                let now = Instant::now();
                let dl = parse_deadline(Some(&val), now).map_err(str::to_owned)?;
                time_limit = Some(dl.duration_since(now));
            }
            Long(flag @ ("maxiter" | "max-iter")) => {
                let flag_name = if flag == "maxiter" {
                    "--maxiter"
                } else {
                    "--max-iter"
                };
                saw_solve_opt.get_or_insert(flag_name);
                let msg = format!("{flag_name} requires a nonnegative integer");
                let val = next_value_string(&mut parser, &msg)?;
                max_iter = Some(val.parse().map_err(|_| msg)?);
            }
            Long("flamegraph") => {
                saw_solve_opt.get_or_insert("--flamegraph");
                flamegraph_path = Some(next_value_string(
                    &mut parser,
                    "--flamegraph requires an output path",
                )?);
            }
            Long("flamegraph-hz") => {
                saw_solve_opt.get_or_insert("--flamegraph-hz");
                let msg = "--flamegraph-hz requires an integer frequency in Hz";
                let val = next_value_string(&mut parser, msg)?;
                let hz: i32 = val.parse().map_err(|_| msg.to_owned())?;
                flamegraph_hz = hz.clamp(10, 4000);
            }
            Value(val) => {
                let s = val.string().map_err(|err| err.to_string())?;
                if mps_path.is_some() {
                    return Err(format!("Unexpected extra positional argument '{s}'"));
                }
                mps_path = Some(s);
            }
            other => return Err(other.unexpected().to_string()),
        }
    }

    if !saw_any {
        return Ok(CliCommand::UsageError);
    }

    if calibrate {
        if let Some(flag) = saw_solve_opt {
            return Err(format!(
                "Option '{flag}' cannot be combined with --calibrate"
            ));
        }
        if let Some(path) = mps_path {
            return Err(format!(
                "Unexpected positional argument '{path}' with --calibrate"
            ));
        }
        return Ok(CliCommand::Calibrate(CalibrateArgs {
            save_path: calibrate_save,
        }));
    }

    if calibrate_save.is_some() {
        return Err(
            "Calibration save options (--save / --save-hw-profile) require --calibrate".to_owned(),
        );
    }

    let mps_path = mps_path.ok_or_else(|| "Missing required <mps-file> argument".to_owned())?;

    Ok(CliCommand::Solve(Box::new(SolveArgs {
        mps_path,
        opts,
        time_limit,
        max_iter,
        hw_profile_path,
        flamegraph_path,
        flamegraph_hz,
    })))
}

/// Run hardware calibration micro-benchmarks and print/save the report.
fn run_calibrate_cli(args: CalibrateArgs) {
    let save_path = args.save_path.map(|target| match target {
        CalibrateSaveTarget::DefaultPath => HardwareProfile::default_path().unwrap_or_else(|| {
            die("Cannot determine default path ($HOME is unset); pass --save-hw-profile <path>")
        }),
        CalibrateSaveTarget::CustomPath(path) => path,
    });
    let (profile, elapsed) = calibrate::run_calibration();
    if let Some(ref p) = save_path
        && let Err(err) = profile.save_to_file(p)
    {
        die(err);
    }
    profile.print_report(elapsed, save_path.as_deref());
}

fn main() {
    let solve = match parse_cli_args_with_parser(lexopt::Parser::from_env()) {
        Ok(CliCommand::UsageError) => {
            print_usage();
            process::exit(1);
        }
        Ok(CliCommand::Help) => {
            print_usage();
            return;
        }
        Ok(CliCommand::Version) => {
            println!("{}", zlp::VERSION_LINE);
            return;
        }
        Ok(CliCommand::Calibrate(args)) => {
            run_calibrate_cli(args);
            return;
        }
        Ok(CliCommand::Solve(solve)) => *solve,
        Err(err) => die(err),
    };

    let SolveArgs {
        mps_path,
        mut opts,
        time_limit,
        max_iter,
        hw_profile_path,
        flamegraph_path,
        flamegraph_hz,
    } = solve;

    let (hw_profile, _) =
        HardwareProfile::resolve(hw_profile_path.as_deref()).unwrap_or_else(|e| die(e));
    set_active_hw_profile(hw_profile);
    opts.simplex.max_iter = iteration_limit(max_iter, time_limit);

    let t_read = Instant::now();
    let (orig, obj_sign) = LpModel::from_mps_file_with_sense(&mps_path)
        .unwrap_or_else(|e| die(format!("Error reading {mps_path}: {e}")));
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Extract [`SolveArgs`] from a parsed [`CliCommand`], panicking on mismatch.
    fn expect_solve(cmd: CliCommand) -> SolveArgs {
        match cmd {
            CliCommand::Solve(args) => *args,
            other => panic!("expected CliCommand::Solve, got {other:?}"),
        }
    }

    #[test]
    fn empty_args_returns_usage_error() {
        assert!(matches!(
            parse_cli_args_from(std::iter::empty::<&str>()),
            Ok(CliCommand::UsageError)
        ));
    }

    #[test]
    fn help_and_version_flags() {
        assert!(matches!(
            parse_cli_args_from(["--help"]),
            Ok(CliCommand::Help)
        ));
        assert!(matches!(parse_cli_args_from(["-h"]), Ok(CliCommand::Help)));
        assert!(matches!(
            parse_cli_args_from(["--version"]),
            Ok(CliCommand::Version)
        ));
        assert!(matches!(
            parse_cli_args_from(["-V"]),
            Ok(CliCommand::Version)
        ));
    }

    #[test]
    fn calibrate_variants_and_rejections() {
        assert!(matches!(
            parse_cli_args_from(["--calibrate"]),
            Ok(CliCommand::Calibrate(CalibrateArgs { save_path: None }))
        ));
        assert!(matches!(
            parse_cli_args_from(["--calibrate", "--save"]),
            Ok(CliCommand::Calibrate(CalibrateArgs {
                save_path: Some(CalibrateSaveTarget::DefaultPath)
            }))
        ));
        assert!(matches!(
            parse_cli_args_from(["--calibrate", "--save-hw-profile=/tmp/hw.json"]),
            Ok(CliCommand::Calibrate(CalibrateArgs {
                save_path: Some(CalibrateSaveTarget::CustomPath(ref p))
            })) if p == &PathBuf::from("/tmp/hw.json")
        ));
        assert!(parse_cli_args_from(["--calibrate", "--save-hw-profile"]).is_err());
        assert!(parse_cli_args_from(["--calibrate", "--threads", "4"]).is_err());
        assert!(parse_cli_args_from(["--calibrate", "model.mps"]).is_err());
        assert!(parse_cli_args_from(["--save", "model.mps"]).is_err());
    }

    #[test]
    fn positional_before_and_after_flags_with_equals_syntax() {
        let before = expect_solve(
            parse_cli_args_from([
                "model.mps",
                "--threads=16",
                "--method",
                "ipm",
                "--no-presolve",
                "--noscale",
                "--tl",
                "30.5",
                "--maxiter=5000",
                "--hw-profile",
                "hw.json",
                "--flamegraph",
                "out.svg",
                "--flamegraph-hz",
                "500",
            ])
            .expect("valid CLI invocation"),
        );
        assert_eq!(before.mps_path, "model.mps");
        assert_eq!(before.opts.threads, 16);
        assert_eq!(before.opts.method, Method::Ipm);
        assert!(!before.opts.enable_presolve);
        assert!(!before.opts.simplex.enable_scaling);
        assert_eq!(before.time_limit, Some(Duration::from_secs_f64(30.5)));
        assert_eq!(before.max_iter, Some(5000));
        assert_eq!(before.hw_profile_path.as_deref(), Some("hw.json"));
        assert_eq!(before.flamegraph_path.as_deref(), Some("out.svg"));
        assert_eq!(before.flamegraph_hz, 500);

        let after = expect_solve(
            parse_cli_args_from([
                "--method=dual",
                "--threads",
                "4",
                "--nopresolve",
                "--presolve",
                "--time-limit=12.25",
                "--max-iter",
                "100",
                "other.mps",
            ])
            .expect("flags before positional should succeed"),
        );
        assert_eq!(after.mps_path, "other.mps");
        assert_eq!(after.opts.threads, 4);
        assert_eq!(after.opts.method, Method::Simplex);
        assert_eq!(after.opts.simplex.method, SimplexMethod::Dual);
        assert!(after.opts.enable_presolve);
        assert_eq!(after.time_limit, Some(Duration::from_secs_f64(12.25)));
        assert_eq!(after.max_iter, Some(100));
    }

    #[test]
    fn all_supported_methods_parse_cleanly() {
        let cases = [
            ("auto", Method::Auto, SimplexMethod::Auto),
            ("simplex", Method::Simplex, SimplexMethod::Auto),
            ("dual", Method::Simplex, SimplexMethod::Dual),
            ("primal", Method::Simplex, SimplexMethod::Primal),
            ("ipm", Method::Ipm, SimplexMethod::Auto),
            ("concurrent", Method::Concurrent, SimplexMethod::Auto),
        ];
        for (name, expected_method, expected_simplex) in cases {
            let parsed = expect_solve(
                parse_cli_args_from(["a.mps", "--method", name]).expect("valid method"),
            );
            assert_eq!(parsed.opts.method, expected_method, "method={name}");
            assert_eq!(
                parsed.opts.simplex.method, expected_simplex,
                "simplex method for {name}"
            );
        }
    }

    #[test]
    fn unknown_flags_and_missing_or_invalid_values_rejected() {
        // Typos and unknown flags must never be silently swallowed.
        assert!(parse_cli_args_from(["model.mps", "--thraeds", "8"]).is_err());
        assert!(parse_cli_args_from(["--thraeds", "8"]).is_err());
        assert!(parse_cli_args_from(["model.mps", "-x"]).is_err());

        // Missing option values must error.
        assert!(parse_cli_args_from(["model.mps", "--threads"]).is_err());
        assert!(parse_cli_args_from(["model.mps", "--method"]).is_err());
        assert!(parse_cli_args_from(["model.mps", "--tl"]).is_err());
        assert!(parse_cli_args_from(["model.mps", "--maxiter"]).is_err());
        assert!(parse_cli_args_from(["model.mps", "--hw-profile"]).is_err());
        assert!(parse_cli_args_from(["model.mps", "--flamegraph"]).is_err());
        assert!(parse_cli_args_from(["model.mps", "--flamegraph-hz"]).is_err());

        // Invalid option values must error.
        assert!(parse_cli_args_from(["model.mps", "--threads", "0"]).is_err());
        assert!(parse_cli_args_from(["model.mps", "--threads", "abc"]).is_err());
        assert!(parse_cli_args_from(["model.mps", "--method", "bogus"]).is_err());
        assert!(parse_cli_args_from(["model.mps", "--tl", "-1"]).is_err());
        assert!(parse_cli_args_from(["model.mps", "--maxiter", "-5"]).is_err());
        assert!(parse_cli_args_from(["model.mps", "--flamegraph-hz", "fast"]).is_err());

        // Missing or duplicate positional MPS paths must error.
        assert!(parse_cli_args_from(["--threads", "4"]).is_err());
        assert!(parse_cli_args_from(["a.mps", "b.mps"]).is_err());
    }
}
