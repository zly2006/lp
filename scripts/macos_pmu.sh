#!/usr/bin/env bash
# macos_pmu.sh — Run `zlp` (built with `--features mem-telemetry`) under macOS
# hardware PMU counters (`kperf` / `kperfdata`) using a single `sudo bash`
# session so Touch ID / password is only prompted once.
#
# Usage:
#   scripts/macos_pmu.sh <zlp-args...>
#   scripts/macos_pmu.sh --batch <<'EOF'
#     "$ZLP_BIN" model1.mps --method dual --threads 1 --tl 10
#     "$ZLP_BIN" model2.mps --method ipm  --threads 1 --tl 10
#   EOF
#
# Environment variables:
#   ZLP_PROFILE   Cargo profile to build/use (default: dev-rel; e.g. release)
#   ZLP_BIN       Override path to a prebuilt `--features mem-telemetry` binary
#   SKIP_BUILD    Set to 1 to skip `cargo build` before invoking `sudo`
set -euo pipefail

if [ "$(uname -s)" != "Darwin" ]; then
  echo "ERROR: scripts/macos_pmu.sh is for macOS only; on Linux run zlp directly with perf_event_paranoid <= 2." >&2
  exit 2
fi

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PROFILE="${ZLP_PROFILE:-dev-rel}"
if [ "$PROFILE" = "dev" ] || [ "$PROFILE" = "debug" ]; then
  TARGET_SUBDIR="debug"
  CARGO_PROFILE_ARGS=()
elif [ "$PROFILE" = "release" ]; then
  TARGET_SUBDIR="release"
  CARGO_PROFILE_ARGS=(--release)
else
  TARGET_SUBDIR="$PROFILE"
  CARGO_PROFILE_ARGS=(--profile "$PROFILE")
fi

ZLP_BIN="${ZLP_BIN:-$ROOT/target/$TARGET_SUBDIR/zlp}"

if [ "${SKIP_BUILD:-0}" != "1" ]; then
  echo "==> Building zlp (--features mem-telemetry, profile=$PROFILE) as current user..." >&2
  cargo build --manifest-path "$ROOT/Cargo.toml" -p zlp --features mem-telemetry "${CARGO_PROFILE_ARGS[@]}"
fi

if [ ! -x "$ZLP_BIN" ]; then
  echo "ERROR: binary not found or not executable: $ZLP_BIN" >&2
  exit 2
fi

if [ "$#" -eq 0 ]; then
  echo "Usage: $0 <zlp-args...> | $0 --batch < commands.sh" >&2
  exit 2
fi

if [ "$1" = "--batch" ]; then
  shift
  if [ "$#" -gt 0 ]; then
    echo "ERROR: --batch reads commands from stdin and takes no extra arguments" >&2
    exit 2
  fi
  echo "==> Starting single sudo bash session for batch macOS kperf PMU run..." >&2
  {
    printf 'set -euo pipefail\n'
    printf 'export ZLP_BIN=%q\n' "$ZLP_BIN"
    printf 'export REPO_ROOT=%q\n' "$ROOT"
    cat
  } | sudo bash
else
  printf -v CMD '%q ' "$ZLP_BIN" "$@"
  echo "==> Starting single sudo bash session for macOS kperf PMU run..." >&2
  printf 'set -euo pipefail\n%s\n' "$CMD" | sudo bash
fi
