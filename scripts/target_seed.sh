#!/usr/bin/env bash
# target_seed.sh [worktree-path]
# Give a worktree its own Cargo target directory seeded via copy-on-write clone
# (macOS APFS `cp -cR` or Linux reflink) from the main checkout's `target/`, so
# heavy dependencies (faer, rayon, serde) stay fresh without extra disk usage,
# while workspace crates are cleaned and rebuilt from this worktree's sources.
set -euo pipefail
if [ "$#" -gt 1 ]; then
  echo "Usage: $0 [worktree-path]" >&2
  exit 2
fi
cd "${1:-$PWD}"
main_root="$(cd "$(git rev-parse --path-format=absolute --git-common-dir)/.." && pwd)"
root="$(git rev-parse --show-toplevel)"
if [ "$root" = "$main_root" ]; then
  echo "ERROR: $root is the main checkout; only worktrees get a seeded target" >&2
  exit 2
fi
if [ -e "$root/target" ]; then
  echo "ERROR: $root/target already exists; remove it first to reseed" >&2
  exit 2
fi
source_target="$main_root/target"
if [ ! -f "$source_target/CACHEDIR.TAG" ]; then
  echo "No built target in $main_root to seed from; $root builds from scratch."
  exit 0
fi
probe="$(mktemp -d)"
if cp -c "$source_target/CACHEDIR.TAG" "$probe/" 2>/dev/null; then
  rm -rf "$probe"
  cp -cR "$source_target" "$root/target"
elif cp --reflink=always "$source_target/CACHEDIR.TAG" "$probe/" 2>/dev/null; then
  rm -rf "$probe"
  cp --reflink=always -a "$source_target" "$root/target"
else
  rm -rf "$probe"
  echo "Copy-on-write cloning is not supported here; $root builds from scratch."
  exit 0
fi
rm -rf "$root/target/debug" "$root/target/bin-snapshots"
packages=()
while IFS= read -r name; do packages+=(-p "$name"); done < <(
  cargo metadata --format-version 1 --no-deps \
    | python3 -c 'import json, sys; [print(p["name"]) for p in json.load(sys.stdin)["packages"]]'
)
cargo clean --profile dev-rel --quiet "${packages[@]}"
cargo clean --profile release --quiet "${packages[@]}"
echo "Seeded $root/target from $source_target (dependencies fresh, workspace packages rebuilt)."
