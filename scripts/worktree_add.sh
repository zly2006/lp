#!/usr/bin/env bash
# worktree_add.sh <name> <new-branch> [commit]
# Create a git worktree under `<repo_root>/.worktrees/<name>` with its own CoW-seeded `target/`.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
if [ "$#" -lt 2 ] || [ "$#" -gt 3 ]; then
  echo "Usage: $0 <name|.worktrees/name> <new-branch> [commit]" >&2
  exit 2
fi
raw="$1" branch="$2" commit="${3:-HEAD}"
name="${raw#"$ROOT/"}"
name="${name#./}"
name="${name#.worktrees/}"
name="${name%/}"
if [ -z "$name" ] || [ "$name" = "." ] || [ "$name" = ".." ] || [[ "$name" == */* ]]; then
  echo "ERROR: worktree name must resolve to a direct child of $ROOT/.worktrees/ (got: $raw)" >&2
  exit 2
fi
wt_path="$ROOT/.worktrees/$name"
mkdir -p "$ROOT/.worktrees"
git -C "$ROOT" worktree add -b "$branch" "$wt_path" "$commit"
bash "$ROOT/scripts/target_seed.sh" "$wt_path"
