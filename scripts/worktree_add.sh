#!/usr/bin/env bash
# worktree_add.sh <path> <new-branch> [commit]
# Create a git worktree under `.worktrees/` with its own CoW-seeded `target/`.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
if [ "$#" -lt 2 ] || [ "$#" -gt 3 ]; then
  echo "Usage: $0 <path> <new-branch> [commit]" >&2
  exit 2
fi
path="$1" branch="$2" commit="${3:-HEAD}"
git -C "$ROOT" worktree add -b "$branch" "$path" "$commit"
bash "$ROOT/scripts/target_seed.sh" "$path"
