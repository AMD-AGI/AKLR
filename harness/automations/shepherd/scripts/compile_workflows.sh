#!/bin/bash
# Compiles the gh-aw sources in ../workflows/ into .github/workflows/<name>.lock.yml, the only shepherd files there.
#
#   compile_workflows.sh           compile, and move each lock to .github/workflows/
#   compile_workflows.sh --check   compile, and fail when a lock in .github/workflows/ differs from its source's
#
# gh-aw writes a lock beside its source, hence the move. The sources are passed as files, not with `--dir`:
# only then does gh-aw finish a lock as it does one compiled in .github/workflows/ (a `--dir` compile leaves
# an expiry on failure issues that nothing in this repository enforces).
set -euo pipefail

[[ ${1:-} == "" || ${1:-} == --check ]] || { echo "usage: $0 [--check]" >&2; exit 2; }
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
src=harness/automations/shepherd/workflows
dst=.github/workflows
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"; rm -f "$src"/*.lock.yml' EXIT

# --approve: gh-aw's safe update compares a lock with the one in git beside its source, which is never there
# (the locks live in .github/workflows), so every secret and action would be warned of as new each time. The
# manifest's changes are seen in the lock's diff at review instead.
gh aw compile --approve --no-check-update "$src"/*.md
mv "$src"/*.lock.yml "$tmp/"

if [[ ${1:-} == --check ]]; then
  code=0
  for lock in "$tmp"/*.lock.yml; do
    name=$(basename "$lock")
    diff -q "$lock" "$dst/$name" > /dev/null 2>&1 ||
      { echo "::error::$dst/$name is not what $src/${name%.lock.yml}.md compiles to: run $0" >&2; code=1; }
  done
  exit $code
fi
mv "$tmp"/*.lock.yml "$dst/"
