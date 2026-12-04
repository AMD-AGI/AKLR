#!/bin/bash
# Compiles the gh-aw sources in ../workflows/ into .github/workflows/<name>.lock.yml, the only shepherd files there.
#
#   compile_workflows.sh           compile, and move each lock to .github/workflows/
#   compile_workflows.sh --check   compile, and fail when a lock in .github/workflows/ differs from its source's
#
# gh-aw writes a lock beside its source, hence the move. The sources are passed as files, not with `--dir`:
# only then does gh-aw finish a lock as it does one compiled in .github/workflows/ (a `--dir` compile leaves
# an expiry on failure issues that nothing in this repository enforces). A workflow that starts others
# (`dispatch-workflow`) is compiled after them: gh-aw reads their locks, and only from
# <the sources' folder>/../../.github/workflows, which exists while this script runs.
set -euo pipefail

[[ ${1:-} == "" || ${1:-} == --check ]] || { echo "usage: $0 [--check]" >&2; exit 2; }
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
src=harness/automations/shepherd/workflows
dst=.github/workflows
seen=harness/automations/.github
tmp=$(mktemp -d)
trap 'rm -rf "$tmp" "$seen"; rm -f "$src"/*.lock.yml' EXIT

started=() starters=()
for source in "$src"/*.md; do
  if grep -q '^  dispatch-workflow:' "$source"; then starters+=("$source"); else started+=("$source"); fi
done
gh aw compile --approve --no-check-update "${started[@]}"
if [[ ${#starters[@]} -gt 0 ]]; then
  mkdir -p "$seen/workflows"
  cp "$src"/*.lock.yml "$seen/workflows/"
  gh aw compile --approve --no-check-update "${starters[@]}"
fi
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
