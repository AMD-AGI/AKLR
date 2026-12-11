#!/bin/bash
set -euo pipefail

[[ ${1:-} == "" || ${1:-} == --check ]] || { echo "usage: $0 [--check]" >&2; exit 2; }
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
src=harness/automations/shepherd/workflows
dst=.github/workflows
seen=harness/automations/.github
tmp=$(mktemp -d)
trap 'rm -rf "$tmp" "$seen"; rm -f "$src"/*.lock.yml' EXIT

mkdir -p "$seen/workflows"
cp "$src"/*.md "$dst"/shepherd-*.yml "$seen/workflows/"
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
