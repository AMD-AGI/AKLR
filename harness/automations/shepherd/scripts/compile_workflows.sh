#!/bin/bash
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
# gh-aw cuts a prompt into chunks of at most 20900 bytes (each line counted with 11 more) on line boundaries; a chunk
# that starts on an indented line breaks the lock's YAML ("'`' is a reserved character"): reflow that line.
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
