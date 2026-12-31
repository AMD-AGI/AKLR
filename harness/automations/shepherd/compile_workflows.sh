#!/bin/bash
# GH_AW: the gh-aw to compile with, v1.5.6 as the locks say (default: the extension of gh)
set -euo pipefail

[[ $# == 0 || ($# == 1 && $1 == --check) ]] || { echo "usage: $0 [--check]" >&2; exit 2; }
check=${1:-}
root=$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)
while IFS= read -r name; do unset "$name"; done < <(git rev-parse --local-env-vars)
src=harness/automations/shepherd/workflows
dst=.github/workflows
aw=.github/aw
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
cd "$root"

shopt -s nullglob
sources=("$src"/*.md)
shared=("$src"/shared/*.md)
((${#sources[@]})) || { echo "no workflow sources in $src" >&2; exit 1; }

mkdir -p "$stage/$dst/shared" "$stage/$aw"
cp -p "${sources[@]}" "$stage/$dst/"
((${#shared[@]} == 0)) || cp -p "${shared[@]}" "$stage/$dst/shared/"
[[ ! -d $aw ]] || cp -pR "$aw/." "$stage/$aw/"
[[ ! -f .gitattributes ]] || cp -p .gitattributes "$stage/"
git -C "$stage" init -q
if ! output=$(cd "$stage" && ${GH_AW:-gh aw} compile --no-check-update 2>&1); then
  printf '%s\n' "$output" >&2
  exit 1
fi

# The sandbox's default network, 172.30.0.0/24, is inside one that aklr-cpu routes to. A source can set another for the
# agent only in non-strict mode, and for the threat detection not at all.
subnet=192.168.233.0/24
for lock in "$stage/$dst"/*.lock.yml; do
  sed -i 's|\\"network\\":{|&\\"subnet\\":\\"'"$subnet"'\\",|g' "$lock"
  sandboxes=$(grep -c 'awf --config' "$lock") subnets=$(grep -oF "$subnet" "$lock" | wc -l)
  ((sandboxes > 0 && sandboxes == subnets)) ||
    { echo "$(basename "$lock"): $sandboxes sandboxes, $subnets with the subnet" >&2; exit 1; }
done

code=0
stale=()
for source in "${sources[@]}"; do
  name=$(basename "$source")
  [[ -f $stage/$dst/${name%.md}.lock.yml ]] ||
    { echo "::error file=$source::gh aw compile wrote no lock for it" >&2; code=1; }
  [[ ! -e $dst/$name ]] || stale+=("$dst/$name")
done
((code == 0)) || { printf '%s\n' "$output" >&2; exit $code; }
for source in "${shared[@]}"; do
  [[ ! -e $dst/shared/$(basename "$source") ]] || stale+=("$dst/shared/$(basename "$source")")
done

published=()
while IFS= read -r -d '' file; do
  published+=("${file#"$stage"/}")
done < <({
  find "$stage/$dst" -maxdepth 1 -type f -name '*.lock.yml' -print0
  find "$stage/$aw" -maxdepth 1 -type f -print0
} | sort -z)
[[ ! -f $stage/.gitattributes ]] || published+=(.gitattributes)

if [[ $check == --check ]]; then
  for file in "${published[@]}"; do
    cmp -s "$stage/$file" "$file" ||
      { echo "::error file=$file::not what $src compiles to: run $0" >&2; code=1; }
  done
  for file in "${stale[@]}"; do
    echo "::error file=$file::a copy of a source in $src: run $0" >&2
    code=1
  done
  exit $code
fi

for file in "${published[@]}"; do
  cmp -s "$stage/$file" "$file" || { cp "$stage/$file" "$file" && echo "wrote $file"; }
done
for file in "${stale[@]}"; do
  rm "$file" && echo "removed $file"
done
rmdir "$dst/shared" 2> /dev/null || true
