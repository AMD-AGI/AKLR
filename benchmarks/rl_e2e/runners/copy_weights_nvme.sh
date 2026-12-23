#!/usr/bin/env bash
# Copy a checkpoint from the shared storage to the node's own disk, several files at once, each held to its size.
# Usage: copy_weights_nvme.sh <src_dir> <dst_dir> <parallel_jobs>
set -euo pipefail

SRC="${1:?src_dir required}"
DST="${2:?dst_dir required}"
JOBS="${3:?parallel_jobs required}"

mapfile -t FILES < <(find "$SRC" -maxdepth 1 \( -type f -o -type l \) ! -name '.*' -printf '%f\n' | sort)
((${#FILES[@]} > 0)) || { echo "ERROR: no files found in $SRC" >&2; exit 1; }

mkdir -p "$DST"
start=$(date +%s)
# -L: a file of the HF hub cache is a link to its blob
printf '%s\n' "${FILES[@]}" | xargs -P "$JOBS" -I{} cp -L "$SRC/{}" "$DST/{}"

for name in "${FILES[@]}"; do
  want=$(stat -L -c %s "$SRC/$name") got=$(stat -c %s "$DST/$name")
  [[ "$want" == "$got" ]] || { echo "ERROR: $name: $got bytes were copied of $want" >&2; exit 1; }
done
echo "copied ${#FILES[@]} files, $(du -sh "$DST" | cut -f1), to $DST in $(($(date +%s) - start)) s"
