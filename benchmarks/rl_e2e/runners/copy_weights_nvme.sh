#!/usr/bin/env bash
# Copy model weights from NFS to node-local NVMe with per-file byte-size verification.
# Safe against interrupted/preempted copies: dereferences symlinks (stat -L), writes .part then mv.
# Usage: copy_weights_nvme.sh <src_dir> <dst_dir> [parallel_jobs]
set -euo pipefail

copy_one() {
  local src="$1" dst="$2" name="$3"
  local s_sz d_sz
  s_sz=$(stat -L -c %s "$src/$name")
  if [ -f "$dst/$name" ] && [ ! -L "$dst/$name" ]; then
    d_sz=$(stat -c %s "$dst/$name" 2>/dev/null || echo -1)
    if [ "$s_sz" = "$d_sz" ]; then
      return 0
    fi
  fi
  rm -f "$dst/$name.part"
  cp -L "$src/$name" "$dst/$name.part"
  d_sz=$(stat -c %s "$dst/$name.part")
  if [ "$s_sz" != "$d_sz" ]; then
    rm -f "$dst/$name.part"
    echo "ERROR: size mismatch while copying $name (src=$s_sz dst=$d_sz)" >&2
    return 1
  fi
  mv -f "$dst/$name.part" "$dst/$name"
}

# One file of a copy in flight: the copy below starts this script again for each file.
if [[ ${1:-} == --one ]]; then
  copy_one "$2" "$3" "$4"
  exit
fi

SRC="${1:?src_dir required}"
DST="${2:?dst_dir required}"
JOBS="${3:-16}"

mkdir -p "$DST"
LOCK="$DST/.copy.lock"
exec 9>"$LOCK"
flock 9

echo "[$(date '+%F %T')] NVMe weight sync: $SRC -> $DST (P=$JOBS)"
t0=$(date +%s)

mapfile -t FILES < <(find "$SRC" -maxdepth 1 \( -type f -o -type l \) ! -name '.*' -printf '%f\n' | sort)
if [ "${#FILES[@]}" -eq 0 ]; then
  echo "ERROR: no files found in $SRC" >&2
  exit 1
fi

# one file a job: this script again, for that file alone
printf '%s\n' "${FILES[@]}" | xargs -P "$JOBS" -I{} bash "$0" --one "$SRC" "$DST" {}

total_bytes=0
checked=0
for name in "${FILES[@]}"; do
  s_sz=$(stat -L -c %s "$SRC/$name")
  if [ ! -f "$DST/$name" ]; then
    echo "ERROR: missing $DST/$name after copy" >&2
    exit 1
  fi
  d_sz=$(stat -c %s "$DST/$name")
  if [ "$s_sz" != "$d_sz" ]; then
    echo "ERROR: final size mismatch for $name (src=$s_sz dst=$d_sz)" >&2
    exit 1
  fi
  total_bytes=$((total_bytes + d_sz))
  checked=$((checked + 1))
done
# The lock file stays: unlinked while held, a copier that waits on it and one that comes after would hold two locks.
rm -f "$DST"/*.part
chmod -R a+rX "$DST" 2>/dev/null || true
dt=$(( $(date +%s) - t0 ))
echo "[$(date '+%F %T')] NVMe weight sync verified: $checked files, $total_bytes bytes in ${dt}s -> $DST"
