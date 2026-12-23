#!/usr/bin/env bash
# Lightweight host-side GPU HBM + Host RAM + GPU Busy monitor (no GPU context).
# Usage: mem_monitor.sh <out_csv> <watch_pid> [interval_sec]
set -u

OUT="${1:?out_csv required}"
WATCH_PID="${2:?watch_pid required}"
INTERVAL="${3:-10}"

# Discover renderD* ordered by PCI address (matching rocm-smi order)
mapfile -t RENDERS < <(
  for d in /sys/class/drm/renderD*; do
    [ -r "$d/device/mem_info_vram_used" ] || continue
    pci=$(awk -F= '/^PCI_SLOT_NAME=/{print $2}' "$d/device/uevent" 2>/dev/null)
    echo "$pci $d"
  done | sort | awk '{print $2}'
)

header="timestamp,epoch,host_used_gib,host_avail_gib"
for i in "${!RENDERS[@]}"; do
  header+=",gpu${i}_vram_gib,gpu${i}_busy_pct"
done
echo "$header" > "$OUT"

while kill -0 "$WATCH_PID" 2>/dev/null; do
  ts=$(date '+%F %T')
  ep=$(date +%s)
  read -r host_used_mb host_avail_mb < <(free -m | awk '/^Mem:/{print $3, $7}')
  host_used_gib=$(awk -v m="$host_used_mb" 'BEGIN{printf "%.2f", m/1024.0}')
  host_avail_gib=$(awk -v m="$host_avail_mb" 'BEGIN{printf "%.2f", m/1024.0}')
  row="$ts,$ep,$host_used_gib,$host_avail_gib"
  for d in "${RENDERS[@]}"; do
    vram_b=$(cat "$d/device/mem_info_vram_used" 2>/dev/null || echo 0)
    busy=$(cat "$d/device/gpu_busy_percent" 2>/dev/null || echo 0)
    vram_gib=$(awk -v b="$vram_b" 'BEGIN{printf "%.2f", b/1073741824.0}')
    row+=",$vram_gib,$busy"
  done
  echo "$row" >> "$OUT"
  sleep "$INTERVAL"
done
