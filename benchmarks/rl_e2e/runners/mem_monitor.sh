#!/usr/bin/env bash
# Sample the cards' memory and use and the host's memory from sysfs (no GPU context) while a process lives.
# profilers/parse_baseline_logs.py reads the file, each run's samples by its window.
# Usage: mem_monitor.sh <out_csv> <watch_pid> <interval_sec>
set -u

OUT="${1:?out_csv required}"
WATCH_PID="${2:?watch_pid required}"
INTERVAL="${3:?interval_sec required}"

# by PCI address: the order of the device ids
mapfile -t RENDERS < <(
  for d in /sys/class/drm/renderD*; do
    [ -r "$d/device/mem_info_vram_used" ] || continue
    echo "$(awk -F= '/^PCI_SLOT_NAME=/{print $2}' "$d/device/uevent") $d"
  done | sort | awk '{print $2}'
)

header="timestamp,epoch,host_used_gib,host_avail_gib"
for i in "${!RENDERS[@]}"; do
  header+=",gpu${i}_vram_gib,gpu${i}_busy_pct"
done
echo "$header" > "$OUT"

while kill -0 "$WATCH_PID" 2> /dev/null; do
  row="$(date '+%F %T,%s'),$(free -m | awk '/^Mem:/{printf "%.2f,%.2f", $3/1024, $7/1024}')"
  for d in "${RENDERS[@]}"; do
    row+=",$(awk '{printf "%.2f", $1/2^30}' "$d/device/mem_info_vram_used"),$(cat "$d/device/gpu_busy_percent")"
  done
  echo "$row" >> "$OUT"
  sleep "$INTERVAL"
done
