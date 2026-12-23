#!/usr/bin/env bash
# The GPU utilization of a job, a line a minute; run_daily.py and the job summary read it:
#
#   <epoch> <mean %> <card %> ...        the mean of the cards, then each card
#   mean GPU use X% over N min           once, when the job ends
#
# usage: gpu_util_log.sh <log> <watch pid> <testing flag> <max idle minutes>
#
# Once the testing flag (a file) is there, that many minutes in a row with every card at 0% send <watch pid> TERM: a
# job that uses none of its cards gives them back. The samples fall at random moments, so that a periodic load does
# not alias. It reads sysfs: no GPU context.
set -u

log=${1:?log} watched=${2:?watch pid} testing=${3:?testing flag} max_idle=${4:?max idle minutes}
idle=0
sysfs=${GPU_UTIL_SYSFS:-/sys/class/drm}
dev=${GPU_UTIL_DEV:-/dev/dri}
sample=${GPU_UTIL_SAMPLE:-5}
period=${GPU_UTIL_PERIOD:-60}

files=()
for card in "$sysfs"/renderD*; do
  [[ -r $card/device/gpu_busy_percent && -e $dev/${card##*/} ]] && files+=("$card/device/gpu_busy_percent")
done
if [[ ${#files[@]} -eq 0 ]]; then
  echo "gpu_util_log.sh: no card with a gpu_busy_percent under $sysfs that $dev holds" >&2
  exit 2
fi

summary() {
  local line
  line=$(awk 'NF > 2 && $1 ~ /^[0-9]+$/ {sum += $2; minutes++}
              END {if (minutes) printf "mean GPU use %.1f%% over %d min", sum / minutes, minutes}' "$log")
  [[ -z $line ]] || echo "$line" >> "$log"
}
trap 'summary; exit 0' TERM INT

sums=()
reset() {
  local index
  for index in "${!files[@]}"; do sums[index]=0; done
  count=0
}
reset
next=$(($(date +%s) + period))
while kill -0 "$watched" 2> /dev/null; do
  wait_ms=$(((RANDOM * 32768 + RANDOM) % (sample * 1000)))
  sleep "$(printf '%d.%03d' $((wait_ms / 1000)) $((wait_ms % 1000)))"
  for index in "${!files[@]}"; do
    read -r busy < "${files[index]}" 2> /dev/null || busy=0
    sums[index]=$((sums[index] + busy))
  done
  count=$((count + 1))
  sleep "$(printf '%d.%03d' $(((sample * 1000 - wait_ms) / 1000)) $(((sample * 1000 - wait_ms) % 1000)))"
  now=$(date +%s)
  if ((now >= next && count > 0)); then
    line=$(printf '%s\n' "${sums[@]}" | awk -v n="$count" '
      {card[NR] = $1 / n; total += $1 / n}
      END {printf "%.1f", total / NR; for (i = 1; i <= NR; i++) printf " %.1f", card[i]}')
    echo "$now $line" >> "$log"
    if [[ -e $testing ]]; then
      busy_total=0
      for index in "${!files[@]}"; do busy_total=$((busy_total + sums[index])); done
      if ((busy_total == 0)); then idle=$((idle + 1)); else idle=0; fi
      if ((idle >= max_idle)); then
        echo "$now idle $idle min: stopping" >> "$log"
        kill -TERM "$watched" 2> /dev/null
        break
      fi
    fi
    reset
    next=$((now + period))
  fi
done
summary
