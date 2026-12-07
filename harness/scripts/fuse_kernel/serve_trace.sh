#!/bin/bash
# serve_trace.sh: serve a model by AKLR's daily recipe and capture, per concurrency, the served step and a
# torch-profiler window of decode steps, with AKLR's own lines. Run it inside the framework's container, through
# `gpu_task.sh run` (one lock for the whole server's life: it stops the server's whole session when it ends).
#
#   serve_trace.sh --recipe JSON --model DIR --out DIR --client DIR [--conc 1,8,16,48] [--prompts N]
#                  [--steps 24] [--input 8192] [--output 1024] [--plain 0|1] [--profile 0|1] [--aklr 0|1]
#                  [--env NAME=VALUE ...]   (an arm's own setting, e.g. AKLR_MEASURED_DIR=<validate's measured files>)
#                  [--capture "<contract regex>;<calls a point>;<dir>[;<every k-th call, 7>]"]  (serving's inputs of those ops for opcheck
#                  --inputs: served without graphs, no profile, its step times not a number)
#
# --conc: the model's daily concurrencies, e2e.yaml's `concurrency` for it (the default is only a guess).
# A first start in a fresh container compiles (DeepSeek-V4.1 at TP4: 631 s cold, 301 s warm), and a lock lasts
# 15 minutes: start once with --conc 1 to warm the caches, then two or three concurrencies a run.
# --model: the weights on the node's local disk (`gpu_task.sh weights` copies them). --client: InferenceX's
# inferencex-e2e directory (the daily client, infx.bench_serving). Per concurrency C: a plain pass of --prompts
# requests (default 2 x C, at least 4: a step time, not a daily number) and a pass of one wave of C requests with a
# profiler window of --steps steps, opened once the C requests decode together (their prefills done). The trace counts once gzip reads it whole.
# Out: server.log (AKLR_TRACE=all), c<C>_plain.json/.log, prof/c<C>/*.trace.json.gz, cmd.txt (the command and env).
set -uo pipefail
RECIPE=; MODEL=; OUT=; CLIENT=; CONCS=1,8,16,48; PROMPTS=; STEPS=24; IN=8192; OUTLEN=1024; PLAIN=1; PROFILE=1; AKLR=1
EXTRA=(); CAPTURE=
while [ $# -gt 0 ]; do
  case $1 in
    --recipe) RECIPE=$2;; --model) MODEL=$2;; --out) OUT=$2;; --client) CLIENT=$2;; --conc) CONCS=$2;;
    --prompts) PROMPTS=$2;; --steps) STEPS=$2;; --input) IN=$2;; --output) OUTLEN=$2;; --plain) PLAIN=$2;;
    --profile) PROFILE=$2;; --aklr) AKLR=$2;; --env) EXTRA+=("$2");; --capture) CAPTURE=$2;;
    *) echo "unknown argument $1" >&2; exit 2;;
  esac
  shift 2
done
[ -f "$RECIPE" ] && [ -d "$MODEL" ] && [ -n "$OUT" ] && [ -d "$CLIENT" ] || {
  sed -n '2,16p' "$0"
  exit 2
}
mkdir -p "$OUT/prof"
PORT=$((20000 + RANDOM % 10000)) # not from the ephemeral range: a client's port can take it
FRAMEWORK=$(python3 -c "import json, sys; c = ' '.join(json.load(open(sys.argv[1]))['launch']['command']); print('vllm' if 'vllm' in c else 'sglang')" "$RECIPE")
NAME=$(python3 -c "import json, sys; print(json.load(open(sys.argv[1]))['served_model_name'])" "$RECIPE")
mapfile -t CMD < <(python3 - "$RECIPE" "$MODEL" "$PORT" << 'PY'
import json, sys
r = json.load(open(sys.argv[1]))
for a in r["launch"]["command"]:
    print(a.replace("${E2E_MODEL_PATH}", sys.argv[2]).replace("${E2E_PORT}", sys.argv[3]))
PY
)
eval "export $(python3 -c "import json, shlex, sys; print(' '.join(f'{k}={shlex.quote(str(v))}' for k, v in json.load(open(sys.argv[1]))['launch'].get('env', {}).items()))" "$RECIPE")"
on=$([ "$AKLR" = 1 ] && echo 1 || echo 0)
if [ "$FRAMEWORK" = sglang ]; then
  export AKLR_SGLANG_PLUGIN=$on SGLANG_TORCH_PROFILER_DIR=$OUT/prof
else
  export AKLR_VLLM_PLUGIN=$on VLLM_TORCH_PROFILER_DIR=$OUT/prof # vLLM before 0.34
  # vLLM 0.34 reads only --profiler-config, and without it registers no /start_profile; the API process skips
  if [ "$PROFILE" = 1 ] && ! printf '%s\n' "${CMD[@]}" | grep -q -- "--profiler-config"; then
    CMD+=(--profiler-config "{\"profiler\": \"torch\", \"torch_profiler_dir\": \"$OUT/prof\", \"torch_profiler_with_stack\": false, \"ignore_frontend\": true}")
  fi
fi
export AKLR_DISABLE=$((1 - on)) AKLR_AITER_PLUGIN=$on AKLR_TRACE=all
for kv in "${EXTRA[@]}"; do export "${kv?}"; done # an arm's own: AKLR_MEASURED_DIR=<validate's measured files>
if [ -n "$CAPTURE" ]; then # serving's own inputs of some ops, for opcheck --inputs: eager, so its times are no number
  export FK_CAPTURE=$CAPTURE PYTHONPATH=$(cd "$(dirname "$0")" && pwd)/capture${PYTHONPATH:+:$PYTHONPATH}
  CMD+=("$([ "$FRAMEWORK" = sglang ] && echo --disable-cuda-graph || echo --enforce-eager)")
  PROFILE=0
  [ "$OUTLEN" = 1024 ] && OUTLEN=64 # inputs, not a run: eager decode of 1024 tokens outlasted a 14-minute lock
fi
{
  echo "port $PORT; ${CMD[*]}"
  env | grep -E "^(AKLR|SGLANG|VLLM|AITER|HSA|ROCM|HIP)" | sort
} > "$OUT/cmd.txt"
echo "cards: $(rocm-smi --showid 2> /dev/null | grep -o 'GPU\[[0-9]*\]' | sort -u | wc -l) (rocm-smi), $(python3 -c 'import torch; print(torch.cuda.device_count())') (torch)"
# a server pinning host memory (vLLM's KV or an engram table) stalls on reclaim when the page cache holds the rest:
# DeepSeek-V4.1 at TP2 never got its 47 GB a rank with 15 GB free after the weights' copy. Drop the model's own
# files from the cache (posix_fadvise, nobody else's) when less than 200 GB is free, until 250 GB is.
free_gb=$(awk '/MemFree/ {print int($2 / 1048576)}' /proc/meminfo)
if [ "${free_gb:-0}" -lt 200 ]; then
  python3 - "$MODEL" << 'PY'
import os, sys

def free_gb():
    for line in open("/proc/meminfo"):
        if line.startswith("MemFree"):
            return int(line.split()[1]) / 1048576

# only as much as the server needs: every file dropped is read cold again (48 shards at 21 s each)
for root, _, files in os.walk(sys.argv[1], followlinks=True):
    for name in sorted(files):
        if free_gb() >= 250:
            sys.exit(0)
        try:
            fd = os.open(os.path.join(root, name), os.O_RDONLY)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            os.close(fd)
        except OSError:
            pass
PY
  echo "host memory free: ${free_gb} GB; the model's files dropped from the page cache: $(awk '/MemFree/ {print int($2 / 1048576)}' /proc/meminfo) GB"
fi
t0=$(date +%s)
"${CMD[@]}" > "$OUT/server.log" 2>&1 &
SERVER=$!
n=0
until curl -sf -m 5 "http://127.0.0.1:$PORT/v1/models" > /dev/null; do
  kill -0 $SERVER 2> /dev/null || {
    echo "the server exited before it was ready: $OUT/server.log"
    exit 1
  }
  sleep 5
  n=$((n + 1))
  # where a slow start is, once a minute: a lock's limit then tells which stage it cut (loading, capture...)
  [ $((n % 12)) -eq 0 ] && echo "starting $(($(date +%s) - t0)) s: $(grep -aE 'Loading|loaded|took|Capturing|capture|offloaded|KV cache|ready' "$OUT/server.log" | grep -avE 'server_args|ServerArgs|non-default args' | tail -1 | tr -d '\r' | cut -c1-160)"
done
echo "ready after $(($(date +%s) - t0)) s"

client() { # concurrency prompts warmups name
  (cd "$CLIENT" && PYTHONPATH=$CLIENT python3 -m infx.bench_serving.benchmark_serving --backend vllm \
    --base-url "http://127.0.0.1:$PORT" --model "$NAME" --tokenizer "$MODEL" --trust-remote-code \
    --dataset-name random --random-input-len "$IN" --random-output-len "$OUTLEN" --random-range-ratio 1.0 \
    --seed "$1" --num-prompts "$2" --max-concurrency "$1" --request-rate inf --ignore-eos --num-warmups "$3" \
    --percentile-metrics ttft,tpot,itl,e2el --save-result --result-dir "$OUT" --result-filename "$4.json")
}
for C in ${CONCS//,/ }; do
  N=${PROMPTS:-$((C * 2 < 4 ? 4 : C * 2))}
  if [ -n "$CAPTURE" ]; then # inputs only: stop once the capture has stopped growing for a minute (eager decode is slow)
    client "$C" "$N" 0 "c${C}_capture" > "$OUT/c${C}_capture.log" 2>&1 &
    CC=$!
    dir=$(echo "$CAPTURE" | cut -d';' -f3) # the third field: a fourth is the sampling step
    # the quiet minute counts only once a request's call is in: an eager first request builds the framework's JIT
    # modules first (aiter's module_moe_asm, minutes), and a stop then killed the build mid-way, its lock left
    base=$(ls "$dir" 2> /dev/null | wc -l) last=-1 still=0
    while kill -0 $CC 2> /dev/null && [ $still -lt 6 ]; do
      sleep 10
      now=$(ls "$dir" 2> /dev/null | wc -l)
      [ "$now" -gt "$base" ] || continue
      [ "$now" = "$last" ] && still=$((still + 1)) || still=0
      last=$now
    done
    kill $CC 2> /dev/null
    wait $CC 2> /dev/null
    echo "c$C capture: $(ls "$dir" | wc -l) calls in $dir"
    continue
  fi
  if [ "$PLAIN" = 1 ]; then
    plain_from=$(wc -l < "$OUT/server.log")
    client "$C" "$N" "$C" "c${C}_plain" > "$OUT/c${C}_plain.log" 2>&1
    # a stall inside the pass (not the pause between concurrencies) makes its numbers worthless (step 10); vLLM logs
    # its engine's throughput every ten seconds instead of each batch: a gap there is over 20 s
    pattern=$([ "$FRAMEWORK" = sglang ] && echo "Decode batch" || echo "log_stats")
    limit=$([ "$FRAMEWORK" = sglang ] && echo 8 || echo 20)
    tail -n +"$plain_from" "$OUT/server.log" | PATTERN=$pattern LIMIT=$limit python3 -c "
import re, sys
from datetime import datetime
import os
pattern, limit = os.environ['PATTERN'], float(os.environ['LIMIT'])
times = []
for line in sys.stdin:
    line = re.sub(r'\x1b\[[0-9;]*m', '', line)  # vLLM 0.34's Rust frontend colours its lines
    if pattern not in line:
        continue
    # SGLang: [2026-12-05 21:00:31 TP0], or with one GPU no rank: [2026-12-06 08:48:07] (Qwen3.8: 0 lines read)
    if (m := re.match(r'\[(\S+ \S+)(?: TP0)?\]', line)):
        times.append(datetime.strptime(m[1], '%Y-%m-%d %H:%M:%S'))
    elif (m := re.search(r'INFO\S* +(\d\d-\d\d \d\d:\d\d:\d\d)', line)):  # vLLM: INFO 12-07 04:13:31 [log_stats...]
        times.append(datetime.strptime('2000-' + m[1], '%Y-%m-%d %H:%M:%S'))
gaps = [(b - a).total_seconds() for a, b in zip(times, times[1:])]
long = [g for g in gaps if g > limit]
print(f'c$C plain: {len(times)} progress lines, longest gap {max(gaps, default=0):.0f} s' + (f' (!) {len(long)} gaps over {limit:.0f} s: a stall' if long else '') + (' (no progress lines: not checked)' if not times else ''))
"
    echo "c$C plain: $(grep -E 'Median ITL|Median TPOT|Output token throughput' "$OUT/c${C}_plain.log" | tr -s ' ' | tr '\n' ';')"
  fi
  [ "$PROFILE" = 1 ] || continue
  from=$(wc -l < "$OUT/server.log")
  # one wave of C requests: their prefills come first and then only decode steps, as long as the outputs last (a
  # second wave's prefills would interleave, and waiting them out outlasted the requests: no window at 16)
  client "$C" "$C" 0 "c${C}_prof" > "$OUT/c${C}_prof.log" 2>&1 &
  CP=$!
  if [ "$FRAMEWORK" = sglang ]; then
    for _ in $(seq 600); do # the wave decoding together
      tail -n +"$from" "$OUT/server.log" | grep -qE "Decode batch.*#running-req: $C," && break
      sleep 0.5
    done
    # and its prefills done: 48 prompts of 8K prefill in about 24 batches, still running when the decode line of
    # 48 requests first shows (a window opened then held two decode steps of 24)
    # until the last five batch lines are decodes of all C requests (chunked prefill puts decode lines between its
    # chunks, and a quiet second can fall between two of them: a window opened then held prefill at 48)
    for _ in $(seq 240); do
      tail -n +"$from" "$OUT/server.log" | grep -E "(Decode|Prefill) batch" | grep -E " TP0\]|^\[[0-9-]+ [0-9:]+\] " | tail -5 \
        | grep -c "Decode batch.*#running-req: $C," | grep -qx 5 && break
      sleep 1
    done
  else # vLLM logs no batch line a step: its /metrics count the running requests (a fixed wait outlasted the
    # wave: one request of 1024 tokens took 1.6 s at speculative acceptance 4, and the window opened on an idle server)
    for _ in $(seq 600); do
      running=$(curl -s -m 2 "http://127.0.0.1:$PORT/metrics" | awk '/^vllm:num_requests_running/ {s += $2} END {print int(s)}')
      waiting=$(curl -s -m 2 "http://127.0.0.1:$PORT/metrics" | awk '/^vllm:num_requests_waiting/ {s += $2} END {print int(s)}')
      [ "${running:-0}" -ge "$C" ] && [ "${waiting:-0}" -eq 0 ] && break
      sleep 0.2
    done
  fi
  mkdir -p "$OUT/prof/c$C"
  window=$(wc -l < "$OUT/server.log")
  if [ "$FRAMEWORK" = sglang ]; then
    curl -s -m 600 -X POST "http://127.0.0.1:$PORT/start_profile" -H 'Content-Type: application/json' \
      -d "{\"output_dir\": \"$OUT/prof/c$C\", \"num_steps\": $STEPS, \"activities\": [\"CPU\", \"GPU\"]}" > /dev/null
  else # vLLM writes into the server-wide directory: move this window's files under prof/c<C>
    before=$(ls "$OUT"/prof/*.gz 2> /dev/null | sort)
    # its window is a time, not steps: --steps steps of the plain pass's median ITL (a step at stream interval 1),
    # 1 to 10 s; 3 s without a plain pass (c32 at 23.7 ms held 127 steps, and its export stopped the engine 10 s)
    hold=$(python3 -c "
import json, sys
try:
    itl = json.load(open(sys.argv[1])).get('median_itl_ms') or 0
except OSError:
    itl = 0
print(f'{min(max(int(sys.argv[2]) * itl / 1000 * 1.2, 1), 10):.2f}' if itl else 3)
" "$OUT/c${C}_plain.json" "$STEPS")
    echo "c$C window: $hold s"
    curl -s -m 60 -X POST "http://127.0.0.1:$PORT/start_profile" > /dev/null
    sleep "$hold"
    curl -s -m 600 -X POST "http://127.0.0.1:$PORT/stop_profile" > /dev/null
    for _ in $(seq 120); do
      new=$(comm -13 <(echo "$before") <(ls "$OUT"/prof/*.gz 2> /dev/null | sort))
      [ -n "$new" ] && sleep 5 && break
      sleep 1
    done
    for f in $(comm -13 <(echo "$before") <(ls "$OUT"/prof/*.gz 2> /dev/null | sort)); do mv "$f" "$OUT/prof/c$C/"; done
  fi
  trace=
  for _ in $(seq 300); do
    trace=$(ls "$OUT"/prof/c"$C"/*.gz 2> /dev/null | head -1)
    [ -n "$trace" ] && gzip -t "$trace" 2> /dev/null && break
    trace=
    sleep 1
  done
  kill $CP 2> /dev/null
  wait $CP 2> /dev/null
  echo "c$C trace: ${trace:-none written in 300 s}"
  if [ "$FRAMEWORK" = sglang ]; then # what the window held, by the server's own lines
    lines=$(tail -n +"$window" "$OUT/server.log")
    at=$(echo "$lines" | grep -c "Decode batch.*#running-req: $C,")
    off=$(echo "$lines" | grep "Decode batch" | grep -vc "#running-req: $C,")
    pre=$(echo "$lines" | grep -c "Prefill batch")
    echo "c$C window: $at decode lines at $C requests, $off at other counts, $pre prefill lines"
    [ "$off" -gt "$at" ] || [ "$pre" -gt 0 ] && echo "c$C (!) the window holds other steps than $C requests decoding: check the trace's batch sizes"
  fi
done
kill $SERVER 2> /dev/null
echo "done after $(($(date +%s) - t0)) s"
