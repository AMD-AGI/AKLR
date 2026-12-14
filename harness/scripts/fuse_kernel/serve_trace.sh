#!/bin/bash
# serve_trace.sh: serve a model by AKLR's daily recipe and capture, per concurrency, the served step and a
# torch-profiler window of decode steps, with AKLR's own lines. Run it inside the framework's container, through
# `gpu_task.sh run` (one lock for the whole server's life: it stops the server's whole session when it ends).
#
#   serve_trace.sh --recipe JSON --model DIR --out DIR --client DIR [--conc 1,8,16,48] [--prompts N|daily]
#                  [--steps 24] [--input 8192] [--output 1024] [--prof-output 1024] [--settle-lines 3]
#                  [--plain 0|1] [--prime 0|1] [--profile 0|1] [--warm READERS] [--hang 20]
#                  [--aklr 0|1] [--hub DIR[,DIR...]] [--synthetic 0|1] [--between CMD]
#                  [--env NAME=VALUE ...]   (an arm's own setting, e.g. AKLR_MEASURED_DIR=<validate's measured files>)
#                  [--calls "<module>:<function>;<calls a row count>;<dir>[;<every k-th call>]"]  (a framework function's
#                  served calls, capture/fk_calls.py: for fuse_kernel replay and scaffold --calls; eager, no profile;
#                  several functions in one server joined by `|`; rank 0's calls from the server's ready on, FK_CALLS_RANKS
#                  and FK_CALLS_PT=0 as fk_calls.py says)
#                  [--shapes 0|1]  (vLLM: the profile windows with each op's recorded shapes, served without graphs, so
#                  that triage reads a kernel's own rows (a draft's attention at 7 rows a request, not the verify's 8);
#                  its step times not a number)
#                  [--capture "<contract regex>;<calls a point>;<dir>[;<every k-th call, 7>]"]  (serving's inputs of those ops for opcheck
#                  --inputs: served without graphs, no profile, its step times not a number)
#                  [--routes DIR[;slots;width;every k-th layer]]  (served routing: each MoE layer's top-k ids, recorded inside the graphs as outside
#                  them by capture/fk_routes.py, one small kernel a routing call; `fuse_kernel routes DIR` reads it)
#                  [--drop ARG ...]  (an argument of the recipe's command left out: a whole-layer kernel that routes
#                  inside itself, --monokernel, calls no router, so --routes serves its rows without it)
#                  [--glue-off 0|1]  (with --routes, vLLM: vLLM's routed-expert capture on (--enable-return-routed-
#                  experts, with the prefix caching it requires), under which a model's decode glue that routes inside
#                  itself steps aside, so that every routing call reaches fk_routes: vLLM 0.35's MiniMax-M3 glue takes
#                  the pure-decode steps of 24-192 rows, and the 12-12 routes run recorded none of c8's and c16's.
#                  ROUTES ONLY: that server is not the daily's (no glue, a capture on), so no profile window, and its
#                  passes are load, c<C>_load.json/.log, not plain passes: no timing is read from it)
#
# --conc: the model's daily concurrencies, e2e.yaml's `concurrency` for it (the default is only a guess).
# A first start in a fresh container compiles (DeepSeek-V4.1 at TP4: 631 s cold, 301 s warm), and a lock lasts
# 15 minutes: start once with --conc 1 to warm the caches, then two or three concurrencies a run.
# --model: the weights on the node's local disk (`gpu_task.sh weights` copies them). --hub: where else the recipe's
# other hub names (a draft) have local copies (models--<org>--<name>), after --model's own directory: weights read
# from another's directory, which takes no copy of ours. --client: InferenceX's
# inferencex-e2e directory (the daily client, infx.bench_serving). Per concurrency C: a plain pass of --prompts
# requests (default 2 x C, at least 4: a step time, not a daily number; `daily`: max(10 x C, 100), the daily e2e's
# count, for an arm whose numbers count), after 2 x C warm-ups as the daily client's (--prime 1: and before those one
# untimed wave of C requests at the level, whose numbers nobody reads: a kernel only this level's shapes reach compiles
# there, not in the timed pass; a c8 rerun alone, 12-15, compiled Triton's _gemm_a16_w16 in its timed window three
# times in four, where the five levels run together had compiled it between c1 and c2), and a pass of one wave of C requests with a
# profiler window of --steps steps, opened once the C requests decode together (their prefills done). The trace counts once gzip reads it whole.
# On SGLang the window opens after --settle-lines decode lines of (90% of) the C requests in a row: a decode
# line stands for 40 decode steps (its decode_log_interval) and a prefill chunk logs its own line, so three mean 120
# steps with no prefill. Five (200 steps) opened Kimi-K3's waves of 1024 tokens at speculative acceptance 4 with two
# steps left. --prof-output (default --output) lengthens the wave's outputs, but SGLang then admits fewer requests at
# once (Kimi-K3 at 48: all 48 at 1024 tokens, 45 at 2048).
# --synthetic 0: the recipe's speculative decoding without its synthetic acceptance (vLLM's rejection_sample_method
# "synthetic" and synthetic_acceptance_*, any flag named synthetic): drafts are verified, as an accuracy run needs and
# as a prefill-side gain is checked (a synthetic acceptance lands a wave's prefills together). --between CMD: run CMD
# once the concurrencies are done (--conc '' for none), the server still up, with FK_PORT, FK_SERVED (the served
# name), FK_MODEL and FK_OUT exported; its exit code is printed (pair.sh's accuracy arms).
# Out: server.log (AKLR_TRACE=all), c<C>_plain.json/.log, prof/c<C>/*.trace.json.gz, cmd.txt (the command and env);
# with --glue-off 1 c<C>_load.json/.log and ROUTES_ONLY in place of the plain passes and the windows.
set -uo pipefail
RECIPE=; MODEL=; OUT=; CLIENT=; CONCS=1,8,16,48; PROMPTS=; STEPS=24; IN=8192; OUTLEN=1024; PROF_OUT=; PLAIN=1; PROFILE=1
PRIME=0
WARM=0; HANG=20
AKLR=1; SETTLE=3; SYNTHETIC=1; BETWEEN=
EXTRA=(); CAPTURE=; HUB=; CALLS=; ROUTES=; DROP=(); SHAPES=0; GLUE_OFF=0; PROFILE_ASKED=
usage() { awk 'NR > 1 && /^#/ {sub(/^# ?/, ""); print; next} NR > 1 {exit}' "$0"; }
while [ $# -gt 0 ]; do
  case $1 in
    -h | --help) usage; exit 0;;
    --recipe) RECIPE=$2;; --model) MODEL=$2;; --out) OUT=$2;; --client) CLIENT=$2;; --conc) CONCS=$2;;
    --prompts) PROMPTS=$2;; --steps) STEPS=$2;; --input) IN=$2;; --output) OUTLEN=$2;; --plain) PLAIN=$2;; --prime) PRIME=$2;;
    --prof-output) PROF_OUT=$2;; --settle-lines) SETTLE=$2;; --warm) WARM=$2;; --hang) HANG=$2;;
    --profile) PROFILE=$2; PROFILE_ASKED=$2;; --aklr) AKLR=$2;; --env) EXTRA+=("$2");; --capture) CAPTURE=$2;; --hub) HUB=$2;;
    --routes) ROUTES=$2;; --drop) DROP+=("$2");; --glue-off) GLUE_OFF=$2;;
    --synthetic) SYNTHETIC=$2;; --between) BETWEEN=$2;; --calls) CALLS=$2;; --shapes) SHAPES=$2;;
    *) echo "unknown argument $1" >&2; exit 2;;
  esac
  shift 2
done
PROF_OUT=${PROF_OUT:-$OUTLEN}
PASS=plain # a concurrency's pass: plain, or load where the server is no timing (--glue-off)
if [ "$GLUE_OFF" = 1 ]; then
  [ -n "$ROUTES" ] || { echo "--glue-off 1 serves routes only: give it --routes DIR" >&2; exit 2; }
  [ "$PROFILE_ASKED" != 1 ] || { echo "--glue-off 1 serves routes only: no profile window (--profile 1) beside it" >&2; exit 2; }
  PROFILE=0 PASS=load
fi
{ [ -f "$RECIPE" ] && [ -d "$MODEL" ] && [ -n "$OUT" ] && [ -d "$CLIENT" ]; } || {
  usage
  echo "(needs --recipe FILE, --model DIR, --out and --client DIR)"
  exit 2
}
# a hub cache's model directory (models--org--name with snapshots/) serves from the snapshot refs/main names: vLLM
# takes a directory with config.json and refused the hub directory itself (Kimi-K3 on vLLM 0.35.0, 12-09)
if [ ! -f "$MODEL/config.json" ] && [ -d "$MODEL/snapshots" ]; then
  rev=$(cat "$MODEL/refs/main" 2> /dev/null)
  [ -n "$rev" ] || rev=$(find "$MODEL/snapshots" -mindepth 1 -maxdepth 1 -printf '%f\n' | head -1)
  MODEL=$MODEL/snapshots/$rev
fi
[ -f "$MODEL/config.json" ] || { echo "--model $MODEL holds no config.json (a model's directory, or a hub cache's)" >&2; exit 2; }
mkdir -p "$OUT/prof"
PORT=$((20000 + RANDOM % 10000)) # not from the ephemeral range: a client's port can take it
FRAMEWORK=$(python3 -c "import json, sys; c = ' '.join(json.load(open(sys.argv[1]))['launch']['command']); print('vllm' if 'vllm' in c else 'sglang')" "$RECIPE")
NAME=$(python3 -c "import json, sys; print(json.load(open(sys.argv[1]))['served_model_name'])" "$RECIPE")
# a hub name the recipe gives besides the model (Kimi-K3's DSpark draft: RadixArk/Kimi-K3-DSpark) is read from the
# hub, which the container has offline: it becomes its local copy beside --model (`gpu_task.sh weights` of its
# snapshot), and one with no copy is named before the start
mapfile -t CMD < <(python3 - "$RECIPE" "$MODEL" "$PORT" "$HUB" "$SYNTHETIC" << 'PY'
import json, os, re, sys
r = json.load(open(sys.argv[1]))
synthetic = sys.argv[5] != "0"
model = sys.argv[2].rstrip("/")
# beside --model: its parent, or a hub cache's root when --model is one of its snapshots
model = model.split("/snapshots/")[0] if "/snapshots/" in model else model
hubs = [os.path.dirname(model)] + [d for d in sys.argv[4].split(",") if d]
# the arguments that load from a path (a model, a draft, a tokenizer): --served-model-name is a name the client asks
paths = re.compile(r"--(model|tokenizer|tokenizer-path|[\w-]*model-path|[\w-]*draft-model[\w-]*)")


def local_copy(where, name):
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", name) or os.path.exists(name):
        return name
    tried = [os.path.join(h, "models--" + name.replace("/", "--")) for h in hubs]
    for local in tried:
        if os.path.isdir(local):
            snaps = os.path.join(local, "snapshots")  # a hub cache's: the snapshot refs/main names
            if not os.path.isfile(os.path.join(local, "config.json")) and os.path.isdir(snaps):
                try:
                    rev = open(os.path.join(local, "refs", "main")).read().strip()
                except OSError:
                    rev = sorted(os.listdir(snaps))[0] if os.listdir(snaps) else ""
                local = os.path.join(snaps, rev)
            print(f"{where} {name}: the local copy {local}", file=sys.stderr)
            return local
    print(f"(!) {where} {name}: a hub name with no local copy ({', '.join(tried)}): copy its snapshot with "
          "gpu_task.sh weights (--hub names where else to look), or the offline start fails on it", file=sys.stderr)
    return name


def verified(config):
    """A speculative config without its synthetic acceptance: the drafts verified."""
    if config.get("rejection_sample_method") == "synthetic":
        config.pop("rejection_sample_method")
    return {k: v for k, v in config.items() if "synthetic" not in k}


prev, skip = "", False
for a in r["launch"]["command"]:
    a = a.replace("${E2E_MODEL_PATH}", sys.argv[2]).replace("${E2E_PORT}", sys.argv[3])
    if not synthetic:
        if skip:  # a synthetic flag's value
            skip = False
            continue
        if a.startswith("--") and "synthetic" in a:
            skip = "=" not in a and not a.endswith("synthetic")
            continue
        if a.startswith("{") and "synthetic" in a:
            a = json.dumps(verified(json.loads(a)))
    if paths.fullmatch(prev):
        a = local_copy(prev, a)
    elif a.startswith("{") and '"model"' in a:  # vLLM's --speculative-config names its draft inside
        config = json.loads(a)
        if isinstance(config.get("model"), str):
            config["model"] = local_copy(f"{prev} model", config["model"])
            a = json.dumps(config)
    print(a)
    prev = a
PY
)
if [ "$GLUE_OFF" = 1 ]; then
  [ "$FRAMEWORK" = vllm ] || { echo "--glue-off 1: vLLM's routed-expert capture; $FRAMEWORK has none" >&2; exit 2; }
  # vLLM's routed-expert capture requires prefix caching: the recipe's --no-enable-prefix-caching becomes
  # --enable-prefix-caching (the daily's random prompts share no prefix)
  kept=()
  for a in "${CMD[@]}"; do [ "$a" = --no-enable-prefix-caching ] && kept+=(--enable-prefix-caching) || kept+=("$a"); done
  CMD=("${kept[@]}" --enable-return-routed-experts)
  echo "routes only (--glue-off 1): vLLM's routed-expert capture on, a decode glue that routes inside itself off;" \
    "this server's step times are not the daily's: no timing is read from it" > "$OUT/ROUTES_ONLY"
fi
for drop in "${DROP[@]}"; do
  kept=()
  for a in "${CMD[@]}"; do [ "$a" = "$drop" ] || kept+=("$a"); done
  [ ${#kept[@]} -lt ${#CMD[@]} ] || { echo "--drop $drop: no such argument in the recipe's command" >&2; exit 2; }
  CMD=("${kept[@]}")
done
eval "export $(python3 -c "import json, shlex, sys; print(' '.join(f'{k}={shlex.quote(str(v))}' for k, v in json.load(open(sys.argv[1]))['launch'].get('env', {}).items()))" "$RECIPE")"
on=$([ "$AKLR" = 1 ] && echo 1 || echo 0)
if [ "$FRAMEWORK" = sglang ]; then
  export AKLR_SGLANG_PLUGIN=$on SGLANG_TORCH_PROFILER_DIR=$OUT/prof
else
  export AKLR_VLLM_PLUGIN=$on VLLM_TORCH_PROFILER_DIR=$OUT/prof # vLLM before 0.34
  # vLLM 0.34 reads only --profiler-config, and without it registers no /start_profile; the API process skips
  if [ "$PROFILE" = 1 ] && ! printf '%s\n' "${CMD[@]}" | grep -q -- "--profiler-config"; then
    shapes=$([ "$SHAPES" = 1 ] && echo ', "torch_profiler_record_shapes": true')
    CMD+=(--profiler-config "{\"profiler\": \"torch\", \"torch_profiler_dir\": \"$OUT/prof\", \"torch_profiler_with_stack\": false, \"ignore_frontend\": true$shapes}")
  fi
  # the rows of each kernel's op: recorded shapes reach only the ops Python launches, so no graph replays
  [ "$SHAPES" = 1 ] && CMD+=(--enforce-eager)
fi
export AKLR_DISABLE=$((1 - on)) AKLR_AITER_PLUGIN=$on AKLR_TRACE=all
for kv in "${EXTRA[@]}"; do export "${kv?}"; done # an arm's own: AKLR_MEASURED_DIR=<validate's measured files>
if [ -n "$ROUTES" ]; then # served routing, inside the graphs: the step keeps its graphs and rows
  mkdir -p "${ROUTES%%;*}"
  here=$(cd "$(dirname "$0")" && pwd)
  export FK_ROUTES=$ROUTES PYTHONPATH=$here/capture${PYTHONPATH:+:$PYTHONPATH}
fi
if [ -n "$CALLS" ]; then # a framework function's served calls (fk_calls.py): eager, values reach Python only so
  here=$(cd "$(dirname "$0")" && pwd)
  # armed once the server is ready: the start's dummy runs (profile, KV sizing) take no row count's quota
  export FK_CALLS=$CALLS FK_CALLS_ARMED=$OUT/.calls_armed PYTHONPATH=$here/capture${PYTHONPATH:+:$PYTHONPATH}
  rm -f "$OUT/.calls_armed"
  [ -n "$CAPTURE" ] || CMD+=("$([ "$FRAMEWORK" = sglang ] && echo --disable-cuda-graph || echo --enforce-eager)")
  PROFILE=0
  [ "$OUTLEN" = 1024 ] && OUTLEN=64
fi
if [ -n "$CAPTURE" ]; then # serving's own inputs of some ops, for opcheck --inputs: eager, so its times are no number
  here=$(cd "$(dirname "$0")" && pwd)
  export FK_CAPTURE=$CAPTURE PYTHONPATH=$here/capture${PYTHONPATH:+:$PYTHONPATH}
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
# DeepSeek-V4.1 at TP2 never got its 47 GB a rank with 15 GB free after the weights' copy. drop_cache GiB drops the
# model's own files from the cache (posix_fadvise, nobody else's) until that much is free
drop_cache() {
  python3 - "$MODEL" "$1" << 'PY'
import os, sys

def free_gib():
    for line in open("/proc/meminfo"):
        if line.startswith("MemFree"):
            return int(line.split()[1]) / 1048576

# only as much as the server needs: every file dropped is read cold again (48 shards at 21 s each)
for root, _, files in os.walk(sys.argv[1], followlinks=True):
    for name in sorted(files):
        if free_gib() >= float(sys.argv[2]):
            sys.exit(0)
        try:
            fd = os.open(os.path.join(root, name), os.O_RDONLY)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            os.close(fd)
        except OSError:
            pass
PY
}
free_gib() { awk '/MemFree/ {print int($2 / 1048576)}' /proc/meminfo; }
free=$(free_gib)
if [ "${free:-0}" -lt 200 ]; then
  drop_cache 250
  echo "host memory free: ${free} GiB; the model's files dropped from the page cache: $(free_gib) GiB"
fi
# vLLM's CPU KV offload pins cpu_bytes_to_use_per_rank a rank once the weights are on the cards: Kimi-K3's daily
# recipe 8 x 209 GiB, which with its 1.5 TB of weights cached is more than a 2.75 TB node holds: pinned with the
# cache left, 230 GiB stayed free, pages kept migrating, and an all-reduce stalled 102 s in c48's window (pages
# migrating stop a card's queues: the box's --memory). So once every rank has loaded, the model's files leave the
# cache until that much and 250 GiB more are free
read -r PIN RANKS < <(printf '%s\n' "${CMD[@]}" | python3 -c '
import re, sys
args, pin, ranks = sys.stdin.read().split("\n"), 0, 1
for i, a in enumerate(args[:-1]):
    if a in ("--tensor-parallel-size", "-tp", "--tp-size", "--data-parallel-size", "-dp", "--dp-size"):
        ranks *= int(args[i + 1])
    pin = max([pin] + [int(m) for m in re.findall(r"\"cpu_bytes_to_use_per_rank\"\s*:\s*(\d+)", a)])
print(pin * ranks >> 30, ranks)')
# --warm READERS: warm.py reads the weights into the page cache first, holding the lock while it does: on a node,
# `gpu_task.sh warm` before the lock does it with the cards free (Kimi-K3: 1.5 TB, about 2 minutes)
# else it counts what the cache still holds (a server beside it can take a warm back before the lock comes)
python3 "$(cd "$(dirname "$0")" && pwd)/warm.py" "$MODEL" "$WARM"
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
  if [ "${PIN:-0}" -gt 0 ] && [ "$(grep -ac "Model loading took" "$OUT/server.log")" -ge "$RANKS" ]; then
    before=$(free_gib)
    drop_cache $((PIN + 250))
    echo "loaded on all $RANKS ranks: the model's files dropped from the page cache for the $PIN GiB the recipe pins" \
      "(host memory free $before -> $(free_gib) GiB)"
    PIN=0
  fi
  # where a slow start is, once a minute: a lock's limit then tells which stage it cut (loading, capture...)
  # a progress bar redraws itself with \r on one line (SGLang's "Multi-thread loading shards: 29%"): split those first,
  # or a 15-minute weight load showed the last line before it all along. aiter's JIT builds count too: Kimi-K3
  # SGLang's 6 minutes of them read "Capturing batches 0/23" all along, a stall to the eye
  [ $((n % 12)) -eq 0 ] && echo "starting $(($(date +%s) - t0)) s: $(tr '\r' '\n' < "$OUT/server.log" | grep -aiE 'loading|loaded|took|capturing|offloaded|KV cache|ready|baton|build \[' | grep -avE 'server_args|ServerArgs|non-default args' | tail -1 | cut -c1-160)"
done
echo "ready after $(($(date +%s) - t0)) s"
[ -n "$CALLS" ] && touch "$OUT/.calls_armed"

client() { # concurrency prompts warmups name [seed, default the concurrency] [output length, default --output]
  (cd "$CLIENT" && PYTHONPATH=$CLIENT python3 -m infx.bench_serving.benchmark_serving --backend vllm \
    --base-url "http://127.0.0.1:$PORT" --model "$NAME" --tokenizer "$MODEL" --trust-remote-code \
    --dataset-name random --random-input-len "$IN" --random-output-len "${6:-$OUTLEN}" --random-range-ratio 1.0 \
    --seed "${5:-$1}" --num-prompts "$2" --max-concurrency "$1" --request-rate inf --ignore-eos --num-warmups "$3" \
    --percentile-metrics ttft,tpot,itl,e2el --save-result --result-dir "$OUT" --result-filename "$4.json")
}
drain() { # a killed client leaves its requests running: SGLang does not abort them when the connection closes (c2's
  # wave ran on 1000 tokens into c8's, whose window then never saw 8 requests alone, and a wave's tail would run into
  # the next plain pass): abort them all, and wait until the batch lines have stopped for 5 s
  [ "$FRAMEWORK" = sglang ] || return 0
  curl -s -m 10 -X POST "http://127.0.0.1:$PORT/abort_request" -H 'Content-Type: application/json' \
    -d '{"abort_all": true}' > /dev/null
  local n=-1 m still=0
  for _ in $(seq 90); do
    m=$(grep -cE "(Decode|Prefill) batch" "$OUT/server.log")
    [ "$m" = "$n" ] && still=$((still + 1)) || still=0
    n=$m
    [ $still -ge 5 ] && return 0
    sleep 1
  done
  echo "c$C (!) the server still logs batches 90 s after abort_request: the next concurrency shares it"
}
decodes_at_least() { # batch lines on stdin: how many are decode lines of at least $1 running requests
  awk -v m="$1" '/Decode batch/ && match($0, /#running-req: [0-9]+/) { if (substr($0, RSTART + 14, RLENGTH - 14) + 0 >= m) n++ } END { print n + 0 }'
}
# a pass's client, ending the run when the server logs no progress for --hang minutes: Kimi-K3's vLLM server held
# its first request with half its ranks spinning at 0% GPU, and the run would have held the lock to its end. Long
# enough for a first request's JIT builds and a slow first prefill that recovers on its own (minutes)
PROGRESS=$([ "$FRAMEWORK" = sglang ] && echo "(Decode|Prefill) batch" || echo "log_stats|Engine [0-9]+: Avg prompt throughput")
watched() { # pid label
  local pid=$1 label=$2 seen last
  seen=$(stat -c %s "$OUT/server.log") last=$(date +%s)
  while kill -0 "$pid" 2> /dev/null; do
    sleep 10
    if tail -c +$((seen + 1)) "$OUT/server.log" | grep -qaE "$PROGRESS"; then
      last=$(date +%s)
    elif [ $(($(date +%s) - last)) -ge $((HANG * 60)) ]; then
      echo "$label (!) the server logged no progress in $HANG minutes: a hang (a bare node's host memory full under a"
      echo "  server's pinned KV: box --memory as the CI pod's); stopping the run"
      kill "$pid" 2> /dev/null
      wait "$pid" 2> /dev/null
      kill $SERVER 2> /dev/null
      exit 3
    fi
    seen=$(stat -c %s "$OUT/server.log")
  done
  wait "$pid"
}
for C in ${CONCS//,/ }; do
  # a wave of C requests at once need not all run at once: SGLang held Kimi-K3's wave of 48 prompts of 8K at 46
  # running and 2 queued with its pools under half full, and let the last two in only as the first ones ended. A
  # window counts a decode line of at least 90% of C requests (as serving at C runs anyway)
  FLOOR=$(( (C * 9 + 9) / 10 ))
  if [ "$PROMPTS" = daily ]; then N=$((C * 10 < 100 ? 100 : C * 10)); else N=${PROMPTS:-$((C * 2 < 4 ? 4 : C * 2))}; fi
  if [ -n "$CAPTURE" ]; then # inputs only: stop once the capture has stopped growing for a minute (eager decode is slow)
    client "$C" "$N" 0 "c${C}_capture" > "$OUT/c${C}_capture.log" 2>&1 &
    CC=$!
    dir=$(echo "$CAPTURE" | cut -d';' -f3) # the third field: a fourth is the sampling step
    # the quiet minute counts only once a request's call is in: an eager first request builds the framework's JIT
    # modules first (aiter's module_moe_asm, minutes), and a stop then killed the build mid-way, its lock left
    base=$(find "$dir" -mindepth 1 -maxdepth 1 2> /dev/null | wc -l) last=-1 still=0
    while kill -0 $CC 2> /dev/null && [ $still -lt 6 ]; do
      sleep 10
      now=$(find "$dir" -mindepth 1 -maxdepth 1 2> /dev/null | wc -l)
      [ "$now" -gt "$base" ] || continue
      [ "$now" = "$last" ] && still=$((still + 1)) || still=0
      last=$now
    done
    kill $CC 2> /dev/null
    wait $CC 2> /dev/null
    drain
    echo "c$C capture: $(find "$dir" -mindepth 1 -maxdepth 1 | wc -l) calls in $dir"
    continue
  fi
  if [ "$PLAIN" = 1 ] && [ "$PRIME" = 1 ]; then
    # its own seed: the plain pass's prompts drawn again would be served from the prefix cache
    client "$C" "$C" 0 "c${C}_prime" $((C + 7919)) > "$OUT/c${C}_prime.log" 2>&1 &
    watched $! "c$C prime"
    drain
    echo "c$C prime: one untimed wave of $C requests"
  fi
  if [ "$PLAIN" = 1 ]; then
    plain_from=$(wc -l < "$OUT/server.log")
    client "$C" "$N" $((2 * C)) "c${C}_$PASS" > "$OUT/c${C}_$PASS.log" 2>&1 &
    watched $! "c$C plain"
    # a stall inside the pass (not the pause between concurrencies) makes its numbers worthless (step 10); vLLM logs
    # its engine's throughput every ten seconds instead of each batch: a gap there is over 20 s. SGLang's prefill
    # batches count as progress: a wave of 8K prompts prefills for 9-21 s with no decode line (Kimi-K3 at 8 and 48)
    # (vLLM 0.34 names its stats line by its logger, not log_stats: "[loggers.py:335] Engine 000: Avg prompt
    # throughput ...", and Kimi-K3's plain passes read "0 progress lines: not checked")
    pattern=$([ "$FRAMEWORK" = sglang ] && echo "(Decode|Prefill) batch" || echo "log_stats|Engine [0-9]+: Avg prompt throughput")
    limit=$([ "$FRAMEWORK" = sglang ] && echo 8 || echo 20)
    tail -n +"$plain_from" "$OUT/server.log" | PATTERN=$pattern LIMIT=$limit python3 -c "
import re, sys
from datetime import datetime
import os
pattern, limit = os.environ['PATTERN'], float(os.environ['LIMIT'])
times = []
for line in sys.stdin:
    line = re.sub(r'\x1b\[[0-9;]*m', '', line)  # vLLM 0.34's Rust frontend colours its lines
    if not re.search(pattern, line):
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
    if [ "$PASS" = plain ]; then
      echo "c$C plain: $(grep -E 'Median ITL|Median TPOT|Output token throughput' "$OUT/c${C}_plain.log" | tr -s ' ' | tr '\n' ';')"
    else
      echo "c$C load: $(grep -E 'Successful requests' "$OUT/c${C}_load.log" | tr -s ' ') (routes only: not a timing)"
    fi
  fi
  [ "$PROFILE" = 1 ] || continue
  from=$(wc -l < "$OUT/server.log")
  # vLLM counts a request's first token once its prefill is done: the wave's prefills are over when that count has
  # grown by the wave
  firsts() { curl -s -m 2 "http://127.0.0.1:$PORT/metrics" | awk '/^vllm:time_to_first_token_seconds_count/ {s += $2} END {print int(s)}'; }
  [ "$FRAMEWORK" = sglang ] || firsts0=$(firsts)
  # one wave of C requests: their prefills come first and then only decode steps, as long as the outputs last (a
  # second wave's prefills would interleave, and waiting them out outlasted the requests: no window at 16). Its
  # prompts are not the plain pass's: the same seed drew the same prompts, served from the prefix cache with
  # speculative acceptance doubled (Kimi-K3 at 1: 8128 of 8192 tokens cached, 3.1 -> 5.9-7.4 accepted), and the wave
  # was over in four batch lines, before a window could open
  client "$C" "$C" 0 "c${C}_prof" $((C + 7919)) "$PROF_OUT" > "$OUT/c${C}_prof.log" 2>&1 &
  CP=$!
  if [ "$FRAMEWORK" = sglang ]; then
    for _ in $(seq 600); do # the wave decoding together
      [ "$(tail -n +"$from" "$OUT/server.log" | decodes_at_least $FLOOR)" -gt 0 ] && break
      sleep 0.5
    done
    # and its prefills done: 48 prompts of 8K prefill in about 24 batches, still running when the decode line of
    # 48 requests first shows (a window opened then held two decode steps of 24)
    # until the last --settle-lines batch lines are decodes of FLOOR requests or more (chunked prefill puts
    # decode lines between its chunks, and a quiet second can fall between two of them: a window opened then held
    # prefill at 48)
    settled=
    for _ in $(seq 240); do
      last=$(tail -n +"$from" "$OUT/server.log" | grep -E "(Decode|Prefill) batch" | grep -E " TP0\]|^\[[0-9-]+ [0-9:]+\] " \
        | tail -"$SETTLE")
      # requests still queued then wait for room, not in a prefill: Kimi-K3's wave of 48 ran 46 with 2 queued for three
      # decode lines, and by the time those two were in, the first ones were ending (41, 27, 18 running)
      [ "$(echo "$last" | decodes_at_least $FLOOR)" = "$SETTLE" ] && { settled=1; break; }
      kill -0 $CP 2> /dev/null || break
      sleep 1
    done
    # a window opened on an idle server never fills its steps: the profile call then hung on until its curl gave up
    if [ -z "$settled" ]; then
      why=$(kill -0 $CP 2> /dev/null && echo 'never settled into' || echo 'ended before')
      kill $CP 2> /dev/null
      wait $CP 2> /dev/null
      drain
      echo "c$C (!) no window: the wave $why $SETTLE decode lines of $FLOOR-$C requests (a longer --prof-output gives it steps, and SGLang may then admit fewer at once; fewer --settle-lines open it sooner)"
      continue
    fi
  else # vLLM logs no batch line a step: its /metrics count the running requests (a fixed wait outlasted the
    # wave: one request of 1024 tokens took 1.6 s at speculative acceptance 4, and the window opened on an idle server)
    # and the first tokens: running and none waiting held while chunked prefills went on (Kimi-K3 at 16: the window
    # opened at the prefills' end and held 10 decode steps where 8 requests' held 75)
    for _ in $(seq 600); do
      running=$(curl -s -m 2 "http://127.0.0.1:$PORT/metrics" | awk '/^vllm:num_requests_running/ {s += $2} END {print int(s)}')
      waiting=$(curl -s -m 2 "http://127.0.0.1:$PORT/metrics" | awk '/^vllm:num_requests_waiting/ {s += $2} END {print int(s)}')
      first=$(firsts)
      [ "${running:-0}" -ge "$FLOOR" ] && [ "${waiting:-0}" -eq 0 ] && [ "${first:-0}" -ge $((${firsts0:-0} + FLOOR)) ] && break
      sleep 0.2
    done
  fi
  mkdir -p "$OUT/prof/c$C"
  window=$(wc -l < "$OUT/server.log")
  if [ "$FRAMEWORK" = sglang ]; then
    curl -s -m 600 -X POST "http://127.0.0.1:$PORT/start_profile" -H 'Content-Type: application/json' \
      -d "{\"output_dir\": \"$OUT/prof/c$C\", \"num_steps\": $STEPS, \"activities\": [\"CPU\", \"GPU\"]}" > /dev/null
  else # vLLM writes into the server-wide directory: move this window's files under prof/c<C>
    before=$(find "$OUT/prof" -maxdepth 1 -name '*.gz' 2> /dev/null | sort)
    # its window is a time, not steps: --steps steps of the plain pass's median ITL (a step at stream interval 1),
    # 1 to 10 s; 3 s without a plain pass (c32 at 23.7 ms held 127 steps, and its export stopped the engine 10 s)
    # a step from the ITL: a streamed chunk of --stream-interval tokens spans interval / acceptance steps (Kimi-K3's
    # vLLM recipe streams 10 tokens at 3.36: an ITL is three steps, and the window held three times the steps asked)
    interval=$(printf '%s\n' "${CMD[@]}" | grep -A1 -x -- --stream-interval | tail -1 | grep -E '^[0-9]+$')
    hold=$(python3 -c "
import json, re, sys
try:
    itl = json.load(open(sys.argv[1])).get('median_itl_ms') or 0
except OSError:
    itl = 0
found = re.findall(r'Mean acceptance length: ([0-9.]+)', open(sys.argv[3], errors='replace').read())
accept = float(found[-1]) if found else 1.0
itl /= max(1.0, int(sys.argv[4] or 1) / accept)
print(f'{min(max(int(sys.argv[2]) * itl / 1000 * 1.2, 1), 10):.2f}' if itl else 3)
" "$OUT/c${C}_plain.json" "$STEPS" "$OUT/server.log" "${interval:-1}")
    echo "c$C window: $hold s"
    curl -s -m 60 -X POST "http://127.0.0.1:$PORT/start_profile" > /dev/null
    sleep "$hold"
    curl -s -m 600 -X POST "http://127.0.0.1:$PORT/stop_profile" > /dev/null
    for _ in $(seq 120); do
      new=$(comm -13 <(echo "$before") <(find "$OUT/prof" -maxdepth 1 -name '*.gz' 2> /dev/null | sort))
      [ -n "$new" ] && sleep 5 && break
      sleep 1
    done
    for f in $(comm -13 <(echo "$before") <(find "$OUT/prof" -maxdepth 1 -name '*.gz' 2> /dev/null | sort)); do mv "$f" "$OUT/prof/c$C/"; done
  fi
  trace='' closed=''
  for i in $(seq 300); do
    trace=$(find "$OUT/prof/c$C" -maxdepth 1 -name '*.gz' 2> /dev/null | sort | head -1)
    [ -n "$trace" ] && gzip -t "$trace" 2> /dev/null && break
    trace=
    # the wave over (and a few seconds for an export) with no trace: the window can no longer fill its steps, and
    # left open it recorded the next concurrency's plain pass and stalled it with its export: close it now
    if [ "$FRAMEWORK" = sglang ] && [ -z "$closed" ] && ! kill -0 $CP 2> /dev/null; then
      ended=${ended:-$i}
      if [ $((i - ended)) -ge 30 ] && [ -z "$(ls "$OUT"/prof/c"$C"/ 2> /dev/null)" ]; then
        curl -s -m 120 -X POST "http://127.0.0.1:$PORT/stop_profile" > /dev/null
        closed=1
        echo "c$C (!) the wave ended before the window held $STEPS steps: stop_profile closed it (its trace is short); fewer --settle-lines open it sooner"
      fi
    fi
    sleep 1
  done
  ended=
  kill $CP 2> /dev/null
  wait $CP 2> /dev/null
  drain
  echo "c$C trace: ${trace:-none written in 300 s}"
  # what the window holds, by the trace itself: Kimi-K3 vLLM's window at 16 held 4 decode steps of a 24-step window,
  # one GEMM running 27 s and its all-reduce 14 s under the profiler (none in the plain pass), with no word from here
  [ -n "$trace" ] && PYTHONPATH="$(dirname "$(readlink -f "$0")")/..${PYTHONPATH:+:$PYTHONPATH}" python3 - "$trace" "$STEPS" "$C" << 'PY'
import sys

from op_census import trace as t

path, want, c = sys.argv[1], int(sys.argv[2]), sys.argv[3]
steps = t.analyse(t.load_events(path), path).steps
decode = [s for s in steps if s.phase == "decode" and s.activities]
# against the median step, the decode steps' longest kernel (a prefill's own, 8K tokens, takes tens of ms); over a
# second, any step's (a stalled step need not read as a decode one)
longest = max((a for s in decode for a in s.activities), key=lambda a: a[3], default=None)
slowest = max((a for s in steps for a in s.activities), key=lambda a: a[3], default=None)
if slowest and slowest[3] > 1e6 and (not longest or slowest[3] > longest[3]):
    longest = slowest
spans = sorted(max(a[2] + a[3] for a in s.activities) - min(a[2] for a in s.activities) for s in decode)
step = spans[len(spans) // 2] if spans else 0.0
print(
    f"c{c} window: {len(decode)} decode steps in the trace"
    + (f", a median one {step / 1e3:.1f} ms" if step else "")
    + (f", its longest kernel {longest[3] / 1e3:.1f} ms ({longest[1][:60]})" if longest else "")
)
if len(decode) < want / 2:
    print(f"c{c} (!) fewer than half the {want} steps asked: too few to price from; capture it again")
# a kernel longer than two steps stalled: c8's lamport all-reduce of 220 ms, steps of 24 ms, under 1 s and unflagged
if longest and (longest[3] > 1e6 or (step and longest[3] > 2 * step)):
    size = f"{longest[3] / step:.0f} median steps" if step else f"{longest[3] / 1e3:.0f} ms"
    print(
        f"c{c} (!) a kernel of {size} in the window: a stall under the profiler, not serving's step "
        "(compare the plain pass's longest gap); its steps are not a picture of serving"
    )
PY
  if [ "$FRAMEWORK" = sglang ]; then # what the window held, by the server's own lines
    lines=$(tail -n +"$window" "$OUT/server.log")
    at=$(echo "$lines" | decodes_at_least $FLOOR)
    off=$(($(echo "$lines" | grep -c "Decode batch") - at))
    pre=$(echo "$lines" | grep -c "Prefill batch")
    counts=$(echo "$lines" | grep "Decode batch" | grep -oE "#running-req: [0-9]+" | awk '{print $2}' | sort -n | uniq | paste -sd, -)
    echo "c$C window: $at decode lines at $FLOOR-$C requests, $off at fewer, $pre prefill lines (running: ${counts:-none})"
    [ "$off" -gt "$at" ] || [ "$pre" -gt 0 ] && echo "c$C (!) the window holds other steps than $FLOOR-$C requests decoding: check the trace's batch sizes"
  fi
done
if [ -n "$BETWEEN" ]; then # another client of the same server (pair.sh's accuracy): it ends before the server
  FK_PORT=$PORT FK_SERVED=$NAME FK_MODEL=$MODEL FK_OUT=$OUT bash -c "$BETWEEN"
  echo "between: rc=$? after $(($(date +%s) - t0)) s"
fi
kill $SERVER 2> /dev/null
echo "done after $(($(date +%s) - t0)) s"
