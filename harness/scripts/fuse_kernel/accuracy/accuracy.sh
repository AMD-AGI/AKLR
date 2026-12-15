#!/bin/bash
# accuracy.sh OUT | --setup: InferenceX's accuracy evals against a ready server, as InferenceX's own eval command runs
# them (--setup: only the eval venv, before two runs that share it).
# Meant as serve_trace.sh's --between command (FK_PORT, FK_SERVED and FK_MODEL come from it; pair.sh's accuracy arms),
# or by hand against any server (PORT, SERVED, MODEL_PATH):
#   sanity  a few prompts any working model answers rightly (sanity_eval.py: "What is the capital of France?" -> Paris,
#         through the chat template; its raw completions are said; SANITY_RAW=1, a base model's, makes them decide and the chat answers said), each alone
#         and then all at once, greedy: a wrong answer fails the run (exit 1, after the other evals) whatever its
#         acceptance length
#   gsm   GSM8K in full (1319, InferenceX's infx/evals/gsm8k.yaml: lm-eval at InferenceX's pinned commit, 5-shot,
#         greedy), CONC requests at once
#   al    the acceptance length on real prompts (al_eval.py: AL_PROMPTS=FILE, else GSM8K's test questions; AL_N of
#         them, 64), each request its own fixed seed (AL_SEED plus its index), AL_RUNS runs (2: phases al1, al2), the
#         same requests each run and each arm: the report reads each arm's spread from them
#   niah  an 8K needle-in-a-haystack set (NIAH=FILE, make_niah.py's), exact match, 16 at once: a long-context check
#         GSM8K's short prompts do not make; without NIAH the served model's own set is built once from its tokenizer
#         (W/niah8k.<checkpoint>.jsonl; the essays from HF_HUB_CACHE, else W's, fetched once), skipped only
#         without MODEL_PATH
#   kvv   Kimi Vendor Verifier's tool-call schemas, InferenceX's, where the server has a tool-call parser
# The client is a venv over the image's packages ($EV, made here once: lm-eval's install never touches the server's
# python), from the daily client's InferenceX checkout (IX: its inferencex-e2e directory, serve_trace's --client). uv,
# where the image has none, goes under $W/evalcache/uvtool, not into the image's python (a pod's is every job's).
# Each phase stamps the server's speculative counters at both ends, for the acceptance length it saw. Out:
# OUT/acc/<phase>/, <phase>.log, spec_<phase>_{t0,t1}.json, STATUS; summary.py reads them.
# Env: EVALS (default "sanity gsm al niah"), SANITY_RAW (1: a base model's check, the raw completions decide and the chat answers are said), CONC (48), NIAH, AL_RUNS (2), AL_PROMPTS, AL_N (64), AL_SEED (1234), IX
# (required), W (a work directory for the venv and the eval caches, default OUT/..), EV ($W/evalenv), DEADLINE
# (epoch: a phase that would start after it is skipped, a running one is stopped at it), EVAL_MAX_MODEL_LEN (the
# server's --max-model-len: InferenceX sizes max_tokens from the model's native context otherwise, and a server of a
# shorter one refuses every request).
set -uo pipefail
O=$1
[ "$O" = --setup ] && O=${W:?--setup needs W}/.setup
A=$O/acc
mkdir -p "$A"
W=${W:-$(dirname "$O")}
EV=${EV:-$W/evalenv}
UVBIN=$W/evalcache/uvtool/bin  # uv where the image has none (pip --target: nothing into the image's python)
PORT=${FK_PORT:-${PORT:-8000}}
SERVED=${FK_SERVED:-${SERVED:-default}}
MODEL_PATH=${FK_MODEL:-${MODEL_PATH:-}}
CONC=${CONC:-48}
HERE=$(cd "$(dirname "$(readlink -f "$0")")" && pwd)
BASE=http://127.0.0.1:$PORT
log() { echo "$(date -u '+%m-%d %H:%M:%S') $*" >> "$A/STATUS"; }
[ -d "${IX:-}" ] || { log "no InferenceX checkout (IX=${IX:-})"; exit 1; }
if [ ! -x "$EV/bin/python" ]; then # the eval client, once: a venv over the image's site packages, lm-eval in it
  mkdir -p "$W/evalcache"
  { command -v uv > /dev/null || [ -x "$UVBIN/uv" ] || python3 -m pip install -q --target "$W/evalcache/uvtool" uv
    UV_CACHE_DIR=$W/evalcache/uv PATH="$UVBIN:$PATH" uv venv --system-site-packages --python "$(command -v python3)" "$EV" \
      && (cd "$IX" && env -u HF_HUB_OFFLINE PATH="$EV/bin:$UVBIN:$PATH" UV_CACHE_DIR="$W/evalcache/uv" PYTHONPATH="$IX" \
        "$EV/bin/python" -c "from infx.bench.eval import lm_eval; lm_eval.install({'PATH': '$EV/bin:$UVBIN:/usr/local/bin:/usr/bin:/bin'})") \
      && "$EV/bin/python" -c 'import lm_eval; print("lm_eval", lm_eval.__file__)'; } > "$A/evalenv.log" 2>&1 \
    || { log "the eval venv failed: $(tail -n 3 "$A/evalenv.log" | tr '\n' ' ')"; exit 1; }
fi
[ "$1" = --setup ] && { log "the eval venv is ready: $EV"; exit 0; }
log "accuracy: endpoint $BASE model $SERVED evals '${EVALS:-sanity gsm al niah}' conc $CONC deadline ${DEADLINE:-none}"

spec() { # spec <file>: the server's speculative counters, summed over their labels
  "$EV/bin/python" - "$BASE/metrics" > "$1" 2> /dev/null << 'PY'
import json, re, sys, urllib.request
names = ("spec_decode_num_drafts", "spec_decode_num_draft_tokens", "spec_decode_num_accepted_tokens")
out = {n: 0.0 for n in names}
try:
    text = urllib.request.urlopen(sys.argv[1], timeout=30).read().decode()
except Exception as error:  # noqa: BLE001
    print(json.dumps({"error": str(error)}))
    raise SystemExit
for line in text.splitlines():
    m = re.match(r"^(?:vllm|sglang):(\w+?)(?:_total)?(?:\{[^}]*\})?\s+([0-9.eE+-]+)$", line)
    if m and m.group(1) in out:
        out[m.group(1)] += float(m.group(2))
print(json.dumps(out))
PY
}
left() { [ -n "${DEADLINE:-}" ] && echo $((DEADLINE - $(date +%s))) || echo 999999; }
phase() { # phase <name> <command...>
  local name=$1 rem rc
  shift
  rem=$(left)
  if [ "$rem" -lt 120 ]; then log "$name: skipped, ${rem} s before the deadline"; return; fi
  rm -rf "${A:?}/$name"
  mkdir -p "$A/$name"
  spec "$A/spec_${name}_t0.json"
  date +%s > "$A/${name}_t0"
  log "$name: starts"
  timeout --signal=INT --kill-after=60 "$rem" bash -c '"$@"' _ "$@" > "$A/$name.log" 2>&1
  rc=$?
  date +%s > "$A/${name}_t1"
  spec "$A/spec_${name}_t1.json"
  log "$name: rc=$rc after $(($(cat "$A/${name}_t1") - $(cat "$A/${name}_t0"))) s"
  return "$rc"
}
# InferenceX's eval command in the venv, from its checkout; the server's context bounds max_tokens
infx_eval() { # infx_eval <stage dir> [VAR=VALUE...]
  local dir=$1
  shift
  (cd "$IX" && env -u HF_HUB_OFFLINE -u TRANSFORMERS_OFFLINE -u HF_DATASETS_OFFLINE -u PYTHONPATH \
    PATH="$EV/bin:$UVBIN:$PATH" HF_HOME="$W/evalcache/hf" HF_HUB_CACHE="$W/evalcache/hf/hub" \
    HF_DATASETS_CACHE="$W/evalcache/hf/datasets" PYTHONSAFEPATH=1 PYTHONPATH="$IX" MODEL="$SERVED" \
    MODEL_NAME="$SERVED" MODEL_PATH="$MODEL_PATH" MAX_MODEL_LEN="${EVAL_MAX_MODEL_LEN:-0}" PORT="$PORT" CONC="$CONC" \
    EVAL_ONLY=false IS_MULTINODE=false OPENAI_API_KEY=EMPTY UV_CACHE_DIR="$W/evalcache/uv" "$@" \
    "$EV/bin/python" -m infx.bench eval --endpoint "$BASE" --concurrency "$CONC" --stage-to "$dir")
}
# the acceptance length's requests: real prompts, a fixed seed each, the eval caches' datasets
al_eval() { # al_eval <out file>
  env -u HF_HUB_OFFLINE -u HF_DATASETS_OFFLINE HF_HOME="$W/evalcache/hf" HF_HUB_CACHE="$W/evalcache/hf/hub" \
    HF_DATASETS_CACHE="$W/evalcache/hf/datasets" "$EV/bin/python" "$HERE/al_eval.py" --port "$PORT" \
    --model "$SERVED" --par "$CONC" --n "${AL_N:-64}" --seed "${AL_SEED:-1234}" ${AL_PROMPTS:+--prompts "$AL_PROMPTS"} \
    --out "$1"
}
export W EV IX CONC PORT SERVED BASE MODEL_PATH HERE AL_N AL_SEED AL_PROMPTS
export -f infx_eval al_eval
for e in ${EVALS:-sanity gsm al niah}; do
  case $e in
    sanity)
      phase sanity python3 "$HERE/sanity_eval.py" --port "$PORT" --model "$SERVED" --out "$A/sanity/sanity.json" \
        ${SANITY_RAW:+--raw}
      SANITY_RC=$?
      log "sanity: $(grep -a '^sanity:' "$A/sanity.log" 2> /dev/null | tail -n 1 || echo 'no verdict: FAIL')"
      ;;
    gsm) phase gsm infx_eval "$A/gsm" EVAL_TASKS_DIR=infx/evals/gsm8k.yaml ${EVAL_LIMIT:+EVAL_LIMIT=$EVAL_LIMIT} ;;
    kvv) phase kvv infx_eval "$A/kvv" EVAL_FRAMEWORK=kimi-vendor EVAL_SUITE="${KVV_SUITE:-kimi_tool_call_schema_full}" ;;
    al) for r in $(seq "${AL_RUNS:-2}"); do phase "al$r" al_eval "$A/al$r/al.json"; done ;;
    niah)
      if [ ! -s "${NIAH:-}" ] && [ -n "$MODEL_PATH" ]; then # no set given: the served model's own, built once
        NIAH=$W/niah8k.$(basename "$(readlink -f "$MODEL_PATH")").jsonl
        if [ ! -s "$NIAH" ]; then
          env -u HF_HUB_OFFLINE -u HF_DATASETS_OFFLINE HF_HUB_CACHE="${HF_HUB_CACHE:-$W/evalcache/hf/hub}" \
            python3 "$HERE/make_niah.py" --tokenizer "$MODEL_PATH" --out "$NIAH.part" > "$A/make_niah.log" 2>&1 \
            && mv "$NIAH.part" "$NIAH"
          log "niah: built from $MODEL_PATH's tokenizer: $(tail -n 1 "$A/make_niah.log" | cut -c1-200)"
        fi
      fi
      if [ -s "${NIAH:-}" ]; then
        phase niah python3 "$HERE/niah_eval.py" --port "$PORT" --model "$SERVED" --data "$NIAH" --par 16 \
          --out "$A/niah/niah8k.txt"
      else
        log "niah: skipped, no set (NIAH=FILE, make_niah.py's)"
      fi
      ;;
    *) log "$e: unknown eval" ;;
  esac
done
python3 "$HERE/summary.py" "$O" > "$A/summary.txt" 2>&1
# a wrong answer in the sanity phase fails the run, whatever its other evals say (pair.sh then keeps no .done for the arm)
if [ "${SANITY_RC:-0}" != 0 ]; then
  log "accuracy: over, the sanity phase FAILED (rc $SANITY_RC)"
  exit 1
fi
log "accuracy: over"
