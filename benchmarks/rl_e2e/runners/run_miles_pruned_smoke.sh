#!/usr/bin/env bash
# Two Miles GRPO steps of a pruned model (rl_e2e/prune_model.py) on two GPUs of a node: one trainer rank, one TP1
# rollout engine. In-container, beside whatever else runs on the node's other GPUs: its Ray cluster has its own
# ports and directory, sees only its two GPUs, and is stopped by what it started, never by name.
#
# What makes two steps of a model that answers nothing right worth running:
#   --rm-type deterministic_random     a pruned model scores 0 on every task, which zeroes every GRPO advantage and
#                                      with it the gradient; a reward drawn from the sample's hash keeps it flowing
#   --check-weight-update-equal        SGLang scrambles the engine's weights at start and compares them, tensor
#                                      for tensor, with what the trainer's first weight update left there
#   --num-rollout 2                    the second rollout runs on weights the first step's update moved
# and rl_e2e/smoke_verdict.py reads the run's log for what the task needs of it (its header says what).
#
# Required: BENCH_ROOT, LOCAL_ROOT (node-local scratch of this leg), RUN_LOG_DIR, PRUNED_MODEL (the pruned HF
#           checkpoint), PRUNED_RECIPE (its recipe), SMOKE_GPUS (two device ids: "3,4"), DATA (dapo-math jsonl)
# AKLR:     AKLR_ENABLE=0|1, AKLR_SRC (checkout), AKLR_COMMIT (its commit, for the startup guard), AKLR_TRACE (default
#           all), AKLR_AITER_PLUGIN (passed on as set; AITER_MODE=image|stack says which the verdict expects),
#           AKLR_MEASURED_DIR, AKLR_DISABLE, SERVED_TARGETS (gates/verify_bench_contract.py --out-targets of a
#           validation run) with SERVED_EXPECT_BASE / SERVED_EXPECT_PR_HEAD (a pull request's commits)
# Verdict:  SMOKE_TOLERATE (known warnings whose traceback is not a failure, separated by "|"; none by default)
# Ports:    PORT_BASE (this leg's block of 1000 ports, default 12000), PORT_LOCK (a file every Miles run on the node
#           locks while its engines start: Miles picks a free service port and binds it minutes later, so two
#           runs starting together pick the same one)
# Others:   RUN_NAME, NUM_ROLLOUT=2, ROLLOUT_BATCH_SIZE=4, N_SAMPLES=4, MAX_RESP_LEN=256, SEED=1234,
#           PRUNED_TORCH_DIST (Megatron checkpoint dir; converted once, shared by legs of one model: only a
#           directory this script published is reused, and one it did not is never removed),
#           RAY_TMP_ROOT (where the leg's Ray directory is made, default /tmp),
#           EXTRA_PYTHONPATH (a stack AITER's site directory, both arms), SGLANG_PLUGINS_BASE, OUT_JSON,
#           EXTRA_MILES_ARGS, MILES_ROOT=/root/miles
set -uo pipefail

: "${BENCH_ROOT:?}" "${LOCAL_ROOT:?}" "${RUN_LOG_DIR:?}" "${PRUNED_MODEL:?}" "${PRUNED_RECIPE:?}" "${SMOKE_GPUS:?}" "${DATA:?}"
AKLR_ENABLE="${AKLR_ENABLE:-0}"
AKLR_SRC="${AKLR_SRC:-/workspace/aklr}"
AKLR_TRACE="${AKLR_TRACE:-all}"
AITER_MODE="${AITER_MODE:-image}"
ARM=$([[ "${AKLR_ENABLE}" == "1" ]] && echo on || echo off)
RUN_NAME="${RUN_NAME:-pruned_smoke_${ARM}}"
NUM_ROLLOUT="${NUM_ROLLOUT:-2}"
ROLLOUT_BATCH_SIZE="${ROLLOUT_BATCH_SIZE:-4}"
N_SAMPLES="${N_SAMPLES:-4}"
MAX_RESP_LEN="${MAX_RESP_LEN:-256}"
SEED="${SEED:-1234}"
PORT_BASE="${PORT_BASE:-12000}"
PORT_LOCK="${PORT_LOCK:-/tmp/track_a_miles_ports.lock}"
MILES_ROOT="${MILES_ROOT:-/root/miles}"
PRUNED_TORCH_DIST="${PRUNED_TORCH_DIST:-${PRUNED_MODEL%/}_torch_dist}"
OUT_JSON="${OUT_JSON:-${RUN_LOG_DIR}/${RUN_NAME}.json}"
LOG="${RUN_LOG_DIR}/${RUN_NAME}.log"
# every process this leg starts carries the token, and is found by it when the leg ends
export TRACK_A_LEG_TOKEN="${TRACK_A_LEG_TOKEN:-smoke_${RUN_NAME}_$$_$(date +%s)}"
# what marks a Megatron checkpoint directory as one this script converted and published whole
CONVERTED_MARK=".converted_by_run_miles_pruned_smoke"
RAY_TMP=""

IFS=',' read -ra GPUS <<< "${SMOKE_GPUS}"
if [[ ${#GPUS[@]} -ne 2 ]]; then
  echo "ERROR: SMOKE_GPUS=${SMOKE_GPUS}: two device ids (trainer, rollout engine)" >&2; exit 2
fi
mkdir -p "${RUN_LOG_DIR}" "${LOCAL_ROOT}"
: > "${LOG}"
echo "=== pruned smoke ${RUN_NAME}: model=${PRUNED_MODEL} gpus=${SMOKE_GPUS} aklr=${ARM} ports=${PORT_BASE}+ ($(date -u '+%F %T UTC')) ==="

stop_leg() {
  # TERM to every process that carries this leg's token in its environment (this shell and its ancestors aside),
  # KILL to those still there after the grace and to whatever they started meanwhile
  python3 - "${TRACK_A_LEG_TOKEN}" >> "${RUN_LOG_DIR}/${RUN_NAME}_stop.log" 2>&1 <<'PY' || true
import os, signal, sys, time
from pathlib import Path

token, grace_s = sys.argv[1], 5.0


def leg_processes() -> list[int]:
    mine, pid = set(), os.getpid()
    while pid > 1:
        mine.add(pid)
        try:
            pid = int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            break
    marker, found = f"TRACK_A_LEG_TOKEN={token}".encode(), []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit() or int(entry.name) in mine:
            continue
        try:
            if marker in (entry / "environ").read_bytes().split(b"\0"):
                found.append(int(entry.name))
        except OSError:
            continue
    return sorted(found)


stopped = leg_processes() if token else []
for pid in stopped:
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError:
        pass
deadline = time.time() + grace_s
while stopped and time.time() < deadline and any(Path(f"/proc/{pid}").exists() for pid in stopped):
    time.sleep(0.2)
for pid in leg_processes() if stopped else []:
    try:
        os.kill(pid, signal.SIGKILL)
    except OSError:
        pass
print(f"stopped {len(stopped)} processes of {token}")
PY
  # only the Ray directory this run made (mktemp below): never a directory it was handed
  if [[ -n "${RAY_TMP}" && -d "${RAY_TMP}" ]]; then rm -rf -- "${RAY_TMP}"; fi
  RAY_TMP=""
}
trap stop_leg EXIT
trap 'exit 143' TERM INT

finish() {  # finish <runner exit code>: the verdict is written whatever happened before
  local rc="$1" verdict_args=()
  [[ -n "${SERVED_TARGETS:-}" ]] && verdict_args+=(--targets "${SERVED_TARGETS}")
  [[ -n "${AKLR_COMMIT:-}" ]] && verdict_args+=(--expect-tested "${AKLR_COMMIT}")
  [[ -n "${SERVED_EXPECT_BASE:-}" ]] && verdict_args+=(--expect-base "${SERVED_EXPECT_BASE}")
  [[ -n "${SERVED_EXPECT_PR_HEAD:-}" ]] && verdict_args+=(--expect-pr-head "${SERVED_EXPECT_PR_HEAD}")
  [[ "${ARM}" == "on" ]] && verdict_args+=(--aiter-mode "${AITER_MODE}" --aklr-root "${AKLR_SRC}")
  if [[ -n "${SMOKE_TOLERATE:-}" ]]; then
    local marker
    while IFS= read -r marker; do [[ -n "${marker}" ]] && verdict_args+=(--tolerate "${marker}"); done <<< "${SMOKE_TOLERATE//|/$'\n'}"
  fi
  # what must be served and the red lines are the recipe's
  python3 "${BENCH_ROOT}/smoke_verdict.py" --run-log "${LOG}" --rc "${rc}" --aklr "${ARM}" \
    --recipe "${PRUNED_RECIPE}" --model "${MODEL_LABEL}" --num-rollout "${NUM_ROLLOUT}" \
    "${verdict_args[@]}" --out-json "${OUT_JSON}"
  exit $?
}

# the recipe's runtime section: the model's name, the weight check's skip list, the engines' arguments
read -r MODEL_LABEL SKIP_LIST MILES_MODEL_KEY ENGINE_ARGS < <(python3 - "${PRUNED_RECIPE}" <<'PY'
import sys, yaml
recipe = yaml.safe_load(open(sys.argv[1]))
runtime = recipe.get("runtime") or {}
# an engine argument --name is Miles's --sglang-name
engine = [("--sglang-" + arg[2:]) if arg.startswith("--") else arg for arg in map(str, runtime.get("engine_args") or [])]
print(recipe["name"], ",".join(runtime.get("check_weight_update_skip") or []) or "-",
      (recipe.get("miles") or {}).get("model_key") or "-", " ".join(engine))
PY
)
if [[ -z "${MODEL_LABEL:-}" || "${MILES_MODEL_KEY}" == "-" ]]; then
  echo "ERROR: ${PRUNED_RECIPE} does not read, or names no miles.model_key" | tee -a "${LOG}" >&2; MODEL_LABEL="${MODEL_LABEL:-unknown}"; finish 2
fi

# AKLR as an installed distribution without touching the image (as runners/run_miles_grpo.sh): only the AKLR-on
# arm gets its checkout and its entry points on PYTHONPATH
AKLR_SITE="${LOCAL_ROOT}/aklr_site"
AKLR_PYTHONPATH=""
if [[ "${ARM}" == "on" ]]; then
  if [[ ! -f "${AKLR_SRC}/aklr/plugins/sglang/__init__.py" ]]; then
    echo "ERROR: AKLR_ENABLE=1 but no AKLR checkout at AKLR_SRC=${AKLR_SRC}" | tee -a "${LOG}" >&2; finish 2
  fi
  mkdir -p "${AKLR_SITE}/aklr-0.1.dev0.dist-info"
  printf 'Metadata-Version: 2.1\nName: aklr\nVersion: 0.1.dev0\n' > "${AKLR_SITE}/aklr-0.1.dev0.dist-info/METADATA"
  printf '[sglang.srt.plugins]\naklr = aklr.plugins.sglang:register\n\n[aiter.plugins]\naklr = aklr.plugins.aiter.provider:provider\n' \
    > "${AKLR_SITE}/aklr-0.1.dev0.dist-info/entry_points.txt"
  AKLR_PYTHONPATH="${AKLR_SRC}:${AKLR_SITE}"
fi

cd "${MILES_ROOT}" || { echo "ERROR: no Miles checkout at ${MILES_ROOT}" | tee -a "${LOG}" >&2; finish 2; }
BASE_PYTHONPATH="${EXTRA_PYTHONPATH:+${EXTRA_PYTHONPATH}:}/root/Megatron-LM:${MILES_ROOT}"
FULL_ARGS_LINE="$(python3 miles/utils/external_utils/model_args_utils.py "${MILES_MODEL_KEY}")"
MODEL_ARGS_LINE="$(python3 "${BENCH_ROOT}/prune_model.py" miles-args --recipe "${PRUNED_RECIPE}" --model-args "${FULL_ARGS_LINE}")"
if [[ -z "${MODEL_ARGS_LINE}" ]]; then
  echo "ERROR: no Megatron arguments for ${MODEL_LABEL} from Miles's ${MILES_MODEL_KEY}" | tee -a "${LOG}" >&2; finish 2
fi
read -ra MODEL_ARGS <<< "${MODEL_ARGS_LINE}"
echo "[smoke] MODEL_ARGS=${MODEL_ARGS_LINE}" | tee -a "${LOG}"

# the Megatron checkpoint of the pruned model: converted once on the trainer's GPU, shared by the legs of a model.
# It is converted into a directory of this run's own beside the target and renamed into place whole, so a reader
# never sees half of one; a target that is there already is reused only if this script published it, and is never
# removed: what is in a directory this script did not make is somebody's
case "$(realpath -m "${PRUNED_TORCH_DIST}")/" in
  "$(realpath -m "${PRUNED_MODEL}")/"*)
    echo "ERROR: PRUNED_TORCH_DIST=${PRUNED_TORCH_DIST} is the pruned model's own directory or inside it" | tee -a "${LOG}" >&2; finish 2 ;;
esac
case "$(realpath -m "${PRUNED_MODEL}")/" in
  "$(realpath -m "${PRUNED_TORCH_DIST}")/"*)
    echo "ERROR: PRUNED_TORCH_DIST=${PRUNED_TORCH_DIST} holds the pruned model" | tee -a "${LOG}" >&2; finish 2 ;;
esac
mkdir -p "$(dirname "${PRUNED_TORCH_DIST}")"
(
  flock 8
  if [[ -f "${PRUNED_TORCH_DIST}/${CONVERTED_MARK}" ]]; then
    echo "[convert] reusing ${PRUNED_TORCH_DIST}"
    exit 0
  fi
  if [[ -e "${PRUNED_TORCH_DIST}" ]]; then
    # an empty directory is nobody's work and gives way; anything else is left as it is
    rmdir -- "${PRUNED_TORCH_DIST}" 2>/dev/null || {
      echo "[convert] REFUSED: ${PRUNED_TORCH_DIST} exists, is not empty and was not published by this script"; exit 1; }
  fi
  staging=$(mktemp -d "${PRUNED_TORCH_DIST}.staging.XXXXXX") || exit 1
  t0=$(date +%s)
  if env HIP_VISIBLE_DEVICES="${GPUS[0]}" CUDA_VISIBLE_DEVICES="${GPUS[0]}" CONVERT_KEEP_PP1=1 CUDA_DEVICE_MAX_CONNECTIONS=1 \
    MILES_HARDWARE_PLATFORM=rocm PYTHONPATH="${BASE_PYTHONPATH}" \
    torchrun --nproc-per-node 1 --master-port "$((PORT_BASE + 20))" tools/convert_hf_to_torch_dist.py \
    "${MODEL_ARGS[@]}" --hf-checkpoint "${PRUNED_MODEL}" --save "${staging}" \
    > "${RUN_LOG_DIR}/${RUN_NAME}_convert.log" 2>&1; then
    printf 'model=%s\nrecipe=%s\nconverted=%s\n' "${PRUNED_MODEL}" "${PRUNED_RECIPE}" "$(date -u +%FT%TZ)" > "${staging}/${CONVERTED_MARK}"
    mv -T -- "${staging}" "${PRUNED_TORCH_DIST}" || { rm -rf -- "${staging}"; exit 1; }
    echo "[convert] done in $(( $(date +%s) - t0 )) s"
  else
    echo "[convert] FAILED, see ${RUN_NAME}_convert.log"; tail -n 20 "${RUN_LOG_DIR}/${RUN_NAME}_convert.log"
    rm -rf -- "${staging}"   # this run's own staging directory
    exit 1
  fi
) 8> "${PRUNED_TORCH_DIST}.lock" 2>&1 | tee -a "${LOG}"
if [[ ! -f "${PRUNED_TORCH_DIST}/${CONVERTED_MARK}" ]]; then
  echo "ERROR: no Megatron checkpoint of the pruned model at ${PRUNED_TORCH_DIST} (see above and ${RUN_NAME}_convert.log)" | tee -a "${LOG}" >&2
  grep -m 3 -E "Traceback|Error" "${RUN_LOG_DIR}/${RUN_NAME}_convert.log" >> "${LOG}" 2>/dev/null
  finish 3
fi

# Ray's sockets live under its temp dir, and a socket's path is at most 107 bytes: a short directory, made here
# for this run alone
RAY_TMP=$(mktemp -d "${RAY_TMP_ROOT:-/tmp}/ta_XXXXXX") || { echo "ERROR: no directory for Ray under ${RAY_TMP_ROOT:-/tmp}" | tee -a "${LOG}" >&2; finish 4; }

# a Ray cluster of this leg alone: its GPUs are the two it was given, its ports this leg's block. Ray names its
# GPUs after the visible-devices list it starts under (HIP_VISIBLE_DEVICES where it finds AMD GPUs, else
# CUDA_VISIBLE_DEVICES: both say the same here), and Miles starts its trainer and engine workers with Ray's own
# setting of that list off, so each inherits the leg's two and maps the id Ray gave it to its place among them
export PYTHONUNBUFFERED=1 MASTER_ADDR=127.0.0.1 RAY_DEDUP_LOGS=0
if ! env HIP_VISIBLE_DEVICES="${SMOKE_GPUS}" CUDA_VISIBLE_DEVICES="${SMOKE_GPUS}" \
  ray start --head --node-ip-address 127.0.0.1 --num-gpus 2 --disable-usage-stats --temp-dir "${RAY_TMP}" \
  --port "$((PORT_BASE + 1))" --dashboard-port "$((PORT_BASE + 2))" --dashboard-agent-listen-port "$((PORT_BASE + 3))" \
  --dashboard-agent-grpc-port "$((PORT_BASE + 4))" --node-manager-port "$((PORT_BASE + 5))" \
  --object-manager-port "$((PORT_BASE + 6))" --metrics-export-port "$((PORT_BASE + 7))" \
  --runtime-env-agent-port "$((PORT_BASE + 8))" --ray-client-server-port "$((PORT_BASE + 9))" \
  --min-worker-port "$((PORT_BASE + 100))" --max-worker-port "$((PORT_BASE + 999))" \
  --object-store-memory "${RAY_OBJECT_STORE_BYTES:-8000000000}" > "${RUN_LOG_DIR}/${RUN_NAME}_ray_start.log" 2>&1
then
  echo "ERROR: ray start failed" | tee -a "${LOG}" >&2; tail -n 20 "${RUN_LOG_DIR}/${RUN_NAME}_ray_start.log" | tee -a "${LOG}"; finish 4
fi
export RAY_ADDRESS="http://127.0.0.1:$((PORT_BASE + 2))"

RUNTIME_ENV_JSON=$(
  ARM="${ARM}" AKLR_PYTHONPATH="${AKLR_PYTHONPATH}" BASE_PYTHONPATH="${BASE_PYTHONPATH}" AKLR_TRACE="${AKLR_TRACE}" \
  JIT_CACHE_ROOT="${LOCAL_ROOT}/jit_cache" python3 - <<'PY'
import json, os
on = os.environ["ARM"] == "on"
jit = os.environ["JIT_CACHE_ROOT"]
env = {
    "PYTHONPATH": (os.environ["AKLR_PYTHONPATH"] + ":" if on else "") + os.environ["BASE_PYTHONPATH"],
    "PYTHONUNBUFFERED": "1",
    "CUDA_DEVICE_MAX_CONNECTIONS": "1",
    "MILES_HARDWARE_PLATFORM": "rocm",
    "SGLANG_USE_AITER": os.environ.get("SGLANG_USE_AITER", "1"),
    # sglang's online MXFP4 conversion of the GDN projections drops weight_loader, and with it the weight update
    "SGLANG_ROCM_GDN_ONLINE_MXFP4": "0",
    "FLA_TILELANG": "0",
    "NCCL_IB_DISABLE": "1",
    "TORCH_NCCL_AVOID_RECORD_STREAMS": "1",
    "TRITON_CACHE_DIR": os.path.join(jit, "triton"),
    "RAY_DEDUP_LOGS": "0",
    "TRACK_A_LEG_TOKEN": os.environ["TRACK_A_LEG_TOKEN"],
}
# an AITER installed apart from the image (EXTRA_PYTHONPATH): its JIT dir and build switches go to every process
for name in ("AITER_JIT_DIR", "AITER_USE_SYSTEM_TRITON", "GPU_ARCHS"):
    if os.environ.get(name):
        env[name] = os.environ[name]
base = os.environ.get("SGLANG_PLUGINS_BASE", "")
if on:
    # SGLANG_PLUGINS=aklr alone loads the plugin and hooks nothing: the routes need AKLR_SGLANG_PLUGIN=1
    env["SGLANG_PLUGINS"] = (base + "," if base else "") + "aklr"
    env["AKLR_SGLANG_PLUGIN"] = "1"
    if os.environ.get("AKLR_TRACE") not in (None, "", "0"):
        env["AKLR_TRACE"] = os.environ["AKLR_TRACE"]
    for name in ("AKLR_AITER_PLUGIN", "AKLR_MEASURED_DIR", "AKLR_DISABLE"):
        if os.environ.get(name):
            env[name] = os.environ[name]
    env["AKLR_KERNEL_CACHE_DIR"] = os.path.join(jit, "aklr_kernels")
    env["FLYDSL_RUNTIME_CACHE_DIR"] = os.path.join(jit, "flydsl-runtime")
    env["FLYDSL_AUTOTUNE_CACHE_DIR"] = os.path.join(jit, "flydsl-autotune")
else:
    # the image's own plugins only, so that an installed AKLR is not loaded (gates/gate_common.py's off arm)
    env["SGLANG_PLUGINS"] = base or "sgl_amd_mono"
print(json.dumps({"env_vars": env}))
PY
)

SKIP_ARGS=()
if [[ "${SKIP_LIST}" != "-" ]]; then
  IFS=',' read -ra _skip <<< "${SKIP_LIST}"
  SKIP_ARGS=(--check-weight-update-skip-list "${_skip[@]}")
fi
CMD=(
  python3 train.py
  "${MODEL_ARGS[@]}"
  --hf-checkpoint "${PRUNED_MODEL}"
  --ref-load "${PRUNED_TORCH_DIST}"
  --prompt-data "${DATA}"
  --input-key prompt
  --label-key label
  --apply-chat-template
  --rm-type deterministic_random
  --rollout-max-response-len "${MAX_RESP_LEN}"
  --rollout-temperature 1.0
  --balance-data
  --rollout-shuffle
  --seed "${SEED}"
  --num-rollout "${NUM_ROLLOUT}"
  --rollout-batch-size "${ROLLOUT_BATCH_SIZE}"
  --n-samples-per-prompt "${N_SAMPLES}"
  --global-batch-size "$((ROLLOUT_BATCH_SIZE * N_SAMPLES))"
  # one trainer rank
  --actor-num-nodes 1
  --actor-num-gpus-per-node 1
  --tensor-model-parallel-size 1
  --pipeline-model-parallel-size 1
  --context-parallel-size 1
  --expert-model-parallel-size 1
  --expert-tensor-parallel-size 1
  --moe-token-dispatcher-type alltoall
  --recompute-granularity full
  --recompute-method uniform
  --recompute-num-layers 1
  --use-dynamic-batch-size
  --max-tokens-per-gpu 16384
  --log-probs-backend torch
  --log-probs-chunk-size 4096
  # GRPO + KL, as the full-size recipe (recipes/qwen35_35b_4p4_async.yaml)
  --advantage-estimator grpo
  --use-kl-loss
  --kl-loss-coef 0.001
  --kl-loss-type low_var_kl
  --entropy-coef 0.00
  --eps-clip 0.2
  --eps-clip-high 0.28
  --optimizer adam
  --use-distributed-optimizer
  --lr 1e-6
  --lr-decay-style constant
  --weight-decay 0.1
  --adam-beta1 0.9
  --adam-beta2 0.98
  --clip-grad 1.0
  # one TP1 rollout engine, started as the full-size recipe starts its four
  --rollout-num-gpus 1
  --rollout-num-gpus-per-engine 1
  --sglang-mem-fraction-static 0.85
  --sglang-max-running-requests 128
  --sglang-disable-shared-experts-fusion
  --use-rollout-routing-replay
  --attention-dropout 0.0
  --hidden-dropout 0.0
  --accumulate-allreduce-grads-in-fp32
  --attention-softmax-in-fp32
  --attention-backend flash
  --check-weight-update-equal
  "${SKIP_ARGS[@]}"
)
if [[ -n "${ENGINE_ARGS:-}" ]]; then
  read -ra _engine <<< "${ENGINE_ARGS}"
  CMD+=("${_engine[@]}")
fi
if [[ -n "${EXTRA_MILES_ARGS:-}" ]]; then
  read -ra _extra <<< "${EXTRA_MILES_ARGS}"
  CMD+=("${_extra[@]}")
fi
{ printf 'CMD:'; printf ' %q' "${CMD[@]}"; echo; echo "ENV: ${RUNTIME_ENV_JSON}"; } >> "${LOG}"

# Miles picks its service ports free now and binds them when the engines are up: one run at a time through that
exec 9> "${PORT_LOCK}"
echo "[smoke] waiting for the node's Miles start lock ($(date -u '+%T'))" | tee -a "${LOG}"
flock 9
echo "[smoke] submitting ${RUN_NAME} ($(date -u '+%T'))" | tee -a "${LOG}"
T_START=$(date +%s)
ray job submit --runtime-env-json="${RUNTIME_ENV_JSON}" -- "${CMD[@]}" >> "${LOG}" 2>&1 &
SUBMIT_PID=$!
(
  # the engines are up once one answers, the weight checker ran or a rollout began; a run that ended is past it too
  for _ in $(seq 1 "${PORT_LOCK_HOLD_S:-900}"); do
    kill -0 "${SUBMIT_PID}" 2>/dev/null || break
    grep -qE "fired up and ready to roll|\[WeightChecker\] handle action|rollout 0:|step 0:" "${LOG}" 2>/dev/null && break
    sleep 1
  done
  flock -u 9
  echo "[smoke] start lock released after $(( $(date +%s) - T_START )) s" >> "${RUN_LOG_DIR}/${RUN_NAME}_stop.log"
) &
RELEASE_PID=$!
wait "${SUBMIT_PID}"
RC=$?
wait "${RELEASE_PID}" 2>/dev/null
exec 9>&-
echo "=== FINISHED ${RUN_NAME} (rc=${RC}, $(( $(date +%s) - T_START )) s, $(date -u '+%F %T UTC')) ===" | tee -a "${LOG}"
stop_leg
finish "${RC}"
