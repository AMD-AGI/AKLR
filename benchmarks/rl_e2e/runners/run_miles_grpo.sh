#!/usr/bin/env bash
# Cluster-decoupled in-container driver for AKLR x Miles RL benchmarking on 8xMI355X (ROCm 10).
#
# Supported MODE values:
#   async            - Single Fully-Async 4+4 GRPO run (train_async.py): what rl_e2e/run_track_b.py drives
#   sync             - Single Sync 4+4 GRPO run (train.py)
#
# AKLR Controls:
#   AKLR_ENABLE=0|1          - Load AKLR's SGLang plugin with its routes in the rollout engines
#                              (SGLANG_PLUGINS=aklr + AKLR_SGLANG_PLUGIN=1; the first alone hooks nothing)
#   AKLR_DISABLE=id1,...     - Comma-separated AKLR contract ids to disable for A/B attribution
#   AKLR_TRACE=plugin|op|all - AKLR's once-per-distinct-call trace in the engine logs (default: plugin)
#   AKLR_EXPORT=0|1          - Record the calls AKLR's dispatch sees (copied to RUN_LOG_DIR/aklr_export_<run>)
#   AKLR_SRC=/workspace/aklr - AKLR checkout mounted in the container (not installed into the image)
#   AKLR_AITER_PLUGIN=0|1    - Passed to the engines as set: AKLR as a provider of the stack AITER's plugin interface
#   RUN_NAME=<name>          - Name of a sync/async run (log, events, export); default sync_4p4 / async_4p4
#   RUNTIME_ENV_EXTRA="A B"  - Names of further variables passed to every process of the run (Ray runtime env)
#   EXTRA_MILES_ARGS="..."   - Further Miles arguments (the fixed eval: --eval-interval, --eval-config,
#                              --skip-eval-before-train)
#   CHECK_WEIGHT_UPDATE_EQUAL=0|1 - 1: --check-weight-update-equal. SGLang scrambles the engines' weights at start,
#                              the first weight sync writes them back and every tensor is compared once, before
#                              the first step (gates/daily_checks.py reads the outcome). No step pays for it
set -euo pipefail

BENCH_ROOT="${BENCH_ROOT:?BENCH_ROOT required}"
LOCAL_ROOT="${LOCAL_ROOT:?LOCAL_ROOT required}"
RUN_LOG_DIR="${RUN_LOG_DIR:?RUN_LOG_DIR required}"

MODEL_NAME="${MODEL_NAME:-Qwen3.5-35B-A3B}"
MILES_MODEL_KEY="${MILES_MODEL_KEY:-qwen3.5-35B-A3B}"
MODE="${MODE:-async}"
AKLR_ENABLE="${AKLR_ENABLE:-0}"
AKLR_DISABLE="${AKLR_DISABLE:-}"
AKLR_TRACE="${AKLR_TRACE:-plugin}"
AKLR_EXPORT="${AKLR_EXPORT:-0}"
AKLR_SRC="${AKLR_SRC:-/workspace/aklr}"
RUN_NAME="${RUN_NAME:-}"
SEED="${SEED:-1234}"
ROLLOUT_SHUFFLE="${ROLLOUT_SHUFFLE:-1}"
USE_R3="${USE_R3:-1}"
MAX_RESP_LEN="${MAX_RESP_LEN:-8192}"
MAX_TOKENS_PER_GPU="${MAX_TOKENS_PER_GPU:-16384}"
RECOMPUTE_GRANULARITY="${RECOMPUTE_GRANULARITY:-full}"
RECOMPUTE_METHOD="${RECOMPUTE_METHOD:-uniform}"
RECOMPUTE_NUM_LAYERS="${RECOMPUTE_NUM_LAYERS:-1}"
RECOMPUTE_MODULES="${RECOMPUTE_MODULES:-}"
LOG_PROBS_BACKEND="${LOG_PROBS_BACKEND:-torch}"
LOG_PROBS_CHUNK_SIZE="${LOG_PROBS_CHUNK_SIZE:-4096}"
EXTRA_MILES_ARGS="${EXTRA_MILES_ARGS:-}"

LOCAL_MODEL="${LOCAL_ROOT}/${MODEL_NAME}"
LOCAL_TORCH_DIST="${LOCAL_ROOT}/${MODEL_NAME}_torch_dist"
LOCAL_DATA="${LOCAL_ROOT}/datasets"
JIT_CACHE_ROOT="${LOCAL_ROOT}/jit_cache"

mkdir -p "${RUN_LOG_DIR}" "${JIT_CACHE_ROOT}"

# Record per-subrun UTC epoch windows for exact mem_monitor.csv slicing
WINDOWS_FILE="${RUN_LOG_DIR}/run_windows.jsonl"
record_window() {
  local name="$1" start_ep="$2" end_ep="$3" rc="$4"
  printf '{"run_name":"%s","start_epoch":%s,"end_epoch":%s,"rc":%s}\n' \
    "$name" "$start_ep" "$end_ep" "$rc" >> "${WINDOWS_FILE}"
}

echo "=== [0] ENVIRONMENT INVENTORY ===" | tee "${RUN_LOG_DIR}/env_info.txt"
{
  date -u '+%Y-%m-%dT%H:%M:%SZ'
  rocm-smi --showproductname --showdriverversion 2>&1 || true
  hipcc --version 2>&1 || true
  free -h
  df -h "${LOCAL_ROOT}" /dev/shm 2>&1 || true
  echo "--- GIT COMMITS ---"
  for repo in /root/miles /root/Megatron-LM /sgl-workspace/sglang /workspace/aklr; do
    if [ -d "${repo}/.git" ]; then
      echo "${repo}: $(git -C "${repo}" log -1 --oneline 2>&1)"
    fi
  done
  echo "--- PYTHON PACKAGES ---"
  python3 - <<'PY'
import os, torch
print("torch:", torch.__version__, "hip:", torch.version.hip, "gpus:", torch.cuda.device_count())
for pkg in ["sglang", "aiter", "transformer_engine", "megatron.core", "miles", "fla", "ray", "triton", "aklr"]:
    try:
        m = __import__(pkg.split(".")[0])
        ver = getattr(m, "__version__", "installed")
        fpath = getattr(m, "__file__", "")
        print(f"{pkg}: {ver} ({fpath})")
    except Exception as e:
        print(f"{pkg}: unavailable ({e})")
PY
} 2>&1 | tee -a "${RUN_LOG_DIR}/env_info.txt"

# AKLR as an installed distribution without touching the image: its checkout on PYTHONPATH and the entry points of
# its pyproject.toml in a dist-info beside it. Only an AKLR-on run gets that PYTHONPATH, so an AKLR-off run in the
# same container is the image as it ships.
AKLR_SITE="${LOCAL_ROOT}/aklr_site"
AKLR_PYTHONPATH=""
if [[ "${AKLR_ENABLE}" == "1" ]]; then
  if [[ ! -f "${AKLR_SRC}/aklr/plugins/sglang/__init__.py" ]]; then
    echo "ERROR: AKLR_ENABLE=1 but no AKLR checkout at AKLR_SRC=${AKLR_SRC}" >&2
    exit 1
  fi
  mkdir -p "${AKLR_SITE}/aklr-0.1.dev0.dist-info"
  printf 'Metadata-Version: 2.1\nName: aklr\nVersion: 0.1.dev0\n' > "${AKLR_SITE}/aklr-0.1.dev0.dist-info/METADATA"
  printf '[sglang.srt.plugins]\naklr = aklr.plugins.sglang:register\n\n[aiter.plugins]\naklr = aklr.plugins.aiter.provider:provider\n' \
    > "${AKLR_SITE}/aklr-0.1.dev0.dist-info/entry_points.txt"
  AKLR_PYTHONPATH="${AKLR_SRC}:${AKLR_SITE}"
  PYTHONPATH="${AKLR_PYTHONPATH}" python3 -c '
from importlib.metadata import entry_points
import aklr
assert any(ep.name == "aklr" for ep in entry_points(group="sglang.srt.plugins")), "sglang.srt.plugins has no aklr"
print("[env] AKLR from", aklr.__file__)' 2>&1 | grep -v '^\[aiter\]' | tee -a "${RUN_LOG_DIR}/env_info.txt"
fi

cd /root/miles
MODEL_ARGS_LINE="$(python3 miles/utils/external_utils/model_args_utils.py "${MILES_MODEL_KEY}")"
read -ra MODEL_ARGS <<< "${MODEL_ARGS_LINE}"
echo "[env] MODEL_ARGS=${MODEL_ARGS_LINE}"

ensure_torch_dist() {
  if [ ! -f "${LOCAL_TORCH_DIST}/.convert_done" ]; then
    echo "=== [0b] Converting HF -> Megatron torch_dist on local NVMe ==="
    rm -rf "${LOCAL_TORCH_DIST}"
    local t0
    t0=$(date +%s)
    PYTHONPATH=/root/Megatron-LM:/root/miles torchrun --nproc-per-node 8 \
      tools/convert_hf_to_torch_dist.py \
      "${MODEL_ARGS[@]}" \
      --hf-checkpoint "${LOCAL_MODEL}" \
      --save "${LOCAL_TORCH_DIST}" \
      2>&1 | tee "${RUN_LOG_DIR}/convert_torch_dist.log"
    touch "${LOCAL_TORCH_DIST}/.convert_done"
    echo "[convert] Done in $(( $(date +%s) - t0 ))s"
  else
    echo "[convert] Reusing existing ${LOCAL_TORCH_DIST}"
  fi
}

build_recompute_args() {
  local gran="$1" method="$2" nlayers="$3" modules="$4"
  RECOMPUTE_CLI=()
  if [[ "${gran}" == "none" || "${gran}" == "off" ]]; then
    return 0
  fi
  RECOMPUTE_CLI+=(--recompute-granularity "${gran}")
  if [[ "${gran}" == "full" ]]; then
    RECOMPUTE_CLI+=(--recompute-method "${method}" --recompute-num-layers "${nlayers}")
  elif [[ "${gran}" == "selective" && -n "${modules}" ]]; then
    read -ra _mods <<< "${modules}"
    RECOMPUTE_CLI+=(--recompute-modules "${_mods[@]}")
  fi
}

run_miles() {
  local run_name="$1"
  local train_script="$2"
  shift 2
  local extra_args=("$@")

  echo "================================================================"
  echo "=== STARTING RUN: ${run_name} ($(date -u '+%F %T UTC')) ==="
  echo "================================================================"

  ray stop --force >/dev/null 2>&1 || true
  # Kill any stray Ray/SGLang workers cleanly by PID (avoid pkill -f self-kill)
  local pids
  mapfile -t pids < <(ps -eo pid,args | awk '/[s]glang::|[r]ay::|[t]rain\.py|[t]rain_async\.py/ {print $1}' || true)
  if [[ ${#pids[@]} -gt 0 ]]; then
    kill -9 "${pids[@]}" >/dev/null 2>&1 || true
  fi
  sleep 3

  export PYTHONUNBUFFERED=1
  export MASTER_ADDR=127.0.0.1
  ray start --head --node-ip-address 127.0.0.1 --num-gpus 8 --disable-usage-stats

  local aklr_export_dir="${LOCAL_ROOT}/aklr_export/${run_name}"
  rm -rf "${aklr_export_dir}"
  # every engine's AKLR lines, not one of four with "[repeated 3x across cluster]"
  export RAY_DEDUP_LOGS=0

  if [[ "${AKLR_ENABLE}" == "1" ]]; then
    # what gates/verify_target_served.py --aiter-mode must be told: unset or 0 image, 1 stack, capture capture
    echo "[env] AKLR_AITER_PLUGIN=${AKLR_AITER_PLUGIN:-unset}" | tee -a "${RUN_LOG_DIR}/env_info.txt"
  fi

  local runtime_env_json triton_shared="${JIT_CACHE_ROOT}/triton_shared" run_jit="${JIT_CACHE_ROOT}/${run_name}"
  runtime_env_json=$(
    AKLR_ENABLE="${AKLR_ENABLE}" \
    AKLR_AITER_PLUGIN="${AKLR_AITER_PLUGIN:-}" \
    AKLR_DISABLE="${AKLR_DISABLE}" \
    AKLR_TRACE="${AKLR_TRACE}" \
    AKLR_EXPORT="${AKLR_EXPORT}" \
    AKLR_EXPORT_DIR="${aklr_export_dir}" \
    AKLR_PYTHONPATH="${AKLR_PYTHONPATH}" \
    TRITON_SHARED_CACHE="${triton_shared}" \
    JIT_CACHE_ROOT="${run_jit}" \
    python3 -c '
import json, os
pp = "/root/Megatron-LM:/root/miles"
if os.environ.get("EXTRA_PYTHONPATH"):
    pp = os.environ["EXTRA_PYTHONPATH"] + ":" + pp
if os.environ.get("AKLR_ENABLE") == "1":
    pp = os.environ["AKLR_PYTHONPATH"] + ":" + pp
env = {
    "PYTHONPATH": pp,
    "PYTHONUNBUFFERED": "1",
    "CUDA_DEVICE_MAX_CONNECTIONS": "1",
    "MILES_HARDWARE_PLATFORM": "rocm",
    "SGLANG_USE_AITER": os.environ.get("SGLANG_USE_AITER", "1"),
    "SGLANG_ROCM_GDN_ONLINE_MXFP4": "0",
    "FLA_TILELANG": "0",
    "NCCL_IB_DISABLE": "1",
    "TORCH_NCCL_AVOID_RECORD_STREAMS": "1",
    "TRITON_CACHE_DIR": os.environ["TRITON_SHARED_CACHE"],
    "RAY_DEDUP_LOGS": "0",
}
# AITER installed apart from the image (EXTRA_PYTHONPATH): its JIT dir and build switches go to every process
for k in ("AITER_JIT_DIR", "AITER_USE_SYSTEM_TRITON", "GPU_ARCHS"):
    if os.environ.get(k):
        env[k] = os.environ[k]
# SGLANG_PLUGINS_BASE (e.g. sgl_amd_mono): the plugins the image ships, named in both arms so that the AKLR-off arm
# loads exactly them and the AKLR-on arm them plus aklr
base_plugins = os.environ.get("SGLANG_PLUGINS_BASE", "")
if os.environ.get("AKLR_ENABLE") != "1" and base_plugins:
    env["SGLANG_PLUGINS"] = base_plugins
    env["AKLR_SGLANG_PLUGIN"] = "0"
    env["AKLR_AITER_PLUGIN"] = "0"
if os.environ.get("AKLR_ENABLE") == "1":
    # SGLANG_PLUGINS=aklr alone loads the plugin and hooks nothing: the routes need AKLR_SGLANG_PLUGIN=1
    env["SGLANG_PLUGINS"] = (base_plugins + "," if base_plugins else "") + "aklr"
    env["AKLR_SGLANG_PLUGIN"] = "1"
    if os.environ.get("AKLR_MEASURED_DIR"):
        env["AKLR_MEASURED_DIR"] = os.environ["AKLR_MEASURED_DIR"]
    if os.environ.get("AKLR_DISABLE"):
        env["AKLR_DISABLE"] = os.environ["AKLR_DISABLE"]
    if os.environ.get("AKLR_TRACE") not in (None, "", "0"):
        env["AKLR_TRACE"] = os.environ["AKLR_TRACE"]
    if os.environ.get("AKLR_EXPORT") == "1":
        env["AKLR_EXPORT"] = "1"
        env["AKLR_EXPORT_DIR"] = os.environ["AKLR_EXPORT_DIR"]
    if os.environ.get("AKLR_AITER_PLUGIN"):
        # set in the scheduler too, or aiter stays at default-deny there and never asks AKLR
        env["AKLR_AITER_PLUGIN"] = os.environ["AKLR_AITER_PLUGIN"]
    jit = os.environ["JIT_CACHE_ROOT"]
    env["AKLR_KERNEL_CACHE_DIR"] = os.path.join(jit, "aklr_kernels")
    env["FLYDSL_RUNTIME_CACHE_DIR"] = os.path.join(jit, "flydsl-runtime")
    env["FLYDSL_AUTOTUNE_CACHE_DIR"] = os.path.join(jit, "flydsl-autotune")
# RUNTIME_ENV_EXTRA: names of further variables handed to every process of the run as they are set here (the
# output file of the eval-score hook, a profiler directory). No apostrophe in this block: it is one quoted string
for k in os.environ.get("RUNTIME_ENV_EXTRA", "").split():
    if os.environ.get(k):
        env[k] = os.environ[k]
print(json.dumps({"env_vars": env}))
')

  build_recompute_args "${RECOMPUTE_GRANULARITY}" "${RECOMPUTE_METHOD}" "${RECOMPUTE_NUM_LAYERS}" "${RECOMPUTE_MODULES}"

  local cmd=(
    python3 "${train_script}"
    "${MODEL_ARGS[@]}"
    --hf-checkpoint "${LOCAL_MODEL}"
    --ref-load "${LOCAL_TORCH_DIST}"
    --prompt-data "${LOCAL_DATA}/dapo-math-17k/dapo-math-17k.jsonl"
    --input-key prompt
    --label-key label
    --apply-chat-template
    --rm-type deepscaler
    --rollout-max-response-len "${MAX_RESP_LEN}"
    --rollout-temperature 1.0
    --balance-data
    --seed "${SEED}"
    # 4 Training GPUs: TP1, PP1, CP1, EP4, ETP1 (BF16 full-param, GPU FP32 dist AdamW)
    --actor-num-nodes 1
    --actor-num-gpus-per-node 4
    --tensor-model-parallel-size 1
    --sequence-parallel
    --pipeline-model-parallel-size 1
    --context-parallel-size 1
    --expert-model-parallel-size 4
    --expert-tensor-parallel-size 1
    --moe-token-dispatcher-type alltoall
    "${RECOMPUTE_CLI[@]}"
    --use-dynamic-batch-size
    --max-tokens-per-gpu "${MAX_TOKENS_PER_GPU}"
    --log-probs-backend "${LOG_PROBS_BACKEND}"
    --log-probs-chunk-size "${LOG_PROBS_CHUNK_SIZE}"
    # GRPO + KL
    --advantage-estimator grpo
    --use-kl-loss
    --kl-loss-coef 0.001
    --kl-loss-type low_var_kl
    --entropy-coef 0.00
    --eps-clip 0.2
    --eps-clip-high 0.28
    # Standard GPU FP32 Distributed AdamW
    --optimizer adam
    --use-distributed-optimizer
    --lr 1e-6
    --lr-decay-style constant
    --weight-decay 0.1
    --adam-beta1 0.9
    --adam-beta2 0.98
    --clip-grad 1.0
    # 4 Rollout GPUs: 4xTP1 SGLang BF16
    --rollout-num-gpus 4
    --rollout-num-gpus-per-engine 1
    --sglang-mem-fraction-static 0.85
    --sglang-max-running-requests 128
    --sglang-disable-shared-experts-fusion
    # Stability
    --attention-dropout 0.0
    --hidden-dropout 0.0
    --accumulate-allreduce-grads-in-fp32
    --attention-softmax-in-fp32
    --attention-backend flash
    --check-weight-update-skip-list visual
    # Tracking
    --use-tensorboard
    --tb-project-name "${RUN_LOG_DIR}/tb"
    --tb-experiment-name "${run_name}"
    --save-debug-event-data "${RUN_LOG_DIR}/events_${run_name}"
  )

  # Miles shuffles by default: leaving --rollout-shuffle out does not turn it off (it did not, until 2026-12-21:
  # ROLLOUT_SHUFFLE=0 runs before that were shuffled with rollout seed 42)
  if [[ "${ROLLOUT_SHUFFLE}" == "1" ]]; then
    cmd+=(--rollout-shuffle)
  else
    cmd+=(--no-rollout-shuffle)
  fi
  if [[ -n "${ROLLOUT_SEED:-}" ]]; then
    cmd+=(--rollout-seed "${ROLLOUT_SEED}")
  fi
  if [[ "${USE_R3}" == "1" ]]; then
    cmd+=(--use-rollout-routing-replay)
  fi
  if [[ "${CHECK_WEIGHT_UPDATE_EQUAL:-0}" == "1" ]]; then
    cmd+=(--check-weight-update-equal)
  fi
  if [[ -n "${EXTRA_MILES_ARGS}" ]]; then
    read -ra _extra <<< "${EXTRA_MILES_ARGS}"
    cmd+=("${_extra[@]}")
  fi
  cmd+=("${extra_args[@]}")

  echo "[run_miles] Launching ${run_name}..." | tee "${RUN_LOG_DIR}/${run_name}.log"
  printf 'CMD: %q ' "${cmd[@]}" >> "${RUN_LOG_DIR}/${run_name}.log"
  echo "" >> "${RUN_LOG_DIR}/${run_name}.log"

  local t_start t_end rc=0 fgc_pid=""
  t_start=$(date +%s)
  # once each rollout engine answers /health, POST /freeze_gc to it (both arms), and log what it said
  if [[ "${FREEZE_GC_AFTER_READY:-1}" == "1" ]]; then
    python3 "${BENCH_ROOT}/runners/freeze_gc_watch.py" --log "${RUN_LOG_DIR}/${run_name}.log" \
      --out "${RUN_LOG_DIR}/freeze_gc_${run_name}.jsonl" --t0 "${t_start}" --expected "${FREEZE_GC_ENGINES:-4}" &
    fgc_pid=$!
  fi
  ray job submit --address="http://127.0.0.1:8265" \
    --runtime-env-json="${runtime_env_json}" \
    -- "${cmd[@]}" \
    2>&1 | tee -a "${RUN_LOG_DIR}/${run_name}.log" || rc=$?
  t_end=$(date +%s)

  [[ -n "${fgc_pid}" ]] && { kill "${fgc_pid}" 2>/dev/null || true; wait "${fgc_pid}" 2>/dev/null || true; }
  record_window "${run_name}" "${t_start}" "${t_end}" "${rc}"
  if [[ -d "${aklr_export_dir}" ]]; then
    rm -rf "${RUN_LOG_DIR}/aklr_export_${run_name}"
    cp -r "${aklr_export_dir}" "${RUN_LOG_DIR}/aklr_export_${run_name}" || true
  fi
  ray stop --force >/dev/null 2>&1 || true
  sleep 3
  echo "=== FINISHED RUN: ${run_name} (rc=${rc}, dur=$((t_end - t_start))s, $(date -u '+%F %T UTC')) ==="
  return "${rc}"
}

case "${MODE}" in
  sync)
    ensure_torch_dist
    run_miles "${RUN_NAME:-sync_4p4}" "train.py" \
      --num-rollout "${NUM_ROLLOUT:-15}" \
      --rollout-batch-size 16 \
      --n-samples-per-prompt 8 \
      --global-batch-size 128
    ;;

  async)
    ensure_torch_dist
    run_miles "${RUN_NAME:-async_4p4}" "train_async.py" \
      --fully-async \
      --pause-generation-mode in_place \
      --num-rollout "${NUM_ROLLOUT:-12}" \
      --rollout-batch-size 16 \
      --n-samples-per-prompt 8 \
      --global-batch-size 128
    ;;

  *)
    echo "ERROR: unknown MODE=${MODE}" >&2
    exit 1
    ;;
esac

echo "=== RUNNER COMPLETE (MODE=${MODE}, $(date -u '+%F %T UTC')) ==="
