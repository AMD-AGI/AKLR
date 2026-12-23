#!/usr/bin/env bash
# One Fully-Async 4+4 GRPO run (Miles, train_async.py) in the Miles image, on all eight cards of a node. Its Miles
# arguments are recipes/qwen35_35b_4p4_async.yaml's and are changed there too.
#
# Called by run_track_b.py (runner_env), which sets:
#   BENCH_ROOT LOCAL_ROOT RUN_LOG_DIR   benchmarks/rl_e2e; node-local weights, data and caches; the logs
#   RUN_NAME NUM_ROLLOUT                the run's log is RUN_LOG_DIR/RUN_NAME.log
#   SEED ROLLOUT_SEED MODEL_NAME MILES_MODEL_KEY MAX_RESP_LEN
#   EXTRA_PYTHONPATH                    first on every process's path: the stack AITER, the eval-score hook
#   EXTRA_MILES_ARGS                    further Miles arguments (the fixed eval, the weight-update check)
#   AKLR_ENABLE=0|1                     1: AKLR's SGLang plugin with its routes in the rollout engines, from
#                                       AKLR_SRC, with AKLR_TRACE, AKLR_AITER_PLUGIN and AKLR_MEASURED_DIR as set
set -euo pipefail

: "${BENCH_ROOT:?}" "${LOCAL_ROOT:?}" "${RUN_LOG_DIR:?}" "${RUN_NAME:?}" "${NUM_ROLLOUT:?}" "${SEED:?}"
: "${ROLLOUT_SEED:?}" "${MODEL_NAME:?}" "${MILES_MODEL_KEY:?}" "${MAX_RESP_LEN:?}" "${EXTRA_PYTHONPATH:?}"
export AKLR_ENABLE="${AKLR_ENABLE:?}"

MODEL="${LOCAL_ROOT}/${MODEL_NAME}"
TORCH_DIST="${MODEL}_torch_dist"
JIT_CACHE_ROOT="${LOCAL_ROOT}/jit_cache"
LOG="${RUN_LOG_DIR}/${RUN_NAME}.log"
ENV_INFO="${RUN_LOG_DIR}/env_info.txt"
mkdir -p "${RUN_LOG_DIR}" "${JIT_CACHE_ROOT}"

# An inventory for the reader of a run: nothing in it stops one.
{
  echo "=== ${RUN_NAME}: environment, $(date -u '+%Y-%m-%dT%H:%M:%SZ') ==="
  rocm-smi --showproductname --showdriverversion || true
  free -h || true
  df -h "${LOCAL_ROOT}" /dev/shm || true
  for repo in /root/miles /root/Megatron-LM /sgl-workspace/sglang "${AKLR_SRC:-}"; do
    [[ ! -e "${repo}/.git" ]] || echo "${repo}: $(git -C "${repo}" log -1 --oneline)"
  done
  python3 -c '
import importlib
for name in ("torch", "sglang", "aiter", "transformer_engine", "megatron.core", "miles", "fla", "ray", "triton"):
    try:
        module = importlib.import_module(name)
        print(name, getattr(module, "__version__", "installed"), module.__file__)
    except Exception as error:
        print(name, "unavailable:", error)' || true
} 2>&1 | tee -a "${ENV_INFO}"

# AKLR as an installed distribution without touching the image: its checkout on PYTHONPATH, and the entry points of
# its pyproject.toml in a dist-info beside it. An AKLR-off run gets neither.
if [[ "${AKLR_ENABLE}" == "1" ]]; then
  dist="${LOCAL_ROOT}/aklr_site/aklr-0.1.dev0.dist-info"
  mkdir -p "${dist}"
  printf 'Metadata-Version: 2.1\nName: aklr\nVersion: 0.1.dev0\n' > "${dist}/METADATA"
  printf '[sglang.srt.plugins]\naklr = aklr.plugins.sglang:register\n\n[aiter.plugins]\naklr = aklr.plugins.aiter.provider:provider\n' \
    > "${dist}/entry_points.txt"
  export AKLR_PYTHONPATH="${AKLR_SRC:?}:${LOCAL_ROOT}/aklr_site"
  PYTHONPATH="${AKLR_PYTHONPATH}" python3 -c 'import aklr; print("[env] AKLR from", aklr.__file__)' | tee -a "${ENV_INFO}"
fi

cd /root/miles
model_args=$(python3 miles/utils/external_utils/model_args_utils.py "${MILES_MODEL_KEY}")
read -ra MODEL_ARGS <<< "${model_args}"

if [[ ! -f "${TORCH_DIST}/.convert_done" ]]; then # the first run of the job converts for all
  echo "=== HF -> Megatron torch_dist ==="
  rm -rf "${TORCH_DIST}"
  PYTHONPATH=/root/Megatron-LM:/root/miles torchrun --nproc-per-node 8 tools/convert_hf_to_torch_dist.py \
    "${MODEL_ARGS[@]}" --hf-checkpoint "${MODEL}" --save "${TORCH_DIST}" 2>&1 | tee "${RUN_LOG_DIR}/convert_torch_dist.log"
  touch "${TORCH_DIST}/.convert_done"
fi

stop_ray() {
  ray stop --force > /dev/null 2>&1 || true
  # by pid: pkill -f would match this script
  local pids
  mapfile -t pids < <(ps -eo pid,args | awk '/[s]glang::|[r]ay::|[t]rain_async\.py/ {print $1}')
  ((${#pids[@]} == 0)) || kill -9 "${pids[@]}" 2> /dev/null || true
  sleep 3
}

stop_ray
export PYTHONUNBUFFERED=1 MASTER_ADDR=127.0.0.1
export RAY_DEDUP_LOGS=0 # every engine's AKLR lines, not one of four with "[repeated 3x across cluster]"
ray start --head --node-ip-address 127.0.0.1 --num-gpus 8 --disable-usage-stats

# The environment of every process of the run.
runtime_env=$(
  JIT_CACHE_ROOT="${JIT_CACHE_ROOT}" python3 - << 'PY'
import json
import os

given = os.environ
path = [given["EXTRA_PYTHONPATH"], "/root/Megatron-LM", "/root/miles"]
env = {
    "PYTHONUNBUFFERED": "1",
    "CUDA_DEVICE_MAX_CONNECTIONS": "1",
    "MILES_HARDWARE_PLATFORM": "rocm",
    "SGLANG_USE_AITER": "1",
    "SGLANG_ROCM_GDN_ONLINE_MXFP4": "0",
    "FLA_TILELANG": "0",
    "NCCL_IB_DISABLE": "1",
    "TORCH_NCCL_AVOID_RECORD_STREAMS": "1",
    "TRITON_CACHE_DIR": given["JIT_CACHE_ROOT"] + "/triton_shared",
    "RAY_DEDUP_LOGS": "0",
}
names = ["AITER_JIT_DIR", "AITER_USE_SYSTEM_TRITON", "GPU_ARCHS", "RL_EVAL_SCORES_FILE"]
# the image's own plugin in both arms: the AKLR-on arm is the AKLR-off arm plus AKLR
if given["AKLR_ENABLE"] == "1":
    path.insert(0, given["AKLR_PYTHONPATH"])
    jit = f"{given['JIT_CACHE_ROOT']}/{given['RUN_NAME']}"
    env |= {
        "SGLANG_PLUGINS": "sgl_amd_mono,aklr",
        "AKLR_SGLANG_PLUGIN": "1",  # without it the plugin loads and hooks nothing
        "AKLR_KERNEL_CACHE_DIR": f"{jit}/aklr_kernels",
        "FLYDSL_RUNTIME_CACHE_DIR": f"{jit}/flydsl-runtime",
        "FLYDSL_AUTOTUNE_CACHE_DIR": f"{jit}/flydsl-autotune",
    }
    names += ["AKLR_TRACE", "AKLR_AITER_PLUGIN", "AKLR_MEASURED_DIR"]
else:
    env |= {"SGLANG_PLUGINS": "sgl_amd_mono", "AKLR_SGLANG_PLUGIN": "0", "AKLR_AITER_PLUGIN": "0"}
env |= {name: given[name] for name in names if given.get(name)}
print(json.dumps({"env_vars": {"PYTHONPATH": ":".join(path), **env}}))
PY
)

read -ra EXTRA <<< "${EXTRA_MILES_ARGS:-}"
cmd=(
  python3 train_async.py
  "${MODEL_ARGS[@]}"
  --hf-checkpoint "${MODEL}"
  --ref-load "${TORCH_DIST}"
  --prompt-data "${LOCAL_ROOT}/datasets/dapo-math-17k/dapo-math-17k.jsonl"
  --num-rollout "${NUM_ROLLOUT}"
  --rollout-max-response-len "${MAX_RESP_LEN}"
  --seed "${SEED}"
  --rollout-seed "${ROLLOUT_SEED}"
  --use-tensorboard
  --tb-project-name "${RUN_LOG_DIR}/tb"
  --tb-experiment-name "${RUN_NAME}"
  --save-debug-event-data "${RUN_LOG_DIR}/events_${RUN_NAME}"
  # miles_args of recipes/qwen35_35b_4p4_async.yaml
  --actor-num-nodes 1
  --actor-num-gpus-per-node 4
  --tensor-model-parallel-size 1
  --sequence-parallel
  --pipeline-model-parallel-size 1
  --context-parallel-size 1
  --expert-model-parallel-size 4
  --expert-tensor-parallel-size 1
  --moe-token-dispatcher-type alltoall
  --rollout-num-gpus 4
  --rollout-num-gpus-per-engine 1
  --fully-async
  --pause-generation-mode in_place
  --input-key prompt
  --label-key label
  --apply-chat-template
  --rm-type deepscaler
  --rollout-temperature 1.0
  --rollout-shuffle
  --rollout-batch-size 16
  --n-samples-per-prompt 8
  --global-batch-size 128
  --balance-data
  --use-rollout-routing-replay
  --sglang-mem-fraction-static 0.85
  --sglang-max-running-requests 128
  --sglang-disable-shared-experts-fusion
  --recompute-granularity full
  --recompute-method uniform
  --recompute-num-layers 1
  --use-dynamic-batch-size
  --max-tokens-per-gpu 16384
  --log-probs-backend torch
  --log-probs-chunk-size 4096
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
  --attention-dropout 0.0
  --hidden-dropout 0.0
  --accumulate-allreduce-grads-in-fp32
  --attention-softmax-in-fp32
  --attention-backend flash
  --check-weight-update-skip-list visual
  "${EXTRA[@]}"
)
{
  echo "[run_miles] Launching ${RUN_NAME}..."
  printf 'CMD:'
  printf ' %q' "${cmd[@]}"
  echo
} | tee "${LOG}"

start=$(date +%s) rc=0
python3 "${BENCH_ROOT}/runners/freeze_gc_watch.py" --log "${LOG}" --out "${RUN_LOG_DIR}/freeze_gc_${RUN_NAME}.jsonl" &
watcher=$!
ray job submit --address="http://127.0.0.1:8265" --runtime-env-json="${runtime_env}" -- "${cmd[@]}" 2>&1 |
  tee -a "${LOG}" || rc=$?
end=$(date +%s)
kill "${watcher}" 2> /dev/null || true
# the run's own span: its samples of mem_monitor.sh are cut by it
printf '{"run_name":"%s","start_epoch":%s,"end_epoch":%s,"rc":%s}\n' "${RUN_NAME}" "${start}" "${end}" "${rc}" \
  >> "${RUN_LOG_DIR}/run_windows.jsonl"
stop_ray
echo "=== ${RUN_NAME} ended: exit ${rc} after $((end - start)) s ==="
exit "${rc}"
