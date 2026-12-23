#!/usr/bin/env bash
# Two Miles GRPO steps of a pruned model (rl_e2e/prune_model.py) with AKLR on, on two cards: one trainer rank, one TP1
# rollout engine. Called in the Miles image by runners/pod_setup.sh (rl_pruned_smoke), alone in its pod.
#
#   --rm-type deterministic_random   a pruned model scores 0 on every task, which zeroes every advantage and with it
#                                    the gradient; a reward drawn from the sample's hash keeps it flowing
#   --check-weight-update-equal      SGLang scrambles the engine's weights at start and compares them, tensor for
#                                    tensor, with what the trainer's first weight update left there
#   --num-rollout 2                  the second rollout runs on weights the first step's update moved
#
# rl_e2e/smoke_verdict.py reads the run's log, whatever became of the run; its exit code is this script's.
#
# Reads BENCH_ROOT, LOCAL_ROOT (node-local scratch), RUN_LOG_DIR, OUT_JSON, PRUNED_MODEL (the checkpoint) and
# PRUNED_RECIPE, SMOKE_GPUS ("0,1"), DATA (dapo-math jsonl), AKLR_SRC (its checkout), AITER_MODE (image|stack) with
# AKLR_AITER_PLUGIN, EXTRA_PYTHONPATH (the stack AITER's tree), SGLANG_PLUGINS_BASE.
set -uo pipefail

: "${BENCH_ROOT:?}" "${LOCAL_ROOT:?}" "${RUN_LOG_DIR:?}" "${OUT_JSON:?}" "${PRUNED_MODEL:?}" "${PRUNED_RECIPE:?}" \
  "${SMOKE_GPUS:?}" "${DATA:?}" "${AKLR_SRC:?}" "${AITER_MODE:?}" "${EXTRA_PYTHONPATH:?}" "${SGLANG_PLUGINS_BASE:?}"
MILES_ROOT="${MILES_ROOT:-/root/miles}" # the tests' stand-in
TORCH_DIST="${LOCAL_ROOT}/torch_dist"
LOG="${RUN_LOG_DIR}/pruned_smoke.log"
export PYTHONUNBUFFERED=1 MASTER_ADDR=127.0.0.1 RAY_DEDUP_LOGS=0
mkdir -p "${RUN_LOG_DIR}" "${LOCAL_ROOT}"

run_smoke() {
  # the recipe's: Miles's key of the full model, the weight check's skip list, the engines' arguments (an sglang
  # argument --name is Miles's --sglang-name)
  local recipe model_key model_args
  recipe=$(python3 - "${PRUNED_RECIPE}" << 'PY'
import sys

import yaml

recipe = yaml.safe_load(open(sys.argv[1]))
print(recipe["miles"]["model_key"])
print(*recipe["runtime"]["check_weight_update_skip"])
print(*(arg.replace("--", "--sglang-", 1) for arg in recipe["runtime"]["engine_args"]))
PY
  ) || return 2
  {
    read -r model_key
    read -ra WEIGHT_CHECK_SKIP
    read -ra ENGINE_ARGS
  } <<< "${recipe}"

  # AKLR as an installed distribution without touching the image
  local dist="${LOCAL_ROOT}/aklr_site/aklr-0.1.dev0.dist-info"
  mkdir -p "${dist}"
  printf 'Metadata-Version: 2.1\nName: aklr\nVersion: 0.1.dev0\n' > "${dist}/METADATA"
  printf '[sglang.srt.plugins]\naklr = aklr.plugins.sglang:register\n\n[aiter.plugins]\naklr = aklr.plugins.aiter.provider:provider\n' \
    > "${dist}/entry_points.txt"

  cd "${MILES_ROOT}" || return 2
  model_args=$(python3 miles/utils/external_utils/model_args_utils.py "${model_key}") || return 2
  model_args=$(python3 "${BENCH_ROOT}/prune_model.py" miles-args --recipe "${PRUNED_RECIPE}" --model-args "${model_args}") ||
    return 2
  read -ra MODEL_ARGS <<< "${model_args}"

  local pythonpath="${EXTRA_PYTHONPATH}:/root/Megatron-LM:${MILES_ROOT}" trainer_gpu="${SMOKE_GPUS%%,*}"
  HIP_VISIBLE_DEVICES="${trainer_gpu}" CUDA_VISIBLE_DEVICES="${trainer_gpu}" CONVERT_KEEP_PP1=1 \
    CUDA_DEVICE_MAX_CONNECTIONS=1 MILES_HARDWARE_PLATFORM=rocm PYTHONPATH="${pythonpath}" \
    torchrun --nproc-per-node 1 tools/convert_hf_to_torch_dist.py "${MODEL_ARGS[@]}" \
    --hf-checkpoint "${PRUNED_MODEL}" --save "${TORCH_DIST}" > "${RUN_LOG_DIR}/convert.log" 2>&1 || {
    tail -n 20 "${RUN_LOG_DIR}/convert.log"
    return 3
  }

  HIP_VISIBLE_DEVICES="${SMOKE_GPUS}" CUDA_VISIBLE_DEVICES="${SMOKE_GPUS}" \
    ray start --head --node-ip-address 127.0.0.1 --num-gpus 2 --disable-usage-stats \
    --object-store-memory 8000000000 || return 4

  local runtime_env
  runtime_env=$(PYTHONPATH_ALL="${AKLR_SRC}:${LOCAL_ROOT}/aklr_site:${pythonpath}" JIT_CACHE_ROOT="${LOCAL_ROOT}/jit_cache" python3 - << 'PY'
import json
import os

jit = os.environ["JIT_CACHE_ROOT"]
env = {
    "PYTHONPATH": os.environ["PYTHONPATH_ALL"],
    "PYTHONUNBUFFERED": "1",
    "CUDA_DEVICE_MAX_CONNECTIONS": "1",
    "MILES_HARDWARE_PLATFORM": "rocm",
    "SGLANG_USE_AITER": "1",
    # sglang's online MXFP4 conversion of the GDN projections drops weight_loader, and with it the weight update
    "SGLANG_ROCM_GDN_ONLINE_MXFP4": "0",
    "FLA_TILELANG": "0",
    "NCCL_IB_DISABLE": "1",
    "TORCH_NCCL_AVOID_RECORD_STREAMS": "1",
    "RAY_DEDUP_LOGS": "0",
    # SGLANG_PLUGINS=aklr alone loads the plugin and hooks nothing: the routes need AKLR_SGLANG_PLUGIN=1
    "SGLANG_PLUGINS": os.environ["SGLANG_PLUGINS_BASE"] + ",aklr",
    "AKLR_SGLANG_PLUGIN": "1",
    "AKLR_TRACE": "all",
    "AKLR_KERNEL_CACHE_DIR": os.path.join(jit, "aklr_kernels"),
    "FLYDSL_RUNTIME_CACHE_DIR": os.path.join(jit, "flydsl-runtime"),
    "FLYDSL_AUTOTUNE_CACHE_DIR": os.path.join(jit, "flydsl-autotune"),
    "TRITON_CACHE_DIR": os.path.join(jit, "triton"),
}
for name in ("AITER_JIT_DIR", "AITER_USE_SYSTEM_TRITON", "GPU_ARCHS", "AKLR_AITER_PLUGIN"):
    if os.environ.get(name):
        env[name] = os.environ[name]
print(json.dumps({"env_vars": env}))
PY
  ) || return 4

  local cmd=(
    python3 train.py
    "${MODEL_ARGS[@]}"
    --hf-checkpoint "${PRUNED_MODEL}"
    --ref-load "${TORCH_DIST}"
    --prompt-data "${DATA}"
    --input-key prompt
    --label-key label
    --apply-chat-template
    --rm-type deterministic_random
    --rollout-max-response-len 256
    --rollout-temperature 1.0
    --balance-data
    --rollout-shuffle
    --seed 1234
    --num-rollout 2
    --rollout-batch-size 4
    --n-samples-per-prompt 4
    --global-batch-size 16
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
    --check-weight-update-skip-list "${WEIGHT_CHECK_SKIP[@]}"
    "${ENGINE_ARGS[@]}"
  )
  printf 'CMD:'
  printf ' %q' "${cmd[@]}"
  printf '\nENV: %s\n' "${runtime_env}"
  ray job submit --address "http://127.0.0.1:8265" --runtime-env-json="${runtime_env}" -- "${cmd[@]}"
}

rc=0
run_smoke > "${LOG}" 2>&1 || rc=$?
tail -n 20 "${LOG}"
ray stop --force > /dev/null 2>&1 || true
exec python3 "${BENCH_ROOT}/smoke_verdict.py" --run-log "${LOG}" --rc "${rc}" --recipe "${PRUNED_RECIPE}" \
  --aiter-mode "${AITER_MODE}" --aklr-root "${AKLR_SRC}" --out-json "${OUT_JSON}"
