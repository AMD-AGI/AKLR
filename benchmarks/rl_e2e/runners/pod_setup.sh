# shellcheck shell=bash
# What every RL job does on its GPU node before its run and after it. Sourced by the script a workflow hands to
# .github/scripts/gpu_job.sh (ci.yaml's rl-mechanism-gate, rl-daily-ci.yaml, rl-convergence-ci.yaml), from the root
# of the checkout, in the Miles image, as root:
#
#   . benchmarks/rl_e2e/runners/pod_setup.sh
#   rl_begin 8                              limits, the cards, node-local directories, the monitors, the cleanup
#   rl_aklr "$RL_AKLR_SHA"                  the AKLR checkout under test (this one, or a worktree at another commit)
#   rl_model <model id> [<config>]          what the recipe says of a model: RL_MODEL_REPO, RL_MODEL_REV,
#                                           RL_MODEL_NAME, RL_DATASET_SHA256, RL_PAIR_EVAL, RL_LONG_EVAL
#   rl_stage_stack "$RL_AITER_SHA"          stack.json's AITER beside the image's, and its JIT directory
#   rl_miles_compat                         AKLR's Miles drift tests, in this image, before a card is used
#   rl_gate_env                             the environment a gate's servers start from (AKLR on PYTHONPATH)
#   rl_measured_dir <validation run>        a validation run of the commit under test: RL_MEASURED_DIR
#   rl_stage_model <hf repo> <revision> <name>     the checkpoint, from the shared HF hub cache
#   rl_stage_pruned <name>                  a pruned checkpoint, from the shared RL directory
#   rl_pruned_smoke <recipe>                two Miles steps of a pruned model on cards 0 and 1, AKLR on
#   rl_stage_datasets <sha256> [<eval manifest> ...]   the training set and the built eval sets, checked
#   rl_run <command ...>                    the run, with its results under $RL_OUT, ended before the pod's limit
#   rl_return                               the results into $REPORTS, small enough to go back with the pod's log
#
# Reads REPORTS (gpu_job.sh), RL_SHARED and RL_HF_HUB (the workflow: the repository variables AKLR_RL_SHARED_DIR and
# AKLR_SHARED_HF_HUB_DIR). Both are on storage the pod mounts read-only:
#
#   $RL_HF_HUB/models--<org>--<model>/snapshots/<revision>/     the full checkpoint, as huggingface_hub lays it out
#   $RL_SHARED/datasets/dapo-math-17k/dapo-math-17k.jsonl       the training prompts (the recipe holds its sha256)
#   $RL_SHARED/datasets/eval/*.jsonl                            the eval sets, as rl_e2e/eval_sets.py build writes them
#   $RL_SHARED/pruned/<name>/                                   pruned checkpoints, as rl_e2e/prune_model.py build writes
#   $RL_SHARED/stack/<aiter commit>/{site,aiter_jit}/           optional: that AITER installed and built for the Miles
#                                                               image (site/.ok marks a whole tree); without it the
#                                                               job installs it and builds its modules as they are
#                                                               first called, which the first servers' starts pay for
#
# Sets RL_SRC (this checkout), RL_BENCH (benchmarks/rl_e2e), RL_STATE, RL_LOCAL (node-local: weights, data, caches),
# RL_OUT (the run's results), RL_AKLR and RL_AKLR_SHA, RL_SITE and RL_AITER_JIT, RL_GPU_UTIL_LOG.

rl_die() { # <message> [<exit code>]
  echo "::error::$1" >&2
  exit "${2:-75}"
}

rl_begin() { # <cards>
  local cards=${1:?rl_begin <cards>} seen
  : "${REPORTS:?}" "${RL_SHARED:?set the repository variable AKLR_RL_SHARED_DIR}"
  [[ -d $RL_SHARED ]] || rl_die "the shared RL directory $RL_SHARED is not mounted in this pod"
  RL_SRC=$PWD
  RL_BENCH=$RL_SRC/benchmarks/rl_e2e
  RL_STATE=$(mktemp -d)
  RL_LOCAL=$RL_STATE/local
  RL_OUT=$RL_STATE/out
  mkdir -p "$RL_LOCAL/datasets" "$RL_LOCAL/hf_cache" "$RL_OUT" "$REPORTS"
  export TMPDIR=$RL_STATE PYTHONDONTWRITEBYTECODE=1 HF_HOME=$RL_LOCAL/hf_cache HF_HUB_OFFLINE=1
  export AITER_USE_SYSTEM_TRITON=1 MILES_HARDWARE_PLATFORM=rocm
  git config --global --add safe.directory '*'

  # A crashed GPU process writes a core of 100 GB; Ray and the engines open files in number.
  ulimit -c 0
  ulimit -n 65535 2> /dev/null || ulimit -n "$(ulimit -Hn)"
  ulimit -s 65536 2> /dev/null || true
  (($(ulimit -n) >= 4096)) || rl_die "nofile is $(ulimit -n): Ray and the engines need more"
  # What a platform sets for a job of several nodes. This job is one node, and Miles and Megatron make their own
  # process group: left set, these would reach every Ray process.
  unset MASTER_ADDR MASTER_PORT RANK WORLD_SIZE NNODES NODE_RANK PET_MASTER_ADDR PET_MASTER_PORT PET_NNODES \
    PET_NODE_RANK PET_NPROC_PER_NODE GLOO_SOCKET_IFNAME
  local name
  for name in $(env | grep -oE '^NCCL_[A-Z0-9_]+' || true); do unset "$name"; done

  seen=$(find /dev/dri -maxdepth 1 -name 'renderD*' 2> /dev/null | wc -l)
  [[ -e /dev/kfd && $seen -ge $cards ]] || rl_die "the pod sees $seen cards and needs $cards, with /dev/kfd" 2
  {
    echo "cards=$seen driver=$(cat /sys/module/amdgpu/version 2> /dev/null) cpus=$(nproc)" \
      "mem=$(free -g | awk '/^Mem:/{print $2}')GiB local_free=$(df -h "$RL_STATE" | awk 'NR==2{print $4}')"
    local card
    for card in /sys/class/drm/renderD*; do
      [[ -r $card/device/mem_info_vram_used ]] || continue
      echo "  ${card##*/}: vram_used=$(($(cat "$card/device/mem_info_vram_used") >> 20))MiB" \
        "busy=$(cat "$card/device/gpu_busy_percent")%"
    done
  } | tee "$RL_OUT/node_check.txt"
  # AITER JIT-builds for these archs, as ci.yaml's test jobs find them.
  GPU_ARCHS=$(python3 -c 'import torch; assert torch.version.hip and torch.cuda.is_available(), "no ROCm GPU"; print(";".join(sorted({torch.cuda.get_device_properties(i).gcnArchName.split(":")[0] for i in range(torch.cuda.device_count())})))')
  export GPU_ARCHS

  RL_GPU_UTIL_LOG=$RL_OUT/gpu_util_job.log
  # once the run has started (rl_run), ten minutes with every card at 0% end the job
  RL_TESTING=$RL_STATE/testing
  bash "$RL_BENCH/runners/gpu_util_log.sh" "$RL_GPU_UTIL_LOG" "$$" "$RL_TESTING" 10 &
  RL_GPU_UTIL_PID=$!
  bash "$RL_BENCH/runners/mem_monitor.sh" "$RL_OUT/mem_monitor_job.csv" "$$" 10 &
  trap rl_end EXIT
  trap 'echo "the job was ended from outside"; exit 143' TERM INT
}

# On every way out: the run's processes, the node-local copies, and the results that are there.
rl_end() {
  local code=$?
  trap - EXIT
  # a run still there (the job was ended from outside, or for idle cards) goes with it
  [[ -z ${RL_RUN_PID:-} ]] || kill -TERM "$RL_RUN_PID" 2> /dev/null || true
  # the logger writes the job's mean when it is told to end
  if kill -TERM "${RL_GPU_UTIL_PID:-}" 2> /dev/null; then wait "$RL_GPU_UTIL_PID" 2> /dev/null || true; fi
  # the results first: what follows may take the time the pod has left
  rl_return || true
  timeout 60 ray stop --force > /dev/null 2>&1 || true
  rm -rf "$RL_LOCAL"
  exit "$code"
}

rl_aklr() { # [<commit>]: the AKLR checkout under test
  local commit=${1:-}
  RL_AKLR=$RL_SRC
  if [[ -n $commit && $commit != "$(git rev-parse HEAD)" ]]; then
    [[ $commit =~ ^[0-9a-f]{40}$ ]] || rl_die "the commit to test must be a full SHA, not $commit" 2
    # the bench is this checkout's, the workflow's commit; what it measures is the commit named
    git fetch -q "$AKLR_REPO" "$commit" || rl_die "cannot fetch $commit from $AKLR_REPO"
    git worktree add -q --detach "$RL_STATE/aklr" "$commit"
    RL_AKLR=$RL_STATE/aklr
  fi
  RL_AKLR_SHA=$(git -C "$RL_AKLR" rev-parse HEAD)
  [[ -f $RL_AKLR/aklr/plugins/sglang/__init__.py ]] || rl_die "$RL_AKLR is no AKLR checkout"
  echo "AKLR under test: $RL_AKLR_SHA at $RL_AKLR"
}

rl_model() { # <model id> [<config, default recipes/rl_e2e.yaml>]
  local line
  line=$(
    python3 - "${2:-$RL_BENCH/recipes/rl_e2e.yaml}" "${1:?rl_model <model id>}" << 'PY'
import sys

import yaml

model = yaml.safe_load(open(sys.argv[1]))["models"][sys.argv[2]]
pair = (model["track_b"]["e2e"].get("eval") or {}).get("sets") or "-"
print(model["weights"]["repo"], model["weights"]["revision"], model["name"], model["dataset"]["sha256"], pair,
      model["convergence"]["eval"]["sets"])
PY
  ) || rl_die "the recipe does not read as a model $1" 2
  read -r RL_MODEL_REPO RL_MODEL_REV RL_MODEL_NAME RL_DATASET_SHA256 RL_PAIR_EVAL RL_LONG_EVAL <<< "$line"
  export RL_MODEL_REPO RL_MODEL_REV RL_MODEL_NAME RL_DATASET_SHA256 RL_PAIR_EVAL RL_LONG_EVAL
}

# sglang-miles is a development build that moves between images. Whether AKLR's routes still fit this image's is
# a question the image answers on a CPU, in seconds, before a card is used. A test skipped here is a failure:
# AKLR does not take this image's sglang for a Miles build, and would hook none of its routes.
rl_miles_compat() {
  local log=$RL_OUT/miles_compat.log code=0
  python3 -m pytest --version > /dev/null 2>&1 || python3 -m pip install -q pytest > "$RL_OUT/pip_pytest.log" 2>&1 ||
    rl_die "no pytest in the image, and none could be installed"
  # with the stack AITER's tree, where there is one: it brings the FlyDSL AKLR's builders import
  (cd "$RL_AKLR" && PYTHONPATH=${RL_SITE:-} python3 -m pytest -q -p no:cacheprovider -rs \
    tests/plugins/sglang/test_miles_compat.py) > "$log" 2>&1 || code=$?
  tail -n 5 "$log"
  [[ $code == 0 ]] || rl_die "AKLR's Miles drift tests failed in this image (exit $code): see miles_compat.log" 1
  ! grep -q '^SKIPPED' "$log" || rl_die "the image's sglang is not a Miles build AKLR knows: see miles_compat.log" 1
}

rl_stage_stack() { # <aiter commit>
  local aiter=${1:?rl_stage_stack <aiter commit>} warm
  [[ $aiter =~ ^[0-9a-f]{40}$ ]] || rl_die "the AITER commit must be a full SHA, not $aiter" 2
  warm=$RL_SHARED/stack/$aiter
  RL_SITE=$RL_LOCAL/stack_site
  RL_AITER_JIT=$RL_LOCAL/aiter_jit
  if [[ -f $warm/site/.ok ]]; then
    cp -a "$warm/site" "$RL_SITE"
    [[ ! -d $warm/aiter_jit ]] || cp -a "$warm/aiter_jit" "$RL_AITER_JIT"
    echo "stack AITER $aiter: the shared copy, $(du -sh "$RL_SITE" | cut -f1)"
  else
    echo "stack AITER $aiter: no shared copy at $warm; installing it, its modules are built as they are first called"
    python3 -m pip install --no-warn-script-location --target "$RL_SITE" \
      "amd-aiter @ git+https://github.com/ROCm/aiter.git@$aiter" > "$RL_OUT/pip_stack_aiter.log" 2>&1 ||
      rl_die "pip could not install ROCm/aiter@$aiter: see pip_stack_aiter.log"
  fi
  # The image's Triton, torch, numpy and pandas stay the image's: pip --target brings its own copies of AITER's
  # dependencies. And no AKLR in a tree both arms import.
  rm -rf "$RL_SITE"/triton "$RL_SITE"/triton-*.dist-info "$RL_SITE"/torch "$RL_SITE"/torch-*.dist-info \
    "$RL_SITE"/nvidia* "$RL_SITE"/numpy "$RL_SITE"/numpy-*.dist-info "$RL_SITE"/numpy.libs "$RL_SITE"/pandas \
    "$RL_SITE"/pandas-*.dist-info "$RL_SITE"/aklr-*.dist-info
  mkdir -p "$RL_AITER_JIT"
  # Found, not imported: AITER asks the driver for its GPU when it is imported.
  PYTHONPATH=$RL_SITE python3 - "$RL_SITE" << 'PY' || rl_die "the stack AITER is not the one Python finds first"
import sys
from importlib.util import find_spec
from pathlib import Path

origin = Path(find_spec("aiter").origin).resolve()
assert origin.is_relative_to(Path(sys.argv[1]).resolve()), origin
print("aiter at", origin)
PY
}

# What the single-server gates (gates/gate_g1_weight_reload.py, gate_g2_routing_replay.py, moe_routing_check.py)
# start from: the stack AITER's tree, AKLR's checkout, and its entry points in a directory of their own. An
# AKLR-off arm drops the last two (gates/gate_common.py, arm_environ); the image's own plugins load in both arms.
rl_gate_env() {
  local dist=$RL_STATE/aklr_dist/aklr-0.1.dev0.dist-info
  mkdir -p "$dist"
  printf 'Metadata-Version: 2.1\nName: aklr\nVersion: 0.1.dev0\n' > "$dist/METADATA"
  printf '[sglang.srt.plugins]\naklr = aklr.plugins.sglang:register\n\n[aiter.plugins]\naklr = aklr.plugins.aiter.provider:provider\n' \
    > "$dist/entry_points.txt"
  export PYTHONPATH=$RL_SITE:$RL_AKLR:$RL_STATE/aklr_dist AITER_JIT_DIR=$RL_AITER_JIT SGLANG_PLUGINS_BASE=sgl_amd_mono
}

rl_stage_model() { # <hf repo> <revision> <name>: $RL_LOCAL/<name>
  local repo=${1:?} revision=${2:?} name=${3:?} snapshot
  : "${RL_HF_HUB:?set the repository variable AKLR_SHARED_HF_HUB_DIR}"
  snapshot=$RL_HF_HUB/models--${repo//\//--}/snapshots/$revision
  [[ -d $snapshot ]] || rl_die "no snapshot $snapshot: prefill the shared HF hub cache with $repo at $revision"
  bash "$RL_BENCH/runners/copy_weights_nvme.sh" "$snapshot" "$RL_LOCAL/$name" 16 || rl_die "the weights were not copied"
}

rl_stage_pruned() { # <name>: $RL_LOCAL/pruned/<name>
  local name=${1:?} source
  source=$RL_SHARED/pruned/$name
  [[ -f $source/pruned_model.json ]] ||
    rl_die "no pruned checkpoint $source: build it with rl_e2e/prune_model.py build (benchmarks/rl_e2e/README.md)"
  mkdir -p "$RL_LOCAL/pruned"
  bash "$RL_BENCH/runners/copy_weights_nvme.sh" "$source" "$RL_LOCAL/pruned/$name" 16 ||
    rl_die "the pruned checkpoint was not copied"
  python3 "$RL_BENCH/prune_model.py" check --model "$RL_LOCAL/pruned/$name" > "$RL_OUT/pruned_check_$name.json" ||
    rl_die "the pruned checkpoint $name does not hold its own record: see pruned_check_$name.json" 1
}

# Two Miles GRPO steps of a pruned model with AKLR on (runners/run_miles_pruned_smoke.sh), for a model too large
# to run whole on one node: rl_pruned_smoke <a file stem of recipes/pruned_models/>. A recipe that is a template
# (no `status: ready`) was never run and is refused.
rl_pruned_smoke() {
  local recipe=$RL_BENCH/recipes/pruned_models/${1:?}.yaml name
  [[ $1 =~ ^[a-z0-9_]+$ && -f $recipe ]] || rl_die "no pruned model recipe $1 under recipes/pruned_models" 2
  name=$(python3 -c 'import sys, yaml; r = yaml.safe_load(open(sys.argv[1])); print(r["name"] if r.get("status") == "ready" else "")' "$recipe")
  [[ -n $name ]] || rl_die "the pruned recipe $1 is a template: it has no status: ready" 2
  rl_stage_pruned "$name"
  BENCH_ROOT=$RL_BENCH LOCAL_ROOT=$RL_LOCAL/smoke_$1 RUN_LOG_DIR=$RL_OUT/pruned_smoke/$1 \
    PRUNED_MODEL=$RL_LOCAL/pruned/$name PRUNED_RECIPE=$recipe SMOKE_GPUS=0,1 \
    DATA=$RL_LOCAL/datasets/dapo-math-17k/dapo-math-17k.jsonl OUT_JSON=$RL_OUT/pruned_smoke/$1/pruned_smoke.json \
    AKLR_ENABLE=1 AKLR_SRC=$RL_AKLR AKLR_COMMIT=$RL_AKLR_SHA AITER_MODE=stack AKLR_AITER_PLUGIN=1 \
    EXTRA_PYTHONPATH=$RL_SITE AITER_JIT_DIR=$RL_AITER_JIT SGLANG_PLUGINS_BASE=sgl_amd_mono \
    rl_run bash "$RL_BENCH/runners/run_miles_pruned_smoke.sh"
}

rl_stage_datasets() { # <sha256 of the training set> [<eval manifest> ...]
  local digest=${1:?} data=$RL_SHARED/datasets manifest
  shift
  [[ -f $data/dapo-math-17k/dapo-math-17k.jsonl ]] || rl_die "no training set under $data/dapo-math-17k"
  cp -r "$data/dapo-math-17k" "$RL_LOCAL/datasets/"
  echo "$digest  $RL_LOCAL/datasets/dapo-math-17k/dapo-math-17k.jsonl" | sha256sum --check --quiet ||
    rl_die "the training set is not the one the recipe names (sha256 $digest)" 1
  (($# == 0)) && return 0
  mkdir -p "$RL_LOCAL/datasets/eval"
  cp "$data"/eval/*.jsonl "$RL_LOCAL/datasets/eval/" || rl_die "no eval sets under $data/eval"
  for manifest in "$@"; do
    python3 "$RL_BENCH/eval_sets.py" check --manifest "$RL_BENCH/$manifest" --dir "$RL_LOCAL/datasets/eval" ||
      rl_die "the eval sets under $data/eval are not $manifest's" 1
  done
}

# The run itself, ended ten minutes before the pod's own limit (TIMEOUT_MINUTES, gpu_job.sh): the pod's limit kills
# every process at once, this script with them, and nothing would go back. Ended here, the script goes on, and what
# the run wrote until then is returned. Exit 124 or 137: the run was ended.
# It takes a command, not one of this file's functions: timeout starts a program.
rl_run() {
  local limit=$((${TIMEOUT_MINUTES:?} * 60 - ${RL_RUN_MARGIN_S:-600}))
  ((limit > 0)) || limit=1 # timeout takes 0 for no limit at all
  [[ -z ${RL_TESTING:-} ]] || touch "$RL_TESTING"
  # in the background and waited for: a signal to this script (the logger's, the pod's) is then handled at once
  timeout -k 60s "${limit}s" "$@" &
  RL_RUN_PID=$!
  local code=0
  wait "$RL_RUN_PID" || code=$?
  RL_RUN_PID=
  return "$code"
}

# A validation run of the commit under test, for a commit whose kernels carry no measurement yet: rl_measured_dir
# <its directory on the shared storage> (report.json and schemas/, as `aklr validate --out` writes). Its schemas are
# what the AKLR-on arms then serve from (AKLR's own AKLR_MEASURED_DIR), copied to the node's disk: RL_MEASURED_DIR.
# A run of another commit, or one without schemas, is refused. A run on such schemas is never published.
rl_measured_dir() {
  local run=${1:?rl_measured_dir <validation run>} measured
  [[ $run == /* && $run != *..* ]] || rl_die "the validation run is an absolute path on the shared storage, not $run" 2
  [[ -f $run/report.json && -d $run/schemas ]] ||
    rl_die "no validation run at $run: report.json and schemas/, as aklr validate --out writes them" 2
  measured=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1])).get("head_sha") or "")' "$run/report.json") ||
    rl_die "$run/report.json does not read" 2
  [[ $measured == "$RL_AKLR_SHA" ]] ||
    rl_die "the validation run at $run measured ${measured:-no commit}, not the commit under test $RL_AKLR_SHA" 2
  find "$run/schemas" -name '*.json' | grep -q . || rl_die "the validation run at $run wrote no schema" 2
  mkdir -p "$RL_LOCAL/measured"
  cp -r "$run/schemas" "$RL_LOCAL/measured/schemas"
  RL_MEASURED_DIR=$RL_LOCAL/measured/schemas
  echo "AKLR-on arms serve from $run/schemas ($(find "$RL_MEASURED_DIR" -name '*.json' | wc -l) schemas of $measured)"
}

# The logs a stage left under a node-local scratch directory, into the results: rl_keep_logs <scratch> <name>
rl_keep_logs() {
  local scratch=${1:?} name=${2:?}
  [[ -d $scratch ]] || return 0
  mkdir -p "$RL_OUT/$name"
  (cd "$scratch" && find . -type f -name '*.log' -print0 | tar --null -T - -cf -) | tar -xf - -C "$RL_OUT/$name"
}

# The results go back to the runner with the pod's log, which the node rotates past about 10 MiB: the JSON files
# whole, the logs as tails that keep the whole under 4 MiB compressed (as e2e perf's sweep returns its own).
rl_return() {
  [[ -d ${RL_OUT:-} ]] || return 0
  local out=$REPORTS/rl cap size
  mkdir -p "$out"
  (cd "$RL_OUT" && find . -type f \( -name '*.json' -o -name '*.jsonl' -o -name '*.md' -o -name '*.txt' \
    -o -name '*.csv' -o -name '*.log' -o -name '*.out' \) -size -64M -print0 | tar --null -T - -cf -) |
    tar -xf - -C "$out"
  for cap in 1048576 262144 65536 8192; do
    find "$out" \( -name '*.log' -o -name '*.out' \) ! -name 'gpu_util_*.log' -size +"$cap"c -print0 |
      while IFS= read -r -d '' log; do
        tail -c "$cap" "$log" > "$log.tail" && mv "$log.tail" "$log"
      done
    size=$(tar -czf - -C "$out" . | wc -c)
    ((size > 4194304)) || break
    echo "::warning::The results are $size bytes compressed; the logs keep shorter tails"
  done
}
