#!/usr/bin/env bash
set -uo pipefail
source "$INPUT_DIR/retry.sh"
DEADLINE_EPOCH_SECONDS=$(( $(date +%s) + ${TIMEOUT_MINUTES%.*} * 60 - 300 ))
export CACHE_ROOT=${CACHE_ROOT:-$CAMPAIGN_WORK_DIR/tmp} RUN_DIR=$CAMPAIGN_WORK_DIR/run REPO_DIR=$CAMPAIGN_WORK_DIR/clone
spec_path=$INPUT_DIR/spec.json
mkdir -p "$RUN_DIR" "$CACHE_ROOT/tmp"
log() { echo "[$(date -u +%H:%M:%S)] $*"; }
remaining_minutes() { echo $(( (DEADLINE_EPOCH_SECONDS - $(date +%s)) / 60 )); }
slot_minutes=${TIMEOUT_MINUTES%.*}
after_loop_minutes=$(( slot_minutes / 3 < 75 ? slot_minutes / 3 : 75 ))

log "bootstrap ($(remaining_minutes) min left)"
bootstrap_runtime() { timeout 45m bash "$INPUT_DIR/bootstrap.sh" > "$RUN_DIR/bootstrap.log" 2>&1; }
bootstrap_failed() {
  log "bootstrap failed"; tail -n 60 "$RUN_DIR/bootstrap.log"
  exit 1
}
if [[ ${1:-} == bootstrap ]]; then
  { bootstrap_runtime && chmod -R a-w "$RUNTIME_DIR"; } || bootstrap_failed
  grep -E '^(flydsl|install) ' "$RUN_DIR/bootstrap.log"
  exit 0
elif [[ -n ${RUNTIME_DIR:-} ]]; then
  [[ -f $RUNTIME_DIR/venv/bin/activate ]] || { log "the pod's shared runtime is not installed"; exit 1; }
else
  export RUNTIME_DIR=$CAMPAIGN_WORK_DIR
  bootstrap_runtime || bootstrap_failed
fi
[[ -f $RUN_DIR/bootstrap.log ]] && grep -E '^(flydsl|install) ' "$RUN_DIR/bootstrap.log"
export HOME=$CAMPAIGN_WORK_DIR/home PATH=$RUNTIME_DIR/home/.local/bin:$PATH
export AITER_USE_SYSTEM_TRITON=1 AITER_JIT_DIR=$CAMPAIGN_WORK_DIR/aiter-jit GPU_ARCHS=gfx950 IS_SANDBOX=1
clone_options=()
if [[ $RUNTIME_DIR != "$CAMPAIGN_WORK_DIR" ]]; then
  clone_options=(--shared)
  mkdir -p "$HOME"
  [[ -d $RUNTIME_DIR/aiter-jit ]] && cp -r "$RUNTIME_DIR/aiter-jit" "$AITER_JIT_DIR" && chmod -R u+w "$AITER_JIT_DIR"
  export DISABLE_AUTOUPDATER=1
fi
export VIRTUAL_ENV=$RUNTIME_DIR/venv PATH=$RUNTIME_DIR/venv/bin:$PATH
unset PYTHONHOME
export FORGE_TASK=$RUNTIME_DIR/aklr/harness/scripts/forge_task

run_stage() {
  local name=$1 stage_started_at_s exit_code; shift
  stage_started_at_s=$(date +%s)
  "$@"; exit_code=$?
  echo "{\"stage\": \"$name\", \"exit_code\": $exit_code, \"start\": $stage_started_at_s, \"end\": $(date +%s)}" >> "$RUN_DIR/stages.jsonl"
  return $exit_code
}

export RUN=$RUN_DIR/task REPORT=$RUN_DIR/report.md ENDED=$RUN_DIR/ended
export START=${START_SHA:-$MAIN_SHA} MERGE_BASE_SHA
export FLYDSL_RUNTIME_CACHE_DIR=$CACHE_ROOT/flydsl TRITON_CACHE_DIR=$CACHE_ROOT/triton AKLR_KERNEL_CACHE_DIR=$CACHE_ROOT/aklr-kernels
export PYTHONPATH=$REPO_DIR TMPDIR=$CACHE_ROOT/tmp
git clone -q "${clone_options[@]}" "$RUNTIME_DIR/aklr" "$REPO_DIR" && cd "$REPO_DIR" || exit 1
git config user.name "AKLR shepherd"; git config user.email "shepherd@users.noreply.github.com"
if [[ -n ${START_FROM:-} ]]; then
  if ! { retry git -C "$REPO_DIR" fetch -q "https://github.com/$REPOSITORY.git" "$START" &&
    git -C "$REPO_DIR" checkout -q --detach "$START"; } > "$RUN_DIR/carry.log" 2>&1; then
    log "the campaign cannot start from $START of $REPOSITORY"; tail -c 1000 "$RUN_DIR/carry.log"
    exit 0
  fi
fi
MERGE_BASE_SHA=$(git merge-base "$MAIN_SHA" HEAD) || exit 0
prepared_schema_path=$(python3 "$INPUT_DIR/campaign_io.py" schema "$spec_path" "$REPO_DIR" "$CAMPAIGN_WORK_DIR/target") || exit 0
starting_kernel_args=()
[[ -d $CAMPAIGN_WORK_DIR/target/starting_kernel ]] && starting_kernel_args=(--starting-kernel "$CAMPAIGN_WORK_DIR/target/starting_kernel")
[[ $MODE == reoptimize ]] && starting_kernel_args+=(--anchor start)
run_stage prepare timeout 30m python "$FORGE_TASK" prepare --aklr-root "$REPO_DIR" --schema-file "$prepared_schema_path" \
  --kernel-backend "$BACKEND" --run-dir "$RUN_DIR/task" "${starting_kernel_args[@]}" || exit 0

loop_minutes=$(( $(remaining_minutes) - after_loop_minutes )); requested_loop_minutes=$(python3 -c "print(int($LOOP_HOURS * 60))")
(( loop_minutes > requested_loop_minutes )) && loop_minutes=$requested_loop_minutes
if (( loop_minutes < 20 )); then
  log "no time left for a loop"; echo '{"stage": "no-time"}' >> "$RUN_DIR/stages.jsonl"
  exit 0
fi
export LOOP_MAX_HOURS; LOOP_MAX_HOURS=$(python3 -c "print(round($loop_minutes / 60, 2))")
log "the agent runs the loop for up to $LOOP_MAX_HOURS hours"
BASH_DEFAULT_TIMEOUT_MS=600000 BASH_MAX_TIMEOUT_MS=1800000 run_stage agent \
  timeout -k 2m "$(( loop_minutes + after_loop_minutes - 5 ))m" claude -p "Read $INPUT_DIR/campaign.md and do what it says. The campaign's spec is $spec_path." \
  --model "$MODEL" --dangerously-skip-permissions >> "$RUN_DIR/agent.log" 2>&1
pkill -KILL -f "$RUN_DIR/task" 2> /dev/null
git -C "$REPO_DIR" diff --quiet "$START" HEAD -- . ':(exclude)harness/skills/kernel-optimization-book' && exit 0

log "checking what the agent left, in a clone without the model"
unset "${!ANTHROPIC_@}"
VERIFY_DIR=$CAMPAIGN_WORK_DIR/verify
git clone -q "$REPO_DIR" "$VERIFY_DIR" && cd "$VERIFY_DIR" && export PYTHONPATH=$VERIFY_DIR || exit 0
mapfile -t changed < <(git diff --name-only --diff-filter=d "$MERGE_BASE_SHA" HEAD -- 'aklr/**/impls/**/*.json')
run_stage export-check python -m aklr export check > "$RUN_DIR/export_check.log" 2>&1
run_stage validate timeout 60m python -m aklr validate --base "$MERGE_BASE_SHA" "${changed[@]}" > "$RUN_DIR/validate.log" 2>&1
run_stage stress timeout 30m python "$RUN_DIR/task/workspace/driver.py" --stress > "$RUN_DIR/stress.log" 2>&1
exit 0
