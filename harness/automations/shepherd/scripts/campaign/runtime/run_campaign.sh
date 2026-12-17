#!/usr/bin/env bash
set -uo pipefail
source "$INPUT_DIR/retry.sh"
started_at_s=$(date +%s)
# The driver forge_task writes holds absolute paths, and KernelForge resumes only the same driver.
task_parent=${TASK_PARENT:-/tmp/aklr-shepherd}
loop_grace_s=900
export CACHE_ROOT=${CACHE_ROOT:-$CAMPAIGN_WORK_DIR/tmp} RUN_DIR=$CAMPAIGN_WORK_DIR/run
spec_path=$INPUT_DIR/spec.json
mkdir -p "$RUN_DIR" "$CACHE_ROOT/tmp"
log() { echo "[$(date -u +%H:%M:%S)] $*"; }

record_stage() {
  echo "{\"stage\": \"$1\", \"exit_code\": $2, \"start\": $3, \"end\": $(date +%s)}" >> "$RUN_DIR/stages.jsonl"
}
run_stage() {
  local name=$1 stage_started_at_s exit_code; shift
  stage_started_at_s=$(date +%s)
  "$@"; exit_code=$?
  record_stage "$name" "$exit_code" "$stage_started_at_s"
  return $exit_code
}
end_campaign() {
  record_stage end "$1" "$(date +%s)"
  exit "$1"
}
# timeout leads its own process group: after it ends, kill what its command left behind.
run_in_group() {
  local pid exit_code
  timeout "$@" &
  pid=$!
  wait "$pid"; exit_code=$?
  kill -KILL -- "-$pid" 2> /dev/null
  return "$exit_code"
}

log "bootstrap (${TIMEOUT_MINUTES%.*} min slot)"
bootstrap_runtime() { timeout 45m bash "$INPUT_DIR/bootstrap.sh" > "$RUN_DIR/bootstrap.log" 2>&1; }
bootstrap_failed() {
  log "bootstrap failed"; tail -n 60 "$RUN_DIR/bootstrap.log"
  [[ -n ${1:-} ]] && end_campaign "$1"
  exit 1
}
if [[ ${1:-} == bootstrap ]]; then
  { bootstrap_runtime && chmod -R a-w "$RUNTIME_DIR"; } || bootstrap_failed
  grep -E '^(flydsl|install) ' "$RUN_DIR/bootstrap.log"
  exit 0
elif [[ -n ${RUNTIME_DIR:-} ]]; then
  run_stage runtime test -f "$RUNTIME_DIR/venv/bin/activate" || {
    exit_code=$?
    log "the pod's shared runtime is not installed"; end_campaign "$exit_code"
  }
else
  export RUNTIME_DIR=$CAMPAIGN_WORK_DIR
  run_stage bootstrap bootstrap_runtime || { exit_code=$?; bootstrap_failed "$exit_code"; }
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

export REPORT=$RUN_DIR/report.md
export START=${START_SHA:-$MAIN_SHA} MERGE_BASE_SHA
if [[ -n ${RESUME:-} ]]; then
  task_root=$(run_stage prepare python "$INPUT_DIR/campaign_io.py" restore "$INPUT_DIR/checkpoint.tar.gz" \
    "$task_parent" "$START" "$BACKEND" "$FORGE_TASK" 2> "$RUN_DIR/prepare.log") || {
    exit_code=$?
    log "the checkpoint cannot be restored"; tail -c 2000 "$RUN_DIR/prepare.log"
    end_campaign "$exit_code"
  }
else
  task_root=$task_parent/$ID
fi
export RUN=$task_root/task REPO_DIR=$task_root/clone
ln -sfn "$RUN" "$RUN_DIR/task"
ln -sfn "$REPO_DIR" "$CAMPAIGN_WORK_DIR/clone"
export FLYDSL_RUNTIME_CACHE_DIR=$CACHE_ROOT/flydsl TRITON_CACHE_DIR=$CACHE_ROOT/triton AKLR_KERNEL_CACHE_DIR=$CACHE_ROOT/aklr-kernels
export PYTHONPATH=$REPO_DIR TMPDIR=$CACHE_ROOT/tmp
mkdir -p "$task_root" || end_campaign $?
run_stage clone git clone -q "${clone_options[@]}" "$RUNTIME_DIR/aklr" "$REPO_DIR" || end_campaign $?
cd "$REPO_DIR" || end_campaign 1
git config user.name "AKLR shepherd"; git config user.email "shepherd@users.noreply.github.com"
if [[ -n ${START_FROM:-} ]]; then
  start_from_started_at_s=$(date +%s)
  { retry git -C "$REPO_DIR" fetch -q "https://github.com/$REPOSITORY.git" "$START" &&
      git -C "$REPO_DIR" checkout -q --detach "$START"; } > "$RUN_DIR/carry.log" 2>&1
  exit_code=$?
  record_stage start-from "$exit_code" "$start_from_started_at_s"
  if ((exit_code)); then
    log "the campaign cannot start from $START of $REPOSITORY"; tail -c 1000 "$RUN_DIR/carry.log"
    end_campaign "$exit_code"
  fi
fi
MERGE_BASE_SHA=$(run_stage merge-base git merge-base "$MAIN_SHA" HEAD) || end_campaign $?
if [[ -z ${RESUME:-} ]]; then
  prepared_schema_path=$(run_stage target python3 "$INPUT_DIR/campaign_io.py" schema "$spec_path" "$REPO_DIR" "$CAMPAIGN_WORK_DIR/target") ||
    end_campaign $?
  prepare_args=()
  [[ -d $CAMPAIGN_WORK_DIR/target/starting_kernel ]] &&
    prepare_args+=(--starting-kernel "$CAMPAIGN_WORK_DIR/target/starting_kernel" --anchor start)
  [[ -f $CAMPAIGN_WORK_DIR/target/points.json ]] && prepare_args+=(--points "$CAMPAIGN_WORK_DIR/target/points.json")
  run_stage prepare timeout 30m python "$FORGE_TASK" prepare --aklr-root "$REPO_DIR" --schema-file "$prepared_schema_path" \
    --kernel-backend "$BACKEND" --run-dir "$RUN" "${prepare_args[@]}" > "$RUN_DIR/prepare.log" 2>&1 || {
    exit_code=$?
    log "prepare failed"; tail -c 2000 "$RUN_DIR/prepare.log"
    end_campaign "$exit_code"
  }
  cat "$RUN_DIR/prepare.log"
  if [[ -n ${GOAL//[[:space:]]/} ]]; then
    {
      printf '\n## The request'"'"'s goal\n\n%s\n' "$GOAL" >> "$RUN/workspace/program.md" &&
        git -C "$RUN/workspace" -c user.name=forge_task -c user.email=forge_task@local commit -qam "shepherd: the request's goal"
    } >> "$RUN_DIR/prepare.log" 2>&1 || { log "the request's goal could not be added to the brief"; end_campaign 1; }
  fi
  if [[ -d $CAMPAIGN_WORK_DIR/target/starting_kernel ]]; then
    log "the starting kernel's stress check, on the task's driver"
    run_stage baseline-stress timeout 30m python "$RUN/workspace/driver.py" --stress > "$RUN_DIR/baseline_stress.log" 2>&1 || {
      exit_code=$?
      log "the starting kernel fails driver.py --stress"; tail -c 2000 "$RUN_DIR/baseline_stress.log"
      end_campaign "$exit_code"
    }
  fi
fi

read_budget() {
  budget=$(python3 "$INPUT_DIR/campaign_io.py" budget "${TIMEOUT_MINUTES%.*}" "$(( $(date +%s) - started_at_s ))" \
    "$LOOP_HOURS" "$DEADLINE_UNIX" "$(date +%s)") || end_campaign $?
  [[ $budget == no-time ]] || read -r loop_max_hours loop_deadline_s agent_deadline_s <<< "$budget"
}
run_loop() {
  local options=(--max-hours "$loop_max_hours" --deadline-unix "$loop_deadline_s" --model "$MODEL"
    --agent-reasoning-effort "$EFFORT" --lanes 1 --no-experience-kb --no-kb-warmstart --no-pr-kb)
  ((MAX_ROUNDS)) && options+=(--max-rounds "$MAX_ROUNDS")
  [[ $ROOFLINE_TARGET != 0 ]] && options+=(--roofline-ceiling on --roofline-target "$ROOFLINE_TARGET")
  log "KernelForge runs $1 until $(date -u -d "@$loop_deadline_s" +%H:%M) UTC"
  run_in_group -k 2m "$(( loop_deadline_s - $(date +%s) + loop_grace_s ))s" "$1" "${options[@]}" >> "$RUN/forge_loop.log" 2>&1
  loop_exit_code=$?
  echo "{\"exit_code\": $loop_exit_code}" > "$RUN_DIR/loop.json"
  log "KernelForge exited $loop_exit_code"
}

read_budget
if [[ $budget == no-time ]]; then
  log "no time left for a loop"; echo '{"stage": "no-time"}' >> "$RUN_DIR/stages.jsonl"
  end_campaign 1
fi
loop_script=$RUN/forge_loop.sh
[[ -n ${RESUME:-} ]] && loop_script=$RUN/forge_loop_resume.sh
run_loop "$loop_script"
if ((loop_exit_code)) && [[ $(python3 "$INPUT_DIR/campaign_io.py" loop-status "$RUN") == @(running|interrupted) ]]; then
  log "the loop did not end; resuming its workspace once"
  read_budget
  [[ $budget == no-time ]] || run_loop "$RUN/forge_loop_resume.sh"
fi
python3 "$INPUT_DIR/campaign_io.py" checkpoint "$RUN" "$START" "$OUTPUT_DIR/checkpoint.tar.gz" "$loop_exit_code" \
  > "$RUN_DIR/checkpoint.json"
log "checkpoint: $(cat "$RUN_DIR/checkpoint.json")"

log "the agent finalizes what the loop kept"
BASH_DEFAULT_TIMEOUT_MS=600000 BASH_MAX_TIMEOUT_MS=1800000 run_stage agent \
  run_in_group -k 2m "$(( agent_deadline_s - $(date +%s) ))s" claude -p "Read $INPUT_DIR/campaign.md and do what it says. The campaign's spec is $spec_path." \
  --model "$MODEL" --dangerously-skip-permissions >> "$RUN_DIR/agent.log" 2>&1
agent_exit_code=$?
git -C "$REPO_DIR" diff --quiet "$START" HEAD -- . ':(exclude)harness/skills/kernel-optimization-book' &&
  end_campaign "$agent_exit_code"

log "checking what the agent left, in a clone without the model"
unset "${!ANTHROPIC_@}"
VERIFY_DIR=$CAMPAIGN_WORK_DIR/verify
run_stage verify-clone git clone -q "$REPO_DIR" "$VERIFY_DIR" || end_campaign $?
cd "$VERIFY_DIR" || end_campaign 1
export PYTHONPATH=$VERIFY_DIR
mapfile -t changed < <(git diff --name-only --diff-filter=d "$MERGE_BASE_SHA" HEAD -- 'aklr/**/impls/**/*.json')
exit_code=$agent_exit_code
keep_first_failure() { ((exit_code)) || exit_code=$1; }
run_stage export-check python -m aklr export check > "$RUN_DIR/export_check.log" 2>&1 || keep_first_failure $?
validate_started_at_s=$(date +%s) validate_exit_code=0 summary_exit_code=0
timeout 60m python -m aklr validate --base "$MERGE_BASE_SHA" --out "$RUN_DIR/validation" "${changed[@]}" \
  > "$RUN_DIR/validate.log" 2>&1 || validate_exit_code=$?
validation_args=("$RUN_DIR/validation" "$VERIFY_DIR" "$MERGE_BASE_SHA" "$FORGE_TASK")
if [[ -n ${REACH:-} && $validate_exit_code == 0 ]]; then
  log "a Reach goal: AKLR validates the result a second time"
  if timeout -k 15s 3m python -m aklr validate --base "$MERGE_BASE_SHA" --out "$RUN_DIR/validation-repeat" "${changed[@]}" \
    > "$RUN_DIR/validate_repeat.log" 2>&1; then
    validation_args+=("$RUN_DIR/validation-repeat")
  else
    log "the repeat did not complete; the provider comparison is unconfirmed"
  fi
fi
python3 "$INPUT_DIR/campaign_io.py" validation "$spec_path" "${validation_args[@]}" \
  > "$RUN_DIR/validation.json" || summary_exit_code=$?
((validate_exit_code)) || validate_exit_code=$summary_exit_code
record_stage validate "$validate_exit_code" "$validate_started_at_s"
((validate_exit_code)) && keep_first_failure "$validate_exit_code"
run_stage stress timeout 30m python "$RUN/workspace/driver.py" --stress > "$RUN_DIR/stress.log" 2>&1 || keep_first_failure $?
end_campaign "$exit_code"
