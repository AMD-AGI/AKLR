#!/usr/bin/env bash
set -uo pipefail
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
  if ((!$1)) && [[ -n ${RUN:-} ]]; then
    python3 "$INPUT_DIR/campaign_io.py" finalized "$RUN" "$OUTPUT_DIR/checkpoint.tar.gz"
  fi
  exit "$1"
}
# Drivers start their own sessions. Reap them before another stage uses the same GPU.
supervise() {
  local code=0
  python3 -I -B "$INPUT_DIR/../pod/reap.py" "$RUN_DIR/reaped" "$@" || code=$?
  rm -- "$RUN_DIR/reaped" || end_campaign 125
  return "$code"
}

log "bootstrap (${TIMEOUT_MINUTES%.*} min slot)"
echo preparing > "$OUTPUT_DIR/phase"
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
if [[ -n ${RESUME:-} ]]; then
  task_root=$(run_stage prepare python "$INPUT_DIR/campaign_io.py" restore "$INPUT_DIR/checkpoint.tar.gz" \
    "$task_parent" "$MAIN_SHA" "$BACKEND" "$FORGE_TASK" 2> "$RUN_DIR/prepare.log") || {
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
run_stage baseline git checkout -q --detach "$MAIN_SHA" || end_campaign $?
if [[ -z ${RESUME:-} ]]; then
  prepared_schema_path=$(run_stage target python3 "$INPUT_DIR/campaign_io.py" schema "$spec_path" "$REPO_DIR" "$CAMPAIGN_WORK_DIR/target") ||
    end_campaign $?
  prepare_args=()
  [[ -d $CAMPAIGN_WORK_DIR/target/starting_kernel ]] &&
    prepare_args+=(--starting-kernel "$CAMPAIGN_WORK_DIR/target/starting_kernel" --anchor start)
  [[ -f $CAMPAIGN_WORK_DIR/target/points.json ]] && prepare_args+=(--points "$CAMPAIGN_WORK_DIR/target/points.json")
  run_stage prepare supervise timeout 30m python "$FORGE_TASK" prepare --aklr-root "$REPO_DIR" --schema-file "$prepared_schema_path" \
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
    run_stage baseline-stress supervise timeout 30m python "$RUN/workspace/driver.py" --stress > "$RUN_DIR/baseline_stress.log" 2>&1 || {
      exit_code=$?
      log "the starting kernel fails driver.py --stress"; tail -c 2000 "$RUN_DIR/baseline_stress.log"
      end_campaign "$exit_code"
    }
  fi
fi

read_budget() {
  budget=$(python3 "$INPUT_DIR/campaign_io.py" budget "$TIMEOUT_MINUTES" "$(( $(date +%s) - started_at_s ))" \
    "$1" "$DEADLINE_UNIX" "$(date +%s)") || end_campaign $?
  [[ $budget == no-time ]] || read -r loop_max_hours loop_deadline_s agent_deadline_s <<< "$budget"
}
run_loop() {
  local options=(--max-hours "$loop_max_hours" --model "$MODEL"
    --agent-reasoning-effort "$EFFORT" --lanes 1 --no-experience-kb --no-kb-warmstart --no-pr-kb)
  ((MAX_ROUNDS)) && options+=(--max-rounds "$MAX_ROUNDS")
  if [[ -n ${HYPERLOOM_SHA:-} ]]; then
    options+=(--deadline-unix "$loop_deadline_s")
    [[ $ROOFLINE_TARGET != 0 ]] && options+=(--roofline-ceiling on --roofline-target "$ROOFLINE_TARGET")
  elif [[ $("$1" --help 2> /dev/null) == *--after-round* ]]; then
    # A pod lost mid-loop resumes from the last round: KernelForge waits for this between rounds. The
    # KernelForge of an older main the request started from has no such option and keeps the old checkpoints.
    local after_round
    printf -v after_round '%q ' python3 "$INPUT_DIR/campaign_io.py" round-checkpoint "$RUN" "$MAIN_SHA" \
      "$OUTPUT_DIR/checkpoint.tar.gz"
    options+=(--after-round "$after_round")
  fi
  log "KernelForge runs $1 until $(date -u -d "@$loop_deadline_s" +%H:%M) UTC"
  # A killed worker may never write an exit code. Its rounds still count.
  echo '{}' > "$RUN_DIR/loop.json" || end_campaign 1
  echo running > "$OUTPUT_DIR/phase"
  supervise timeout -k 2m "$(( loop_deadline_s - $(date +%s) + loop_grace_s ))s" "$1" "${options[@]}" >> "$RUN/forge_loop.log" 2>&1
  loop_exit_code=$?
  echo "{\"exit_code\": $loop_exit_code}" > "$RUN_DIR/loop.json"
  log "KernelForge exited $loop_exit_code"
}

search=open
[[ -n ${RESUME:-} ]] && search=$(python3 "$INPUT_DIR/campaign_io.py" search-ended "$RUN")
# A search that ended needs only the time to finalize what it kept.
if [[ $search == ended ]]; then read_budget 0; else read_budget "$LOOP_HOURS"; fi
if [[ $budget == no-time ]]; then
  log "no time left (the search is $search)"; echo '{"stage": "no-time"}' >> "$RUN_DIR/stages.jsonl"
  end_campaign 1
fi
loop_script=$RUN/forge_loop.sh
[[ -n ${RESUME:-} ]] && loop_script=$RUN/forge_loop_resume.sh
if [[ $search == ended ]]; then
  log "the checkpoint's loop had ended; finalizing what it kept without searching again"
  loop_exit_code=0
  echo '{"exit_code": 0}' > "$RUN_DIR/loop.json" || end_campaign 1
else
  run_loop "$loop_script"
fi
if ((loop_exit_code)) && [[ $(python3 "$INPUT_DIR/campaign_io.py" loop-status "$RUN") == @(running|interrupted) ]]; then
  log "the loop did not end; resuming its workspace once"
  read_budget "$LOOP_HOURS"
  [[ $budget == no-time ]] || run_loop "$RUN/forge_loop_resume.sh"
fi
echo finalizing > "$OUTPUT_DIR/phase"
if [[ $search == ended ]]; then
  # A finalization resumed from a checkpoint runs once: lost or failed again, it leaves none to resume.
  echo '{"available": false, "reason": "a resumed finalization keeps no checkpoint", "bytes": null}' \
    > "$RUN_DIR/checkpoint.json"
else
  python3 "$INPUT_DIR/campaign_io.py" checkpoint "$RUN" "$MAIN_SHA" "$OUTPUT_DIR/checkpoint.tar.gz" "$loop_exit_code" \
    > "$RUN_DIR/checkpoint.json"
fi
log "checkpoint: $(cat "$RUN_DIR/checkpoint.json")"

if [[ $(python3 "$INPUT_DIR/campaign_io.py" candidate "$RUN" "$RUN_DIR/candidate" "${VALIDATED_CANDIDATE:-}") == unchanged ]]; then
  log "no new candidate to finalize"
  record_stage unchanged 0 "$(date +%s)"
  end_campaign "$loop_exit_code"
fi
log "the agent finalizes what the loop kept"
BASH_DEFAULT_TIMEOUT_MS=600000 BASH_MAX_TIMEOUT_MS=1800000 run_stage agent \
  supervise timeout -k 2m "$(( agent_deadline_s - $(date +%s) ))s" claude -p "Read $INPUT_DIR/campaign.md and do what it says. The campaign's spec is $spec_path." \
  --model "$MODEL" --dangerously-skip-permissions >> "$RUN_DIR/agent.log" 2>&1
agent_exit_code=$?
git -C "$REPO_DIR" diff --quiet "$MAIN_SHA" HEAD -- . ':(exclude)harness/skills/kernel-optimization-book' &&
  end_campaign "$agent_exit_code"

log "checking what the agent left, in a clone without the model"
unset "${!ANTHROPIC_@}"
VERIFY_DIR=$CAMPAIGN_WORK_DIR/verify
run_stage verify-clone git clone -q "$REPO_DIR" "$VERIFY_DIR" || end_campaign $?
cd "$VERIFY_DIR" || end_campaign 1
export PYTHONPATH=$VERIFY_DIR
mapfile -t changed < <(git diff --name-only --diff-filter=d "$MAIN_SHA" HEAD -- 'aklr/**/impls/**/*.json')
exit_code=$agent_exit_code
keep_first_failure() { ((exit_code)) || exit_code=$1; }
run_stage export-check python -m aklr export check > "$RUN_DIR/export_check.log" 2>&1 || keep_first_failure $?
validate_started_at_s=$(date +%s) validate_exit_code=0 summary_exit_code=0
echo validating > "$OUTPUT_DIR/phase"
supervise timeout 60m python -m aklr validate --base "$MAIN_SHA" --out "$RUN_DIR/validation" "${changed[@]}" \
  > "$RUN_DIR/validate.log" 2>&1 || validate_exit_code=$?
supervise python3 "$INPUT_DIR/campaign_io.py" validation "$spec_path" "$RUN_DIR/validation" "$VERIFY_DIR" "$MAIN_SHA" "$FORGE_TASK" \
  > "$RUN_DIR/validation.json" || summary_exit_code=$?
((validate_exit_code)) || validate_exit_code=$summary_exit_code
record_stage validate "$validate_exit_code" "$validate_started_at_s"
((validate_exit_code)) && keep_first_failure "$validate_exit_code"
run_stage stress supervise timeout 30m python "$RUN/workspace/driver.py" --stress > "$RUN_DIR/stress.log" 2>&1 || keep_first_failure $?
end_campaign "$exit_code"
