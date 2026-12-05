#!/usr/bin/env bash
# A shepherd batch: one container on its request's node, one campaign per card.
# entrypoint.sh runs it: $INPUT holds this folder's files and specs.json (the campaigns' specs, see
# ../../workflows/optimize-and-deliver-kernels.md). $OUTPUT gets
# batch.json and, per campaign, <id>/result.json, <id>/change.bundle (when it delivers) and <id>/log_tail.txt.
# Env: MAIN_SHA, HYPERLOOM_SHA, CLAUDE_VERSION, EFFORT, TIMEOUT_MINUTES (the step's own limit),
# and the ANTHROPIC_* variables. The script always exits 0: what happened is in $OUTPUT.
# $B is the request's folder, on the cluster's shared home: the request's batches run over it one after another,
# and it outlives each one's container and node. So the install is made once (bootstrap.sh), and a batch whose
# node was lost is run again by the request's next node: each campaign goes on from the step it was left in
# (`campaign_io.py begin`), its loop from the last round on disk. $L is the container's own disk: temporary
# files and compile caches, which hipBLAS and the compilers do not take on a network disk.
set -uo pipefail
# When the step ends, less the time the container needs to return $OUTPUT.
DEADLINE=$(( $(date +%s) + ${TIMEOUT_MINUTES%.*} * 60 - 300 ))
export B=/root/shepherd L=/tmp/shepherd
# What is this batch's alone of the request's folder.
S=$B/batches/$SHEPHERD_BATCH
mkdir -p "$B/runs" "$S/specs" "$L" "$OUTPUT"
log() { echo "[$(date -u +%H:%M:%S)] $*"; }
left_min() { echo $(( (DEADLINE - $(date +%s)) / 60 )); }

python3 "$INPUT/campaign_io.py" specs "$INPUT/specs.json" "$S/specs" > "$S/campaigns.txt" || exit 0
export CARDS MODEL
CARDS=$(wc -l < "$S/campaigns.txt")
MODEL=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))[0]["model"])' "$INPUT/specs.json")

log "bootstrap ($(left_min) min left)"
if ! timeout 45m bash "$INPUT/bootstrap.sh" > "$S/bootstrap.log" 2>&1; then
  tail -c 20000 "$S/bootstrap.log" > "$OUTPUT/bootstrap.log_tail.txt"
  echo '{"stage": "bootstrap"}' > "$OUTPUT/batch.json"
  log "bootstrap failed"; tail -n 25 "$S/bootstrap.log"
  exit 0
fi
grep -E '^(flydsl|install) ' "$S/bootstrap.log"
echo '{"stage": "campaigns"}' > "$OUTPUT/batch.json"
export PATH=$B/home/.local/bin:$PATH AITER_USE_SYSTEM_TRITON=1 AITER_JIT_DIR=$B/aiter-jit GPU_ARCHS=gfx950
# Claude Code refuses to run unattended as root unless told it is in a sandbox; the container is one.
export IS_SANDBOX=1
# shellcheck disable=SC1091
source "$B/venv/bin/activate"

stage() {  # <name> <command>...: runs it, and records how it ended for campaign_io.py
  local name=$1 start code; shift
  start=$(date +%s)
  "$@"; code=$?
  echo "{\"stage\": \"$name\", \"exit_code\": $code, \"start\": $start, \"end\": $(date +%s)}" >> "$R/stages.jsonl"
  return $code
}

deliver() {  # <id>: the campaign's commits, for whoever harvests the batch
  git -C "$A" diff --quiet "$MAIN_SHA" HEAD || git -C "$A" bundle create -q "$OUTPUT/$1/change.bundle" "$MAIN_SHA..HEAD"
}

campaign() {  # <id>: prepare (script), optimize and finalize (agent), verify (script)
  local c=$1 spec=$S/specs/$1.json
  export R=$B/runs/$c A=$B/clones/$c
  eval "$(python3 "$INPUT/campaign_io.py" env "$spec")"  # CARD BACKEND MODE LOOP_HOURS MODEL SCHEMA_PATH NAME
  # shellcheck disable=SC2153  # CARD and MODE are the eval's above.
  export HIP_VISIBLE_DEVICES=$CARD HOME=$B/homes/$c RUN=$R/task REPORT=$R/report.md
  mkdir -p "$HOME" "$R" "$B/clones"
  cp -r "$B/home/.local" "$B/home/.claude" "$B/home/.claude.json" "$HOME/" 2> /dev/null || true
  export FLYDSL_RUNTIME_CACHE_DIR=$L/$c/flydsl TRITON_CACHE_DIR=$L/$c/triton AKLR_KERNEL_CACHE_DIR=$L/$c/aklr-kernels
  export PYTHONPATH=$A TMPDIR=$L/$c/tmp; mkdir -p "$TMPDIR"
  local FROM RESUMED USED_MINUTES
  eval "$(python3 "$INPUT/campaign_io.py" begin "$R" "$A")"  # Where the campaign goes on: all of it, unless its node was lost.
  if [[ $FROM == "done" ]]; then deliver "$c"; return; fi
  if [[ $FROM == prepare ]]; then
    rm -rf "$A" "$R/task" "$R/stages.jsonl" "$B/targets/$c"
    git clone -q "$B/aklr" "$A" && cd "$A" || return
    git config user.name "AKLR shepherd"; git config user.email "shepherd@users.noreply.github.com"
    # The schema file the campaign optimizes: the target's Points only, outside the clone, and for a
    # schema that has a kernel, emptied of it with that kernel beside it as the starting one.
    local prepared; prepared=$(python3 "$INPUT/campaign_io.py" schema "$spec" "$A" "$B/targets/$c") || return
    local -a start=()
    # shellcheck disable=SC2153
    [[ $MODE == reoptimize ]] && start=(--starting-kernel "$B/targets/$c/starting_kernel" --anchor start)
    stage prepare timeout 30m python harness/scripts/forge_task prepare --aklr-root "$A" --schema-file "$prepared" \
      --kernel-backend "$BACKEND" --run-dir "$R/task" "${start[@]}" || return
  fi
  cd "$A" || return
  if [[ $FROM != checks ]]; then
    # Leave an hour for finalize, distill and the checks; a wait for a node may have eaten the loop's time.
    local loop_min asked
    loop_min=$(( $(left_min) - 75 )); asked=$(python3 -c "print(max(0, int($LOOP_HOURS * 60) - $USED_MINUTES))")
    (( loop_min > asked )) && loop_min=$asked
    # A loop begun before its node was lost is finished whatever time is left: what it kept is still to deliver.
    if (( loop_min < 20 && RESUMED == 0 )); then echo "no time left for a loop"; echo '{"stage": "no-time"}' >> "$R/stages.jsonl"; return; fi
    (( loop_min < 0 )) && loop_min=0
    export LOOP_MAX_HOURS RESUMED; LOOP_MAX_HOURS=$(python3 -c "print(round($loop_min / 60, 2))")
    local prompt="Read $INPUT/campaign.md and do what it says. The campaign's spec is $spec."
    (( RESUMED )) && prompt+=" This campaign was started before and its node was lost: go on as the section 'Started again' says."
    # Claude Code's shell tool may wait up to 30 minutes on one command: the agent sleeps between looks.
    BASH_DEFAULT_TIMEOUT_MS=600000 BASH_MAX_TIMEOUT_MS=1800000 stage agent \
      timeout -k 2m "$(( loop_min + 70 ))m" claude -p "$prompt" --model "$MODEL" --dangerously-skip-permissions \
      >> "$R/agent.log" 2>&1
    # Whatever the agent left running would spend, and share the card with the checks.
    pkill -KILL -f "$R/task" 2> /dev/null
  fi
  if git -C "$A" diff --quiet "$MAIN_SHA" HEAD; then touch "$R/done"; return; fi  # Nothing delivered: the result says why.
  # The checks, in a clone of their own and with no model access: export check, validate, stress.
  (
    unset "${!ANTHROPIC_@}"
    local V=$B/verify/$c
    rm -rf "$V"
    git clone -q "$A" "$V" && cd "$V" && export PYTHONPATH=$V || exit 1
    mapfile -t changed < <(git diff --name-only "$MAIN_SHA" HEAD -- 'aklr/**/impls/**/*.json')
    stage export-check python -m aklr export check > "$R/export_check.log" 2>&1
    stage validate timeout 60m python -m aklr validate --base "$MAIN_SHA" "${changed[@]}" > "$R/validate.log" 2>&1
    stage stress timeout 30m python "$R/task/workspace/driver.py" --stress > "$R/stress.log" 2>&1
  )
  deliver "$c"
  touch "$R/done"
}

while read -r c; do
  (
    mkdir -p "$OUTPUT/$c" "$B/runs/$c"
    ( campaign "$c" ) >> "$B/runs/$c.log" 2>&1
    python3 "$INPUT/campaign_io.py" result "$S/specs/$c.json" "$B/runs/$c" "$B/clones/$c" "$MAIN_SHA" \
      > "$OUTPUT/$c/result.json" 2>> "$B/runs/$c.log"
    tail -c 20000 "$B/runs/$c.log" > "$OUTPUT/$c/log_tail.txt"
    log "$c: $(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["stage"])' "$OUTPUT/$c/result.json" 2>&1)"
  ) &
done < "$S/campaigns.txt"
wait
exit 0
