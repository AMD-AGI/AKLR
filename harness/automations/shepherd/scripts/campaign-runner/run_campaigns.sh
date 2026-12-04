#!/usr/bin/env bash
# A shepherd batch: one Primus-SaFE workload, one campaign per card.
# entrypoint.sh runs it: $INPUT holds this folder's files and specs.json (the campaigns' specs, see
# ../../workflows/optimize-and-deliver-kernels.md). $OUTPUT gets
# batch.json and, per campaign, <id>/result.json, <id>/change.bundle (when it delivers) and <id>/log_tail.txt.
# Env: MAIN_SHA, HYPERLOOM_SHA, CLAUDE_VERSION, EFFORT, SAFE_DEADLINE (epoch seconds SaFE ends
# the workload at, its wait for a node included), TIMEOUT_MINUTES (the step's own limit),
# and the ANTHROPIC_* variables. The script always exits 0: what happened is in $OUTPUT.
set -uo pipefail
# Whichever ends the step first, less the time the pod needs to return $OUTPUT.
DEADLINE=$(( $(date +%s) + ${TIMEOUT_MINUTES%.*} * 60 ))
(( SAFE_DEADLINE < DEADLINE )) && DEADLINE=$SAFE_DEADLINE
DEADLINE=$(( DEADLINE - 300 ))
export B=/root/shepherd
mkdir -p "$B/runs" "$B/specs" "$OUTPUT"
log() { echo "[$(date -u +%H:%M:%S)] $*"; }
left_min() { echo $(( (DEADLINE - $(date +%s)) / 60 )); }

python3 "$INPUT/campaign_io.py" specs "$INPUT/specs.json" "$B/specs" > "$B/campaigns.txt" || exit 0
export CARDS MODEL
CARDS=$(wc -l < "$B/campaigns.txt")
MODEL=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))[0]["model"])' "$INPUT/specs.json")

log "bootstrap ($(left_min) min left)"
if ! timeout 45m bash "$INPUT/bootstrap.sh" > "$B/bootstrap.log" 2>&1; then
  tail -c 20000 "$B/bootstrap.log" > "$OUTPUT/bootstrap.log_tail.txt"
  echo '{"stage": "bootstrap"}' > "$OUTPUT/batch.json"
  log "bootstrap failed"; tail -n 25 "$B/bootstrap.log"
  exit 0
fi
grep '^flydsl ' "$B/bootstrap.log"
echo '{"stage": "campaigns"}' > "$OUTPUT/batch.json"
export PATH=$B/home/.local/bin:$PATH AITER_USE_SYSTEM_TRITON=1 AITER_JIT_DIR=$B/aiter-jit GPU_ARCHS=gfx950
# Claude Code refuses to run unattended as root unless told it is in a sandbox; a pod is one.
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

campaign() {  # <id>: prepare (script), optimize and finalize (agent), verify (script)
  local c=$1 spec=$B/specs/$1.json
  export R=$B/runs/$c A=$B/clones/$c
  eval "$(python3 "$INPUT/campaign_io.py" env "$spec")"  # CARD BACKEND MODE LOOP_HOURS MODEL SCHEMA_PATH NAME
  export HIP_VISIBLE_DEVICES=$CARD HOME=$B/homes/$c RUN=$R/task REPORT=$R/report.md
  mkdir -p "$HOME" "$R" "$B/clones"
  cp -r "$B/home/.local" "$B/home/.claude" "$B/home/.claude.json" "$HOME/" 2> /dev/null || true
  export FLYDSL_RUNTIME_CACHE_DIR=$HOME/.flydsl/cache TRITON_CACHE_DIR=$HOME/.triton AKLR_KERNEL_CACHE_DIR=$HOME/.aklr-kernels
  export PYTHONPATH=$A TMPDIR=$HOME/tmp; mkdir -p "$TMPDIR"
  git clone -q "$B/aklr" "$A" && cd "$A" || return
  git config user.name "AKLR shepherd"; git config user.email "shepherd@users.noreply.github.com"
  # The schema file the campaign optimizes: the target's Points only, outside the clone, and for a
  # schema that has a kernel, emptied of it with that kernel beside it as the starting one.
  local prepared; prepared=$(python3 "$INPUT/campaign_io.py" schema "$spec" "$A" "$B/targets/$c") || return
  local -a start=()
  [[ $MODE == reoptimize ]] && start=(--starting-kernel "$B/targets/$c/starting_kernel" --anchor start)
  stage prepare timeout 30m python harness/scripts/forge_task prepare --aklr-root "$A" --schema-file "$prepared" \
    --kernel-backend "$BACKEND" --run-dir "$R/task" "${start[@]}" || return
  # Leave an hour for finalize, distill and the checks; a wait for a node may have eaten the loop's time.
  local loop_min=$(( $(left_min) - 75 )) asked=$(python3 -c "print(int($LOOP_HOURS * 60))")
  (( loop_min > asked )) && loop_min=$asked
  if (( loop_min < 20 )); then echo "no time left for a loop"; echo '{"stage": "no-time"}' >> "$R/stages.jsonl"; return; fi
  export LOOP_MAX_HOURS; LOOP_MAX_HOURS=$(python3 -c "print(round($loop_min / 60, 2))")
  local prompt="Read $INPUT/campaign.md and do what it says. The campaign's spec is $spec."
  # Claude Code's shell tool may wait up to 30 minutes on one command: the agent sleeps between looks.
  BASH_DEFAULT_TIMEOUT_MS=600000 BASH_MAX_TIMEOUT_MS=1800000 stage agent \
    timeout -k 2m "$(( loop_min + 70 ))m" claude -p "$prompt" --model "$MODEL" --dangerously-skip-permissions \
    > "$R/agent.log" 2>&1
  # Whatever the agent left running would spend, and share the card with the checks.
  pkill -KILL -f "$R/task" 2> /dev/null
  git -C "$A" diff --quiet "$MAIN_SHA" HEAD && return  # Nothing delivered: the result says why.
  # The checks, in a clone of their own and with no model access: export check, validate, stress.
  (
    unset "${!ANTHROPIC_@}"
    local V=$B/verify/$c
    git clone -q "$A" "$V" && cd "$V" && export PYTHONPATH=$V || exit 1
    mapfile -t changed < <(git diff --name-only "$MAIN_SHA" HEAD -- 'aklr/**/impls/**/*.json')
    stage export-check python -m aklr export check > "$R/export_check.log" 2>&1
    stage validate timeout 60m python -m aklr validate --base "$MAIN_SHA" "${changed[@]}" > "$R/validate.log" 2>&1
    stage stress timeout 30m python "$R/task/workspace/driver.py" --stress > "$R/stress.log" 2>&1
  )
  git -C "$A" bundle create -q "$OUTPUT/$c/change.bundle" "$MAIN_SHA..HEAD"
}

while read -r c; do
  (
    mkdir -p "$OUTPUT/$c" "$B/runs/$c"
    ( campaign "$c" ) > "$B/runs/$c.log" 2>&1
    python3 "$INPUT/campaign_io.py" result "$B/specs/$c.json" "$B/runs/$c" "$B/clones/$c" "$MAIN_SHA" \
      > "$OUTPUT/$c/result.json" 2>> "$B/runs/$c.log"
    tail -c 20000 "$B/runs/$c.log" > "$OUTPUT/$c/log_tail.txt"
    log "$c: $(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["stage"])' "$OUTPUT/$c/result.json" 2>&1)"
  ) &
done < "$B/campaigns.txt"
wait
exit 0
