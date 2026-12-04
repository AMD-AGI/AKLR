#!/usr/bin/env bash
# A shepherd batch: one Primus-SaFE workload, one campaign per card.
# entrypoint.sh runs it: $INPUT holds this folder's files and specs.json (the campaigns' specs, see
# ../../workflows/optimize-and-deliver-kernels.md). $OUTPUT gets
# batch.json and, per campaign, <id>/result.json, <id>/change.bundle (when it delivers) and <id>/log_tail.txt.
# Env: MAIN_SHA, HYPERLOOM_SHA, CLAUDE_VERSION, EFFORT, SAFE_DEADLINE (epoch seconds SaFE ends
# the workload at, its wait for a node included), TIMEOUT_MINUTES (the step's own limit),
# and the ANTHROPIC_* variables. The script always exits 0: what happened is in $OUTPUT.
#
# A campaign is the script's from end to end: it prepares the task, runs KernelForge's loop and stops it once
# the goal holds, reviews the kept rounds (forge-finalize), gates them (stress), publishes the kernel, distills
# the knowledge, and checks the result in a clean clone. The one model session of its own, after all that, is
# the in-batch agent of campaign.md: it reviews the knowledge patch, commits and writes the report. Nothing a
# campaign delivers depends on that agent having done its part.
set -uo pipefail
# Whichever ends the step first, less the time the pod needs to return $OUTPUT.
DEADLINE=$(( $(date +%s) + ${TIMEOUT_MINUTES%.*} * 60 ))
(( SAFE_DEADLINE < DEADLINE )) && DEADLINE=$SAFE_DEADLINE
DEADLINE=$(( DEADLINE - 300 ))
# What a campaign keeps after its loop: finalize, the stress gate, publish, distill, the agent and the checks.
# RESOURCES.md's workload.overhead_minutes covers this, the install and prepare.
AFTER_LOOP=150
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

stage() {  # <name> <command>...: runs it while time is left, and records how it ended for campaign_io.py
  local name=$1 start code; shift
  start=$(date +%s)
  if (( $(left_min) < 5 )); then echo "no time left for $name"; code=124; else "$@"; code=$?; fi
  echo "{\"stage\": \"$name\", \"exit_code\": $code, \"start\": $start, \"end\": $(date +%s)}" >> "$R/stages.jsonl"
  return $code
}

loop_state() { python3 "$INPUT/campaign_io.py" loop "$spec" "$W"; }  # {"kept", "cases", "goal_met"}

run_loop() {  # <forge_loop.sh or forge_loop_resume.sh> <hours>: the loop, in a process group of its own
  local pid stopped=
  setsid bash "$1" --max-hours "$2" --model "$MODEL" --agent-reasoning-effort "$EFFORT" \
    --lanes 1 --no-experience-kb --no-kb-warmstart --no-pr-kb >> "$RUN/forge_loop.log" 2>&1 &
  pid=$!
  # Looked at every five minutes: once a speedup goal holds on every Point, the loop stops after its round;
  # more rounds buy nothing the requester asked for. A roofline goal takes the loop's whole time: the loop's
  # own --roofline-target needs a ceiling estimate the shepherd does not pay for, and Harvest states the gap.
  while kill -0 "$pid" 2> /dev/null; do
    sleep 300
    if [[ -z $stopped ]] && loop_state | grep -q '"goal_met": true'; then
      touch "$W/.stop"; stopped=1; log "$c: the goal holds on every Point; the loop stops after its round"
    fi
  done
  wait "$pid"
}

campaign() {  # <id>: prepare, loop, finalize, gate, publish, distill (script); review and commit (agent); verify (script)
  local c=$1 spec=$B/specs/$1.json
  export R=$B/runs/$c A=$B/clones/$c
  eval "$(python3 "$INPUT/campaign_io.py" env "$spec")"  # CARD BACKEND MODE LOOP_HOURS MODEL SCHEMA_PATH NAME GOAL_KIND GOAL_VALUE
  export HIP_VISIBLE_DEVICES=$CARD HOME=$B/homes/$c RUN=$R/task W=$R/task/workspace REPORT=$R/report.md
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
    --kernel-backend "$BACKEND" --run-dir "$RUN" "${start[@]}" || return
  # The loop's hours: what was asked, within what is left after the wait for a node, less what follows the loop.
  local loop_min=$(( $(left_min) - AFTER_LOOP )) asked; asked=$(python3 -c "print(int($LOOP_HOURS * 60))")
  (( loop_min > asked )) && loop_min=$asked
  if (( loop_min < 60 )); then  # forge-loop takes no --max-hours under 1.0
    echo "no time left for a loop ($loop_min min)"; echo '{"stage": "no-time"}' >> "$R/stages.jsonl"; return
  fi
  local hours; hours=$(python3 -c "print(round($loop_min / 60, 2))")
  stage loop run_loop "$RUN/forge_loop.sh" "$hours"
  local code=$?
  # A loop that ended without finishing (a crash, not a stop) is resumed once, for the time left.
  if (( code != 0 )) && [[ ! -e $W/.stop ]] && (( $(left_min) - AFTER_LOOP >= 60 )); then
    hours=$(python3 -c "print(round(($(left_min) - AFTER_LOOP) / 60, 2))")
    log "$c: the loop ended with $code; resumed once"
    stage loop-resume run_loop "$RUN/forge_loop_resume.sh" "$hours"
  fi
  pkill -KILL -f "$RUN" 2> /dev/null  # Whatever the loop left running would spend, and share the card.
  local state; state=$(loop_state); log "$c: loop $state"
  # Nothing kept: the stage stays `loop` and the result says no-gain.
  python3 -c 'import json, sys; sys.exit(0 if json.loads(sys.argv[1])["kept"] else 1)' "$state" || return
  # The kept rounds reviewed and squashed into one commit of the workspace (harness/scripts/forge_task/README.md § 5).
  local -a guides=()
  [[ $BACKEND == flydsl ]] && guides=(--review-guide "$B/review_guide/flydsl_code_cleanup.md" --review-guide "$B/review_guide/guides.md")
  stage finalize timeout -k 2m 90m python -m kernelforge.cli forge-finalize --workspace "$W" --model "$MODEL" \
    --agent-reasoning-effort "$EFFORT" --author "AKLR shepherd <shepherd@users.noreply.github.com>" \
    --lint "python -m ruff check --no-fix --config $A/pyproject.toml" \
    --lint "python -m ruff format --check --config $A/pyproject.toml" "${guides[@]}" > "$R/finalize.log" 2>&1 || return
  # The stress gate: the same answer on a stream limited to a few CUs, which validate cannot tell.
  stage stress-gate timeout 30m python "$W/driver.py" --stress > "$R/stress_gate.log" 2>&1
  grep -q 'stress: PASS' "$R/stress_gate.log" || { log "$c: the stress gate failed; nothing is published"; return; }
  stage publish python harness/scripts/forge_task publish "$RUN" > "$RUN/publish.txt" 2>&1 || return
  if [[ $BACKEND == flydsl ]]; then  # What the book should learn, as a patch the agent reviews. Not for Triton.
    stage distill timeout -k 2m 40m python -m kernelforge.cli forge-distill --workspace "$W" --model "$MODEL" \
      --agent-reasoning-effort "$EFFORT" --skill-dir "$A/harness/skills/kernel-optimization-book" \
      --out "$RUN/knowledge_patch" --reference "$A" --guide CONTRIBUTING.md \
      --lint "python maintenance/book_lint.py --errors-only --repo-root {repo}" > "$R/distill.log" 2>&1 ||
      log "$c: distill failed; the kernel goes without knowledge"
  fi
  # The agent: reviews the knowledge patch, commits the kernel with what holds of it, writes the report.
  local prompt="Read $INPUT/campaign.md and do what it says. The campaign's spec is $spec."
  BASH_DEFAULT_TIMEOUT_MS=600000 stage agent timeout -k 2m 45m claude -p "$prompt" --model "$MODEL" \
    --max-turns 80 --dangerously-skip-permissions > "$R/agent.log" 2>&1
  pkill -KILL -f "$RUN" 2> /dev/null
  # No commit from the agent: the published kernel is committed here, so what the loop earned is not lost.
  if git -C "$A" diff --quiet "$MAIN_SHA" HEAD; then
    git -C "$A" add aklr/plugins/aiter && git -C "$A" commit -qm "feat($BACKEND): $NAME kernel from shepherd campaign $c" || return
  fi
  # The checks, in a clone of their own and with no model access: export check, validate, stress.
  (
    unset "${!ANTHROPIC_@}"
    local V=$B/verify/$c
    git clone -q "$A" "$V" && cd "$V" && export PYTHONPATH=$V || exit 1
    mapfile -t changed < <(git diff --name-only "$MAIN_SHA" HEAD -- 'aklr/**/impls/**/*.json')
    stage export-check python -m aklr export check > "$R/export_check.log" 2>&1
    stage validate timeout 60m python -m aklr validate --base "$MAIN_SHA" "${changed[@]}" > "$R/validate.log" 2>&1
    stage stress timeout 30m python "$W/driver.py" --stress > "$R/stress.log" 2>&1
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
