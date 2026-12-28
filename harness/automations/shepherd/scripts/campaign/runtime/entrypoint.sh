#!/usr/bin/env bash
set -uo pipefail
export INPUT_DIR=${INPUT_DIR:-${INPUT:-/campaign}} OUTPUT_DIR=${OUTPUT_DIR:-${OUTPUT:-/out}}
export CAMPAIGN_WORK_DIR=${CAMPAIGN_WORK_DIR:-${B:-/work}}
export RUNTIME_DIR=${RUNTIME_DIR:-${RUNTIME:-}}
spec_path=$INPUT_DIR/spec.json
mkdir -p "$OUTPUT_DIR" "$CAMPAIGN_WORK_DIR/run"

[[ -n ${ANTHROPIC_API_KEY:-} && -n ${ANTHROPIC_BASE_URL:-} ]] ||
  { echo "the container has no ANTHROPIC_API_KEY and ANTHROPIC_BASE_URL"; exit 1; }
values=$(python3 "$INPUT_DIR/campaign_io.py" env "$spec_path") || { echo "the campaign's spec could not be read"; exit 1; }
set -a
eval "$values"
set +a
export ANTHROPIC_CUSTOM_HEADERS="Ocp-Apim-Subscription-Key: $ANTHROPIC_API_KEY"
export ANTHROPIC_SMALL_FAST_MODEL=$MODEL ANTHROPIC_DEFAULT_HAIKU_MODEL=$MODEL
# A command that names no model runs on the campaign's too, not on a default of Claude Code's or of KernelForge's
export ANTHROPIC_MODEL=$MODEL KERNEL_AGENTS_MODEL=$MODEL

cd "$CAMPAIGN_WORK_DIR" || exit 1
: > "$CAMPAIGN_WORK_DIR/run/campaign.log"
timeout -k 60s "${TIMEOUT_MINUTES}m" bash "$INPUT_DIR/run_campaign.sh" "$@" > "$CAMPAIGN_WORK_DIR/run/campaign.log" 2>&1 &
worker_pid=$!
tail --pid="$worker_pid" -n +1 -s 0.1 -f "$CAMPAIGN_WORK_DIR/run/campaign.log" |
  while IFS= read -r line || [[ -n $line ]]; do printf 'step | %s\n' "${line:0:2000}"; done
wait "$worker_pid"
exit_code=$?
[[ ${1:-} == bootstrap ]] && exit "$exit_code"
unset "${!ANTHROPIC_@}"

python3 "$INPUT_DIR/campaign_io.py" result "$spec_path" "$CAMPAIGN_WORK_DIR/run" "$CAMPAIGN_WORK_DIR/clone" "$MAIN_SHA" > "$OUTPUT_DIR/result.json"
git -C "$CAMPAIGN_WORK_DIR/clone" format-patch -q --stdout "$MAIN_SHA..HEAD" > "$OUTPUT_DIR/changes.patch" 2> /dev/null
tail -c 20000 "$CAMPAIGN_WORK_DIR/run/campaign.log" > "$OUTPUT_DIR/log_tail.txt"
echo "campaign ended at stage $(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["stage"])' "$OUTPUT_DIR/result.json" 2>&1), exit $exit_code"
exit "$exit_code"
