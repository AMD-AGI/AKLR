#!/usr/bin/env bash
set -uo pipefail
# A job queued before the rename passes the old names: each is read only when its new name is unset.
export INPUT_DIR=${INPUT_DIR:-${INPUT:-/campaign}} OUTPUT_DIR=${OUTPUT_DIR:-${OUTPUT:-/out}}
export CAMPAIGN_WORK_DIR=${CAMPAIGN_WORK_DIR:-${B:-/work}}
export RUNTIME_DIR=${RUNTIME_DIR:-${RUNTIME:-}} SHEPHERD_GPU_LOCK_FILE=${SHEPHERD_GPU_LOCK_FILE:-${SHEPHERD_GPU_LOCK:-}}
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

cd "$CAMPAIGN_WORK_DIR" || exit 1
timeout -k 60s "${TIMEOUT_MINUTES}m" bash "$INPUT_DIR/run_campaign.sh" 2>&1 | tee "$CAMPAIGN_WORK_DIR/run/campaign.log" |
  while IFS= read -r line || [[ -n $line ]]; do printf 'step | %s\n' "${line:0:2000}"; done
exit_code=${PIPESTATUS[0]}
unset "${!ANTHROPIC_@}"

patch_base_sha=${START_SHA:-$MAIN_SHA}
python3 "$INPUT_DIR/campaign_io.py" result "$spec_path" "$CAMPAIGN_WORK_DIR/run" "$CAMPAIGN_WORK_DIR/clone" "$patch_base_sha" > "$OUTPUT_DIR/result.json"
git -C "$CAMPAIGN_WORK_DIR/clone" format-patch -q --stdout "$patch_base_sha..HEAD" > "$OUTPUT_DIR/changes.patch" 2> /dev/null
tail -c 20000 "$CAMPAIGN_WORK_DIR/run/campaign.log" > "$OUTPUT_DIR/log_tail.txt"
echo "campaign ended at stage $(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["stage"])' "$OUTPUT_DIR/result.json" 2>&1), exit $exit_code"
exit "$exit_code"
