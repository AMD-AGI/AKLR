#!/usr/bin/env bash
set -uo pipefail
export INPUT=${INPUT:-/campaign} OUTPUT=${OUTPUT:-/out} B=${B:-/work}
spec=$INPUT/spec.json
mkdir -p "$OUTPUT" "$B/run"

[[ -n ${ANTHROPIC_API_KEY:-} && -n ${ANTHROPIC_BASE_URL:-} ]] ||
  { echo "the container has no ANTHROPIC_API_KEY and ANTHROPIC_BASE_URL"; exit 1; }
values=$(python3 "$INPUT/campaign_io.py" env "$spec") || { echo "the campaign's spec could not be read"; exit 1; }
set -a
eval "$values"
set +a
export ANTHROPIC_CUSTOM_HEADERS="Ocp-Apim-Subscription-Key: $ANTHROPIC_API_KEY"
export ANTHROPIC_SMALL_FAST_MODEL=$MODEL ANTHROPIC_DEFAULT_HAIKU_MODEL=$MODEL

cd "$B" || exit 1
timeout -k 60s "${TIMEOUT_MINUTES}m" bash "$INPUT/run_campaign.sh" 2>&1 | tee "$B/run/campaign.log" |
  while IFS= read -r line || [[ -n $line ]]; do printf 'step | %s\n' "${line:0:2000}"; done
code=${PIPESTATUS[0]}
unset "${!ANTHROPIC_@}"

start=${START_SHA:-$MAIN_SHA}
python3 "$INPUT/campaign_io.py" result "$spec" "$B/run" "$B/clone" "$start" > "$OUTPUT/result.json"
git -C "$B/clone" format-patch -q --stdout "$start..HEAD" > "$OUTPUT/changes.patch" 2> /dev/null
tail -c 20000 "$B/run/campaign.log" > "$OUTPUT/log_tail.txt"
echo "campaign ended at stage $(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["stage"])' "$OUTPUT/result.json" 2>&1), exit $code"
exit "$code"
