#!/usr/bin/env bash
# The entry of a shepherd batch's pod: runs the worker (run_campaigns.sh, beside this file) and prints what it returns.
# The workload starts it from the repository at the workflow's commit (../../RESOURCES.md has the command).
# Nothing can be sent to or fetched from the pod afterwards: the worker gets this folder and the campaigns'
# specs at $INPUT, and what it leaves in $OUTPUT rides the pod's log, for `campaign_io.py unpack` to read back.
# Keep that small: the node rotates the log at 10 MiB, so a worker writes its bulk to files and prints little.
# Env: SHEPHERD_BATCH (<issue>-b<n>), SHEPHERD_SPECS (the specs, a JSON list in base64), SHEPHERD_MODEL_SECRET
# (the SaFE secret that holds the model's access), TIMEOUT_MINUTES (the worker's own limit), and what run_campaigns.sh
# reads. SHEPHERD_ONCE and SHEPHERD_SECRETS are the tests': return instead of idling, and where secrets are.
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
# A Deployment restarts a container that ends: the pod idles once it has printed, until its workload is deleted.
idle() { [[ -n ${SHEPHERD_ONCE:-} ]] && exit 0; while :; do sleep 3600; done; }
fail() { echo "SHEPHERD_ERROR $*"; idle; }

started=/dev/shm/shepherd-batch-started
if [[ -z ${SHEPHERD_ONCE:-} ]]; then
  # The worker would run again from its start.
  [[ -e $started ]] && fail "the container restarted during the batch"
  touch "$started"
fi

work=$(mktemp -d)
export INPUT=$work/input OUTPUT=$work/output
mkdir "$INPUT" "$OUTPUT"
find "$here" -maxdepth 1 -type f -exec cp {} "$INPUT/" \;
python3 "$INPUT/campaign_io.py" carried "$INPUT/specs.json" || fail "the campaigns' specs could not be read"

# The model's access is SaFE's to mount: the workload carries no key.
secret=${SHEPHERD_SECRETS:-/etc/secrets}/${SHEPHERD_MODEL_SECRET:-}
key=$(cat "$secret/ANTHROPIC_API_KEY" 2> /dev/null) url=$(cat "$secret/ANTHROPIC_BASE_URL" 2> /dev/null)
[[ -n $key && -n $url ]] ||
  fail "the secret ${SHEPHERD_MODEL_SECRET:-} is not mounted with ANTHROPIC_API_KEY and ANTHROPIC_BASE_URL"
model=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))[0]["model"])' "$INPUT/specs.json") ||
  fail "the first spec names no model"
export ANTHROPIC_API_KEY=$key ANTHROPIC_BASE_URL=$url
# The gateway reads its key from this header.
export ANTHROPIC_CUSTOM_HEADERS="Ocp-Apim-Subscription-Key: $key"
export ANTHROPIC_SMALL_FAST_MODEL=$model ANTHROPIC_DEFAULT_HAIKU_MODEL=$model

cd "$work" || fail "no work directory"
(
  # timeout leads a process group: what the worker left in it would hold the output open.
  timeout -k 60s "${TIMEOUT_MINUTES}m" bash "$INPUT/run_campaigns.sh" &
  wait $!; code=$?
  kill -s KILL -- -$! 2> /dev/null
  exit $code
# Read by the shell, which buffers nothing: a line is in the pod's log when the worker prints it, cut at 2000.
) 2>&1 | while IFS= read -r line || [[ -n $line ]]; do printf 'step | %s\n' "${line:0:2000}"; done
code=${PIPESTATUS[0]}

tar -czf "$work/returned.tgz" -C "$OUTPUT" . || fail "the output could not be packed"
# 3072 bytes a line: each line decodes on its own.
base64 -w 4096 "$work/returned.tgz" | sed 's/^/SHEPHERD_DATA /'
echo "SHEPHERD_DONE $code $(base64 -w 4096 "$work/returned.tgz" | wc -l) $(sha256sum "$work/returned.tgz" | cut -d' ' -f1)"
idle
