#!/usr/bin/env bash
# The entry of a shepherd batch's container: runs the worker (run_campaigns.sh, beside this file) and prints what it
# returns. The batch's job starts it from the repository at the workflow's commit (../../RESOURCES.md has the command).
# Nothing can be sent to or fetched from the container afterwards: the worker gets this folder and the campaigns'
# specs at $INPUT, and what it leaves in $OUTPUT rides the job's log, for `campaign_io.py unpack` to read back.
# Keep that small: a worker writes its bulk to files and prints little.
# Env: SHEPHERD_BATCH (<issue>-b<n>), SHEPHERD_SPECS (the specs, a JSON list in base64), SHEPHERD_MODEL_SECRET
# (the cluster's folder that holds the model's access), TIMEOUT_MINUTES (the worker's own limit), and what
# run_campaigns.sh reads. SHEPHERD_OWNER (<uid>:<gid>) is the cluster's user, who owns the request's folder the
# container mounts at /root/shepherd. SHEPHERD_SECRETS is the tests': where secrets are.
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
# The container ends once it has printed, and its job with it: spur starts neither again.
fail() { echo "SHEPHERD_ERROR $*"; exit 1; }

work=$(mktemp -d)
export INPUT=$work/input OUTPUT=$work/output
mkdir "$INPUT" "$OUTPUT"
find "$here" -maxdepth 1 -type f -exec cp {} "$INPUT/" \;
python3 "$INPUT/campaign_io.py" carried "$INPUT/specs.json" || fail "the campaigns' specs could not be read"

# The model's access is the cluster's to mount: the job carries no key.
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

# The request's folder outlives this container, and the last one gave what it made there to the cluster's user
# (below): git refuses a repository of another user's unless told. In the system's configuration, which every
# HOME a campaign has reads: a variable does not reach the git a local clone starts for its source.
git config --system --get-all safe.directory 2> /dev/null | grep -qxF '*' ||
  git config --system --add safe.directory '*' || fail "git's system configuration could not be written"

cd "$work" || fail "no work directory"
(
  # timeout leads a process group: what the worker left in it would hold the output open.
  timeout -k 60s "${TIMEOUT_MINUTES}m" bash "$INPUT/run_campaigns.sh" &
  wait $!; code=$?
  kill -s KILL -- -$! 2> /dev/null
  exit $code
# Read by the shell, which buffers nothing: a line is in the job's log when the worker prints it, cut at 2000.
) 2>&1 | while IFS= read -r line || [[ -n $line ]]; do printf 'step | %s\n' "${line:0:2000}"; done
code=${PIPESTATUS[0]}
# The container is root, and what root makes on the shared home only root removes: the folders it made in the
# request's are given to the cluster's user, who removes the request's folder when it is done.
[[ -z ${SHEPHERD_OWNER:-} ]] ||
  find /root/shepherd -xdev -type d -uid 0 -exec chown "$SHEPHERD_OWNER" {} + 2> /dev/null

tar -czf "$work/returned.tgz" -C "$OUTPUT" . || fail "the output could not be packed"
# 3072 bytes a line: each line decodes on its own.
base64 -w 4096 "$work/returned.tgz" | sed 's/^/SHEPHERD_DATA /'
echo "SHEPHERD_DONE $code $(base64 -w 4096 "$work/returned.tgz" | wc -l) $(sha256sum "$work/returned.tgz" | cut -d' ' -f1)"
