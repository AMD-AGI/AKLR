#!/bin/bash
# Before Shepherd's model starts: which run handles each hotspot of the request, and the tool that reads its traces.
# common/request/prepare_shepherd.sh runs it in the checkout, with ISSUE and EVIDENCE. A request without a diagnosis has no
# hotspots, and one without traces installs nothing.
set -euo pipefail

export PYTHONPATH=harness/automations/shepherd
python3 -m scenarios.inference.hotspot_status save --issue "$ISSUE" --output "$EVIDENCE/hotspot_status.json"

# None of this belongs into a commit.
printf '/%s\n' TraceLens venv analysis captures >> .git/info/exclude
# With the version of TraceLens that split the newest traces.
newest=$(find "$EVIDENCE" -path '*/traces/*' -name tracelens_commit | sort -V | tail -n 1)
if [[ -n $newest ]]; then
  harness/skills/diagnose-inference/scripts/install_tracelens.sh "$(< "$newest")"
fi
