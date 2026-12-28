#!/bin/bash
# Before Shepherd's model starts: fetch what the request's runs left and install what reads their traces.
# A file of its own, because gh-aw installs Python when it finds this command in a workflow's steps.
set -euo pipefail

export PYTHONPATH=harness/automations/shepherd
evidence=/tmp/gh-aw/agent/evidence
python3 -m common.progress.evidence --issue "$ISSUE" --directory "$evidence"
python3 -m scenarios.inference.hotspot_status save --issue "$ISSUE" --output "$evidence/hotspot_status.json"

# None of this belongs into a commit.
printf '/%s\n' TraceLens venv analysis captures handoff .claude/agents >> .git/info/exclude
# With the version of TraceLens that split the newest traces.
newest=$(find "$evidence" -path '*/traces/tracelens_commit' | sort -V | tail -n 1)
if [[ -n $newest ]]; then
  harness/skills/diagnose-inference/scripts/install_tracelens.sh "$(< "$newest")"
fi
