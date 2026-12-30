#!/bin/bash
# Before a Shepherd's model starts: fetch what the request's runs left, and let its scenario prepare what it needs.
# A file of its own, because gh-aw installs Python when it finds this command in a workflow's steps.
set -euo pipefail

export PYTHONPATH=harness/automations/shepherd
export EVIDENCE=/tmp/gh-aw/agent/evidence
python3 -m common.request.evidence --issue "$ISSUE" --directory "$EVIDENCE"

# None of this belongs into a commit.
printf '/%s\n' handoff .claude/agents >> .git/info/exclude
# The workflow of a scenario has the name <scenario>-orchestrator.
prepare=$PYTHONPATH/scenarios/${GITHUB_WORKFLOW%-orchestrator}/prepare_round.sh
[[ ! -f $prepare ]] || bash "$prepare"
