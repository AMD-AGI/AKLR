#!/bin/bash
# Before a round of Shepherd is published: refuse one that forgets a hotspot.
# The Shepherd of the scenario runs it from main's copy of harness/automations/shepherd, with ISSUE, HANDOFF and GH_AW_AGENT_OUTPUT. The state is
# read anew, because the agent could change the copy that prepare_round.sh saved.
set -euo pipefail

status=$(mktemp)
python3 -m scenarios.inference.hotspot_status save --issue "$ISSUE" --shepherd-run "$GITHUB_RUN_ID" --output "$status"
python3 -m scenarios.inference.hotspot_status check --status "$status" --handoff "$HANDOFF" \
  --agent-output "$GH_AW_AGENT_OUTPUT"
