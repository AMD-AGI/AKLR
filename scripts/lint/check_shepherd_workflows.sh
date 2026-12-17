#!/bin/bash
set -euo pipefail
exec "$(git rev-parse --show-toplevel)/harness/automations/shepherd/compile_workflows.sh" --check
