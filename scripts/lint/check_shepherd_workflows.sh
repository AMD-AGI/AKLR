#!/bin/bash
# The gh-aw-compile hook: the shepherd's published workflows are what their sources compile to.
set -euo pipefail
exec "$(git rev-parse --show-toplevel)/harness/automations/shepherd/compile_workflows.sh" --check
