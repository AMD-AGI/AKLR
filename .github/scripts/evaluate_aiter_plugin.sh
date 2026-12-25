#!/usr/bin/env bash
# Evaluate kernels of aklr/plugins/aiter against the aiter that stack.json names, in the container that
# run_in_container.sh starts.
#
# Usage: evaluate_aiter_plugin.sh <machine> <kernels.txt> <comparisons.json> <reports directory>
set -euo pipefail

machine=$1
kernels=$2
comparisons=$3
reports=$4
mkdir -p "$reports/results"

echo '::group::Install aiter and AKLR'
aiter=$(python3 -c 'import json; print(json.load(open("stack.json"))["aiter"])')
versions='import torch, triton; print(torch.__version__, triton.__version__)'
before=$(python3 -c "$versions")
# without it aiter's setup.py replaces the image's Triton by the one it pins
AITER_USE_SYSTEM_TRITON=1 python3 -m pip install "amd-aiter @ git+https://github.com/ROCm/aiter.git@$aiter"
python3 -m pip install -e .
after=$(python3 -c "$versions")
[[ $after == "$before" ]] || { echo "::error::the image's torch and Triton, $before, became $after"; exit 1; }
# the image has an aiter of its own: the one imported must be the one just installed
AITER_COMMIT=$aiter MACHINE=$machine python3 - << 'PY'
import json
import os
from importlib.metadata import distribution
from pathlib import Path

import aiter

from aklr.core.platform.device import machine

installed = distribution("amd-aiter")
expected = Path(installed.locate_file("aiter/__init__.py")).resolve()
assert Path(aiter.__file__).resolve() == expected, f"aiter is imported from {aiter.__file__}, not {expected}"
commit = json.loads(installed.read_text("direct_url.json"))["vcs_info"]["commit_id"]
assert commit == os.environ["AITER_COMMIT"], f"aiter is at {commit}"
assert machine(0) == os.environ["MACHINE"], f"the runner is to have {os.environ['MACHINE']}, it has {machine(0)}"
print("aiter", installed.version, "at", expected, "on", machine(0))
PY
echo '::endgroup::'

echo "::group::Evaluate $(wc -l < "$kernels") kernels on $machine"
code=0
mapfile -t files < "$kernels"
python3 -m aklr evaluate --repeats 3 --out "$reports/results" --kernels "${files[@]}" \
  2>&1 | tee "$reports/evaluate.log" || code=$?
echo '::endgroup::'

python3 .github/scripts/aiter_plugin_ci.py summarize "$machine" "$comparisons" "$reports/results" "$reports/evaluate.log" \
  > "$reports/summary.md" || code=$?
exit "$code"
