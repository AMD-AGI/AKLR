#!/usr/bin/env bash
# Install the aiter that stack.json names, and AKLR, into a container of stack.json's aiter_image, keeping the
# image's torch and Triton. Run it from the repository's root.
#
#   bash scripts/install_aiter.sh
set -euo pipefail

aiter=$(python3 -c 'import json; print(json.load(open("stack.json"))["aiter"])')
versions='import torch, triton; print(torch.__version__, triton.__version__)'
before=$(python3 -c "$versions")
# without it aiter's setup.py replaces the image's Triton by the one it pins
AITER_USE_SYSTEM_TRITON=1 python3 -m pip install "amd-aiter @ git+https://github.com/ROCm/aiter.git@$aiter"
python3 -m pip install -e .
after=$(python3 -c "$versions")
[[ $after == "$before" ]] || { echo "::error::the image's torch and Triton, $before, became $after"; exit 1; }
# the image has an aiter of its own: the one imported must be the one just installed
AITER_COMMIT=$aiter python3 - << 'PY'
import json
import os
from importlib.metadata import distribution
from pathlib import Path

import aiter

installed = distribution("amd-aiter")
expected = Path(installed.locate_file("aiter/__init__.py")).resolve()
assert Path(aiter.__file__).resolve() == expected, f"aiter is imported from {aiter.__file__}, not {expected}"
commit = json.loads(installed.read_text("direct_url.json"))["vcs_info"]["commit_id"]
assert commit == os.environ["AITER_COMMIT"], f"aiter is at {commit}"
print("aiter", installed.version, "at", expected)
PY
