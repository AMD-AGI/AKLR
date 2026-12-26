#!/usr/bin/env bash
# Install ROCm/aiter at $AKLR_BASELINE_AITER, the baseline AITER, and this checkout of AKLR.
set -euo pipefail

# Keep the image's Triton: otherwise aiter's setup.py swaps in the one it pins.
image_triton=$(python3 -c 'import torch, triton; print(triton.__version__)')
AITER_USE_SYSTEM_TRITON=1 python3 -m pip install "amd-aiter @ git+https://github.com/ROCm/aiter.git@$AKLR_BASELINE_AITER"
python3 -m pip install -e .
triton=$(python3 -c 'import torch, triton; print(triton.__version__)')
[[ $triton == "$image_triton" ]] || { echo "::error::The image's Triton $image_triton became $triton"; exit 1; }
# The aiter Python imports is the one just installed, not the image's copy on sys.path.
python3 - <<'PY'
import json
import os
from importlib.metadata import distribution, version
from pathlib import Path
import aiter
dist = distribution("amd-aiter")
installed = Path(dist.locate_file("aiter/__init__.py")).resolve()
assert Path(aiter.__file__).resolve() == installed, aiter.__file__
# pip's record of the commit it built: a release tag's version carries none
commit = json.loads(dist.read_text("direct_url.json"))["vcs_info"]["commit_id"]
assert commit == os.environ["AKLR_BASELINE_AITER"], commit
print("amd-aiter", version("amd-aiter"), "at", installed)
PY
