#!/usr/bin/env bash
# Install ROCm/aiter at <commit> over the image's AITER, with its aiter.plugin and the FlyDSL it pins, keeping the
# image's Triton, and check that Python imports it. Shared by CI's aiter-test (its baseline AITER) and install_aklr.sh
# (stack.json's). Export AITER_JIT_DIR first: aiter's default is its site-packages tree.
set -euo pipefail

commit=${1:?usage: install_aiter.sh <ROCm/aiter commit>}
[[ $commit =~ ^[0-9a-f]{40}$ ]] || { echo "not a full commit: $commit" >&2; exit 2; }
image_triton=$(python3 -c 'import torch, triton; print(triton.__version__)')
# pip keeps an installed amd-aiter of the same version, whatever it was built from (vLLM 0.35.0's wheel is
# 0.1.30.post2, as stack.json's commit): this one replaces the image's, or in a virtual environment over the image's
# packages shadows it, which pip leaves in place; then its dependencies, from the wheel pip has just built.
# AITER_USE_SYSTEM_TRITON: otherwise aiter's setup.py swaps in the Triton it pins.
aiter_url="amd-aiter @ git+https://github.com/ROCm/aiter.git@$commit"
AITER_USE_SYSTEM_TRITON=1 python3 -m pip install --force-reinstall --no-deps "$aiter_url"
AITER_USE_SYSTEM_TRITON=1 python3 -m pip install "$aiter_url"
triton=$(python3 -c 'import torch, triton; print(triton.__version__)')
[[ $triton == "$image_triton" ]] || { echo "The image's Triton $image_triton became $triton" >&2; exit 1; }
AITER_COMMIT=$commit python3 - <<'PY'
import json
import os
from importlib.metadata import distribution, version
from pathlib import Path

import aiter

# The aiter Python imports is the one just installed, not the image's copy on sys.path.
dist = distribution("amd-aiter")
installed = Path(dist.locate_file("aiter/__init__.py")).resolve()
assert Path(aiter.__file__).resolve() == installed, aiter.__file__
# pip's record of the commit it built: a release tag's version carries none
commit = json.loads(dist.read_text("direct_url.json"))["vcs_info"]["commit_id"]
assert commit == os.environ["AITER_COMMIT"], commit
print("amd-aiter", version("amd-aiter"), "at", installed, "; flydsl", version("flydsl"))
PY
