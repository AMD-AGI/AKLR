#!/bin/bash
# stack_aiter.sh <tree> <cache>: stack.json's AITER over the image's, installed as main's scripts/install_aklr.sh
# installs it for "stack" (its stack branch carried here, so that a tree whose own install_aklr.sh is older installs
# it the same way), then checked and its modules built. container.sh (step 1) and launcher.sh's stress run it before
# `install_aklr.sh <cache> <framework> image`, which then serves on what this installed.
#
# 1. The image's amd-aiter uninstalled: pip keeps an installed amd-aiter of stack.json's version whatever it was built
#    from (vLLM 0.35's wheel is 0.1.30.post2, as stack.json's commit), and a git install over it does nothing.
# 2. stack.json's commit (the tree's stack.json) from git, AITER_USE_SYSTEM_TRITON=1: the image's Triton kept.
# 3. Checked, else exit 1: Triton's version as before; the installed amd-aiter's direct_url.json vcs_info.commit_id is
#    stack.json's; `import aiter` is the installed copy. The last line says them: "STACK amd-aiter <version> @<commit>
#    at <path>; flydsl <version>; triton <version> (the image's)".
# 4. Its modules built under <cache>/aiter-jit (AITER_JIT_DIR, which the caller exports for every later process):
#    stack.json's AITER comes without them and builds each at its first call (module_deepgemm_opus once took 1,207 s
#    inside a step). A module that does not build is a WARNING, not a failure.
set -euo pipefail
tree=$(cd "${1:?usage: stack_aiter.sh <tree> <cache>}" && pwd -P)
cache=${2:?usage: stack_aiter.sh <tree> <cache>}
mkdir -p "$cache"
cache=$(cd "$cache" && pwd -P)
export AITER_JIT_DIR="$cache/aiter-jit"
cd /tmp  # no checkout's folder named like a package on the import path
stack_aiter=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["aiter"])' "$tree/stack.json")
image_triton=$(python3 -c 'import torch, triton; print(triton.__version__)')
python3 -m pip uninstall -y amd-aiter
AITER_USE_SYSTEM_TRITON=1 python3 -m pip install "amd-aiter @ git+https://github.com/ROCm/aiter.git@$stack_aiter"
triton=$(python3 -c 'import torch, triton; print(triton.__version__)')
[[ $triton == "$image_triton" ]] || { echo "STACK_FAILED: the image's Triton $image_triton became $triton" >&2; exit 1; }
STACK_AITER=$stack_aiter TRITON=$triton python3 - << 'PY'
import json
import os
import sys
from importlib.metadata import distribution, version
from pathlib import Path

import aiter

dist = distribution("amd-aiter")
installed = Path(dist.locate_file("aiter/__init__.py")).resolve()
if Path(aiter.__file__).resolve() != installed:
    sys.exit(f"STACK_FAILED: import aiter is {aiter.__file__}, not the installed {installed}")
commit = (json.loads(dist.read_text("direct_url.json") or "{}").get("vcs_info") or {}).get("commit_id")
if commit != os.environ["STACK_AITER"]:
    sys.exit(f"STACK_FAILED: the installed amd-aiter is from {commit or 'no git commit'}, not stack.json's {os.environ['STACK_AITER']}")
print(
    f"STACK amd-aiter {version('amd-aiter')} @{commit} at {installed.parent}; flydsl {version('flydsl')}; "
    f"triton {os.environ['TRITON']} (the image's)"
)
PY
python3 - << 'PY'
import sys
import time

from aiter.jit import core

for name in ("module_deepgemm_opus",):
    start = time.monotonic()
    try:
        try:
            core.get_module(name)
        except ModuleNotFoundError:
            args = core.get_args_of_build(name)
            core.build_module(
                md_name=name,
                srcs=args["srcs"],
                flags_extra_cc=args["flags_extra_cc"],
                flags_extra_hip=args["flags_extra_hip"],
                flags_extra_hip_per_source=args.get("flags_extra_hip_per_source", {}),
                blob_gen_cmd=args["blob_gen_cmd"],
                extra_include=args["extra_include"],
                extra_ldflags=args["extra_ldflags"],
                verbose=args["verbose"],
                is_python_module=args["is_python_module"],
                is_standalone=args["is_standalone"],
                torch_exclude=args["torch_exclude"],
                third_party=args.get("third_party", []),
                hipify=args.get("hipify", False),
            )
            core.get_module(name)
    except Exception as exc:
        print(f"WARNING: AITER's {name} is not built; a server builds it at its first call: {exc!r}", file=sys.stderr)
    else:
        print(f"AITER's {name} is built ({time.monotonic() - start:.0f} s)", file=sys.stderr)
PY
