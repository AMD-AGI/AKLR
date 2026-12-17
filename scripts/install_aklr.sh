#!/usr/bin/env bash
# Install this checkout into the serving image as it ships, as a user does, with its kernel caches under <cache dir>,
# and check that the framework will load AKLR's plugin. Shared by AgentX and the daily e2e perf. The serving AITER is
# the image's own unless the third argument is "stack" (a daily e2e recipe's "aiter").
set -euo pipefail

cache=${1:?usage: install_aklr.sh <cache dir> <sglang|vllm> [image|stack]}
framework=${2:?usage: install_aklr.sh <cache dir> <sglang|vllm> [image|stack]}
aiter=${3:-image}
case $framework in
  sglang) group=sglang.srt.plugins ;;
  vllm) group=vllm.general_plugins ;;
  *) echo "unsupported framework: $framework" >&2; exit 2 ;;
esac
case $aiter in
  image | stack) ;;
  *) echo "unsupported AITER: $aiter" >&2; exit 2 ;;
esac
root=$(pwd -P)
git config --global --add safe.directory '*'
mkdir -p "$cache"
cache=$(cd "$cache" && pwd -P)
export FLYDSL_RUNTIME_CACHE_DIR="$cache/flydsl-runtime" FLYDSL_AUTOTUNE_CACHE_DIR="$cache/flydsl-autotune" \
  TRITON_CACHE_DIR="$cache/triton" AKLR_KERNEL_CACHE_DIR="$cache/aklr-kernels" PIP_CACHE_DIR="$cache/pip"
# The plugins fix the framework and AITER in memory where they need it (aklr/plugins/compat), on disk nothing; a run
# ends at a patch whose code moved rather than serving without it.
export AKLR_COMPAT_PATCHES_STRICT=1
# stack: stack.json's AITER over the image's, as aiter-test installs it (its aiter.plugin, the FlyDSL it pins, the
# image's Triton kept), with its built modules under the cache; both modes of a run then serve on it and differ in
# AKLR alone.
if [[ $aiter == stack ]]; then
  export AITER_JIT_DIR="$cache/aiter-jit"
  stack_aiter=$(python3 -c 'import json; print(json.load(open("stack.json"))["aiter"])')
  image_triton=$(python3 -c 'import torch, triton; print(triton.__version__)')
  # pip keeps an installed amd-aiter of stack.json's version, whatever it was built from (vLLM 0.35.0's wheel is
  # 0.1.30.post2, as stack.json's commit): the image's goes first.
  python3 -m pip uninstall -y amd-aiter
  AITER_USE_SYSTEM_TRITON=1 python3 -m pip install "amd-aiter @ git+https://github.com/ROCm/aiter.git@$stack_aiter"
  triton=$(python3 -c 'import torch, triton; print(triton.__version__)')
  [[ $triton == "$image_triton" ]] || { echo "The image's Triton $image_triton became $triton" >&2; exit 1; }
  STACK_AITER=$stack_aiter python3 - <<'PY'
import json
import os
from importlib.metadata import distribution, version
from pathlib import Path

import aiter

dist = distribution("amd-aiter")
installed = Path(dist.locate_file("aiter/__init__.py")).resolve()
assert Path(aiter.__file__).resolve() == installed, aiter.__file__
commit = json.loads(dist.read_text("direct_url.json"))["vcs_info"]["commit_id"]
assert commit == os.environ["STACK_AITER"], commit
print("amd-aiter", version("amd-aiter"), "at", installed, "; flydsl", version("flydsl"))
PY
  # stack.json's AITER comes without built modules and builds each at its first call, on as many jobs as the
  # cgroup's free memory holds. A server builds most while it loads; module_deepgemm_opus it first calls at
  # concurrency 8, when Kimi-K3 on vLLM has pinned the pod's memory: one job, 1,207 s inside a step, past vLLM's
  # step timeout (13.6 s once that server had gone). Built here, while the memory is free; both modes import it.
  python3 - <<'PY'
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
        print(f"AITER's {name} is built ({time.monotonic() - start:.0f} s)")
PY
fi
python3 -m pip install -e .
python3 - "$group" <<'PY'
import sys
from importlib.metadata import entry_points
from pathlib import Path

import aklr

assert Path(aklr.__file__).resolve().is_relative_to(Path.cwd().resolve()), aklr.__file__
assert any(ep.name == "aklr" for ep in entry_points(group=sys.argv[1])), f"{sys.argv[1]} has no AKLR plugin"
PY

if [[ $framework == sglang ]]; then
  python3 - <<'PY'
import subprocess
import sys

try:
    from sglang.srt.mem_cache.unified_cache import tree_core_registry as registry
except ImportError:
    print("Rust TreeCore warmup skipped: this SGLang has no TreeCore registry")
    sys.exit(0)

try:
    manifest = registry._RUST_TREE_CORE_MANIFEST
    if manifest.is_file():
        for command in (("cargo", "--version", "--verbose"), ("rustc", "-vV")):
            subprocess.run(command, cwd=manifest.parent.parent, check=True)
    import sglang.srt.mem_cache.rust_tree_core.extension  # noqa: F401
except Exception as exc:
    print(f"WARNING: Rust TreeCore warmup failed; servers will resolve it themselves: {exc!r}", file=sys.stderr)
else:
    print("Rust TreeCore warmed up")
PY
fi

out=$cache/aklr.env
: > "$out"
for name in FLYDSL_RUNTIME_CACHE_DIR FLYDSL_AUTOTUNE_CACHE_DIR TRITON_CACHE_DIR AKLR_KERNEL_CACHE_DIR PIP_CACHE_DIR \
  AITER_JIT_DIR AKLR_COMPAT_PATCHES_STRICT; do
  [[ -z ${!name:-} ]] || printf '%s=%s\n' "$name" "${!name}"
done >> "$out"
echo "AKLR installed from $root for $framework; environment in $out"
