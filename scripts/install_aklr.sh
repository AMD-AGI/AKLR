#!/usr/bin/env bash
# Install this checkout into the serving image as it ships, as a user does, with its kernel caches under <cache dir>,
# and check that the framework will load AKLR's plugin. Shared by every benchmark (e2e_perf, accuracy, mono).
# The serving AITER is the image's own unless the third argument is "stack" (a recipe's "aiter").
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
# stack: stack.json's AITER over the image's, as the aiter plugin's evaluation installs it in
# .github/actions/setup-aiter (its aiter.plugin, the FlyDSL it pins, the image's Triton kept), with its
# built modules under the cache; both modes of a run then serve on it and differ in AKLR alone. Where the image's
# is an editable checkout (SGLang's), stack.json's is one too: SGLang's JIT kernels include aiter's headers from
# the csrc/include beside the aiter package, which a wheel has under aiter_meta.
if [[ $aiter == stack ]]; then
  export AITER_JIT_DIR="$cache/aiter-jit"
  stack_aiter=$(python3 -c 'import json; print(json.load(open("stack.json"))["aiter"])')
  image_triton=$(python3 -c 'import torch, triton; print(triton.__version__)')
  # pip keeps an installed amd-aiter of stack.json's version, whatever it was built from (vLLM 0.35.0's wheel is
  # 0.1.30.post2, as stack.json's commit): the image's goes first.
  image_checkout=$(python3 -c '
import json
from importlib.metadata import distribution
url = json.loads(distribution("amd-aiter").read_text("direct_url.json") or "{}")
print("yes" if url.get("dir_info", {}).get("editable") else "")')
  python3 -m pip uninstall -y amd-aiter
  if [[ -n $image_checkout ]]; then
    rm -rf "$cache/aiter"
    git clone --quiet --filter=blob:none https://github.com/ROCm/aiter.git "$cache/aiter"
    git -C "$cache/aiter" checkout --quiet "$stack_aiter"
    git -C "$cache/aiter" submodule update --quiet --init --recursive
    AITER_USE_SYSTEM_TRITON=1 python3 -m pip install -e "$cache/aiter"
  else
    AITER_USE_SYSTEM_TRITON=1 python3 -m pip install "amd-aiter @ git+https://github.com/ROCm/aiter.git@$stack_aiter"
  fi
  triton=$(python3 -c 'import torch, triton; print(triton.__version__)')
  [[ $triton == "$image_triton" ]] || { echo "The image's Triton $image_triton became $triton" >&2; exit 1; }
  STACK_AITER=$stack_aiter python3 - <<'PY'
import json
import os
import subprocess
from importlib.metadata import distribution, version
from pathlib import Path

import aiter

dist = distribution("amd-aiter")
url = json.loads(dist.read_text("direct_url.json"))
if url.get("dir_info", {}).get("editable"):
    checkout = Path(url["url"].removeprefix("file://"))
    installed = (checkout / "aiter/__init__.py").resolve()
    commit = subprocess.check_output(["git", "-C", checkout, "rev-parse", "HEAD"], text=True).strip()
else:
    installed = Path(dist.locate_file("aiter/__init__.py")).resolve()
    commit = url["vcs_info"]["commit_id"]
assert Path(aiter.__file__).resolve() == installed, aiter.__file__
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
  AITER_JIT_DIR; do
  [[ -z ${!name:-} ]] || printf '%s=%s\n' "$name" "${!name}"
done >> "$out"
echo "AKLR installed from $root for $framework; environment in $out"
