#!/usr/bin/env bash
# Prepare a GPU node's container for the kernel Worker: the AITER baseline and AKLR in a venv over the image's
# packages. A step has no root, so all of it is in $TOOLS.
set -euo pipefail
# sandbox.py lets the agents read it.
TOOLS=/tmp/aklr-kernel-tools
# The automation, which is installed here, and the code that the agents clone.
AKLR=$PWD
CODE=$AKLR/$CODE_UNDER_WORK

retry() { for _ in 1 2; do "$@" && return; sleep 20; done; "$@"; }

mkdir -p "$TOOLS"
image_triton=$(python3 -c 'import triton; print(triton.__version__)')
image_site=$(python3 -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
python3 -m venv "$TOOLS/venv"
venv_site=$("$TOOLS/venv/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
echo "import site; site.addsitedir(\"$image_site\")" > "$venv_site/image.pth"
export PATH=$TOOLS/venv/bin:$PATH AITER_USE_SYSTEM_TRITON=1 GPU_ARCHS=gfx950
unset PYTHONHOME
aiter_source=$(python3 "$SCRIPTS/aiter_source.py")
if [[ $aiter_source == stack ]]; then
  aiter=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["aiter"])' "$CODE/stack.json")
  retry pip install -q "amd-aiter @ git+https://github.com/ROCm/aiter.git@$aiter"
  python - "$aiter" <<'CHECK'
import json, sys
from importlib.metadata import distribution
installed = json.loads(distribution("amd-aiter").read_text("direct_url.json"))["vcs_info"]["commit_id"]
assert installed == sys.argv[1], f"AITER is at {installed}"
CHECK
fi
retry pip install -q -e "$AKLR" "ruff==0.15.12"
[[ $(python -c 'import triton; print(triton.__version__)') == "$image_triton" ]] ||
  { echo "the image's Triton $image_triton changed"; exit 1; }
# The tools of the proof and the sanitizers that `aklr validate` runs.
retry bash .github/scripts/install_validation_deps.sh "$TOOLS/validation"

{
  echo "AITER_USE_SYSTEM_TRITON=1"
  echo "VIRTUAL_ENV=$TOOLS/venv"
} >> "$GITHUB_ENV"
printf '%s\n' "$TOOLS/validation/bin" "$TOOLS/venv/bin" >> "$GITHUB_PATH"
