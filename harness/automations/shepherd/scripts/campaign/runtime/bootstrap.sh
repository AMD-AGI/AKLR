#!/usr/bin/env bash
set -euo pipefail
# shellcheck disable=SC1091
source "$(dirname "$0")/retry.sh"
# The runtime goes into the campaign's own folder, or into the one the pod's campaigns share.
RUNTIME_DIR=${RUNTIME_DIR:-$CAMPAIGN_WORK_DIR}
export HOME=$RUNTIME_DIR/home
mkdir -p "$HOME"

echo "== $REPOSITORY at $MAIN_SHA"
clone_aklr() { rm -rf "$RUNTIME_DIR/aklr" && git clone -q "https://github.com/$REPOSITORY.git" "$RUNTIME_DIR/aklr"; }
retry clone_aklr
git -C "$RUNTIME_DIR/aklr" checkout -q --force "$MAIN_SHA"
AITER_SHA=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["aiter"])' "$RUNTIME_DIR/aklr/stack.json")
export AITER_USE_SYSTEM_TRITON=1 AITER_JIT_DIR=$RUNTIME_DIR/aiter-jit GPU_ARCHS=gfx950
export PATH=$HOME/.local/bin:$PATH

echo "install claude $CLAUDE_VERSION hyperloom $HYPERLOOM_SHA aiter $AITER_SHA"
echo "== Claude Code $CLAUDE_VERSION"
install_claude() { curl -fsSL https://claude.ai/install.sh | bash -s "$CLAUDE_VERSION"; }
retry install_claude

echo "== KernelForge at $HYPERLOOM_SHA"
mkdir -p "$RUNTIME_DIR/hl" && git -C "$RUNTIME_DIR/hl" init -q
retry git -C "$RUNTIME_DIR/hl" fetch -q --depth=1 https://github.com/AMD-AGI/Hyperloom.git "$HYPERLOOM_SHA"
git -C "$RUNTIME_DIR/hl" checkout -q FETCH_HEAD

echo "== a venv over the image's packages"
image_site=$(python3 -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
python3 -m venv "$RUNTIME_DIR/venv"
venv_site=$("$RUNTIME_DIR/venv/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
echo "import site; site.addsitedir(\"$image_site\")" > "$venv_site/image.pth"
image_triton=$(python3 -c 'import triton; print(triton.__version__)')
image_flydsl=$(python3 -c 'import flydsl; print(flydsl.__version__)' 2> /dev/null || echo none)
# shellcheck disable=SC1091
source "$RUNTIME_DIR/venv/bin/activate"
retry pip install -q "amd-aiter @ git+https://github.com/ROCm/aiter.git@$AITER_SHA"
retry pip install -q -e "$RUNTIME_DIR/aklr"
retry pip install -q "ruff==0.15.12"
retry pip install -q -e "$RUNTIME_DIR/hl[forge]"

echo "== the model answers"
claude --version
model_answers() { timeout 120 claude -p "reply ok" --model "$MODEL" | grep -qi ok; }
retry model_answers

echo "== preflight"
[[ $(python -c 'import triton; print(triton.__version__)') == "$image_triton" ]] ||
  { echo "the image's Triton $image_triton changed"; exit 1; }
python - <<PY
import torch, aiter, flydsl
assert torch.version.hip and torch.cuda.is_available(), "no ROCm GPU"
print("flydsl", flydsl.__version__, "(image: $image_flydsl)", "cards", torch.cuda.device_count())
import aklr.plugins.aiter.provider.gemm.baseline  # noqa: F401
PY
python -m kernelforge.cli forge-loop --help > /dev/null
python "$RUNTIME_DIR/aklr/harness/scripts/forge_task" prepare --help > /dev/null
mkdir -p "$RUNTIME_DIR/review_guide"
cp "$RUNTIME_DIR/aklr/harness/skills/kernel-optimization-book/flydsl/guides.md" "$RUNTIME_DIR/review_guide/"
retry curl -sSfL https://raw.githubusercontent.com/ROCm/FlyDSL/v0.3.2/.claude/skills/kernel-code-cleanup/SKILL.md \
  -o "$RUNTIME_DIR/review_guide/flydsl_code_cleanup.md"
echo "== bootstrap ok"
