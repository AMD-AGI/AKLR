#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/retry.sh"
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

KERNELFORGE=$RUNTIME_DIR/aklr/harness/kernelforge
if [[ -n ${HYPERLOOM_SHA:-} ]]; then
  mkdir -p "$RUNTIME_DIR/hl"
  git -C "$RUNTIME_DIR/hl" init -q
  retry git -C "$RUNTIME_DIR/hl" fetch -q --depth=1 https://github.com/AMD-AGI/Hyperloom.git "$HYPERLOOM_SHA"
  git -C "$RUNTIME_DIR/hl" checkout -q FETCH_HEAD
  KERNELFORGE="$RUNTIME_DIR/hl[forge]"
fi
echo "install claude $CLAUDE_VERSION kernelforge ${HYPERLOOM_SHA:-$MAIN_SHA} aiter $AITER_SHA"
echo "== Claude Code $CLAUDE_VERSION"
install_claude() { curl -fsSL https://claude.ai/install.sh | bash -s "$CLAUDE_VERSION"; }
retry install_claude

echo "== a venv over the image's packages"
image_site=$(python3 -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
python3 -m venv "$RUNTIME_DIR/venv"
venv_site=$("$RUNTIME_DIR/venv/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
echo "import site; site.addsitedir(\"$image_site\")" > "$venv_site/image.pth"
image_triton=$(python3 -c 'import triton; print(triton.__version__)')
export VIRTUAL_ENV=$RUNTIME_DIR/venv PATH=$RUNTIME_DIR/venv/bin:$PATH
unset PYTHONHOME
retry pip install -q "amd-aiter @ git+https://github.com/ROCm/aiter.git@$AITER_SHA"
retry pip install -q -e "$RUNTIME_DIR/aklr"
retry pip install -q "ruff==0.15.12"
retry pip install -q -e "$KERNELFORGE"

echo "== the model answers"
claude --version
model_answers() { timeout 120 claude -p "reply ok" --model "$MODEL" | grep -qi ok; }
retry model_answers

echo "== preflight"
[[ $(python -c 'import triton; print(triton.__version__)') == "$image_triton" ]] ||
  { echo "the image's Triton $image_triton changed"; exit 1; }
python - <<'PY'
import torch, aiter
assert torch.version.hip and torch.cuda.is_available(), "no ROCm GPU"
print("cards", torch.cuda.device_count())
import aklr.plugins.aiter.provider.gemm.baseline
PY
python -m kernelforge.cli forge-loop --help > /dev/null
python "$RUNTIME_DIR/aklr/harness/scripts/forge_task" prepare --help > /dev/null
if [[ ,${POD_BACKENDS:-${BACKEND:-flydsl}}, == *,flydsl,* ]]; then
  flydsl_tag=v$(python -c 'import flydsl; print(flydsl.__version__)')
  echo "flydsl $flydsl_tag"
  mkdir -p "$RUNTIME_DIR/review_guide"
  cp "$RUNTIME_DIR/aklr/harness/skills/kernel-optimization-book/flydsl/guides.md" "$RUNTIME_DIR/review_guide/"
  retry curl -sSfL "https://raw.githubusercontent.com/ROCm/FlyDSL/$flydsl_tag/.claude/skills/kernel-code-cleanup/SKILL.md" \
    -o "$RUNTIME_DIR/review_guide/flydsl_code_cleanup.md"
fi
echo "== bootstrap ok"
