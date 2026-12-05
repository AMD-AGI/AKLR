#!/usr/bin/env bash
# Once per batch, before any campaign and any model spend: installs what a campaign needs and checks that
# it works. Exit non-zero: the batch ends at stage `bootstrap` and starts no campaign. Every download and
# the model's first answer go through `retry` (retry.sh): a remote that fails once does not end the batch.
# Env: B (the batch's directory), REPOSITORY (the batch's, `<owner>/<name>`), MAIN_SHA, HYPERLOOM_SHA,
# CLAUDE_VERSION, MODEL, CARDS (how many cards the batch uses), and the ANTHROPIC_* variables.
set -euo pipefail
# shellcheck disable=SC1091
source "$(dirname "$0")/retry.sh"
export HOME=$B/home
mkdir -p "$HOME"

echo "== Claude Code $CLAUDE_VERSION, and the model answers"
install_claude() { curl -fsSL https://claude.ai/install.sh | bash -s "$CLAUDE_VERSION"; }
retry install_claude
export PATH=$HOME/.local/bin:$PATH
claude --version
model_answers() { timeout 120 claude -p "reply ok" --model "$MODEL" | grep -qi ok; }
retry model_answers

echo "== $REPOSITORY at $MAIN_SHA, KernelForge at $HYPERLOOM_SHA"
clone_aklr() { rm -rf "$B/aklr" && git clone -q "https://github.com/$REPOSITORY.git" "$B/aklr"; }
retry clone_aklr
git -C "$B/aklr" checkout -q "$MAIN_SHA"
# The baseline AITER GPU CI installs for this commit.
AITER_SHA=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["aiter"])' "$B/aklr/stack.json")
mkdir -p "$B/hl" && git -C "$B/hl" init -q
retry git -C "$B/hl" fetch -q --depth=1 https://github.com/AMD-AGI/Hyperloom.git "$HYPERLOOM_SHA"
git -C "$B/hl" checkout -q FETCH_HEAD

echo "== a venv over the image's packages"
# The image's python is itself a venv: --system-site-packages would hide torch, and a plain path line
# would skip the image's editable installs.
image_site=$(python3 -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
python3 -m venv "$B/venv"
venv_site=$("$B/venv/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
echo "import site; site.addsitedir(\"$image_site\")" > "$venv_site/image.pth"
# shellcheck disable=SC1091
source "$B/venv/bin/activate"
image_triton=$(python -c 'import triton; print(triton.__version__)')
image_flydsl=$(python -c 'import flydsl; print(flydsl.__version__)' 2> /dev/null || echo none)
export AITER_USE_SYSTEM_TRITON=1 AITER_JIT_DIR=$B/aiter-jit GPU_ARCHS=gfx950
# As GPU CI installs the baseline (ci.yaml). FlyDSL is never installed here: the baseline AITER refuses
# one older than it was built for, so the batch keeps what the image and this install leave.
retry pip install -q "amd-aiter @ git+https://github.com/ROCm/aiter.git@$AITER_SHA"
retry pip install -q -e "$B/aklr"
retry pip install -q "ruff==0.15.12"
retry pip install -q -e "$B/hl[forge]"

echo "== preflight"
[[ $(python -c 'import triton; print(triton.__version__)') == "$image_triton" ]] ||
  { echo "the image's Triton $image_triton changed"; exit 1; }
python - <<PY
import torch, aiter, flydsl
assert torch.version.hip and torch.cuda.is_available(), "no ROCm GPU"
assert torch.cuda.device_count() >= $CARDS, f"{torch.cuda.device_count()} cards, $CARDS needed"
print("flydsl", flydsl.__version__, "(image: $image_flydsl)", "cards", torch.cuda.device_count())
# What forge_task prepare times against: importing it is where a FlyDSL the baseline refuses shows.
import aklr.plugins.aiter.provider.gemm.baseline  # noqa: F401
PY
python -m kernelforge.cli forge-loop --help > /dev/null
python "$B/aklr/harness/scripts/forge_task" prepare --help > /dev/null
mkdir -p "$B/review_guide"
cp "$B/aklr/harness/skills/kernel-optimization-book/flydsl/guides.md" "$B/review_guide/"
retry curl -sSfL https://raw.githubusercontent.com/ROCm/FlyDSL/v0.3.2/.claude/skills/kernel-code-cleanup/SKILL.md \
  -o "$B/review_guide/flydsl_code_cleanup.md"
echo "== bootstrap ok"
