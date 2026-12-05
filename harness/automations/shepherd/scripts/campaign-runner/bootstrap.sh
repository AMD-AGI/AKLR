#!/usr/bin/env bash
# Before a batch's campaigns and any model spend: installs what a campaign needs and checks that it works.
# Exit non-zero: the batch ends at stage `bootstrap` and starts no campaign. Every download and the model's
# first answer go through `retry` (retry.sh): a remote that fails once does not end the batch.
# $B is the request's folder, which its batches share. The install (Claude Code, the venv, the baseline AITER,
# KernelForge) is made once for what it is made of, `$B/install.key`: a later batch of the request, or the same
# batch on another node, only moves the repository to its MAIN_SHA and runs the preflight.
# Env: B, REPOSITORY (the batch's, `<owner>/<name>`), MAIN_SHA, HYPERLOOM_SHA, CLAUDE_VERSION, MODEL, CARDS (how
# many cards the batch uses), SHEPHERD_IMAGE (the container's image), and the ANTHROPIC_* variables.
set -euo pipefail
# shellcheck disable=SC1091
source "$(dirname "$0")/retry.sh"
export HOME=$B/home
mkdir -p "$HOME"

echo "== $REPOSITORY at $MAIN_SHA"
clone_aklr() { rm -rf "$B/aklr" && git clone -q "https://github.com/$REPOSITORY.git" "$B/aklr"; }
fetch_aklr() { git -C "$B/aklr" fetch -q "https://github.com/$REPOSITORY.git" "$MAIN_SHA"; }
if [[ -d $B/aklr/.git ]]; then
  retry fetch_aklr
else
  retry clone_aklr
fi
git -C "$B/aklr" checkout -q --force "$MAIN_SHA"
# The baseline AITER GPU CI installs for this commit.
AITER_SHA=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["aiter"])' "$B/aklr/stack.json")
export AITER_USE_SYSTEM_TRITON=1 AITER_JIT_DIR=$B/aiter-jit GPU_ARCHS=gfx950
export PATH=$HOME/.local/bin:$PATH

key="claude $CLAUDE_VERSION hyperloom $HYPERLOOM_SHA aiter $AITER_SHA image ${SHEPHERD_IMAGE:-}"
if [[ $(cat "$B/install.key" 2> /dev/null) == "$key" ]]; then
  echo "install kept ($key)"
  # shellcheck disable=SC1091
  source "$B/venv/bin/activate"
else
  echo "install made ($key)"
  rm -rf "$B/install.key" "$B/venv" "$B/hl" "$B/aiter-jit"
  echo "== Claude Code $CLAUDE_VERSION"
  install_claude() { curl -fsSL https://claude.ai/install.sh | bash -s "$CLAUDE_VERSION"; }
  retry install_claude

  echo "== KernelForge at $HYPERLOOM_SHA"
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
  image_triton=$(python3 -c 'import triton; print(triton.__version__)')
  image_flydsl=$(python3 -c 'import flydsl; print(flydsl.__version__)' 2> /dev/null || echo none)
  # shellcheck disable=SC1091
  source "$B/venv/bin/activate"
  # As GPU CI installs the baseline (ci.yaml). FlyDSL is never installed here: the baseline AITER refuses
  # one older than it was built for, so the batch keeps what the image and this install leave.
  retry pip install -q "amd-aiter @ git+https://github.com/ROCm/aiter.git@$AITER_SHA"
  retry pip install -q -e "$B/aklr"
  retry pip install -q "ruff==0.15.12"
  retry pip install -q -e "$B/hl[forge]"
  echo "triton $image_triton flydsl $image_flydsl" > "$B/install.image"
  echo "$key" > "$B/install.key"
fi
read -r _ image_triton _ image_flydsl < "$B/install.image"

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
