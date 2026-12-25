#!/usr/bin/env bash
set -euo pipefail
if [[ -n ${4:-} ]]; then
  state=$4
  mkdir -m 700 "$state"
else
  state=$(mktemp -d)
fi
cd "$state"
export TMPDIR=$state HOME=$state/home XDG_CACHE_HOME=$state/cache PYTHONDONTWRITEBYTECODE=1
export AITER_ROOT_DIR=$state/aiter-root
export AITER_JIT_DIR=$state/aiter FLYDSL_RUNTIME_CACHE_DIR=$state/flydsl TRITON_CACHE_DIR=$state/triton
mkdir claims results home aiter-root
finish() {
  local code=$?
  cd "$state/results"
  if ((code)); then tail -c 2000 setup.log >&2; fi
  if [[ -s results.json ]]; then tar -czf - -- results.json ./*.log; fi
  exit "$code"
}
trap finish EXIT
(
  tar -xzf - -C claims
  echo "image python $(command -v python3)"
  image_site=$(python3 -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
  image_triton=$(python3 -c 'import triton; print(triton.__version__)')
  python3 -m venv "$state/venv"
  venv_site=$("$state/venv/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
  echo "import site; site.addsitedir(\"$image_site\")" > "$venv_site/image.pth"
  export VIRTUAL_ENV=$state/venv PATH=$state/venv/bin:$PATH
  python - <<'PY'
import torch
assert torch.version.hip and torch.cuda.is_available(), "no ROCm GPU"
cards = torch.cuda.device_count()
assert cards >= 8, f"{cards} GPUs visible, the claims run on GPUs 0-7"
print("cards", cards)
PY
  git init -q repo
  cd repo
  git fetch -q --depth=1 "https://github.com/$1.git" "$2"
  git checkout -q --detach "$2"
  AITER_USE_SYSTEM_TRITON=1 python -m pip install "amd-aiter @ git+https://github.com/ROCm/aiter.git@$3"
  python -m pip install -e .
  [[ $(python -c 'import triton; print(triton.__version__)') == "$image_triton" ]] ||
    { echo "the image's Triton $image_triton changed"; exit 1; }
  python -c 'import aiter'
  python -c 'import aklr.core.utils.testing'
  verify=harness/automations/shepherd/scripts/book_verify.py
  python "$verify" check --manifest "$state/claims/manifest.json"
  left=$((140 - SECONDS / 60))
  ((left > 0))
  python "$verify" run --manifest "$state/claims/manifest.json" --out "$state/results" --minutes "$left" --run-minutes 30
) > "$state/results/setup.log" 2>&1
