#!/usr/bin/env bash
set -euo pipefail
state=$(mktemp -d)
cd "$state"
export TMPDIR=$state XDG_CACHE_HOME=$state/cache PYTHONDONTWRITEBYTECODE=1
export AITER_JIT_DIR=$state/aiter FLYDSL_RUNTIME_CACHE_DIR=$state/flydsl TRITON_CACHE_DIR=$state/triton
mkdir claims results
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
  git init -q repo
  cd repo
  git fetch -q --depth=1 "https://github.com/$1.git" "$2"
  git checkout -q --detach "$2"
  python3 -m venv --system-site-packages "$state/venv"
  export PATH=$state/venv/bin:$PATH
  AITER_USE_SYSTEM_TRITON=1 python -m pip install "amd-aiter @ git+https://github.com/ROCm/aiter.git@$3"
  python -m pip install -e .
  verify=harness/automations/shepherd/scripts/book_verify.py
  python "$verify" check --manifest "$state/claims/manifest.json"
  left=$((140 - SECONDS / 60))
  ((left > 0))
  python "$verify" run --manifest "$state/claims/manifest.json" --out "$state/results" --minutes "$left" --run-minutes 30
) > "$state/results/setup.log" 2>&1
