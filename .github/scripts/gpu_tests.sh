#!/usr/bin/env bash
# The GPU test body: ci.yaml runs it on a GPU node through gpu_job.sh, AKLR Condor CI through condor_checks.py.
set -euo pipefail
: "${REPORTS:?}" "${TESTS:?}"
state=$(mktemp -d)
reports=$REPORTS
cache=$state/cache
mkdir -p "$reports/test-reports" "$cache"

export PYTHONDONTWRITEBYTECODE=1
git config --global --add safe.directory '*'
# AITER JIT-builds for these archs.
GPU_ARCHS=$(python3 -c 'import torch; assert torch.version.hip and torch.cuda.is_available(), "no ROCm GPU"; print(";".join(sorted({torch.cuda.get_device_properties(i).gcnArchName.split(":")[0] for i in range(torch.cuda.device_count())})))')
echo "🔧 GPU_ARCHS=$GPU_ARCHS"
export GPU_ARCHS FLYDSL_RUNTIME_CACHE_DIR=$cache/flydsl-runtime FLYDSL_AUTOTUNE_CACHE_DIR=$cache/flydsl-autotune \
  TRITON_CACHE_DIR=$cache/triton XDG_CACHE_HOME=$cache/xdg AKLR_KERNEL_CACHE_DIR=$cache/aklr-kernels
# Bench task directories need a local disk (peak len(devices) × 16 GiB): flock, atomic renames, real free space.
export TMPDIR=$state

if [[ -n ${AKLR_BASELINE_AITER:-} ]]; then
  echo '::group::Install the baseline AITER and AKLR'
  # Not aiter's default, its site-packages tree.
  export AITER_JIT_DIR=$cache/aiter-jit
  # Keep the image's Triton: otherwise aiter's setup.py swaps in the one it pins.
  image_triton=$(python3 -c 'import torch, triton; print(triton.__version__)')
  AITER_USE_SYSTEM_TRITON=1 python3 -m pip install "amd-aiter @ git+https://github.com/ROCm/aiter.git@$AKLR_BASELINE_AITER"
  python3 -m pip install -e .
  triton=$(python3 -c 'import torch, triton; print(triton.__version__)')
  [[ $triton == "$image_triton" ]] || { echo "::error::The image's Triton $image_triton became $triton"; exit 1; }
  # The aiter Python imports is the one just installed, not the image's copy on sys.path.
  python3 - <<'PY'
import json
import os
from importlib.metadata import distribution, version
from pathlib import Path
import aiter
dist = distribution("amd-aiter")
installed = Path(dist.locate_file("aiter/__init__.py")).resolve()
assert Path(aiter.__file__).resolve() == installed, aiter.__file__
# pip's record of the commit it built: a release tag's version carries none
commit = json.loads(dist.read_text("direct_url.json"))["vcs_info"]["commit_id"]
assert commit == os.environ["AKLR_BASELINE_AITER"], commit
print("amd-aiter", version("amd-aiter"), "at", installed)
PY
else
  echo '::group::Install AKLR'
  python3 -m pip install -e .
fi
echo '::endgroup::'

echo '::group::Enable coverage and test tools'
# Install coverage over any copy the image ships, so pip never has to uninstall it.
python3 -m pip install --ignore-installed --no-deps -r requirements/test.txt
site_packages=$(python3 -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
echo 'import coverage; coverage.process_startup()' > "$site_packages/coverage_subprocess.pth"
export COVERAGE_FILE=$state/.coverage COVERAGE_PROCESS_START=$PWD/pyproject.toml
echo '::endgroup::'

echo "::group::Run unit tests ($TESTS)"
tests=0
# shellcheck disable=SC2086 # TESTS is a list of paths
timeout -k 60s 45m python3 -m coverage run -m pytest -v $TESTS \
  --timeout=600 --timeout-method=thread \
  --junitxml="$reports/test-reports/aklr.xml" \
  2>&1 | tee "$reports/test-reports/aklr.log" || tests=$?
echo '::endgroup::'
# The coverage of failed tests is reported too. From here on its tracer would skew the measurements.
unset COVERAGE_PROCESS_START
python3 -m coverage combine --append "$state"
cp "$COVERAGE_FILE" "$reports/coverage_data_$GITHUB_JOB"
[[ $tests == 0 ]] || { echo "::error::Unit tests failed (exit $tests)"; exit "$tests"; }

[[ ${VALIDATE:-} == true ]] || exit 0
echo '::group::Install validation tools'
bash .github/scripts/install_validation_deps.sh "$state/validation-deps"
export PATH=$state/validation-deps/bin:$PATH
echo '::endgroup::'
# The exit code is the conclusion; report.md's first line says which failure.
flags=(${BASE:+--base "$BASE"})
[[ ${MEASURED_BY_BOT:-} != true ]] || flags+=(--allow-measured-edits)
if [[ -n ${AKLR_BASELINE_AITER:-} ]]; then
  echo '::group::Validate aklr/plugins/aiter'
  python3 -m aklr validate "${flags[@]}" --under aklr/plugins/aiter --out "$reports/validation-report"
else
  : "${PLUGINS:?}"
  echo "::group::Validate plugins ($PLUGINS), check aklr/plugins/aiter"
  plugins=0 ops=0
  # shellcheck disable=SC2086 # PLUGINS is a list of flags
  python3 -m aklr validate "${flags[@]}" $PLUGINS --out "$reports/validation-report" \
    2>&1 | tee "$state/validation-report.log" || plugins=$?
  python3 -m aklr validate "${flags[@]}" --under aklr/plugins/aiter --no-timing --out "$reports/validation-check" \
    2>&1 | tee "$state/validation-check.log" || ops=$?
  echo '::endgroup::'
  # The log ends with the second validation's conclusion: repeat what failed in each.
  failures() { # <exit code> <what was validated> <its log>
    [[ $1 != 0 ]] || return 0
    echo "::error::Validation of $2 failed (exit $1)"
    grep -E '^\[[0-9:]+\] [a-z_]+: (failed|aborted|  )|^validation ' "$3" || true
  }
  failures "$plugins" "plugins ($PLUGINS)" "$state/validation-report.log"
  failures "$ops" 'aklr/plugins/aiter (--no-timing)' "$state/validation-check.log"
  exit $((plugins ? plugins : ops))
fi
