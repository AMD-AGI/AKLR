#!/usr/bin/env bash
# validation_job.sh: one AKLR-CI validation job in its stack's image (STACK=aiter|sglang|vllm), run from the checkout.
#   <stack>-prepare (JOB_DEVICE=cpu, no SHARD): when VALIDATE=true, compiles what the stack's GPU job benches into
#     PRECOMPILE_DIR (.github/scripts/bench_cache.py prepare); then the unit tests (TESTS) with coverage.
#   static-validation (JOB_DEVICE=cpu, SHARD=INDEX/COUNT, INDEX from 0): python -m aklr validate --validators
#     sanitize,verify --shard SHARD on VALIDATION_WORKERS workers; when every validation passed and STATIC_TRITON_DIR
#     is set, packs the Triton groups it compiled there (.github/scripts/bench_cache.py static).
#   <stack>-test (JOB_DEVICE=gpu): restores PRECOMPILE_DIR with the shards' artifacts under STATIC_TRITON_DIR, when
#     set (.github/scripts/bench_cache.py restore), then bench. bench_cache.py reads STACK, IMAGE, BASE and
#     GPU_ARCHS as its defaults, and in static SHARD, GITHUB_RUN_ID and GITHUB_RUN_ATTEMPT.
# Each validation writes its report to $REPORTS/report (the stack's plugins, or aklr/plugins/aiter in the
# aiter image) or $REPORTS/check (aklr/plugins/aiter in the sglang and vllm images), and a few lines to
# $REPORTS/summary.md for the job summary. REPORTS defaults to $RUNNER_TEMP/gpu-reports, read here: in a
# job container ${{ runner.temp }} is the host's path.
# shellcheck disable=SC2153 # the workflow passes STACK, TESTS, PLUGINS and the rest
set -euo pipefail
: "${JOB_DEVICE:?}" "${STACK:?}"
shard=${SHARD:-}
case $JOB_DEVICE/${shard:+shard} in
  cpu/shard) : "${VALIDATION_WORKERS:?}" ;;
  cpu/) : "${TESTS:?}" ;;
  gpu/) ;;
  *) echo "::error::JOB_DEVICE=$JOB_DEVICE with SHARD='$shard': a shard runs on cpu, and the device is cpu or gpu"; exit 1 ;;
esac
# Only the aiter image installs the baseline AITER; the sglang and vllm images keep theirs.
case $STACK/${AKLR_BASELINE_AITER:+baseline} in
  aiter/baseline | sglang/ | vllm/) ;;
  *) echo "::error::STACK=$STACK with AKLR_BASELINE_AITER='${AKLR_BASELINE_AITER:-}': only aiter installs a baseline AITER, and it must"; exit 1 ;;
esac
[[ -n $shard || ${VALIDATE:-} != true ]] || : "${PRECOMPILE_DIR:?}"

export PYTHONDONTWRITEBYTECODE=1
git config --global --add safe.directory '*'
checkout=$(git rev-parse --show-toplevel)
reports=$(realpath -m "${REPORTS:-${RUNNER_TEMP:?}/gpu-reports}")
precompile=${PRECOMPILE_DIR:+$(realpath -m "$PRECOMPILE_DIR")}
static_triton=${STATIC_TRITON_DIR:+$(realpath -m "$STATIC_TRITON_DIR")}
# Validation counts an untracked file as a change: reports and artifacts stay out of the checkout.
for directory in "$reports" ${precompile:+"$precompile"} ${static_triton:+"$static_triton"}; do
  [[ $directory/ != "$checkout"/* ]] || { echo "::error::$directory is inside the checkout $checkout"; exit 1; }
done

state=$(mktemp -d)
# The same path in the prepare and the bench job: compiled entries that record where they were built
# (Triton's group files, AKLR's build.ninja) stay valid. A fresh container starts without it.
cache=$(realpath -m "${BENCH_CACHE_DIR:-/tmp/aklr-bench-cache}")
if [[ -e $cache && -n $(ls -A "$cache") ]]; then
  echo "::error::$cache is not empty: this stage needs a fresh container"
  exit 1
fi
mkdir -p "$reports/test-reports" "$cache"

# bench_cache.py packs and restores these same directories of $cache (its CACHES).
export FLYDSL_RUNTIME_CACHE_DIR=$cache/flydsl-runtime FLYDSL_AUTOTUNE_CACHE_DIR=$cache/flydsl-autotune \
  TRITON_CACHE_DIR=$cache/triton XDG_CACHE_HOME=$cache/xdg AKLR_KERNEL_CACHE_DIR=$cache/aklr-kernels \
  TILELANG_CACHE_DIR=$cache/tilelang TVM_FFI_CACHE_DIR=$cache/tvm-ffi AITER_ROOT_DIR=$cache/aiter-root
# Bench task directories need a local disk (peak len(devices) × 16 GiB): flock, atomic renames, real free space.
export TMPDIR=$state

case $JOB_DEVICE in
  cpu)
    [[ ! -e /dev/kfd ]] || { echo '::error::The CPU validation job can see the GPU driver'; exit 1; }
    python3 -c 'import torch; assert torch.cuda.device_count() == 0, "a GPU is visible"'
    # AITER JIT-builds on import, for the arch it asks rocminfo for unless GPU_ARCHS names one: here
    # there is none to ask. gfx950 is the GPU jobs' arch (MI355X); the bench restores only for it.
    export GPU_ARCHS=gfx950
    ;;
  gpu)
    # AITER JIT-builds for these archs.
    GPU_ARCHS=$(python3 -c 'import torch; assert torch.version.hip and torch.cuda.is_available(), "no ROCm GPU"; print(";".join(sorted({torch.cuda.get_device_properties(i).gcnArchName.split(":")[0] for i in range(torch.cuda.device_count())})))')
    echo "🔧 GPU_ARCHS=$GPU_ARCHS"
    export GPU_ARCHS
    ;;
esac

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
else
  echo '::group::Install AKLR'
  python3 -m pip install -e .
fi
echo '::endgroup::'

# FlyDSL records up to FLYDSL_DEBUG_MAX_LOC_DEPTH (default 5) Python frames as the location of each op it traces,
# on a cache hit too; 1 keeps the op's own line and the kernel's, and takes about a tenth off the trace time. Its
# cache keys and compiled kernels carry no locations. The artifact binding hashes every FLYDSL_* variable, so the
# precompile, a static shard's validation and pack, the restore and the bench get the same value; any
# FLYDSL_DEBUG_*, FLYDSL_DUMP_* or FLYDSL_KTRACE_* variable set (an empty one too) leaves FlyDSL's settings as given.
flydsl_env=()
if [[ ${VALIDATE:-} == true && -z ${!FLYDSL_DEBUG_*}${!FLYDSL_DUMP_*}${!FLYDSL_KTRACE_*} ]]; then
  flydsl_env=(FLYDSL_DEBUG_MAX_LOC_DEPTH=1)
fi

# Before anything imports AITER: the import builds AITER's core module into the jit directory, which restore
# fills from the CPU job (and refuses to fill when the module is there already).
if [[ $JOB_DEVICE == gpu && ${VALIDATE:-} == true ]]; then
  echo '::group::Restore the CPU precompile'
  restored=0
  env "${flydsl_env[@]}" python3 .github/scripts/bench_cache.py restore --cache-dir "$cache" \
    --artifact-dir "$precompile" ${static_triton:+--static-triton-dir "$static_triton"} \
    --summary "$reports/summary.md" || restored=$?
  echo '::endgroup::'
  if [[ $restored != 0 ]]; then
    echo "::error::The CPU precompile was not restored (exit $restored); nothing was benched"
    exit "$restored"
  fi
fi

if [[ -n ${AKLR_BASELINE_AITER:-} ]]; then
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
fi

if [[ $JOB_DEVICE == cpu && -z $shard ]]; then
  # Before the tests: in the sglang and vllm images prepare packs the AITER modules the precompile
  # adds to the image's jit directory, and the tests may import AITER, which builds there too.
  precompiled=0
  if [[ ${VALIDATE:-} == true ]]; then
    echo '::group::Compile the GPU job'"'"'s bench on CPU'
    env "${flydsl_env[@]}" python3 .github/scripts/bench_cache.py prepare --cache-dir "$cache" \
      --artifact-dir "$precompile" --summary "$reports/summary.md" || precompiled=$?
    echo '::endgroup::'
    [[ $precompiled == 0 ]] || echo "::error::The CPU precompile failed (exit $precompiled); the GPU job cannot start"
  fi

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
  # The coverage of failed tests is reported too; validation is not covered.
  unset COVERAGE_PROCESS_START
  python3 -m coverage combine --append "$state"
  cp "$COVERAGE_FILE" "$reports/coverage_data_$STACK"
  [[ $tests == 0 ]] || { echo "::error::Unit tests failed (exit $tests)"; exit "$tests"; }
  exit "$precompiled"
fi

[[ ${VALIDATE:-} == true ]] || exit 0
# The exit code is the conclusion; report.md's first line says which failure.
flags=(${BASE:+--base "$BASE"})
check_flags=()
if [[ -n $shard ]]; then
  echo '::group::Install validation tools'
  bash .github/scripts/install_validation_deps.sh "$state/validation-deps"
  export PATH=$state/validation-deps/bin:$PATH
  echo '::endgroup::'
  # sanitize and verify of this shard's share; an empty share still writes its report.
  validate=(env "${flydsl_env[@]}" python3 -m aklr validate --validators 'sanitize,verify'
    --workers "$VALIDATION_WORKERS" --shard "$shard" "${flags[@]}")
else
  validate=(env "${flydsl_env[@]}" python3 -m aklr validate "${flags[@]}" --validators bench)
  check_flags+=(--no-timing)
fi

# summarize <report directory> <artifact>: a few lines for the job summary, which takes at most 1 MiB
# a step; the artifact holds the whole report. Fails when the report lacks report.json or report.md.
summarize() {
  if [[ ! -f $1/report.json || ! -f $1/report.md ]]; then
    echo "::error::$2: validation wrote no complete report (report.json and report.md) to $1"
    printf "\n\`%s\`: no complete report; the job log says why\n" "$2" >> "$reports/summary.md"
    return 1
  fi
  python3 - "$@" >> "$reports/summary.md" <<'PY' || true
import json
import statistics
import sys
from pathlib import Path

directory, artifact = Path(sys.argv[1]), sys.argv[2]
try:
    report = json.loads((directory / "report.json").read_text(encoding="utf-8"))
    conclusion = (directory / "report.md").read_text(encoding="utf-8").splitlines()[0].lstrip("# ")
except (OSError, ValueError, IndexError) as error:
    print(f"\n`{artifact}`: no report ({type(error).__name__}); the job log says why\n")
    sys.exit()
print(f"\n**{conclusion}** · artifact `{artifact}` · head `{report['head_sha'][:12]}`\n")
print("| validator | status | findings | elapsed seconds |")
print("| --- | --- | --- | --- |")
busy = None
for validator in report["validators"]:
    elapsed = validator.get("elapsed_secs")
    elapsed = "-" if elapsed is None else f"{elapsed:.1f}"
    print(f"| {validator['name']} | {validator['status']} | {len(validator.get('findings') or [])} | {elapsed} |")
    busy = (validator.get("gpu_utilization") or {}).get("busy_percent") or busy
if busy:
    print(f"\nGPU busy {statistics.fmean(busy.values()):.1f}% on average over {len(busy)} devices")
PY
}

# pack_static: once every validation of a shard passed, the Triton groups it compiled, for the GPU jobs.
pack_static() {
  [[ -n $shard && -n $static_triton ]] || return 0
  echo '::group::Pack the Triton groups the shard compiled'
  local packed=0
  env "${flydsl_env[@]}" python3 .github/scripts/bench_cache.py static --cache-dir "$cache" \
    --artifact-dir "$static_triton" --summary "$reports/summary.md" || packed=$?
  echo '::endgroup::'
  [[ $packed == 0 ]] || echo "::error::The shard's Triton groups were not packed (exit $packed)"
  return "$packed"
}

if [[ $STACK == aiter ]]; then
  echo '::group::Validate aklr/plugins/aiter'
  code=0
  "${validate[@]}" --under aklr/plugins/aiter --out "$reports/report" || code=$?
  echo '::endgroup::'
  summarize "$reports/report" "${REPORT_ARTIFACT:-}" || code=$((code ? code : 1))
  [[ $code != 0 ]] || pack_static || code=$?
  exit "$code"
fi
: "${PLUGINS:?}"
echo "::group::Validate plugins ($PLUGINS), check aklr/plugins/aiter"
plugins=0 ops=0
# shellcheck disable=SC2086 # PLUGINS is a list of flags
"${validate[@]}" $PLUGINS --out "$reports/report" \
  2>&1 | tee "$state/report.log" || plugins=$?
"${validate[@]}" --under aklr/plugins/aiter "${check_flags[@]}" \
  --out "$reports/check" 2>&1 | tee "$state/check.log" || ops=$?
echo '::endgroup::'
summarize "$reports/report" "${REPORT_ARTIFACT:-}" || plugins=$((plugins ? plugins : 1))
summarize "$reports/check" "${CHECK_ARTIFACT:-}" || ops=$((ops ? ops : 1))
# The log ends with the second validation's conclusion: repeat what failed in each.
failures() { # <exit code> <what was validated> <its log>
  [[ $1 != 0 ]] || return 0
  echo "::error::Validation of $2 failed (exit $1)"
  grep -E '^\[[0-9:]+\] [a-z_]+: (failed|aborted|  )|^validation ' "$3" || true
}
failures "$plugins" "plugins ($PLUGINS)" "$state/report.log"
failures "$ops" "aklr/plugins/aiter (${check_flags[*]:-sanitize, verify})" "$state/check.log"
code=$((plugins ? plugins : ops))
[[ $code != 0 ]] || pack_static || code=$?
exit "$code"
