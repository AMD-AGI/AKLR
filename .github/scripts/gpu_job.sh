#!/usr/bin/env bash
set -euo pipefail

if [[ -n ${JOB_DEVICE:-} ]]; then
  export PASS_ENV="JOB_DEVICE STACK IMAGE BASE TESTS VALIDATE VALIDATION_WORKERS AKLR_BASELINE_AITER REPORT_ARTIFACT CHECK_ARTIFACT PYTHONDONTWRITEBYTECODE"
fi

# Use the same test body and report locations for both execution backends.
case ${AKLR_GPU_RUNNER:-aklr-safe} in
  aklr-safe) exec python3 .github/scripts/safe_job.py "$@" ;;
  aklr-gpu) ;;
  *) echo '::error::AKLR_GPU_RUNNER must be aklr-safe or aklr-gpu'; exit 1 ;;
esac

name=aklr-ci-$GITHUB_RUN_ID-$GITHUB_RUN_ATTEMPT-$GITHUB_JOB${JOB_DEVICE:+-$JOB_DEVICE}

if [[ ${1:-} == delete ]]; then
  # An earlier checkout/setup failure may have left no container.
  if docker container inspect "$name" > /dev/null 2>&1; then
    docker rm --force "$name"
  fi
  exit
fi

script=${1:?usage: gpu_job.sh <script> | delete}
[[ -f $script ]]
: "${IMAGE:?}" "${TIMEOUT_MINUTES:?}"
[[ $TIMEOUT_MINUTES =~ ^[1-9][0-9]*$ ]]

# Pass only the variables the test body needs, as on SaFE. Do not inherit host credentials.
pass_env=()
read -r -a variables <<< "${PASS_ENV:-}"
for variable in "${variables[@]}"; do
  [[ $variable =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]]
  [[ ! -v $variable ]] || pass_env+=(--env "$variable=${!variable}")
done

devices=(--device=/dev/kfd --device=/dev/dri --ipc=host)
work=/tmp/aklr-src
reports=$RUNNER_TEMP/gpu-reports
cache=/tmp/aklr-validation/precompile
if [[ -n ${JOB_DEVICE:-} ]]; then
  work=/tmp/aklr-validation/src
  reports=$RUNNER_TEMP/$JOB_DEVICE-reports
  pass_env+=(--env "PRECOMPILE_DIR=$cache")
  if [[ $JOB_DEVICE == cpu ]]; then
    devices=(--shm-size=64g)
  fi
fi

docker create --name "$name" "${devices[@]}" \
  --security-opt=seccomp=unconfined --ulimit memlock=-1:-1 \
  --workdir "$work" --env REPORTS=/tmp/aklr-reports \
  --env "TIMEOUT_MINUTES=$TIMEOUT_MINUTES" "${pass_env[@]}" \
  --entrypoint bash "$IMAGE" -ec \
  'mkdir -p "$REPORTS"; exec timeout --signal=TERM --kill-after=60s "${TIMEOUT_MINUTES}m" bash /tmp/aklr-job.sh'

# Copy into the container so editable installs, JIT and tests do not change the host checkout.
# The checkout includes its Git history, used to select the validation range.
docker cp "$GITHUB_WORKSPACE/." "$name:$work"
docker cp "$script" "$name:/tmp/aklr-job.sh"

if [[ ${JOB_DEVICE:-} == gpu ]]; then
  docker cp "$RUNNER_TEMP/precompile" "$name:$cache"
  if [[ -n ${AKLR_BASELINE_AITER:-} ]]; then
    docker cp "$RUNNER_TEMP/cpu-reports/baseline.tar.gz" "$name:$cache/"
  fi
fi

# docker start's status is not the workload exit status; inspect it explicitly.
status=0
docker start --attach "$name" || status=$?
exit_code=$(docker inspect --format '{{.State.ExitCode}}' "$name")
mkdir -p "$reports"
# Preserve reports from failing tests too; missing reports must fail a successful workload.
docker cp "$name:/tmp/aklr-reports/." "$reports/" || status=1
if [[ $exit_code != 0 ]]; then
  exit "$exit_code"
fi
if [[ ${JOB_DEVICE:-} == cpu && ${VALIDATE:-} == true && $status == 0 ]]; then
  docker cp "$name:$cache" "$RUNNER_TEMP/precompile"
fi
exit "$status"
