# shellcheck shell=sh
# One runner in a pod of its own: it takes one campaign with the one-time registration, and the pod ends
# with it. The autoscaler puts REGISTRATION='<the registration>' before these lines and gives the whole to
# SaFE as the pod's entry point. The pod is the campaign's image and runs as root; the image's environment
# stays as it is, since its Python and ROCm are found through it. SaFE may run this with sh, not bash.
set -u
RUNNER_VERSION=2.338.2
RUNNER_SHA256=baebf204307bac6193480852732f0aba2ae97b6c5597c244f4d5558390147c40

home=$(mktemp -d "${TMPDIR:-/tmp}/shepherd-runner.XXXXXX") && cd "$home" || exit 1
if ! curl -fsSL --retry 3 -o runner.tgz \
  "https://github.com/actions/runner/releases/download/v$RUNNER_VERSION/actions-runner-linux-x64-$RUNNER_VERSION.tar.gz" ||
  ! echo "$RUNNER_SHA256  runner.tgz" | sha256sum -c --quiet -; then
  echo "the runner could not be downloaded"
  exit 1
fi
tar --no-same-owner -xzf runner.tgz && rm runner.tgz || exit 1
# Without RUNNER_ALLOW_RUNASROOT the runner refuses root, and ends with 0.
HOME=$home RUNNER_ALLOW_RUNASROOT=1 ACTIONS_RUNNER_INPUT_JITCONFIG=${REGISTRATION:?} exec ./run.sh
