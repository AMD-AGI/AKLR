# shellcheck shell=sh
# One runner in a pod of its own: it takes one campaign with the one-time registration, and the pod ends
# with it. launcher.py provision puts JIT_FILE='/etc/secrets/<secret>/jitconfig', the file of the SaFE secret
# that holds the registration, before these lines and gives the whole to SaFE as the pod's entry point.
# The pod is the campaign's image and runs as root; the image's environment stays as it is, since its
# Python and ROCm are found through it. SaFE may run this with sh, not bash.
set -u
RUNNER_VERSION=2.338.2
RUNNER_SHA256=baebf204307bac6193480852732f0aba2ae97b6c5597c244f4d5558390147c40

# A mounted secret is readable by anyone: its directory's parent becomes root's alone before anything else
# runs, so the campaign, run later without privileges, cannot read the registration. No runner otherwise.
secrets_dir=$(dirname "$(dirname "${JIT_FILE:?}")")
if ! chmod 700 "$secrets_dir" || [ "$(stat -c '%u %a' "$secrets_dir")" != "$(id -u) 700" ]; then
  echo "the runner's secret could not be kept to root"
  exit 1
fi
if ! registration=$(cat "$JIT_FILE") || [ -z "$registration" ]; then
  echo "the runner's secret holds no registration"
  exit 1
fi

runner_home=$(mktemp -d "${TMPDIR:-/tmp}/shepherd-runner.XXXXXX") && cd "$runner_home" || exit 1
if ! curl -fsSL --retry 3 -o runner.tgz \
  "https://github.com/actions/runner/releases/download/v$RUNNER_VERSION/actions-runner-linux-x64-$RUNNER_VERSION.tar.gz" ||
  ! echo "$RUNNER_SHA256  runner.tgz" | sha256sum -c --quiet -; then
  echo "the runner could not be downloaded"
  exit 1
fi
tar --no-same-owner -xzf runner.tgz && rm runner.tgz || exit 1
# Without RUNNER_ALLOW_RUNASROOT the runner refuses root, and ends with 0.
HOME=$runner_home RUNNER_ALLOW_RUNASROOT=1 ACTIONS_RUNNER_INPUT_JITCONFIG=$registration exec ./run.sh
