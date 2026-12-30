#!/usr/bin/env bash
# Set up this machine as a runner of CI's GPU jobs, which each take the whole machine. It runs as a systemd
# service of the user who runs this script, who must be able to use docker.
#
# The registration token is read from stdin and kept nowhere:
#   gh api -X POST repos/AMD-AGI/AKLR/actions/runners/registration-token --jq .token |
#       ssh <machine> bash setup_ci_runner.sh <label>
set -euo pipefail

label=${1:?usage: setup_ci_runner.sh <label>, such as aklr-gpu-mi355x}
read -r token

version=2.339.1
sha256=54f810059f43463d2caf9d57fec2fc04fab8f57fd207c6d77be57ff7f07ba11f
directory=$HOME/$label

docker info > /dev/null
mkdir -m 700 "$directory"
cd "$directory"
curl -fsSL -o runner.tar.gz \
  "https://github.com/actions/runner/releases/download/v$version/actions-runner-linux-x64-$version.tar.gz"
echo "$sha256  runner.tar.gz" | sha256sum --check --quiet
tar -xzf runner.tar.gz
rm runner.tar.gz

# The runner runs this before each job, and the job fails if it does. It is on the machine, so no pull request
# can change it: whatever a workflow says, the machine takes the jobs of main and refactor/main alone, and no fork's.
cat > check_job.sh << 'EOF'
#!/usr/bin/env bash
set -euo pipefail
case $GITHUB_EVENT_NAME in
  pull_request)
    from=$(jq -r '.pull_request.head.repo.full_name + " into " + .pull_request.base.ref' "$GITHUB_EVENT_PATH")
    allowed=("$GITHUB_REPOSITORY into main" "$GITHUB_REPOSITORY into refactor/main")
    ;;
  push | workflow_dispatch)
    from=$GITHUB_REF
    allowed=(refs/heads/main refs/heads/refactor/main)
    ;;
  schedule)  # the benchmarks' scheduled runs, which GitHub starts on the default branch
    from="schedule on $GITHUB_REF"
    allowed=("schedule on refs/heads/main")
    ;;
  *)
    from=$GITHUB_EVENT_NAME
    allowed=(pull_request push workflow_dispatch schedule)
    ;;
esac
for one in "${allowed[@]}"; do
  if [[ $from == "$one" ]]; then
    exit 0
  fi
done
echo "::error::this runner takes no job of: $from. It takes: $(IFS=,; echo "${allowed[*]}")"
exit 1
EOF
chmod +x check_job.sh
echo "ACTIONS_RUNNER_HOOK_JOB_STARTED=$directory/check_job.sh" >> .env

# without the default labels: a job that asks for any self-hosted runner is not for this machine
ACTIONS_RUNNER_INPUT_TOKEN=$token ./config.sh --unattended --url https://github.com/AMD-AGI/AKLR \
  --name "$label-$(hostname -s)" --labels "$label" --no-default-labels

mkdir -p ~/.config/systemd/user
cat > ~/.config/systemd/user/"$label".service << EOF
[Unit]
Description=GitHub Actions runner $label of AMD-AGI/AKLR

[Service]
WorkingDirectory=$directory
ExecStart=$directory/run.sh
Restart=always
RestartSec=10
KillSignal=SIGINT
TimeoutStopSec=5min

[Install]
WantedBy=default.target
EOF
loginctl enable-linger  # the service runs on when the user is not logged in
systemctl --user daemon-reload
systemctl --user enable --now "$label".service
systemctl --user --no-pager status "$label".service
