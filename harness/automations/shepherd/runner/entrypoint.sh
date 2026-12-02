#!/bin/bash
set -euo pipefail

# cgroup v2: a cgroup with processes of its own cannot hand controllers to children, which the inner
# Docker needs for its containers. Move everything into a child first.
sudo sh -c '
  if [ -f /sys/fs/cgroup/cgroup.controllers ]; then
    mkdir -p /sys/fs/cgroup/init
    xargs -rn1 < /sys/fs/cgroup/cgroup.procs > /sys/fs/cgroup/init/cgroup.procs 2> /dev/null || :
    sed -e "s/ / +/g" -e "s/^/+/" < /sys/fs/cgroup/cgroup.controllers > /sys/fs/cgroup/cgroup.subtree_control
  fi
  rm -f /var/run/docker.pid
  dockerd > /var/log/dockerd.log 2>&1 &
'
timeout 60 sh -c 'until docker info > /dev/null 2>&1; do sleep 1; done'

cd /home/runner
if [ ! -f .runner ]; then
  ./config.sh --unattended --replace --url "$RUNNER_URL" --token "$RUNNER_TOKEN" \
    --name "$RUNNER_NAME" --labels "$RUNNER_NAME" --no-default-labels
fi
unset RUNNER_TOKEN
exec ./run.sh
