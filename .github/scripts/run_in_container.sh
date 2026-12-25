#!/usr/bin/env bash
# Run evaluate_aiter_plugin.sh in a container on this machine's GPUs. The checkout is copied in, not mounted: the
# container changes nothing on the machine. The reports are copied out, also when the evaluation fails.
#
# Usage: run_in_container.sh <container name> <machine> <arch> <plan directory> <reports directory>
set -euo pipefail

name=$1
machine=$2
arch=$3
plan=$4
reports=$5
# one image for each arch: an image's ROCm runs on the arch it is built for alone
image=$(python3 -c 'import json, sys; print(json.load(open("stack.json"))["aiter_image"][sys.argv[1]])' "$arch")

# People use this machine too. Sharing a GPU with them gives wrong timings, and may break their work.
for file in /sys/class/drm/card*/device/mem_info_vram_used; do
  used=$(($(< "$file") / 1024 ** 2))
  if ((used > 2048)); then
    echo "::error::$file: $used MiB are in use, so someone is on this GPU of $(hostname). Run the job again later."
    exit 1
  fi
done

docker create --name "$name" \
  --device=/dev/kfd --device=/dev/dri --ipc=host --security-opt=seccomp=unconfined --ulimit memlock=-1:-1 \
  --workdir /aklr --entrypoint bash "$image" \
  .github/scripts/evaluate_aiter_plugin.sh "$machine" /tmp/kernels.txt /tmp/comparisons.json /tmp/reports > /dev/null
docker cp --quiet . "$name:/aklr"
docker cp --quiet "$plan/kernels-$arch.txt" "$name:/tmp/kernels.txt"
docker cp --quiet "$plan/comparisons-$machine.json" "$name:/tmp/comparisons.json"

code=0
docker start --attach "$name" || code=$?
mkdir -p "$reports"
docker cp --quiet "$name:/tmp/reports/." "$reports" || code=1
exit "$code"
