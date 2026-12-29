#!/usr/bin/env bash
# Evaluate kernels of aklr/plugins/aiter against the aiter that stack.json names, which it installs: run it in a
# container of stack.json's aiter_image.
#
# Usage: evaluate_aiter_plugin.sh <machine> <plan directory> <reports directory>
set -euo pipefail
shopt -s nullglob

machine=$1
kernels=$2/kernels-$1.txt
comparisons=$2/comparisons-$1.json
reports=$3
mkdir -p "$reports/results"

# People use this machine too. Sharing a GPU with them gives wrong timings, and may break their work.
for file in /sys/class/drm/card*/device/mem_info_vram_used; do
  used=$(($(< "$file") / 1024 ** 2))
  if ((used > 2048)); then
    echo "::error::$file: $used MiB are in use, so someone is on this GPU. Run the job again later."
    exit 1
  fi
done

# GitHub's HOME is a directory of the machine, which would keep the kernels compiled for the next job. /root will not
# do: some runners do not run the container as root.
HOME=$(mktemp -d)
export HOME

echo '::group::Install aiter, AKLR and the tool of waitcheck'
bash scripts/install_aiter.sh
# without it, the evaluation leaves out waitcheck
bash scripts/install_rocjitsu.sh "$HOME/tools"
export PATH=$HOME/tools/bin:$PATH
MACHINE=$machine python3 - << 'PY'
import os

from aklr.core.platform.device import machine

assert machine(0) == os.environ["MACHINE"], f"the runner is to have {os.environ['MACHINE']}, it has {machine(0)}"
PY
echo '::endgroup::'

echo "::group::Evaluate $(wc -l < "$kernels") kernels on $machine"
code=0
mapfile -t files < "$kernels"
# all but race, which would keep a GPU waiting for minutes while it runs on the CPU
tasks=static_check,correctness,cudagraph,torch_compile,waitcheck,performance
python3 -m aklr evaluate --tasks "$tasks" --repeats 3 --out "$reports/results" --kernels "${files[@]}" \
  2>&1 | tee "$reports/evaluate.log" || code=$?
echo '::endgroup::'

python3 .github/scripts/aiter_plugin_ci.py summarize "$machine" "$comparisons" "$reports/results" "$reports/evaluate.log" \
  > "$reports/summary.md" || code=$?
exit "$code"
