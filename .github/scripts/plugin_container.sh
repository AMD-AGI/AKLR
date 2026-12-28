#!/usr/bin/env bash
# Build AKLR's wheel with a plugin's kernels compiled ahead, or evaluate the kernels as that wheel installs them. Run
# both in a container of the image that stack.json names for the plugin: a kernel compiled ahead is used only with
# the versions it was compiled with. The aiter plugin is evaluated against the aiter that stack.json names, which this
# installs, the others against what their image has.
#
# Usage: plugin_container.sh build <plugin> <machine> <plan directory> <wheel directory>
#        plugin_container.sh evaluate <plugin> <machine> <plan directory> <wheel directory> <reports directory>
set -euo pipefail
shopt -s nullglob

command=$1
plugin=$2
machine=$3
kernels=$(realpath "$4")/kernels-$machine.txt
comparisons=$(realpath "$4")/comparisons-$machine.json
mkdir -p "$5"
wheels=$(realpath "$5")
checkout=$PWD
mapfile -t files < "$kernels"

# Import aklr as installed: python3 -m and python3 -c look into the current directory first, and the checkout has an
# aklr too.
elsewhere=$(mktemp -d)

# GitHub's HOME is a directory of the machine, which would keep the kernels compiled for the next job. /root will not
# do: some runners do not run the container as root.
HOME=$(mktemp -d)
export HOME

print_versions() {
  (cd "$elsewhere" && python3 - "$plugin" << 'PY'
import sys
from importlib.metadata import version

import torch
import triton

print("torch", torch.__version__, "triton", triton.__version__, end=" ")
if sys.argv[1] == "vllm":
    print("vllm", version("vllm"), "aiter", version("amd-aiter"), end=" ")
PY
  )
}

# Install AKLR, given as pip takes it, with nothing that the image has replaced by another version.
install() {
  local before after aiter
  before=$(print_versions)
  if [[ $plugin == aiter ]]; then
    aiter=$(python3 -c 'import json; print(json.load(open("stack.json"))["aiter"])')
    # without it aiter's setup.py replaces the image's Triton by the one it pins
    AITER_USE_SYSTEM_TRITON=1 python3 -m pip install "amd-aiter @ git+https://github.com/ROCm/aiter.git@$aiter"
  fi
  python3 -m pip install "$@"
  after=$(print_versions)
  [[ $after == "$before" ]] || { echo "::error::the image's $before became $after"; exit 1; }
  echo "$after"
  [[ $plugin == aiter ]] || return 0
  # the image has an aiter of its own: the one imported must be the one just installed
  (cd "$elsewhere" && AITER_COMMIT=$aiter python3 - << 'PY'
import json
import os
from importlib.metadata import distribution
from pathlib import Path

import aiter

installed = distribution("amd-aiter")
expected = Path(installed.locate_file("aiter/__init__.py")).resolve()
assert Path(aiter.__file__).resolve() == expected, f"aiter is imported from {aiter.__file__}, not {expected}"
commit = json.loads(installed.read_text("direct_url.json"))["vcs_info"]["commit_id"]
assert commit == os.environ["AITER_COMMIT"], f"aiter is at {commit}"
print("aiter", installed.version, "at", expected)
PY
  )
}

build() {
  local arch
  arch=$(basename "$(dirname "${files[0]}")")
  echo '::group::Install AKLR'
  install -e .
  echo '::endgroup::'

  echo "::group::Compile ${#files[@]} kernels ahead for $arch, those that can be"
  rm -rf aklr/data/aot
  AKLR_LOG_LEVEL=INFO python3 -m aklr build --arch "$arch" --kernels "${files[@]}"
  cat "aklr/data/aot/$arch/manifest.json"
  python3 .github/scripts/plugin_ci.py list-ahead "$kernels" > "$wheels/ahead.txt"
  echo '::endgroup::'

  echo '::group::Build the wheel'
  python3 -m pip wheel . --no-deps --wheel-dir "$wheels"
  echo '::endgroup::'
  echo "$(wc -l < "$wheels/ahead.txt") of ${#files[@]} kernels are compiled ahead in" "$wheels"/*.whl
}

evaluate() {
  local reports=$1 code=0 file used installed
  mkdir -p "$reports/results"
  reports=$(realpath "$reports")

  # People use this machine too. Sharing a GPU with them gives wrong timings, and may break their work.
  for file in /sys/class/drm/card*/device/mem_info_vram_used; do
    used=$(($(< "$file") / 1024 ** 2))
    if ((used > 2048)); then
      echo "::error::$file: $used MiB are in use, so someone is on this GPU. Run the job again later."
      exit 1
    fi
  done

  echo '::group::Install the wheel'
  install "$wheels"/*.whl
  cd "$elsewhere"
  installed=$(python3 -c 'import aklr; print(next(iter(aklr.__path__)))')
  installed=$(realpath "$installed/..")
  [[ $installed != "$checkout" ]] || { echo '::error::aklr is imported from the checkout, not the wheel'; exit 1; }
  MACHINE=$machine python3 - << 'PY'
import os

from aklr.core.platform.device import machine

assert machine(0) == os.environ["MACHINE"], f"the runner is to have {os.environ['MACHINE']}, it has {machine(0)}"
PY
  echo '::endgroup::'

  if [[ $plugin == vllm ]]; then
    echo '::group::Check that vLLM takes the plugin'
    python3 -m aklr check 2>&1 | tee "$reports/check.log" || code=$?
    echo '::endgroup::'
  fi

  echo "::group::Evaluate ${#files[@]} kernels on $machine"
  # at INFO the log tells which kernels were loaded as compiled ahead, which summarize looks for
  AKLR_LOG_LEVEL=INFO python3 -m aklr evaluate --repeats 3 --out "$reports/results" \
    --kernels "${files[@]/#/$installed/}" 2>&1 | tee "$reports/evaluate.log" || code=$?
  echo '::endgroup::'

  cd "$checkout"
  python3 .github/scripts/plugin_ci.py summarize "$plugin" "$machine" "$comparisons" "$wheels/ahead.txt" \
    "$reports/results" "$reports/evaluate.log" > "$reports/summary.md" || code=$?
  exit "$code"
}

case $command in
  build) build ;;
  evaluate) evaluate "$6" ;;
  *) echo "no command $command: build or evaluate" >&2; exit 2 ;;
esac
