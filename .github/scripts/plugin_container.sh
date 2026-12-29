#!/usr/bin/env bash
# Build AKLR's wheel with the kernels compiled ahead that are used where a plugin is, for every arch, or evaluate a
# plugin's kernels as that wheel installs them. Run both in a container of the image that stack.json names for the
# plugin: a kernel compiled ahead is used only with the versions it was compiled with. The aiter plugin is evaluated
# against the aiter that stack.json names, which this installs, the others against what their image has. Building
# takes no GPU, nor does evaluating by tasks that need none: a job is for a machine if the plan has comparisons for it.
#
# Usage: plugin_container.sh build <plugin> <wheel directory>
#        plugin_container.sh evaluate <plugin> <wheel directory> <job> <plan directory> <reports directory> \
#          <argument of aklr evaluate>...
set -euo pipefail
shopt -s nullglob

command=$1
plugin=$2
mkdir -p "$3"
wheels=$(realpath "$3")
checkout=$PWD
# what the race and waitcheck tasks run. It works in the directory it was built in alone, the same in every container
tools=$checkout/ci-cache/tools
# of a runner aklr-cpu. nproc tells those of its node, unless OMP_NUM_THREADS does
cpus=8

# Import aklr as installed: python3 -m and python3 -c look into the current directory first, and the checkout has an
# aklr too.
elsewhere=$(mktemp -d)

# GitHub's HOME is a directory of the machine, which would keep the kernels compiled for the next job. /root will not
# do: some runners do not run the container as root.
HOME=$(mktemp -d)
export HOME

# setuptools_scm asks git for the version, which refuses a checkout of another user than the container's
export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0='*'

print_versions() {
  (cd "$elsewhere" && python3 - "$plugin" << 'PY'
import sys
from importlib.metadata import version

import torch
import triton

print("torch", torch.__version__, "triton", triton.__version__, end=" ")
if sys.argv[1] != "aiter":
    print(sys.argv[1], version(sys.argv[1]), "aiter", version("amd-aiter"), end=" ")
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
  # the image has an aiter of its own: the one found must be the one just installed. Importing it takes a GPU
  (cd "$elsewhere" && AITER_COMMIT=$aiter python3 - << 'PY'
import json
import os
from importlib.metadata import distribution
from importlib.util import find_spec
from pathlib import Path

installed = distribution("amd-aiter")
expected = Path(installed.locate_file("aiter/__init__.py")).resolve()
found = find_spec("aiter").origin
assert Path(found).resolve() == expected, f"aiter is found at {found}, not {expected}"
commit = json.loads(installed.read_text("direct_url.json"))["vcs_info"]["commit_id"]
assert commit == os.environ["AITER_COMMIT"], f"aiter is at {commit}"
print("aiter", installed.version, "at", expected)
PY
  )
}

# rocjitsu takes a C++ library with std::format, which an image of Ubuntu 22.04 lacks. What runs is given that library.
build_tools() {
  [[ -z $(find "$tools" -maxdepth 2 -name installed 2> /dev/null) ]] || return 0  # the cache's, which is of this script
  local key='https://keyserver.ubuntu.com/pks/lookup?op=get&options=mr&search=0xC8EC952E2A0E1FBDC5090F6A2C277A0A352154E5'
  if ! g++ -std=c++20 -fsyntax-only -x c++ - <<< '#include <format>' 2> /dev/null; then
    curl -fsSL "$key" -o /etc/apt/trusted.gpg.d/toolchain.asc
    echo "deb https://ppa.launchpadcontent.net/ubuntu-toolchain-r/test/ubuntu $(sed -n 's/^VERSION_CODENAME=//p' /etc/os-release) main" \
      > /etc/apt/sources.list.d/toolchain.list
    apt-get update -q
    apt-get install -yq g++-13
    export CC=gcc-13 CXX=g++-13
  fi
  bash scripts/install_rocjitsu.sh "$tools"
  cp -L "$("${CXX:-g++}" -print-file-name=libstdc++.so.6)" "$tools"/rocjitsu-*/lib/
}

build() {
  local plugins arch archs
  export OMP_NUM_THREADS=$cpus
  # aiter's kernels are used in SGLang and vLLM too
  plugins=("aklr/plugins/$plugin")
  [[ $plugin == aiter ]] || plugins+=(aklr/plugins/aiter)
  mapfile -t archs < <(find "${plugins[@]}" -path '*/impls/*/*.json' -printf '%h\n' | xargs -n1 basename | sort -u)

  echo '::group::Install AKLR'
  install -e .
  echo '::endgroup::'

  rm -rf aklr/data/aot
  for arch in "${archs[@]}"; do
    echo "::group::Compile the kernels ahead for $arch, those that can be"
    AKLR_LOG_LEVEL=INFO python3 -m aklr build --arch "$arch" --workers "$(nproc)" --kernels "${plugins[@]}"
    cat "aklr/data/aot/$arch/manifest.json"
    echo '::endgroup::'
  done

  echo "$(find aklr/data/aot -mindepth 2 -maxdepth 2 -type d | wc -l) kernels are compiled ahead, by their code"

  echo '::group::Build the wheel'
  python3 -m pip wheel . --no-deps --wheel-dir "$wheels"
  echo '::endgroup::'

  echo '::group::Build rocjitsu, unless the cache has it'
  build_tools
  tar -C "$tools" -czf "$wheels/tools.tar.gz" .  # an artifact keeps no modes and no links
  echo '::endgroup::'
}

evaluate() {
  local job=$1 plan reports=$3 machine='' code=0 file files used installed
  plan=$(realpath "$2")
  mapfile -t files < "$plan/kernels-$job.txt"
  [[ ! -f $plan/comparisons-$job.json ]] || machine=$job
  [[ -n $machine ]] || export OMP_NUM_THREADS=$cpus
  shift 3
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
  [[ -z $machine ]] || MACHINE=$machine python3 - << 'PY'
import os

from aklr.core.platform.device import machine

assert machine(0) == os.environ["MACHINE"], f"the runner is to have {os.environ['MACHINE']}, it has {machine(0)}"
PY
  mkdir -p "$tools"
  tar -C "$tools" -xzf "$wheels/tools.tar.gz"
  (cd "$checkout" && bash scripts/install_rocjitsu.sh "$tools")
  export PATH=$tools/bin:$PATH
  python3 -c 'import rocjitsu'
  echo '::endgroup::'

  if [[ -n $machine && $plugin != aiter ]]; then
    echo "::group::Check that $plugin takes AKLR's plugin"
    python3 -m aklr check 2>&1 | tee "$reports/check.log" || code=$?
    echo '::endgroup::'
  fi

  echo "::group::Evaluate ${#files[@]} kernels: $job"
  # at INFO the log tells which kernels were loaded as compiled ahead, which summarize looks for
  AKLR_LOG_LEVEL=INFO python3 -m aklr evaluate "$@" --out "$reports/results" \
    --kernels "${files[@]/#/$installed/}" 2>&1 | tee "$reports/evaluate.log" || code=$?
  echo '::endgroup::'

  cd "$checkout"
  python3 .github/scripts/plugin_ci.py summarize "$plugin" "$job" "$plan" "$reports" \
    > "$reports/summary.md" || code=$?
  exit "$code"
}

case $command in
  build) build ;;
  evaluate) evaluate "${@:4}" ;;
  *) echo "no command $command: build or evaluate" >&2; exit 2 ;;
esac
