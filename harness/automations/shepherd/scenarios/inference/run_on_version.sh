#!/bin/bash
# Carry out a scenario's targets with the accumulated version checked out and, on a GPU machine, installed into the image.
# usage: run_on_version.sh <scenario's script> <commit> [TraceLens commit]
set -euo pipefail

script=$1 commit=$2 tracelens=${3:-}
git config --global --add safe.directory '*'
# An earlier job on this machine may have left its entry.
git worktree prune
git worktree add --quiet --detach version "$commit"
# A simulated target has no image.
if [[ -f prepared/install.env ]]; then
  # shellcheck source=/dev/null
  . prepared/install.env
  # In the image's /tmp, AITER's directory for its merged tables is root's.
  TMPDIR=$(mktemp -d)
  export TMPDIR
  # AITER copies the kernels that the image has built to the home directory when that has none, and fails on those that
  # only root can read. It builds the ones that are missing here again.
  package=$(python3 -c 'import importlib.util; print(*importlib.util.find_spec("aiter").submodule_search_locations)')
  mkdir -p ~/.aiter
  cp -r "$package/jit" ~/.aiter/ 2> /dev/null || echo "Some of AITER's built kernels are not readable"
  (cd version && scripts/install_aklr.sh /tmp/aklr-cache "$FRAMEWORK" "$AITER")
  # For an interface's hook tests.
  python3 -m pip install --quiet pytest
  set -a
  # shellcheck source=/dev/null
  . /tmp/aklr-cache/aklr.env
  set +a
  export AKLR_EXECUTION_FILE=$PWD/prepared/execution.json HF_HUB_CACHE=/mnt/hf_cache HF_HUB_OFFLINE=1
  if [[ -n $tracelens ]]; then
    git clone --quiet https://github.com/AMD-AGI/TraceLens /tmp/tracelens
    git -C /tmp/tracelens checkout --quiet --detach "$tracelens"
  fi
fi
python3 "$script" run
# The repository may be public.
if [[ -d traces ]]; then
  # Shepherd reads them with the same version.
  echo "$tracelens" > traces/tracelens_commit
  find traces -name '*.gz' -print0 | while IFS= read -r -d '' trace; do
    zcat "$trace" | sed "s/$(hostname)/gpu-machine/g" | gzip > "$trace.tmp"
    mv "$trace.tmp" "$trace"
  done
fi
