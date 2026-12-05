#!/usr/bin/env bash
# Sourced by bootstrap.sh. `retry <command>...` runs the command, and again after a pause when it fails: three
# tries in all, then the command's own exit code. For what the bootstrap downloads: one answer a remote did
# not give would otherwise end a batch that waited for its node. RETRY_PAUSE is the first pause in seconds.
retry() {
  local code=0 try
  for try in 1 2 3; do
    if "$@"; then return 0; else code=$?; fi
    echo "retry: try $try of 3 failed ($code): $*" >&2
    if (( try < 3 )); then sleep "$(( ${RETRY_PAUSE:-20} * try ))"; fi
  done
  return "$code"
}
