#!/usr/bin/env bash
retry() {
  local exit_code=0 try
  for try in 1 2 3; do
    if "$@"; then return 0; else exit_code=$?; fi
    echo "retry: try $try of 3 failed ($exit_code): $*" >&2
    if (( try < 3 )); then sleep "$(( ${RETRY_PAUSE:-20} * try ))"; fi
  done
  return "$exit_code"
}
