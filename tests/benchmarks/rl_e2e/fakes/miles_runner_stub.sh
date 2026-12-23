#!/usr/bin/env bash
# runners/run_miles_grpo.sh for the tests: no GPU, no Ray, no Miles. See miles_runner_stub.py.
exec python3 "$(dirname "$0")/miles_runner_stub.py"
