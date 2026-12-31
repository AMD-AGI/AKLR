---
steps:
  - name: Install what code-lint checks with
    run: |
      # the sandbox sees this folder and may write to it
      LINT_ENV="$RUNNER_TEMP/gh-aw/sandbox/agent/lint-env"
      TEST_ENV="$RUNNER_TEMP/gh-aw/sandbox/agent/test-env"
      export PRE_COMMIT_HOME="$LINT_ENV/pre-commit"
      python3 -m venv --clear "$LINT_ENV"
      "$LINT_ENV/bin/python" -m pip install -r requirements.txt
      "$LINT_ENV/bin/pre-commit" install-hooks
      # apart from lint's: mypy finds other errors where torch is installed
      python3 -m venv --clear "$TEST_ENV"
      "$TEST_ENV/bin/python" -m pip install torch --index-url https://download.pytorch.org/whl/cpu
      "$TEST_ENV/bin/python" -m pip install -r requirements.txt flydsl ninja pyyaml
      chmod -R a+rwX "$LINT_ENV" "$TEST_ENV"
---

`$RUNNER_TEMP/gh-aw/sandbox/agent` holds two environments. `lint-env/bin` has the `pre-commit`, `ruff` and `mypy` that
`lint` uses: put that folder first on `PATH` and set `PRE_COMMIT_HOME` to `lint-env/pre-commit`. `test-env/bin/python`
has `pytest` and the CPU build of torch, so from the repository's root `aklr` imports under it: run `python -m aklr` and
the tests with it. The sandbox's own Python has none of it. Say what you could not run.
