---
steps:
  - name: Install what code-lint checks with
    env:
      LINT_ENV: /tmp/gh-aw/agent/lint-env
      TEST_ENV: /tmp/gh-aw/agent/test-env
      PRE_COMMIT_HOME: /tmp/gh-aw/agent/lint-env/pre-commit
    run: |
      python3 -m venv --clear "$LINT_ENV"
      "$LINT_ENV/bin/python" -m pip install -r requirements.txt
      "$LINT_ENV/bin/pre-commit" install-hooks
      # apart from lint's: mypy finds other errors where torch is installed
      python3 -m venv --clear "$TEST_ENV"
      "$TEST_ENV/bin/python" -m pip install torch --index-url https://download.pytorch.org/whl/cpu
      "$TEST_ENV/bin/python" -m pip install -r requirements.txt flydsl ninja pyyaml
      chmod -R a+rwX "$LINT_ENV" "$TEST_ENV"
---

`/tmp/gh-aw/agent/lint-env/bin` holds the `pre-commit`, `ruff` and `mypy` that `lint` uses: put that folder first on
`PATH` and set `PRE_COMMIT_HOME=/tmp/gh-aw/agent/lint-env/pre-commit`. `/tmp/gh-aw/agent/test-env/bin/python` has
`pytest` and the CPU build of torch, so from the repository's root `aklr` imports under it: run `python -m aklr` and
the tests with it. The runner's own `python3` has none of it, and no `pip`. Say what you could not run.
