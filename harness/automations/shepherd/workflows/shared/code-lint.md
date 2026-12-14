---
steps:
  - name: Install what code-lint checks with
    env:
      LINT_ENV: /tmp/gh-aw/agent/lint-env
      PRE_COMMIT_HOME: /tmp/gh-aw/agent/lint-env/pre-commit
    run: |
      python3 -m venv --clear "$LINT_ENV"
      "$LINT_ENV/bin/python" -m pip install -r requirements/lint.txt
      "$LINT_ENV/bin/python" -m pip install torch --index-url https://download.pytorch.org/whl/cpu
      "$LINT_ENV/bin/python" -m pip install pytest pyyaml
      "$LINT_ENV/bin/pre-commit" install-hooks
      chmod -R a+rwX "$LINT_ENV"
---

`/tmp/gh-aw/agent/lint-env/bin` holds the `python`, `pre-commit`, `ruff` and `pytest` that `code-lint` uses,
with what it installs, so `aklr` imports under that `python`; the runner's own `python3` has none of it, and
no `pip`. Put that folder first on `PATH` and set `PRE_COMMIT_HOME=/tmp/gh-aw/agent/lint-env/pre-commit`.
Run the tests the runner can with it too, and say what you could not run.
