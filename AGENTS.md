# Agent rules

- Do not modify anything under `aklr/core/runtime/`. If a task cannot be done without changing it,
  stop before editing and tell a code owner (`.github/CODEOWNERS`): which files, what change, and
  why there is no way around it. Edit only after a code owner approves, and say so in the PR
  description.
- Change what code under `aklr/` does test-first: write the test, run it and see it fail, then write
  the code.
- Run `pre-commit run` on your change before you finish, and fix what it reports in the change; do
  not add an ignore. Its hooks carry the repository's mechanical rules.
