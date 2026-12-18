# Agent rules

- Inspect only the current branch and its current worktree. Do not list, read, search, or compare
  other branches or worktrees, whether local or remote. This rule also applies to subagents.
- Do not modify anything under `aklr/core/runtime/`. If a task cannot be done without changing it,
  stop before editing and tell a code owner (`.github/CODEOWNERS`): which files, what change, and
  why there is no way around it. Edit only after a code owner approves, and say so in the PR
  description.
- Change what code under `aklr/` does test-first: write the test, run it and see it fail, then write
  the code.
- Declare every `AKLR_*` environment variable that AKLR reads (the `aklr` package and its plugins,
  and code that imports it) in `aklr/core/platform/env.py`: a `TYPE_CHECKING` declaration and an
  `environment_variables` entry with the comment that documents it. Code reads it as `env.AKLR_*`
  (`from aklr.core.platform import env`) and writes it with `env.set_env`, never through `os.environ`
  or `os.getenv`; tests set it with `monkeypatch.setenv` and then call `env.reset_cache()`. No hook
  checks this. Not declared there: variables of other projects (`SGLANG_*`, `VLLM_*`, `AITER_*`, ...)
  and of tooling that does not import `aklr` (`.github/` CI, `benchmarks/utils`).
- Run `pre-commit run` on your change before you finish, and fix what it reports in the change; do
  not add an ignore. Its hooks carry the repository's mechanical rules.
- A change under `harness/kernelforge/` runs KernelForge's tests and forge_task's, which drive it, before you
  finish: `pip install -e "harness/kernelforge[dev]"`, then
  `python -m pytest harness/kernelforge/tests harness/tests/forge_task`. Fix what fails in the change; do not skip
  or xfail a test. A behavior the change makes is tested in `harness/kernelforge/tests`. A few driver tests load a
  kernel and need torch (the CPU build will do): without it they fail, not skip. CI runs the same command
  (`.github/workflows/kernelforge-tests.yaml`).
