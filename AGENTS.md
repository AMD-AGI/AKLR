# Agent rules

## Protected code

Do not modify anything under `aklr/core/runtime/`.

If a task cannot be done without changing them, stop before editing and tell a code owner
(`.github/CODEOWNERS`): which files, what change, and why there is no way around it. Edit only after
a code owner approves. In a PR, say so in the description.

## Environment variables

Declare every `AKLR_*` environment variable that AKLR reads (the `aklr` package and its plugins, and
code that imports it) in `aklr/core/platform/env.py`, a new switch or limit included: a
`TYPE_CHECKING` declaration with its type and default, and an `environment_variables` entry with the
comment that documents it. Code reads it as `env.AKLR_*` (`from aklr.core.platform import env`),
never through `os.environ` or `os.getenv`; tests set it with `monkeypatch.setenv` and then call
`env.reset_cache()`. After changing `env.py`, run `python scripts/lint/gen_env_docs.py` to update
`docs/env.md` (the `env-docs` pre-commit hook checks it).

Not declared there: variables owned by other projects (`SGLANG_*`, `VLLM_*`, `AITER_*`, `HOME`, ...),
and those of tooling that does not import `aklr` (`.github/` CI, `benchmarks/perf/`).

## Tests first

Change what code under `aklr/` does test-first: write the test, run it and see it fail (red), then
write the code. The `aklr:tdd` skill is the loop. Before writing a test, read `tests/AGENTS.md`.
