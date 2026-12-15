# Contributing to AKLR

## Code style and linting

We use [Ruff](https://docs.astral.sh/ruff/) for Python linting and formatting. All checks run
through [pre-commit](https://pre-commit.com/) and are enforced in CI.

Set up once after cloning:

```bash
pip install -r requirements/lint.txt
pre-commit install
```

After this, the hooks run automatically on every `git commit`. To check all files manually
(e.g. before opening a PR):

```bash
pre-commit run --all-files
```

You can also run Ruff directly without pre-commit:

```bash
ruff check --fix .   # lint + auto-fix (import sorting, unused imports, ...)
ruff format .        # format code
```

Ruff rules live in `pyproject.toml`; tool versions are pinned in `.pre-commit-config.yaml` and
`requirements/lint.txt`.

Style checks do not replace operator correctness tests or performance
qualification. Follow the workflows in [harness/README.md](harness/README.md)
for kernel lifecycle changes.

## Stale pull requests

A PR with no update for 14 days is closed automatically by
`.github/workflows/stale-prs.yaml`, which runs daily. After 11 quiet days it gets the `stale`
label and a warning comment; a push, comment or review in the next 3 days removes the label and
restarts the count. A closed PR can be reopened at any time.

## The AITER baseline

[AITER](https://github.com/ROCm/aiter) is the baseline AKLR's kernels are timed against in
performance tests, at the commit `aiter` in `stack.json`, which CI installs over the image's
AITER (with the FlyDSL it pins). Install it the same way before validating locally:
`AITER_USE_SYSTEM_TRITON=1 pip install "amd-aiter @ git+https://github.com/ROCm/aiter.git@<that commit>"`.
To time an op against an AITER function, call it from the contract's baseline class in the op's
`baseline.py`. To move the baseline, change that commit: the next validation re-measures every
kernel against it.

## GPU CI runners

`.github/workflows/ci.yaml` runs every validation job on SaFE's ephemeral `aklr-validation` runners,
after `code-lint` passes its audit:

| Trigger | Validation jobs |
| --- | --- |
| PR with `ci:gpu` | Run (`ci:gpu-direct` is an alias of `ci:gpu`) |
| PR without `ci:gpu` or `ci:gpu-direct` | Skipped |
| Push to `main` | Run |
| Manual run | Run |

Adding or removing a label restarts the PR workflow and cancels its previous run.

The `aiter-prepare`, `sglang-prepare` and `vllm-prepare` jobs run each stack's unit tests with
coverage on `aklr-validation-cpu` and, when the stack benches, precompile its bench kernels. The
`static-validation` shards sanitize and verify on `aklr-validation-cpu`, without a GPU. The
`aiter-test`, `sglang-test` and `vllm-test` jobs run only bench on `aklr-validation-gpu`, each only
when the plan benches its stack. Each job runs in its stack's image, pinned by digest in
`stack.json`. A PR's jobs get no secrets.

The runs carry a priority. High selects the `-high` variant of each runner label:

| Trigger | Priority |
| --- | --- |
| PR with `ci:gpu` | medium |
| PR with `ci:gpu` and `ci:priority-high` | high |
| Push to `main` | high: its run takes the published measurements |
| Manual run | Choose in the `gpu_priority` dropdown; defaults to medium |

`ci:priority-high` alone starts no validation job. It stays on the PR, so every later push runs at
high too: remove it once the urgent run is done.
It also raises the e2e perf run of a PR with `ci:e2e-perf-mi355x`, which always runs on SaFE, to
high: adding it to such a PR cancels the running e2e perf run and starts it again at high.
Scheduled e2e perf runs stay at medium.

The four pools `aklr-validation-cpu`, `aklr-validation-cpu-high`, `aklr-validation-gpu` and
`aklr-validation-gpu-high` require external provisioning, by SaFE ARC or an equivalent isolated
ephemeral JIT provisioner, and are not deployed yet. A job with no matching runner stays queued for
up to 24 hours. Each runner takes one job. Its job pod must hold no runner home, JIT secret or SaFE
`USER_APIKEY`, and needs an init process, `64Gi` shared memory, and on GPU pools `/dev/kfd` and
render nodes. `harness/skills/read-validation/references/ci.md` describes what each job validates
and where its report is.
