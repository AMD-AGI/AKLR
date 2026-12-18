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

The `aiter-test`, `sglang-test` and `vllm-test` jobs run on one GPU runner label per workflow
run, after the lint/audit job passes. Labels follow `aklr-gpu-<gpu_type>`:

| Trigger | GPU runner |
| --- | --- |
| PR with `ci:gpu` (and, on SaFE-backed runners, an approval of its current head) | `aklr-gpu-mi355x` |
| PR without `ci:gpu` | Skip GPU tests |
| Push to `main` | `aklr-gpu-mi355x` |
| Manual run, on any branch | Choose the GPU machine type in the `gpu_runner` dropdown; defaults to `aklr-gpu-mi355x` |

Selection is defined in `.github/workflows/ci.yaml`. Adding or removing a label restarts the PR
workflow and cancels its previous run.

GPU jobs carry a priority as `AKLR_GPU_PRIORITY` in their `container.env`. The SaFE controller
reads it and applies it to workloads in the dedicated CI workspace. Workloads in the dev workspace
always run at ordinary priority. On other runners it is an ordinary environment variable.
GitHub Actions dispatches queued jobs to runners in its own order, which the priority leaves
unchanged.

| Trigger | GPU workload priority |
| --- | --- |
| PR with `ci:gpu` | medium |
| PR with `ci:gpu` and `ci:priority-high` | high |
| Push to `main` | high: its run takes the published measurements |
| Manual run | Choose in the `gpu_priority` dropdown; defaults to medium |

`ci:priority-high` alone starts no GPU job. It stays on the PR, so every later push runs at high
too: remove it once the urgent run is done.
It also raises the e2e perf, accuracy and mono runs of a PR with `ci:e2e-perf-mi355x`,
`ci:accuracy-mi355x` or `ci:mono-mi355x` to high: adding it to such a PR cancels the running run
and starts it again at high. Scheduled runs stay at medium.

GPU jobs pass the runner label and the image pinned in the checkout's `stack.json` to a
reusable workflow as `runner` and `image`. It sets `runs-on` and `container.image` for each job.
On SaFE-backed runners, GitHub assigns the job to a single-use CPU runner whose container hook
starts the requested image on one SaFE GPU node. Up to two jobs can run concurrently.

On SaFE-backed runners, the SaFE controller checks for approval of the current PR head by a member,
collaborator or owner before accepting GPU jobs. Apply the GPU label after approval. If jobs are
already queued when the review arrives, cancel that run and choose **Re-run all jobs**. Each new
push needs a fresh approval. Only `main` publishes measurements.

Any third-party or local GPU host can serve these jobs by registering a self-hosted runner with
the same label, such as `aklr-gpu-mi355x`; it needs no separate label. The runner needs Linux,
Docker access, ROCm GPU devices (`/dev/kfd` and `/dev/dri`), network access to the images in
`stack.json`, and enough local disk for image pulls, source copies and builds. Docker must run on
the runner host. Dedicate the visible GPUs to this runner: each test container uses its visible
devices, and multiple runner services on the same GPU host would run competing tests. One runner
service executes one job at a time. The three test jobs may run in parallel when multiple runners
are available.

GitHub Actions manages the local job container and its checkout. Failing tests still upload reports.
There is no automatic fallback between runner labels when the selected runners are busy or offline.

For PRs changing only kernel schemas under `aklr/plugins/aiter` (optionally with Markdown case
notes under `harness/skills/kernel-optimization-book/cases/`), AITER's GPU baseline/reference comparison
runs every small point for the affected contract IDs. A replacement includes the IDs
from both versions. Unrecognized changes or a contract without a small point use the
full comparison. The other unit tests and per-image kernel validation keep their usual
coverage. Pushes and manual runs perform the full unit suite.
