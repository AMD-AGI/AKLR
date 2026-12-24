# RL CI

[中文](README.zh.md)

Checks what an RL run on Miles (AMD Instinct MI355X) can break and serving checks do not see: a weight cache that goes stale after a hot reload, a routing replay that no longer captures the experts, a KL that drifts over steps. The model is Qwen3.5-35B-A3B on Miles Fully-Async 4+4 (four TP1 SGLang rollout engines, four training GPUs), AKLR off against AKLR on.

| Tier | Where | Trigger | GPU |
| --- | --- | --- | --- |
| Pull request | `AKLR-CI` | `ci:rl` beside `ci:gpu`, not a draft | the test jobs' own, plus one short pod when the diff calls for a gate |
| Daily | `AKLR-rl-daily-ci` | schedule, or by hand to re-test one commit | one 8-GPU SaFE node, about 110 minutes |

No check holds two forward passes of the whole model to the same log-probabilities bit for bit: SGLang's own BF16 forward of this model does not repeat (about 0.08 nat a token between two passes of one AKLR-off server). Bitwise repeatability is held one kernel at a time; the weight-reload and routing-replay gates let the AKLR-on server differ from an AKLR-off one by no more than two AKLR-off servers differ from each other.

## 1. Pull requests

`code-lint` plans the checks from the labels and the diff and writes what it selected, and why, to the job summary. `coverage-report`, the required check, fails when one of them fails.

| Check | Runs when | What it holds |
| --- | --- | --- |
| `aklr validate --check-repeat` | the change has schemas to bench | each changed kernel of the aiter and sglang plugins gives the same bits when it runs again |
| [`verify_bench_contract.py`](gates/verify_bench_contract.py) | the same | each point the change adds or edits there is timed, passed, not demoted and more than 5% faster |
| Weight reload, [`gate_weight_reload.py`](gates/gate_weight_reload.py) | the diff touches the weight epoch, the sglang hooks, or a package that holds copies derived from weights | scores move with perturbed weights and come back, over Miles's update path with a request in flight |
| Routing replay, [`gate_routing_replay.py`](gates/gate_routing_replay.py) and [`moe_routing_check.py`](gates/moe_routing_check.py) | the diff touches the fused MoE, its routing, or a BF16 fused_moe schema | the replayed experts are the ones that ran; the changed kernels are right on extreme routings |

The selection rules are `PATHS` and `TEXTS` in [`run_pr_rl_gates.py`](gates/run_pr_rl_gates.py). The gates serve the full Qwen3.5-35B-A3B on two cards. A kernel the pull request adds carries no measurement yet, so the gates' server does not serve it: `moe_routing_check.py` and the repeat check run it directly.

Every RL pod first runs the Miles drift tests (`tests/plugins/sglang/test_miles_compat.py`) in the Miles image. The job `miles-cpu-compat` runs them for every commit where a runner holds that image.

## 2. The daily run

1. **Sweep** ([`rollout_sweep.py`](runners/rollout_sweep.py)): on each card, an (off, on) pair of fresh servers, so a card's own speed cancels. Each decode and prefill point is `GAIN_CONFIRMED`, `REGRESSION` or `INCONCLUSIVE` against the A/A calibration ([`sweep_verdict.py`](gates/sweep_verdict.py)); a `REGRESSION` fails the run.
2. **Pair** ([`pair_verdict.py`](gates/pair_verdict.py)): 25 steps with AKLR off, then on. It compares the steady steps' speed and memory, holds the logs to the RL mechanisms (weight epochs, Miles's weight-update check, the routing-replay guard) and the metrics to red lines, and scores MATH-500 (100 problems, greedy) after the last step.

The run is `PASS`, `FAIL`, `INCOMPLETE`, or `INVALID_NO_TARGET_SERVED` when the AKLR-on arm served nothing the recipe registers. A kernel for the rollout is registered in `expect_served` of [`rl_e2e.yaml`](recipes/rl_e2e.yaml), in the commit that adds it: a run that serves a contract without one there fails. A scheduled run is skipped while its run key (the commit, the image, AITER, the recipe, the weights, the data, the seed) is the published one.

A run that is not `PASS` puts a ticket in the job summary ([`triage.py`](triage.py)): the commits since the last green run, ranked against what failed, and the command that re-tests one. `AKLR_DISABLE=<contract id>` stops one operator at once.

**By hand**: a reviewer in `main`'s [`allowlist.yaml`](../allowlist.yaml) starts [the workflow](https://github.com/AMD-AGI/AKLR/actions/workflows/rl-daily-ci.yaml) from `main`. The run tests the commit `ref` with `main`'s bench, recipe, image and AITER, and publishes nothing. `eval_before_train` also scores each arm before training. For a commit whose kernels carry no measurement yet, `measured_dir` names its validation run on the shared storage (`report.json` and `schemas/`), and the AKLR-on arm serves from that.

**Publishing**: as the other sections of the [site](https://amd-agi.github.io/AKLR/). [`report.py`](report.py) renders the run's pages, a manual run's too (the artifact `rl-daily-site`); [`publish.py`](publish.py) merges those of `main`'s scheduled run into site-data's `rl/`, a red run as red, and keeps the past states. Paths, addresses and node numbers are taken out first (`SANITIZE` in `report.py`).

## 3. Commands

On a CPU, from `benchmarks/`: `python3 -m rl_e2e {plan,report,publish,rerender,eval-sets} --help`. On a GPU node the scripts are started by path in the Miles image; [`pod_setup.sh`](runners/pod_setup.sh) prepares the node, and the workflows show the full commands.

```bash
# which gates a diff selects; nothing runs
python3 benchmarks/rl_e2e/gates/run_pr_rl_gates.py plan --base origin/main --aklr-root .

# the tests, on a CPU
python3 -m pytest -q tests/benchmarks/rl_e2e
```

The Miles image is pinned in [`recipes/rl_e2e.yaml`](recipes/rl_e2e.yaml), not in `stack.json`: a change to `stack.json` re-measures every kernel. After a change of image, driver or card model, calibrate the sweep again as the daily run measures it, on the eight cards at once with `stack.json`'s AITER (`--site`: a tree that `pip install --target` made in the Miles image), and with AKLR off in both arms:

```bash
for card in {0..7}; do
  AITER_JIT_DIR=<scratch>/jit$card python3 benchmarks/rl_e2e/runners/rollout_sweep.py --model-path <checkpoint> \
    --work-dir <scratch>/$card --out aa/gpu$card.json --site <AITER tree> --arm off_a:off --arm off_b:off \
    --rounds 1 --first-round $card --gpu $card --port $((31000 + card)) &
done
wait
python3 benchmarks/rl_e2e/gates/sweep_verdict.py calibrate --raw aa/gpu*.json \
  --out benchmarks/rl_e2e/recipes/sweep_mde_calibration.yaml --set image=... --set aiter=... --set gpu=... --set driver=...
```

## 4. Repository settings

1. The label `ci:rl`.
2. Repository variables:

| Variable | Required | Value |
| --- | --- | --- |
| `AKLR_RL_SHARED_DIR` | Yes | The RL directory under `/shared_nfs` (item 4), mounted read-only |
| `AKLR_SHARED_HF_HUB_DIR` | Yes | The HF hub cache under `/shared_nfs`; it holds `Qwen/Qwen3.5-35B-A3B` at the revision the recipe pins, for the daily run and the gates |
| `AKLR_RL_DAILY_SCHEDULE_ENABLED` | For scheduled runs | `true` |
| `AKLR_RL_DAILY_SCHEDULE_CRON` | No | Five-field cron, UTC; 16:17 daily when unset |
| `AKLR_RL_E2E_BOT_LOGIN` | To publish | The bot's login, `<app name>[bot]` |
| `AKLR_RL_E2E_DISPLAY_ENABLED` | No | `false` hides the RL section of the site |
| `AKLR_RL_GATE_GPUS` | No | `2` where the CI workspace admits part of a node: the gates then ask for two cards |
| `AKLR_MILES_CPU_RUNNER` | No | The label of a self-hosted CPU runner that keeps the Miles image |

3. The environment `rl-e2e-bot`, deploying from `main` only, with the secrets `AKLR_RL_E2E_BOT_APP_ID` and `AKLR_RL_E2E_BOT_PRIVATE_KEY` of a GitHub App with `contents: write`. The App bypasses the ruleset that protects `site-data`.
4. The shared RL directory:

```text
datasets/dapo-math-17k/dapo-math-17k.jsonl    the training prompts; rl_e2e.yaml holds the sha256
datasets/eval/math500_100.jsonl               the eval set, built once (below)
stack/<stack.json's aiter>/{site,aiter_jit}/  optional: that AITER installed for the Miles image (pip install --target, then
                                              touch site/.ok) and its built modules. Without it every job installs its own
```

```bash
python3 -m rl_e2e eval-sets build --manifest rl_e2e/recipes/eval_math500_100.json \
  --math500 <MATH-500 test.jsonl> --out <shared>/datasets/eval
```

## 5. Not here

- Kernel profiles (Kineto) and 50- or 100-step convergence runs. The daily pair covers the first 25 steps: a drift that only shows later is not caught here.
- TODO: a model too large for one 8-GPU node, cut to a few layers of the same shape. It comes with the first such model.
