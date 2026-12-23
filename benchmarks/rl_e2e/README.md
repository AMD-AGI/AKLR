# RL CI

[中文](README.zh.md)

Checks what an RL run on Miles (AMD Instinct MI355X) can break and serving checks do not see: a weight cache that goes stale after a hot reload, a routing replay that no longer captures the experts, a KL that drifts over steps. The model is Qwen3.5-35B-A3B on Miles Fully-Async 4+4 (four TP1 SGLang rollout engines, four training GPUs), AKLR off against AKLR on.

| Tier | Where | Trigger | GPU |
| --- | --- | --- | --- |
| Pull request | `AKLR-CI` | `ci:rl` beside `ci:gpu`, not a draft | the test jobs' own, plus one short pod when the diff calls for a gate |
| Daily | `AKLR-rl-daily-ci` | schedule, or by hand to re-test one commit | one 8-GPU SaFE node, about 110 minutes |
| Long run (L4) | `AKLR-rl-convergence-ci` | by hand, before a release or a change of precision or of the MoE core | one 8-GPU SaFE node, about 90 minutes for 50 steps |

No check holds two forward passes of the whole model to the same log-probabilities bit for bit: SGLang's own BF16 forward of this model does not repeat (about 0.08 nat a token between two passes of one AKLR-off server). Bitwise repeatability is held one kernel at a time; G1 and G2 hold the AKLR-on server to what two AKLR-off servers differ by.

## 1. Pull requests

`code-lint` plans the checks from the labels and the diff and writes the plan to the job summary. `coverage-report`, the required check, fails when one of them fails.

| Check | Runs when | What it holds |
| --- | --- | --- |
| `aklr validate --check-repeat` | always | each changed kernel gives the same bits when it runs again |
| [`verify_bench_contract.py`](gates/verify_bench_contract.py) | the change has schemas to bench | each point the change adds or edits is timed, passed, not demoted and more than 5% faster |
| G1, [`gate_g1_weight_reload.py`](gates/gate_g1_weight_reload.py) | the diff touches the weight epoch, the sglang hooks, or a package that holds copies derived from weights | scores move with perturbed weights and come back, over Miles's update path with a request in flight |
| G2, [`gate_g2_routing_replay.py`](gates/gate_g2_routing_replay.py) and [`moe_routing_check.py`](gates/moe_routing_check.py) | the diff touches the fused MoE, its routing, or a BF16 fused_moe schema | the replayed experts are the ones that ran; the changed kernels are right on extreme routings |

The selection rules are `PATH_RULES` and `CONTENT_RULES` in [`run_pr_rl_gates.py`](gates/run_pr_rl_gates.py). The gates run on a pruned four-layer model. A kernel the pull request adds carries no measurement yet, so the gates' server does not serve it: `moe_routing_check.py` and the repeat check run it directly.

Every pod first runs the Miles drift tests (`tests/plugins/sglang/test_miles_compat.py`) in the Miles image. The job `miles-cpu-compat` runs them for every commit where a runner holds that image.

## 2. The daily run

1. **Sweep** ([`rollout_sweep_abba.py`](runners/rollout_sweep_abba.py)): on each card, an (off, on) pair of fresh servers, so a card's own speed cancels. Each decode and prefill point is `GAIN_CONFIRMED`, `REGRESSION` or `INCONCLUSIVE` against the A/A calibration ([`sweep_verdict.py`](gates/sweep_verdict.py)); a `REGRESSION` fails the run.
2. **Pair** ([`g3_verdict.py`](gates/g3_verdict.py)): 25 steps with AKLR off, then on. It compares the steady steps' speed and memory, holds the logs to the RL mechanisms (weight epochs, Miles's weight-update check, the routing-replay guard) and the metrics to red lines, and scores MATH-500 (100 problems, greedy) after the last step.

The run is `PASS`, `FAIL`, `INCOMPLETE`, or `INVALID_NO_TARGET_SERVED` when the AKLR-on arm served nothing the recipe registers. A scheduled run is skipped while its run key (the commit, the image, AITER, the recipe, the weights, the data, the seed) is the published one.

A run that is not `PASS` puts a ticket in the job summary ([`triage.py`](triage.py)): the commits since the last green run, ranked against what failed, and the command that re-tests one. `AKLR_DISABLE=<contract id>` stops one operator at once.

**By hand**: a reviewer in `main`'s [`allowlist.yaml`](../allowlist.yaml) starts [the workflow](https://github.com/AMD-AGI/AKLR/actions/workflows/rl-daily-ci.yaml) from `main`. It tests the commit `ref` and publishes nothing. For a commit whose kernels carry no measurement yet, `measured_dir` names its validation run on the shared storage (`report.json` and `schemas/`), and the AKLR-on arm serves from that. The form describes the other inputs.

**Publishing**: the scheduled run of `main` writes site-data's `rl/`, a red run as red. Paths, addresses and node numbers are taken out first (`SANITIZE` in [`report.py`](report.py)).

## 3. The long run

One arm for 50 or 100 steps, with the fixed eval before training and every 25 steps, judged by the rules P1 to P5 in [`convergence_verdict.py`](convergence_verdict.py) against the golden baselines of its band: AKLR-off runs of the same model, image, AITER, length, eval set and data order.

1. Start the baselines first: `arm=off` with the seeds 1234, 2345 and 3456. Until there are three, a candidate is `BASELINE_CALIBRATING`.
2. Start the candidate: `arm=on`.
3. After `NEEDS_RECHECK`, start it again with another seed and `recheck_of` set to the first run's id. A second borderline result fails.

Only a commit on `main` is published.

## 4. Commands

On a CPU, from `benchmarks/`: `python3 -m rl_e2e {plan,report,verdict,eval-sets,prune} --help`. On a GPU node the scripts are started by path in the Miles image; [`pod_setup.sh`](runners/pod_setup.sh) prepares the node, and the workflows show the full commands.

```bash
# which gates a diff selects; nothing runs
python3 benchmarks/rl_e2e/gates/run_pr_rl_gates.py plan --base origin/main --aklr-root . \
  --labels '["ci:rl", "ci:gpu"]' --out rl-gates-plan.json

# the tests, on a CPU
python3 -m pytest -q tests/benchmarks/rl_e2e tests/benchmarks/test_rl_e2e.py
```

The Miles image is pinned in [`recipes/rl_e2e.yaml`](recipes/rl_e2e.yaml), not in `stack.json`: a change to `stack.json` re-measures every kernel. After a change of image, driver or card model, calibrate the sweep again with AKLR off in both arms:

```bash
python3 benchmarks/rl_e2e/runners/rollout_sweep_abba.py --model-path <checkpoint> --work-dir <scratch> --out aa_raw.json \
  --arm off_a:off --arm off_b:off --compare aa:off_a:off_b --rounds 8
python3 benchmarks/rl_e2e/gates/sweep_verdict.py calibrate --raw aa_raw.json --out benchmarks/rl_e2e/recipes/sweep_mde_calibration.yaml
```

## 5. Repository settings

1. The label `ci:rl`.
2. Repository variables:

| Variable | Required | Value |
| --- | --- | --- |
| `AKLR_RL_SHARED_DIR` | Yes | The RL directory under `/shared_nfs` (item 4), mounted read-only |
| `AKLR_SHARED_HF_HUB_DIR` | Yes | The HF hub cache under `/shared_nfs`; it holds the checkpoint at the revision the recipe pins |
| `AKLR_RL_DAILY_SCHEDULE_ENABLED` | For scheduled runs | `true` |
| `AKLR_RL_DAILY_SCHEDULE_CRON` | No | Five-field cron, UTC; 16:17 daily when unset |
| `AKLR_RL_E2E_BOT_LOGIN` | To publish | The bot's login, `<app name>[bot]` |
| `AKLR_RL_E2E_DISPLAY_ENABLED` | No | `false` hides the RL section of the site |
| `AKLR_RL_GATE_GPUS` | No | `2` where the CI workspace admits part of a node: the gates and the pruned smoke then ask for two cards |
| `AKLR_MILES_CPU_RUNNER` | No | The label of a self-hosted CPU runner that keeps the Miles image |

3. The environment `rl-e2e-bot`, deploying from `main` only, with the secrets `AKLR_RL_E2E_BOT_APP_ID` and `AKLR_RL_E2E_BOT_PRIVATE_KEY` of a GitHub App with `contents: write`. The App bypasses the ruleset that protects `site-data`.
4. The shared RL directory:

```text
datasets/dapo-math-17k/dapo-math-17k.jsonl    the training prompts; rl_e2e.yaml holds the sha256
datasets/eval/                                the eval sets, built once (below)
pruned/Qwen3.5-35B-A3B-4layer/                the gates' model, built once (below)
stack/<stack.json's aiter>/{site,aiter_jit}/  optional: that AITER installed for the Miles image (pip install --target, then
                                              touch site/.ok) and its built modules. Without it every job installs its own
```

```bash
python3 -m rl_e2e eval-sets build --manifest rl_e2e/recipes/eval_sets/fixed_eval_math500_v2.json \
  --math500 <MATH-500 test.jsonl> --out <shared>/datasets/eval
# only for the long run's eval_set fixed_eval_v1
python3 -m rl_e2e eval-sets build --manifest rl_e2e/recipes/eval_sets/fixed_eval_v1.json \
  --math500 <MATH-500 test.jsonl> --aime <aime-2024.jsonl> --out <shared>/datasets/eval
python3 -m rl_e2e prune build --recipe rl_e2e/recipes/pruned_models/qwen35_35b_a3b_4layer.yaml \
  --source <the full checkpoint> --out <shared>/pruned/Qwen3.5-35B-A3B-4layer
```
