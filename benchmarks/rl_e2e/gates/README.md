# Gates and verdicts

Serving accuracy checks cannot see what an RL run breaks: a weight cache that goes stale after a hot reload, a
routing replay that no longer captures the experts, a KL that drifts over steps. This directory holds the gates
for those, the two contract gates that sit between AKLR's own validation and an RL run, and the verdicts of the
daily run's two rulers. `R3` always means Rollout Routing Replay; the gates are `G1`, `G2`, `G3`.

| File | What it is | Runs on |
| :--- | :--- | :--- |
| `gate_g1_weight_reload.py` | G1, weight reload round trip | 2 GPUs (server, sender), about 15 min |
| `gate_g2_routing_replay.py` | G2, routing replay | 1 GPU, about 12 min |
| `moe_routing_check.py` | a fused-MoE kernel on routings a uniform draw misses | 1 GPU, a few min |
| `run_pr_rl_gates.py` | which of the three a pull request's changed files call for, and their run | CPU to plan; the gates' GPUs to run |
| `gate_common.py` | what G1 and G2 share: an arm's server and environment, AKLR's evidence in its log | |
| `verify_bench_contract.py` | does AKLR's validation run prove the change's points more than 5% faster | CPU |
| `verify_target_served.py` | did every engine's scheduler serve those points with the change's kernels | CPU |
| `targets_contract.py` | the format of the targets file the first contract gate hands to the second | |
| `sweep_verdict.py` | ruler A: the A/A calibration and the three-state verdict of the rollout sweep | CPU |
| `g3_verdict.py` | ruler B: the verdict of the Fully-Async AKLR off / on pair | CPU |
| `daily_checks.py` | what the daily pair is held to beside its speed (G3's checks 9, 11, 12 and the steps an eval delayed) | CPU |
| `schema/` | JSON Schemas of a run JSON (`run_result.schema.json`) and of the manifest (`manifest_v1_1.schema.json`) | |

Paths here are relative to `benchmarks/rl_e2e/`. `run_track_b.py` calls `sweep_verdict.py` and `g3_verdict.py` in the daily run; each also reads the same
files again wherever they were fetched to.

## PR-level mechanism gates

| Gate | What it runs | Passes when |
| :--- | :--- | :--- |
| **G1** | Three TP1 servers in turn (AKLR off, off again, on). Each takes four whole-checkpoint updates over Miles's path (`pause_generation(in_place)`, `begin_weight_update`, `update_weights_from_distributed`, `end_weight_update`, `continue_generation`): the checkpoint itself with a request in flight, two perturbed copies, the checkpoint again. The same prompts are scored after each. | No failed call or traceback; `aklr hooks N` with N > 0; one `aklr weight epoch` per update; scores move with the perturbed weights and come back; AKLR-on scores are as close to AKLR-off as a second AKLR-off server is; the in-flight request's log-probabilities after the pause match a fresh scoring of its tokens. |
| **G2** | Three TP1 servers in turn with `--enable-return-routed-experts`; the same prompts, `return_routed_experts`. | Rows decode as the trainer reads them (`[tokens, layers, top-k]`, ids in range); AKLR-on rows agree with AKLR-off rows as a second AKLR-off server's do; AKLR served no MoE block route and did not hook `select_experts`. |
| **MoE routing check** | A bf16 fused-MoE definition file against the contract's reference and aiter: every token on the same experts, hot experts, Zipf, one expert at exactly 16 / 17 / 32 / 33 routes, padded ids. `MOE_TIME=1` also times it. | No case below 45 dB, non-finite or not bitwise repeatable; a padded row is zero. |

G1 and G2 have a second AKLR-off arm because SGLang's BF16 forward of Qwen3.5-35B-A3B is not repeatable token for
token (one prompt scored twice on one AKLR-off server differs by about 0.08 nat a token, and about 75% of its
(token, layer) cells route to the same experts). A fixed tolerance would fail the native server against itself, so
the AKLR-on server is held to what two AKLR-off servers differ by.

```bash
# inside the Miles image, AKLR's checkout importable with its entry points, the checkpoint on a node-local disk
python3 gates/gate_g1_weight_reload.py  --model-path <ckpt> --data <dapo-math.jsonl> --work-dir <scratch> \
  --out-json <g1.json> --server-gpu 0 --sender-gpu 1
python3 gates/gate_g2_routing_replay.py --model-path <ckpt> --data <dapo-math.jsonl> --work-dir <scratch> \
  --out-json <g2.json> --server-gpu 0
python3 gates/moe_routing_check.py <definition.json> <out.json> [<other definition.json to time beside it>]
```

Loading AKLR needs both `SGLANG_PLUGINS=aklr` and `AKLR_SGLANG_PLUGIN=1`: the first alone loads the plugin and
hooks nothing. The gates read the server log for `aklr hooks N sglang functions` and fail on N = 0. `--server-arg`
hands further arguments to every arm's server (a pruned model's state pool size).

**`run_pr_rl_gates.py`** is the one script AKLR's PR CI calls (`.github/workflows/ci.yaml`: code-lint plans, the
job `rl-mechanism-gate` runs). A pull request that is not a draft and carries `ci:rl` beside a GPU label (`ci:gpu`,
or `ci:gpu-direct`) gets the gates its diff touches; any other gets none, and `skipped` says why.

```bash
run_pr_rl_gates.py plan (--diff-files FILE|- [--aklr-root DIR] | --base REF [--head REF] --aklr-root DIR)
                        [--labels ci:rl,ci:gpu] [--draft [true|false]] [--out plan.json]
run_pr_rl_gates.py run  (the same selection arguments) --out DIR [--dry-run]
                        --model-path DIR --data JSONL [--g1-model-path DIR] [--gpus 0,1] [--work-dir DIR]
                        [--aiter-mode image|stack|capture] [--measured-dir DIR] [--port N]
                        [--g1-arg=ARG ...] [--g2-arg=ARG ...]
```

| Selected | By a change of |
| :--- | :--- |
| G1 | `aklr/plugins/sglang/weight_epoch.py`, `hook.py`, `__init__.py`; the package that holds copies derived from weights; any `aklr/**.py` that names the weight-epoch API |
| G2 | `aklr/plugins/aiter/provider/fused_moe*/` and `topk/`; `aklr/plugins/sglang/hook.py`, `models/moe_blocks.py`, `models/qwen2_moe/`, `layers/moe_topk/`; a BF16 fused_moe schema; any `aklr/plugins/sglang/**.py` that names sglang's router or the replay's record |
| `moe_routing_check.py` | once for each changed BF16 fused_moe schema; for every committed one when the code of the provider's `fused_moe*/` packages changed |

The changed files are `--diff-files` or `git diff --name-only --no-renames <base>...<head>`. `plan` prints the plan
as JSON (`gates.{g1,g2,moe_routing_check}.{run, why}`) and, with `GITHUB_OUTPUT` set, writes `run_g1`, `run_g2`,
`moe_schemas` and `any`. `run` runs what the plan selects, one gate after another, each result under `--out` with
`pr_rl_gates.json`; a gate that fails does not stop the next. Exit 0 when every selected gate passed or none was
selected, 1 when one failed, 2 when the plan could not be made or a selected gate lacks an argument. The rules,
with the AKLR code each follows from, are `PATH_RULES` and `CONTENT_RULES` in the script.

## Contract gates (CPU)

Between AKLR's single-op validation (`python -m aklr validate`) and an RL run. Both read files only and exit 0 on
`PASS`, 1 on `FAIL`.

- **`verify_bench_contract.py`** reads AKLR's checkout through git, the validation run's `report.json` and
  optionally its `schemas/`. Every point the change adds or edits (derived from the schema files at the base and at
  the commit measured) must be timed against the baseline or an incumbent, passed, not demoted, with
  `comparison.ratio > 1.05` strictly, whatever the record's threshold is. A schema's stored `speedup`, an admission
  and `threshold == "hard_entry"` are not taken for that proof; the module's header says why. A change with no
  kernel to measure passes with `--has-bench-paths false`. It hands on the targets (`--out-targets`). CI validates
  in three jobs, each the schemas under one directory: `--under DIR` holds a job's report to the points under its
  own directory (`ci.yaml`'s job `rl-bench-contract` runs it on aiter-test's and sglang-test's reports).
- **`verify_target_served.py`** reads the rollout engines' logs and those targets. Every engine's scheduler must
  have confirmed its hooks, and each target must be in that scheduler's `[aklr op]` lines as its own contract,
  scenario and point, `result=served`, by the change's kernel. `--aiter-mode image|stack|capture` says which
  `AKLR_AITER_PLUGIN` the engines were started with and has no default. With `--aklr off`: every engine there, and
  no AKLR line. The daily run and the pruned smoke use it as their startup guard. Two further checks, each only
  when asked for: `--expect-weight-epochs N` (every scheduler logged the weight epochs 1..N, each once and in
  rising order; a run of S steps makes S + 1) and `--expect-r3-guard` (the run has the routing replay on: no
  process hooked `select_experts`, no `[aklr plugin]` line routes it, no MoE block route was served, and the block's
  route lines are in the log at all). The daily run asks for both on its timed AKLR-on arm; an arm cut short by a
  cancellation is not held to the epochs it did not live to make.

```bash
python3 gates/verify_bench_contract.py --repo <AKLR checkout> --report validation-report \
  --expect-tested "$TESTED_SHA" --expect-base "$BASE_SHA" [--pr-head "$PR_HEAD_SHA"] [--schemas <AKLR_MEASURED_DIR>] \
  --out-json <bench_contract.json> --out-targets targets.json
python3 gates/verify_target_served.py --run-log <run log> --expected-engines 4 --targets targets.json \
  --expect-tested "$TESTED_SHA" --expect-base "$BASE_SHA" [--expect-pr-head "$PR_HEAD_SHA"] --aiter-mode image \
  --out-json <target_served.json>
```

## Ruler A: the rollout sweep (`runners/rollout_sweep_abba.py`, `sweep_verdict.py`)

One server per arm, once, cannot tell two arms apart, so the sweep runs as rounds: a round starts every arm's
server once, afresh, on the same GPU, in an alternating order, and gives each comparison one paired difference.
Pure decode is timed as `wall(n2) - wall(n1)` on a flushed cache at bs 32 / 16 / 8 / 4 / 1, prefill on prompts of
exactly 4096 and 8192 tokens; the corpus is fixed and its digest and a `protocol_id` are in the output.

Per point, from the paired differences of `n` rounds (mean and 95% interval), against
`MDE(n) = max(2.5 * sigma / sqrt(n), floor)` with `sigma` the point's A/A noise in
`recipes/sweep_mde_calibration.yaml`:

| State | Rule |
| :--- | :--- |
| `GAIN_CONFIRMED` | mean > MDE and the interval's lower end > 0 |
| `REGRESSION` | mean < -MDE and the interval's upper end < 0 |
| `INCONCLUSIVE` | every other valid measurement |

A file is judged only when it is whole (every round asked for, every compared arm started in every round, no
failed server, every point measured validly); otherwise it is `INVALID`, which is never a pass. The daily run judges
with `--dashboard`: a `REGRESSION` at any point alarms, an `INCONCLUSIVE` point is shown and blocks nothing, and no
re-test is asked for. Without it, `judge` is the gate's reading with one re-test and optional waivers; its exit
codes and the format of the verdict file (`verdict_version`) are in the module's header.

```bash
# the calibration: AKLR off against AKLR off under the protocol's defaults
python3 runners/rollout_sweep_abba.py --model-path <ckpt> --work-dir <scratch> --out aa_raw.json \
  --arm off_a:off --arm off_b:off --compare aa:off_a:off_b --rounds 8
python3 gates/sweep_verdict.py calibrate --raw aa_raw.json --out recipes/sweep_mde_calibration.yaml
python3 gates/sweep_verdict.py judge --raw raw.json --calibration recipes/sweep_mde_calibration.yaml --out-json sweep_verdict.json
```

Re-calibrate after a change of image, driver or card model, and whenever a run's `noise_ratio` stays well above 1.
The committed calibration is of eight cards of one node at once, one round a card, as the daily run measures.

## Ruler B: the G3 verdict (`g3_verdict.py`)

Reads the two arms' run JSONs (`profilers/parse_baseline_logs.py`) and logs.

| State | Exit | Meaning |
| :--- | ---: | :--- |
| `PASS` | 0 | every check holds |
| `FAIL` | 1 | a check failed |
| `NEEDS_TOPUP` | 3 | nothing failed, but the arms share too few legal steady steps and a top-up is still allowed |
| `INSUFFICIENT_STEADY_STEPS` | 4 | the same with `--topup-done`; terminal, not a pass. The daily run passes `--fixed-length`: its pair is run once at its length (25 steps, above the 18 of a pair with a top-up) and is never topped up |

Checks, in the module's numbering:

- **1-3** both runs finished; the AKLR-on engines hooked and traced and the AKLR-off ones did not; every weight
  update moved the weight epoch in every engine; no traceback. With `--expect-weight-epochs N` (the daily pair:
  steps + 1) every engine logged each of the epochs 1..N.
- **4 Convergence-risk screen** over the steps from `--skip-first` on, each metric against a red line and against
  the AKLR-off arm: `abs_diff`, `train_rollout_kl` (level, ratio to off, trend), `tis_clip_ratio`, `grad_norm`,
  `policy_entropy`, `mean_response_len`; `raw_reward` only raises an alarm. A metric the log does not carry is
  `NOT_LOGGED`. This is preliminary risk screening; whether a long run converges as before is L4's to show.
- **5 Steady state** from `perf/rollout_time` and `rollout/fully_async/queue_size`: a step that waited is
  `rollout_bound`; a run of steps that found the buffer full is `train_bound`; a step that did not wait before the
  first step that waited is cold-start backlog and is dropped. An eval holds the engines, so the step after one
  starts late (87 s -> 160 s measured): it is no steady step (`eval_delayed_steps`). The daily pair evaluates after
  its last step only and delays none.
- **6** E2E effective tok/GPU/s on the common steady steps is not more than `--max-e2e-regression-pct` below OFF.
- **7** Rollout HBM is not more than `--max-rollout-hbm-delta-gib` above OFF, compared on `--hbm-stat` (`p95`, the
  level held, or `peak`).
- **8 Rollout net gain**: Miles does not log the fields a rollout-active throughput needs (`NOT_INSTRUMENTED`), so
  ruler A (`--sweep-verdict`) stands in; a `REGRESSION` there fails the gate, and a gain that is not confirmed
  fails only with `--require-rollout-gain`.

The daily pair is held to four more, each only when its flag is given (`daily_checks.py`; none costs a steady step):

- **9** `--expect-weight-update-equal`: both arms ran with Miles's `--check-weight-update-equal` (the engines'
  weights are scrambled at start, the first sync writes them back, every tensor is compared once), the engines
  compared, and no tensor was unequal.
- **10** `--expect-r3-guard`: the routing-replay guard of `verify_target_served.py` on the AKLR-on arm's log.
- **11** `--eval-scores-off` / `--eval-scores-on` (`--eval-delta`, default 0.05): the fixed eval after each arm's
  LAST step, AKLR on against off problem by problem (McNemar, bootstrap interval). Two fully-async runs share their
  prompts, not their trajectories: the pair fails only when AKLR on is worse by more than the tolerance AND the 95%
  interval lies below zero. An arm without an eval after its last step is `NOT_RUN`, which fails.
- **12** `--tail-window N` (`--tail-reward-delta`, `--tail-kl-loss-ratio`): the mean raw reward and KL loss of the
  last N steps with the standard error of the difference; a tolerance on window means, never step against step.

The limits and switches the daily run passes are the model's `track_b.e2e` section in `recipes/rl_e2e.yaml`
(`expect_weight_epochs`, `check_weight_update_equal`, `r3_guard`, `eval`, `tail_window`).

## Tests

```bash
python3 -m pytest -q tests/benchmarks/rl_e2e tests/benchmarks/test_rl_e2e.py      # from the repository's root
```

Under `tests/benchmarks/rl_e2e/`: `test_rl_ci_contracts.py` holds the two contract gates (schemas in memory, the
run's files written as AKLR writes them); `test_sweep_verdict.py` the verdict's rules, the calibration and the sweep
runner against `fakes/sglang`; `test_g3_verdict.py` a replay of the G3 pair of 2026-12-16 (`fixtures/g3_pair_20261216/`) and made-up runs;
`test_daily_checks.py` the daily checks and the eval manifests; `test_daily_25step.py` the daily job on the
stand-ins (the pair shortened to the fixture's 12 steps), checks 9 to 12 and the guard on made-up pairs,
`--fixed-length` at 25 steps; `test_pr_rl_gates.py` the pull-request router. The server-arguments of G1 and G2 are
held in `test_triage_and_pruned_smoke.py`.
