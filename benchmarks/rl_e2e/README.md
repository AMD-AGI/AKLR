# RL CI Guide

[中文](README.zh.md)

The RL CI of AKLR on Miles (AMD Instinct MI355X): what a pull request that touches the RL path is held to, the daily two-stage run on one 8-GPU node, and the long convergence run started by hand. It measures Qwen3.5-35B-A3B on Miles Fully-Async 4+4 (four TP1 SGLang rollout engines, four training GPUs), AKLR off against AKLR on.

Serving accuracy checks cannot see what an RL run breaks: a weight cache that goes stale after a hot reload, a routing replay that no longer captures the experts, a KL that drifts over steps. These checks are for that.

| Tier | Workflow, job | Trigger | GPU | What it holds |
| --- | --- | --- | --- | --- |
| Every commit | `AKLR-CI`, `code-lint` (step `miles-cpu-compat`) | every pull request and push | none | the Miles drift tests as far as a CPU runner can run them (section 1.1) |
| RL pull request | `AKLR-CI`: `aiter-test`, `sglang-test`, `rl-bench-contract`, `rl-mechanism-gate` | a pull request that is not a draft, with `ci:rl` beside `ci:gpu` | the test jobs' own pods, plus one short pod when the diff calls for a gate | bitwise repeatability of each changed kernel, a gain above 5% at each changed point, G1 / G2 / `moe_routing_check.py` by the files changed |
| Daily | `AKLR-rl-daily-ci` | schedule (skipped while nothing changed), or by hand to re-test one commit | one 8-GPU SaFE node, about 105-110 min | the rollout sweep, then the 25-step off / on pair with its mechanisms and its eval after the last step |
| On demand | `AKLR-rl-convergence-ci` | by hand, before a release | one 8-GPU SaFE node, about 90 min for 50 steps | L4: a long run judged against golden baselines (P1 to P5) |

A pull request without `ci:rl` runs `AKLR-CI` exactly as before. If it breaks an operator RL shares, the daily run turns red and its ticket ranks the commits since the last green run.

**No check holds two forward passes of the whole model to the same log-probabilities bit for bit.** SGLang's own BF16 forward of Qwen3.5-35B-A3B does not repeat: one prompt scored twice on one AKLR-off server differs by about 0.08 nat a token, and about 75% of its (token, layer) cells route to the same experts. Such a check would fail the image against itself. Bitwise repeatability is held one kernel at a time (`aklr validate --check-repeat`); G1 and G2 hold the AKLR-on server to what two AKLR-off servers differ by; the daily pair is held to red lines and to tolerances on window means.

## 1. Pull Requests

### 1.1 Every commit: the Miles drift tests

`tests/plugins/sglang/test_miles_compat.py` checks that the sglang-miles functions AKLR's routes hook still take what the routes were audited on. They read sglang-miles itself, which a CPU runner does not have: `code-lint` runs them every commit and all but the checks they are built from are skipped there. They run whole in the Miles image at the start of every RL pod (`rl-mechanism-gate`, the daily run, the long run), before a card is used, and a skipped test fails the pod: AKLR would not take that image's sglang for a Miles build.

### 1.2 `ci:rl` with `ci:gpu`

Add both labels to a pull request that is not a draft (`ci:gpu-direct` stands for `ci:gpu`). `code-lint` then plans the RL checks from the diff against the validation base and writes the plan to the job summary:

| Check | Runs when | What it does |
| --- | --- | --- |
| `aklr validate --check-repeat` | always (the validation of a pull request has a base) | In `aiter-test` and `sglang-test`, each kernel the change touches runs twice more on every trial's inputs; outputs that differ in a bit demote the workload. A validation without a base benches every schema and gets no repeat check |
| `rl-bench-contract` (CPU) | the change has schemas to bench | [`gates/verify_bench_contract.py`](gates/verify_bench_contract.py) on the two jobs' validation reports: every point the change adds or edits is timed, passed, not demoted, and more than 5% faster, whatever threshold its record was admitted at |
| G1, [`gates/gate_g1_weight_reload.py`](gates/gate_g1_weight_reload.py) | the diff touches `aklr/plugins/sglang/weight_epoch.py`, `hook.py`, `__init__.py`, a package that holds copies derived from weights, or code that names the weight-epoch API | Four whole-checkpoint updates over Miles's path with a request in flight; scores move with perturbed weights and come back |
| G2, [`gates/gate_g2_routing_replay.py`](gates/gate_g2_routing_replay.py), and [`gates/moe_routing_check.py`](gates/moe_routing_check.py) | the diff touches the aiter provider's `fused_moe*/` or `topk/`, the sglang MoE routes, or a BF16 fused_moe schema | Routing replay rows as the trainer reads them, on three servers; each changed BF16 fused_moe kernel on routings a uniform draw misses (all tokens on one expert, Zipf, padded ids) |

G1 and G2 start their servers on the schemas the commit carries. A kernel the pull request adds has no measurement yet, so the AKLR-on server does not serve it: the two gates hold the mechanisms around it (the weight epoch, the routing replay), and the kernel itself is exercised by `moe_routing_check.py` and by the repeat check of its validation. Serving the pull request's own validation schemas to the gates (`--measured-dir`) is not wired into CI yet.

The rules, each with the AKLR code it follows from, are `PATH_RULES` and `CONTENT_RULES` in [`gates/run_pr_rl_gates.py`](gates/run_pr_rl_gates.py). G1, G2 and the routing check share one pod (`rl-mechanism-gate`) in the Miles image, on the pruned four-layer model, always on SaFE. `coverage-report`, the required check, fails when an RL job fails. [`gates/README.md`](gates/README.md) describes each gate in full.

## 2. The Daily Run

[rl-daily-ci.yaml](../../.github/workflows/rl-daily-ci.yaml) (workflow name `AKLR-rl-daily-ci`):

```mermaid
%%{init: {"htmlLabels": false, "flowchart": {"htmlLabels": false, "wrappingWidth": 400}}}%%
flowchart TD
    T["Schedule,<br>or a manual re-test"] --> P["plan<br>run key against<br>the published one"]
    L["site-data rl/rl_e2e/latest.json"] -.->|"Published run keys,<br>last green commit"| P
    P -->|"key changed"| S["run: one SaFE node<br>stage A: sweep on 8 cards<br>stage B: 25 steps off, then on"]
    P -->|"unchanged"| N["skipped, no GPU"]
    S -->|"scheduled run of main"| D["publish<br>the run into rl/"]
    S -->|"not PASS"| X["job summary:<br>triage ticket"]
    D -.->|"workflow_run"| W["site.yaml<br>deploy site-data<br>to Pages"]
```

| Stage | What it does |
| --- | --- |
| A, the sweep | [`runners/rollout_sweep_abba.py`](runners/rollout_sweep_abba.py): on each of the eight cards, an (off, on) pair of fresh TP1 servers, so a card's own speed cancels. Decode at batch 32 / 16 / 8 / 4 / 1 and prefill at 4K / 8K, judged against the A/A calibration ([`recipes/sweep_mde_calibration.yaml`](recipes/sweep_mde_calibration.yaml)): each point is `GAIN_CONFIRMED`, `REGRESSION` or `INCONCLUSIVE`. A `REGRESSION` turns the run red |
| B, the pair | 25 steps an arm, AKLR off then on, on that node. **Speed**: the steps after the cold-start backlog, about 20 in a row; no eval inside the run. **Mechanisms**, on the pair's own logs: the timed AKLR-on arm traces at op level (`AKLR_TRACE=op`) and must serve what the recipe registers; every scheduler's weight epoch rose once at the first sync and once a step; Miles's `--check-weight-update-equal` found no tensor unequal; the routing-replay guard holds (no `select_experts` hooked, no whole MoE block served). **Convergence**: MATH-500 (100 problems, greedy) after the last step of each arm, compared problem by problem, and the mean reward and KL loss of the last ten steps, each with a tolerance |

The summary carries one verdict: `PASS`, `FAIL`, `INVALID_NO_TARGET_SERVED` (the AKLR-on arm served nothing registered: no gain is published from it) or `INCOMPLETE`. A group's run key is a digest of the AKLR commit, the GPU backend, the Miles image's digest, the AITER mode and commit, the recipe, the weights' revision, the training set's digest and the seed. A scheduled run whose key is the published one, complete, is skipped and takes no GPU.

### 2.1 Manual Trigger

Open the [AKLR-rl-daily-ci workflow](https://github.com/AMD-AGI/AKLR/actions/workflows/rl-daily-ci.yaml) and click **Run workflow**. Only the reviewers in `main`'s [`allowlist.yaml`](../allowlist.yaml) may start a manual run, and only from `main`. A manual run re-tests one commit and never publishes.

| Input | Default | Meaning |
| --- | --- | --- |
| `ref` | empty: this run's commit | The AKLR commit to test (a SHA, a branch or a tag). The bench is `main`'s |
| `stages` | `sweep,e2e` | `sweep,e2e,evidence` adds a short AKLR-on run traced in full with one Kineto window: the dashboard's table B |
| `enable_kineto` | unchecked | Adds the evidence stage, as the choice above |
| `eval_before_train` | unchecked | Also evaluates each arm before training (a diagnosis; about 1.5 minutes an arm, and step 1 starts late) |
| `measured_dir` | empty | A validation run of the commit under test, on the shared storage (`report.json` and `schemas/`): for a commit whose kernels carry no measurement yet, the AKLR-on arms serve from its schemas (`AKLR_MEASURED_DIR`). Its `report.json` must name the commit under test as `head_sha` |
| `pruned_smoke_models` | empty | Recipes under [`recipes/pruned_models/`](recipes/pruned_models/) to smoke for two steps (file stems, comma-separated); only a recipe with `status: ready` runs |

### 2.2 A red run

A run that is not `PASS` writes the ticket of [`triage.py`](triage.py) into the job summary: what failed, the commits since the last green run ranked by how the paths each changed meet the failure, and the command that re-tests one commit:

```bash
gh workflow run rl-daily-ci.yaml --repo AMD-AGI/AKLR --ref main -f ref=<commit> -f stages=sweep,e2e,evidence
```

A fix whose kernels carry no measurement yet is re-tested by hand on a node with `run_track_b.py run --measured-dir <its validation run's schemas>` (AKLR's own `AKLR_MEASURED_DIR`); such a run is never published. To stop one operator at once, `AKLR_DISABLE=<contract id>`.

### 2.3 Publishing

Only the scheduled run of `main` publishes, a red run as red (it does not move the last green commit). The `publish` job runs in the `rl-e2e-bot` environment and writes site-data's `rl/` through [`commit_site_data.sh`](../../.github/scripts/commit_site_data.sh); [site.yaml](../../.github/workflows/site.yaml) then deploys the site. `rl/` is the results' root (`rl_e2e/latest.json`, `rl_e2e/daily/`, `gates/`, `sweeps/`, `runs/`, `convergence/`), with the dashboard page ([`site/index.html`](site/index.html)), its data (`data.js`) and `section.json`. What is published names no place it was made in: a run's own directories, shared-storage and node-local paths and addresses are taken out ([`report.py`](report.py)).

## 3. The Long Run (L4)

[rl-convergence-ci.yaml](../../.github/workflows/rl-convergence-ci.yaml) (workflow name `AKLR-rl-convergence-ci`) is started by hand only, by an allowlisted reviewer from `main`: before a release, or before a change of precision or of the MoE core.

| Input | Default | Meaning |
| --- | --- | --- |
| `ref` | empty: this run's commit | The commit to run |
| `arm` | `on` | `off`: a golden baseline, which joins its band. `on`: a candidate, held to the band |
| `steps` | `50` | `50` or `100` |
| `seed` | `1234` | The training seed; a band's three baselines are of 1234, 2345 and 3456 |
| `eval_set` | `fixed_eval_math500_v2` | The fixed eval's manifest under [`recipes/eval_sets/`](recipes/eval_sets/); evaluated before training and every 25 steps |
| `recheck_of` | empty | The run id of the published `NEEDS_RECHECK` run this one re-runs, with another seed: a second borderline result fails |
| `publish` | checked | Publish to site-data's `rl/convergence/`; only a commit on `main` is published |

The states are `PASS`, `BASELINE_CALIBRATING` (fewer than three baselines in the band), `NEEDS_RECHECK` and `FAIL`; the rules P1 to P5 are in the header of [`convergence_verdict.py`](convergence_verdict.py). A band is of one model, image, AITER, step count, eval set and data order.

## 4. CLI Commands

On a CPU, from `benchmarks/` (as the workflows): `python3 -m rl_e2e {plan,run,report,verdict,eval-sets,triage,prune,pr-gates,bench-contract} [args]`; each command's `--help` says what it takes. On a GPU node the modules are started by path, inside the Miles image as root, with AKLR and `stack.json`'s AITER on `PYTHONPATH` and nothing installed into the image; [`runners/pod_setup.sh`](runners/pod_setup.sh) is what a workflow's pod sources before its run.

```bash
# which gates a diff selects (nothing runs)
python3 benchmarks/rl_e2e/gates/run_pr_rl_gates.py plan --base origin/main --aklr-root . --labels ci:rl,ci:gpu

# the daily run on one 8-GPU node (weights and data under <local>, on the node's own disk)
python3 -m rl_e2e plan --track track_b --commit "$SHA" --aiter-mode stack --aiter-sha "$(jq -r .aiter ../stack.json)" --out "$PLAN"
python3 benchmarks/rl_e2e/run_track_b.py run --plan "$PLAN/qwen35-35b-a3b/mi355x-8gpu/track_b/plan.json" \
  --out "$OUT" --local "$LOCAL" --aklr-root "$AKLR" --aklr-sha "$SHA" --aiter-mode stack --site "$STACK_SITE" \
  --aiter-jit-dir "$AITER_JIT" --eval-dir "$LOCAL/datasets/eval" --no-publish [--stages sweep,e2e,evidence]

# a finished run's summary read again from its files
python3 benchmarks/rl_e2e/run_track_b.py reread --run-dir "$OUT" --aklr-root "$AKLR" --out track_b_summary_reread.json
```

### 4.1 Layout

Paths in this directory's docstrings are relative to `benchmarks/` (`rl_e2e/...`) or to this directory (`gates/`, `runners/`, `recipes/`, `profilers/`).

```text
plan.py                  run key of a group (model, target, track); skips a group already published
run_track_b.py           the daily run (`run`), the long run (`convergence`), `aa-compare`, `merge-sweep`, `reread`
eval_sets.py             the fixed eval sets: manifest (select, derive), build, check
convergence_verdict.py   the L4 verdict (P1 to P5) and the golden baselines' store
report.py                publishes a run into the site's section, rebuilds its manifest, data and page
triage.py                ranks the commits since the last green run against a red run's fingerprint
prune_model.py           cuts a model to a few layers (the gates' model; a model too large to run whole)
smoke_verdict.py         the verdict of a pruned model's two-step smoke; run_track_b.py uses its served checks
recipes/                 rl_e2e.yaml (the Miles image, the models, stages, thresholds, what must be served), the
                         Miles recipes, the sweep's A/A calibration, the eval manifests, pruned-model recipes
runners/                 pod_setup.sh (a pod's setup), run_miles_grpo.sh (one Miles run), rollout_sweep_abba.py
                         (the sweep), gpu_util_log.sh and mem_monitor.sh (a job's samples), the eval-score hook
gates/                   G1, G2, moe_routing_check.py, the pull-request router, the contract gates, the verdicts
                         of the sweep and of the pair, JSON Schemas (gates/README.md)
profilers/               a Miles log as a run JSON; Kineto traces by kernel
site/index.html          the dashboard: one file, no network access of its own, its data in data.js beside it
```

## 5. Repository Settings

1. **Labels**: create `ci:rl` ("RL checks: with ci:gpu, on a pull request that is not a draft").

2. **Variables** under **Settings → Secrets and variables → Actions → Variables**:

| Repository variable | Required | Value and purpose |
| --- | --- | --- |
| `AKLR_RL_SHARED_DIR` | Yes | Absolute path of the RL directory under `/shared_nfs` (item 4), mounted read-only in every RL pod |
| `AKLR_SHARED_HF_HUB_DIR` | Yes (daily and long run) | The HF hub cache under `/shared_nfs`, as e2e perf's: it holds `Qwen/Qwen3.5-35B-A3B` at the revision the recipe pins |
| `AKLR_RL_DAILY_SCHEDULE_ENABLED` | To enable scheduled runs | The string `true` |
| `AKLR_RL_DAILY_SCHEDULE_CRON` | Optional | Five-field cron, UTC. When unset, 16:17 UTC daily |
| `AKLR_RL_E2E_BOT_LOGIN` | To publish | The bot login used as the commit author (`<app name>[bot]`); unset, nothing is published or re-rendered |
| `AKLR_RL_E2E_DISPLAY_ENABLED` | To hide the RL section | `false` (any case) omits the section from the deployed site; the results stay in `site-data` |
| `AKLR_RL_GATE_GPUS` | Optional | `2` where the CI workspace admits a pod of part of a node: `rl-mechanism-gate` and the pruned smoke then ask for two cards. Unset, a whole node |
| `AKLR_MILES_CPU_RUNNER` | Optional | The label of a self-hosted CPU runner that keeps the Miles image: with it, `miles-cpu-compat` runs the 17 drift tests whole in the image every commit. Unset, the job is skipped and the tests run whole only in the RL pods |

3. **Publishing**: an environment `rl-e2e-bot` whose deployment branches allow only `main`, with the secrets `AKLR_RL_E2E_BOT_APP_ID` and `AKLR_RL_E2E_BOT_PRIVATE_KEY` of a GitHub App installed on this repository with `contents: write`. Add the App to the bypass list of the ruleset that protects `site-data`, as the other benchmarks' bots.

4. **The shared RL directory** (`AKLR_RL_SHARED_DIR`), read-only to the pods:

```text
datasets/dapo-math-17k/dapo-math-17k.jsonl    the training prompts; rl_e2e.yaml holds its sha256
datasets/eval/math500_100.jsonl               python3 -m rl_e2e eval-sets build --manifest rl_e2e/recipes/eval_sets/fixed_eval_math500_v2.json
                                                --math500 <MATH-500 test.jsonl> --out datasets/eval
datasets/eval/aime-2024.jsonl                 only for the long run's eval_set fixed_eval_v1:
                                              python3 -m rl_e2e eval-sets build --manifest rl_e2e/recipes/eval_sets/fixed_eval_v1.json
                                                --math500 <MATH-500 test.jsonl> --aime <aime-2024.jsonl> --out datasets/eval
                                              to accept either: python3 -m rl_e2e eval-sets check --manifest <that manifest> --dir datasets/eval
pruned/Qwen3.5-35B-A3B-4layer/                python3 -m rl_e2e prune build --recipe rl_e2e/recipes/pruned_models/qwen35_35b_a3b_4layer.yaml
                                                --source <the full checkpoint> --out pruned/Qwen3.5-35B-A3B-4layer
stack/<stack.json's aiter>/site/              optional: that AITER installed for the Miles image (pip install --target, then
stack/<stack.json's aiter>/aiter_jit/           touch site/.ok) and its built modules. Without it each job installs AITER and
                                                builds its modules as they are first called: the first servers start slower
```

5. **The Miles image** is pinned in [`recipes/rl_e2e.yaml`](recipes/rl_e2e.yaml) (`image`), not in `stack.json`: a change to `stack.json` re-measures every kernel. The CI workspace must be able to pull it.

## 6. Tests

```bash
python3 -m pytest -q tests/benchmarks/rl_e2e tests/benchmarks/test_rl_e2e.py
```

CPU only. `tests/benchmarks/rl_e2e/fakes/` stands in for SGLang (a server that sleeps as a rollout engine computes) and for the Miles runner, so the whole daily job, the long run and the publication run end to end without a GPU.
