# Daily Accuracy CI Guide

[中文](README.zh.md)

This guide covers the AKLR daily accuracy pipeline: what it evaluates and how it judges, GitHub triggers, the site pages, local CLI, configuration, and runner setup.

## 1. GitHub Runner Pipeline

[accuracy-ci.yaml](../../.github/workflows/accuracy-ci.yaml) (workflow name `AKLR-accuracy-ci`) evaluates each selected group on its target's runner (a machine of [`../targets.yaml`](../targets.yaml), in a container of the planned image, reading the weights from the machine's HF hub cache as e2e's sweep does) and judges it against its reference. It calls [benchmark.yaml](../../.github/workflows/benchmark.yaml), the workflow e2e, mono and accuracy share, which contains five jobs: `schedule-gate` runs only on scheduled ticks and decides whether the cron is due (section 1.3); the other four are:

```mermaid
%%{init: {"htmlLabels": false, "flowchart": {"htmlLabels": false, "wrappingWidth": 400}}}%%
flowchart TD
    T["Manual, PR label,<br>or scheduled trigger"] --> P["plan<br>select groups, decide<br>whether a reference is built"]
    L["site-data accuracy/latest.json"] -.->|"Published run keys<br>and references"| P
    P --> S["sweep<br>one matrix job<br>per group"]
    S --> R["report<br>judge scores,<br>render pages"]
    R -->|"main, schedule or<br>publish checked"| D["publish<br>replace this run's<br>groups in accuracy/"]
    D -.->|"workflow_run"| W["site.yaml<br>deploy site-data<br>to Pages"]
    P -.->|"Upload"| A["accuracy-plan artifact"]
    A -.->|"Read plan.json"| S
    A -.->|"Read manifest.json"| R
    S -.->|"Upload"| E["accuracy-results artifact"] -.-> R
    R -.->|"Upload"| F["accuracy-site artifact"] -.-> D
```

### 1.1 Manual Trigger

Open the [AKLR-accuracy-ci workflow](https://github.com/AMD-AGI/AKLR/actions/workflows/accuracy-ci.yaml) and click **Run workflow**. Only the reviewers in `main`'s [`allowlist.yaml`](../allowlist.yaml) may start or re-run a manual run, and only from `main` or `refactor/main` (the GPU runners take only `refactor/main`'s jobs until it merges into `main`); only `main`'s runs publish. Re-run with **Re-run all jobs**: a re-run that reuses the plan skips sweep and report.

| Setting / input | Default | Meaning |
| --- | --- | --- |
| Branch / Use workflow from | Default branch, `main` | `main` or `refactor/main`; other branches fail the plan |
| `models` | `all` | Model IDs in `accuracy.yaml`, comma-separated, such as `glm53-fp4`; `all` selects every model |
| `frameworks` | `all` | `sglang` and/or `vllm`, comma-separated, or `all` |
| `targets` | `all` | Machines of [`../targets.yaml`](../targets.yaml), comma-separated, such as `mi355x`, or `all` |
| `mode` | `auto` | `auto` builds a reference only where none holds for the group's reference key; `reference` always rebuilds it; `daily` never builds one (section 2.2) |
| `force` | `true`, checked | Evaluate every selected group, even if unchanged since its published result |
| `publish` | `false`, unchecked | When checked, replace the evaluated groups on the site with this run's results (section 1.4) |

### 1.2 Trigger with a PR Label

For a PR from a branch in this repository targeting `main` or `refactor/main`, add **`ci:accuracy`** and one or more machine labels, **`ci:mi355x`** or **`ci:mi300x`** (`ci:<target>` of [`../targets.yaml`](../targets.yaml)), under **Labels** on the PR page.

| Trigger | Groups | Skips unchanged groups | Publish Pages |
| --- | --- | --- | --- |
| PR labels `ci:accuracy` and `ci:<target>` | Every framework of the models an allowlisted reviewer's `/accuracy` comment names, on the targets of the PR's machine labels | No | No |

Notes:

- Opening a PR, pushing new commits to it, or reopening it triggers a run when it carries this label. Adding a label starts a run only when it is `ci:accuracy` or a machine label and `ci:accuracy` is on the PR.
- Pushing new commits while keeping the label cancels that PR's running or queued accuracy run and starts a new one.
- A reviewer in `allowlist.yaml` authorizes the run and picks its models with a PR comment whose first line starts with `/accuracy` followed by model IDs in `accuracy.yaml`, ignoring case, separated by commas or spaces, such as `/accuracy glm53-fp4, glm53-fp8`; `/accuracy all` selects every model. The latest such comment counts; names that are not model IDs are skipped, and a comment that selects no model skips the run.
- The machine labels choose where it runs: each `ci:<target>` on the PR adds that machine. Without one the run is skipped; with only machines that none of the selected models has a recipe for, the plan fails.
- A comment does not start a run. After a reviewer comments, re-run all jobs or push a new commit. Authorization uses `main`'s `allowlist.yaml`.

### 1.3 Scheduled Runs

Set the repository variable `AKLR_ACCURACY_SCHEDULE_ENABLED` to `true` to enable scheduled runs. `AKLR_ACCURACY_SCHEDULE_CRON` sets when, in GitHub Actions' five-field cron (minute hour day-of-month month day-of-week, UTC); when unset it is `47 4 * * *` (04:47 UTC daily). Scheduled runs use mode `auto`.

| Trigger | Groups | Skips unchanged groups | Publish Pages |
| --- | --- | --- | --- |
| Schedule | Every group in `accuracy.yaml` | Yes, unless a reference must be built | Yes |

### 1.4 Publishing to the Site

Every result on the site comes from `main`; PR runs only upload the `accuracy-site` artifact, which cannot be imported: report records the run's trigger event and ref in the site's `manifest.json`, and publish takes only a run whose event is not `pull_request*` and whose ref is `refs/heads/main` (and so must the `--event`/`--ref` it is given), with `--run-id` equal to the site's own run id; a site of unknown trigger is refused too. The publish job runs for scheduled runs and for manual runs with `publish` checked. publish:

- first copies the section as it stands, without `runs/`, into `accuracy/history/<its last run id>/`, re-renders that copy for the dashboard's history menu and keeps the newest 30 such past states;
- replaces this run's groups and keeps the groups the run skipped or did not select;
- keeps a group already published from a newer `main` commit;
- keeps each group's reference in `latest.json`: this run's new one when complete, else the one it judged with, else the one published before;
- appends the run to the group's `history.json` (one point per date, the later run of a date wins, the last 30 dates);
- drops groups no longer in `accuracy.yaml`, and archives each group's `results.json` under `accuracy/runs/<run-id>/`;
- rewrites `accuracy/latest.json`, `accuracy/index.html` and `accuracy/section.json`.

```text
site-data/accuracy/
├── latest.json            # Per group: status, run key, scores, and the reference the next plan reuses
├── index.html
├── section.json           # The home page's entry: status counts and last run
├── history/<run-id>/      # A past state of the section, without runs/, re-rendered with the current code
├── models/<model-id>/targets/<target-id>/frameworks/<framework>/
│   ├── index.html         # Only for a group with results
│   ├── results.json
│   └── history.json
└── runs/<run-id>/models/<model-id>/targets/<target-id>/frameworks/<framework>/results.json
```

[site.yaml](../../.github/workflows/site.yaml) runs after each scheduled or manual `AKLR-accuracy-ci` run on `main` completes and deploys the newest `site-data` to GitHub Pages. [site-render.yaml](../../.github/workflows/site-render.yaml) with section `accuracy` (or `all`) re-renders the pages from the results `site-data` holds, with `main`'s code.

## 2. Evaluation

### 2.1 Suites

| Suite | What runs | Endpoint | Score |
| --- | --- | --- | --- |
| GSM8K | InferenceX's lm-eval task [`infx/evals/gsm8k.yaml`](https://github.com/SemiAnalysisAI/InferenceX) | `/v1/chat/completions` | `strict-match` exact match, in points; `flexible-extract` is recorded beside it |
| NIAH | lm-eval RULER `niah_single_2`, `niah_multikey_2` and `niah_multivalue` at 8K, 32K and 128K, 100 samples per task and length, greedy, at most 128 output tokens | `/v1/completions` | Per length, the mean of the three tasks' scores, in points |

### 2.2 Reference and Daily Phases

| Phase | AKLR | Repeats | When |
| --- | --- | --- | --- |
| `reference` | off | 3 (`reference.repeats`) | Mode `reference`, or mode `auto` when site-data holds no complete reference for the group's reference key, or the reference served another weights revision than the hub cache now holds |
| `daily` | on | 1 | Every evaluated group, after the reference phase if any |

A reference is complete when the run completed and every metric (GSM8K and each NIAH length that fits) scored in every repeat. For each metric:

```text
threshold = mean − max(3 × σ, min tolerance)
```

where mean and σ (sample standard deviation) are over the reference repeats, and the minimum tolerance is 1.0 point for GSM8K and 2.0 points per NIAH length. The daily score passes when it is at least its threshold.

### 2.3 Statuses

| Status | Meaning |
| --- | --- |
| `pass` | The daily score is at least its threshold |
| `fail` | The daily score is below its threshold |
| `error` | The metric was not evaluated or failed: setup, the server, lm-eval, a sample count mismatch, or unusable results |
| `pending` | Evaluated, but no complete reference holds for the group's reference key (for example mode `daily` with none, or a failed reference phase) |
## 3. CLI Commands

### 3.1 Environment and Entry Point

Run the commands in this section from `benchmarks` in the repository.

```bash
# Start at the repository root
cd benchmarks
python3 -m pip install pyyaml==6.0.3
python3 -m accuracy pipeline --help
```

| Command | Purpose |
| --- | --- |
| `pipeline` | Run one model/target/framework through plan → sweep → report → cleanup |
| `plan` | Select groups, compute reference and run keys, decide the phases, skip unchanged groups, and write a `plan.json` per group plus `manifest.json` |
| `inspect-images` | Write each planned group's `execution.json` from the image registry, for a sweep in a container of the image, which has no Docker |
| `sweep` | Evaluate one group in its pinned Docker image: install the current checkout with `scripts/install_aklr.sh`, refuse it unless it is the planned commit, prepare the clients, then run the planned phases |
| `report` | Judge the daily scores against the references and render the index, one page per evaluated group, and `manifest.json` |
| `publish` | Merge a `report` site into `accuracy/` of a `site-data` checkout (section 1.4) |
| `rerender` | Re-render the pages in `accuracy/` of a `site-data` checkout from the results it holds, and those of its past states under `history/`, with this checkout's code |

### 3.2 Run One Group with pipeline

`pipeline` evaluates one model/target/framework at a time and requires `--model <id>`. The example assumes the pinned weight snapshot is already cached in `/data/hf/hub`; the first run needs network access to prepare the clients.

```bash
python3 -m accuracy pipeline \
  --model glm53-fp4 \
  --framework sglang \
  --commit "$(git rev-parse HEAD)" \
  --hub /data/hf/hub \
  --work /data/accuracy/work \
  --out /data/accuracy/local-001
```

Without `--latest` no reference is published, so mode `auto` builds one (AKLR off ×3) before the daily phase. Pass a copy of `site-data`'s `accuracy/latest.json` to reuse its references, or `--mode daily` to skip the reference (the scores are then `pending`).

| Option | Description |
| --- | --- |
| `--config` | Custom YAML path; defaults to `accuracy.yaml` in this directory |
| `--model` | Required model ID |
| `--target` | Target ID; optional only when the model has one target |
| `--framework` | `sglang` or `vllm`; optional only when that target has one framework |
| `--commit` | Required: the AKLR commit to evaluate; part of the run key |
| `--mode` | `auto` (default), `daily` or `reference`, as plan takes |
| `--hub` | Required: host HF hub cache, mounted read-only and used offline |
| `--out` | Required: a fresh run directory containing `plan/`, `results/` and `site/` |
| `--work` / `--cache` | Persistent work directory (lm-eval venv, datasets) and kernel cache; without them, `<out>/work` and `<out>/cache` are deleted after the run |
| `--latest` | `site-data` `accuracy/latest.json`; its references are reused; missing means none |
| `--force` | Evaluate the group even when the published result matches |
| `--run-id` / `--run-url` | Shared run ID (generated if omitted) and the run link shown in the report |

### 3.3 Run the Stages

Run, work and cache directories must be outside the source checkout, and plan and sweep must use the same `--run-id`.

```bash
python3 -m accuracy plan \
  --models glm53-fp4 \
  --frameworks sglang \
  --mode auto \
  --commit "$(git rev-parse HEAD)" \
  --run-id local-001 \
  --out /data/accuracy/local-001/plan

python3 -m accuracy sweep \
  --plan /data/accuracy/local-001/plan/models/glm53-fp4/targets/mi355x/frameworks/sglang/plan.json \
  --hub /data/hf/hub \
  --work /data/accuracy/work \
  --run-id local-001 \
  --out /data/accuracy/local-001/results/models/glm53-fp4/targets/mi355x/frameworks/sglang

python3 -m accuracy report \
  --plan /data/accuracy/local-001/plan/manifest.json \
  --results /data/accuracy/local-001/results \
  --out /data/accuracy/local-001/site
```

| Command | Option | Description |
| --- | --- | --- |
| `plan` | `--config` | Custom YAML path; defaults to `accuracy.yaml` in this directory |
| `plan` | `--models` / `--frameworks` / `--targets` | Comma-separated IDs or `all` (default) |
| `plan` | `--commit` | Required: the AKLR commit to evaluate; part of the run key |
| `plan` | `--mode` | `auto` (default), `daily` or `reference` (section 2.2) |
| `plan` | `--latest` | `site-data` `accuracy/latest.json`; a missing or empty file means nothing published |
| `plan` | `--force` | Evaluate every selected group, skipping none |
| `plan` | `--run-id` | Defaults to `$GITHUB_RUN_ID`, else `local` |
| `plan` | `--pr-comments` / `--pr-labels` / `--allowlist` / `--manual-actor` / `--manual-ref` | CI authorization (sections 1.1 and 1.2); `--allowlist` defaults to `benchmarks/allowlist.yaml` |
| `sweep` | `--plan` / `--out` | Required: one group's `plan.json` and its result directory |
| `sweep` | `--hub` | Host HF hub cache, mounted read-only and used offline |
| `sweep` | `--cache` / `--work` | Host kernel cache and work directory; default to `<out>/cache` and `<out>/work`. Reuse `--work` across runs to keep the lm-eval venv and the datasets |
| `sweep` | `--run-id` | Defaults to `$GITHUB_RUN_ID`, else `local`; must match the plan's for report to accept the results |
| `report` | `--run-url` | CI run link shown in the pages |

### 3.4 Output Directory

```text
<run>/
├── plan/
│   ├── manifest.json
│   └── models/<model-id>/targets/<target-id>/frameworks/<framework>/plan.json
├── results/models/<model-id>/targets/<target-id>/frameworks/<framework>/
│   ├── launcher.log
│   ├── install.log
│   ├── prefetch.log
│   ├── results.json
│   └── attempts/<attempt-id>/<phase>/       # reference or daily
│       ├── server.log
│       └── r<repeat>/
│           ├── gsm8k/{tasks/,client.log,lm-eval/}  # lm-eval/: results_*.json only
│           └── niah-<length>/{tasks/,client.log,lm-eval/}
├── work/ cache/                             # pipeline's defaults, deleted after the run;
│                                            # work/lm-eval/ keeps lm-eval's per-sample logs;
│                                            # work/data/<pins>/ the datasets and punkt_tab
└── site/
    ├── index.html
    ├── manifest.json
    └── models/<model-id>/targets/<target-id>/frameworks/<framework>/
        ├── index.html
        ├── results.json
        └── history.json
```

## 4. Configuration

### 4.1 accuracy.yaml Fields

GSM8K's task and chat-completions patch (`infx/evals`) come from the InferenceX commit [`benchmarks/inferencex.yaml`](../inferencex.yaml) pins for every benchmark.

| Field | Description |
| --- | --- |
| `client.lm_eval.repo` / `sha` | lm-evaluation-harness and the commit InferenceX pins; RULER's NIAH tasks come from it |
| `client.packages` | `name==version` pins installed with lm-eval: `wonderwords` and `nltk`, which NIAH's generator uses and lm-eval leaves unpinned |
| `client.nltk_data.repo` / `sha` / `punkt_tab_sha256` | nltk_data commit and checksum of `punkt_tab`, the sentence splitter NIAH's essay haystack uses |
| `reference.repeats` | Reference repeats, at least 2 |
| `reference.sigmas` | σ multiplier in the threshold |
| `suites.gsm8k.num_fewshot` / `samples` | Few-shot count and the number of questions lm-eval must score |
| `suites.gsm8k.metric` | The judged filter, `strict-match` or `flexible-extract`; the other is recorded |
| `suites.niah.tasks` / `lengths` / `samples` | RULER `niah_*` tasks, ascending lengths in tokens, samples per task and length |
| `suites.niah.max_gen_toks` / `max_conc` / `kv_fraction` | NIAH output budget and the concurrency formula's cap and KV fraction |
| `suites.<suite>.min_tolerance` | Minimum tolerance in points (per length for NIAH) |
| `suites.<suite>.dataset.repo` / `revision` | Dataset and its pinned 40-hex revision, fetched before the evaluations; GSM8K's task and NIAH's essay haystack read it at that revision, offline, from a cache of these pins only |
| `models.<id>` | Model identity: 1–64 lowercase letters, digits, `_` or `-`, starting with a letter or digit |
| `display_name` / `family` | Name shown in reports; model series, whose recipes live in `recipes/<family>/` |
| `weights.repo` | Hugging Face repository |
| `concurrency` | GSM8K concurrency, a positive integer |
| `targets.<target-id>` | A machine in [`../targets.yaml`](../targets.yaml), such as `mi355x`. Its GPUs (every visible GPU must match `gpu_name_pattern` and `arch`, and the count must equal `gpu_count`) and its runner, part of the reference key, come from there |
| `targets.<target-id>.frameworks` | List of `sglang` and/or `vllm`; each is one group with its own recipe |

### 4.2 Recipes

Each group serves with `recipes/<family>/<target-id>/<framework>/accuracy.<model-id>.json`, such as [accuracy.glm53-fp4.json](recipes/GLM/mi355x/sglang/accuracy.glm53-fp4.json):

| Field | Description |
| --- | --- |
| `schema` | `1` |
| `gpus` | GPUs the server uses; must equal the single tensor-parallel size in the command (`--tp`, `--tp-size`, `--tensor-parallel-size` or `-tp`) and not exceed `gpu_count` |
| `served_model_name` | Model name the clients request |
| `aiter` | Optional: `image` (default) or `stack`; with `stack`, `stack.json`'s AITER commit is part of the reference key |
| `launch.command` | Server argv; holds `${ACC_MODEL_PATH}` and `${ACC_PORT}` once each, as their own arguments, and no other `${...}`; must set `--context-length` (SGLang) or `--max-model-len` (vLLM), which bounds the NIAH lengths |
| `launch.env` | Server environment. The sweep sets `AKLR_PLUGIN`, `AKLR_PLUGIN_SGLANG` / `AKLR_PLUGIN_VLLM` and `AKLR_PLUGIN_AITER` per phase |
| `runtime` | `ready_timeout_s`, `poll_s`, `suite_timeout_s` |
| `notes` | Where the command comes from and what was changed |

## 5. Repository Settings

1. Set these variables under **Settings → Secrets and variables → Actions → Variables**:

| Repository variable | Required | Value and purpose |
| --- | --- | --- |
| `AKLR_ACCURACY_SCHEDULE_ENABLED` | To enable scheduled runs | Set to the string `true`; controls scheduled triggers only |
| `AKLR_ACCURACY_SCHEDULE_CRON` | Optional | Five-field cron, UTC, such as `47 4 * * *`. When unset, 04:47 UTC daily |
| `AKLR_HF_CACHE_MI300X` | To evaluate MI300X targets | The MI300X runner's HF hub cache, a host path; the sweep job of an MI300X group fails while it is unset |
| `AKLR_ACCURACY_DISPLAY_ENABLED` | To hide the accuracy section | Set to `false` (any case) to omit the accuracy section from the deployed site. Unset or any other value shows it. The results stay in `site-data`. |

The sweep container needs network access: each run installs lm-eval and downloads the datasets into a temporary work directory.

2. To publish reports, set the build and deployment source to **GitHub Actions** under **Settings → Pages**. The publish job (and site-render's `accuracy` job) runs in the `accuracy-bot` environment (deployment branches allow only `main`) and pushes as the accuracy bot GitHub App:

| Name | Kind | Purpose |
| --- | --- | --- |
| `AKLR_ACCURACY_BOT_APP_ID` | `accuracy-bot` environment secret | App ID for `actions/create-github-app-token` (token with `contents: write`) |
| `AKLR_ACCURACY_BOT_PRIVATE_KEY` | `accuracy-bot` environment secret | The App's private key |
| `AKLR_ACCURACY_BOT_LOGIN` | `accuracy-bot` environment variable | Bot login used as the commit author (`<app-slug>[bot]`) |
