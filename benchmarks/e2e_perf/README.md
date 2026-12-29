# Daily E2E Perf CI Guide

[中文](README.zh.md)

This guide covers the AKLR daily end-to-end performance pipeline, GitHub triggers, local CLI, model configuration, and runner setup.

## 1. GitHub Runner Pipeline

[e2e-perf-ci.yaml](../../.github/workflows/e2e-perf-ci.yaml) (workflow name `AKLR-e2e-perf-ci`) runs an AKLR on/off ablation across concurrency points for each model × target × framework group. It calls [benchmark.yaml](../../.github/workflows/benchmark.yaml), the workflow e2e, mono and accuracy share, which contains five jobs: `schedule-gate` runs only on scheduled ticks and decides whether the cron is due (section 1.3); the other four are:

```mermaid
%%{init: {"htmlLabels": false, "flowchart": {"htmlLabels": false, "wrappingWidth": 400}}}%%
flowchart TD
    T["Manual, PR label,<br>or scheduled trigger"] --> P["plan<br>select groups,<br>skip unchanged ones"]
    L["site-data e2e/latest.json"] -.->|"Published run keys"| P
    P --> S["sweep<br>one matrix job<br>per group"]
    S --> R["report<br>pair off/on points,<br>render pages"]
    R -->|"main, schedule or<br>publish checked"| D["publish<br>replace this run's<br>groups in e2e/"]
    D -.->|"workflow_run"| W["site.yaml<br>deploy site-data<br>to Pages"]
    P -.->|"Upload"| A["e2e-plan artifact"]
    A -.->|"Read plan.json"| S
    A -.->|"Read manifest.json"| R
    S -.->|"Upload"| E["e2e-results artifact"] -.-> R
    R -.->|"Upload"| F["e2e-site artifact"] -.-> D
```

### 1.1 Manual Trigger

Open the [AKLR-e2e-perf-ci workflow](https://github.com/AMD-AGI/AKLR/actions/workflows/e2e-perf-ci.yaml) and click **Run workflow**. Only the reviewers in `main`'s [`allowlist.yaml`](../allowlist.yaml) may start or re-run a manual run, and only from `main` or `refactor/main` (the GPU runners take only `refactor/main`'s jobs until it merges into `main`); only `main`'s runs publish. Re-run with **Re-run all jobs**: a re-run that reuses the plan skips sweep and report.

| Setting / input | Default | Meaning |
| --- | --- | --- |
| Branch / Use workflow from | Default branch, `main` | `main` or `refactor/main`; other branches fail the plan |
| `models` | `all` | Model IDs in `e2e.yaml`, comma-separated, such as `glm53-fp4`; `all` selects every model |
| `frameworks` | `all` | `sglang` and/or `vllm`, comma-separated, or `all` |
| `targets` | `all` | Machines of [`../targets.yaml`](../targets.yaml), comma-separated, such as `mi355x`, or `all` |
| `force` | `true`, checked | Measure every selected group, even if unchanged since its published result |
| `publish` | `false`, unchecked | When checked, replace the measured groups on the site with this run's results (section 1.4) |

### 1.2 Trigger with a PR Label

For a PR from a branch in this repository targeting `main` or `refactor/main`, add **`ci:e2e-perf`** and one or more machine labels, **`ci:mi355x`** or **`ci:mi300x`** (`ci:<target>` of [`../targets.yaml`](../targets.yaml)), under **Labels** on the PR page.

| Trigger | Groups | Skips unchanged groups | Publish Pages |
| --- | --- | --- | --- |
| PR labels `ci:e2e-perf` and `ci:<target>` | Every framework of the models an allowlisted reviewer's `/e2e-perf` comment names, on the targets of the PR's machine labels | No | No |

Notes:

- Opening a PR, pushing new commits to it, or reopening it triggers a run when it carries this label. Adding a label starts a run only when it is `ci:e2e-perf` or a machine label and `ci:e2e-perf` is on the PR.
- Pushing new commits while keeping the label cancels that PR's running or queued e2e run and starts a new one.
- A reviewer in `allowlist.yaml` authorizes the run and picks its models with a PR comment whose first line starts with `/e2e-perf` followed by model IDs in `e2e.yaml`, ignoring case, separated by commas or spaces, such as `/e2e-perf glm53-fp4, kimik3-fp4`; `/e2e-perf all`, with `all` as the only name, selects every model. The latest such comment counts; names that are not model IDs are skipped, and a comment that selects no model skips the run.
- The machine labels choose where it runs: each `ci:<target>` on the PR adds that machine. Without one the run is skipped; with only machines that none of the selected models has a recipe for, the plan fails.
- A comment does not start a run. After a reviewer comments, re-run all jobs or push a new commit. Authorization uses `main`'s `allowlist.yaml`, so a PR that edits the list takes effect only after it merges.

### 1.3 Scheduled Runs

Set the repository variable `AKLR_E2E_PERF_SCHEDULE_ENABLED` to `true` to enable scheduled runs. `AKLR_E2E_PERF_SCHEDULE_CRON` sets when, in GitHub Actions' five-field cron (minute hour day-of-month month day-of-week, UTC); when unset it is `23 2 * * *` (02:23 UTC daily).

| Trigger | Groups | Skips unchanged groups | Publish Pages |
| --- | --- | --- | --- |
| Schedule | Every group in `e2e.yaml` | Yes | Yes |

### 1.4 Publishing to the Site

Every result on the site comes from `main`; PR runs only upload the `e2e-site` artifact. The publish job runs for scheduled runs and for manual runs with `publish` checked. publish:

- replaces this run's groups and keeps the groups the run skipped or did not select;
- keeps a group already published from a newer `main` commit;
- replaces a group's results only with a completed attempt, every point matched. An incomplete attempt keeps the numbers of a group that already holds matched pairs and records itself in the row's `last_attempt`: the index shows the attempt's status and error, greys the kept numbers and names their run ("run N (date); the numbers are still from run M (date)"), and `section.json` counts the row by the attempt's status. The kept row keeps its old run key, so the next scheduled run measures the group again; a completed attempt replaces the row;
- drops groups no longer in `e2e.yaml`, and archives each group's `results.json` under `e2e/runs/<run-id>/`;
- rewrites `e2e/latest.json`, `e2e/index.html` and `e2e/section.json`.

[site.yaml](../../.github/workflows/site.yaml) runs after each scheduled or manual `AKLR-e2e-perf-ci` run on `main` completes and deploys the newest `site-data` to GitHub Pages.

## 2. CLI Commands

### 2.1 Environment and Entry Point

Run the commands in this section from `benchmarks` in the repository.

```bash
# Start at the repository root
cd benchmarks
python3 -m pip install pyyaml==6.0.3
python3 -m e2e_perf pipeline --help
```

| Command | Purpose |
| --- | --- |
| `pipeline` | Run one model/target/framework through plan → sweep → report → cleanup |
| `plan` | Select groups, compute run keys, skip unchanged ones, and write a `plan.json` per group plus `manifest.json` |
| `sweep` | Measure one group in its pinned Docker image: install the current checkout with `scripts/install_aklr.sh`, read the weight snapshot into the page cache (32 files at a time, kept mapped until the first mode's server is ready, so that it does not load them cold), then AKLR off and on. Before each mode's server starts, it waits until `amd-smi` reads 0% VRAM use on every GPU; after 300 seconds it aborts |
| `report` | Pair AKLR off/on points and render the index, one page per measured group, and `manifest.json` |
| `publish` | Merge a `report` site into `e2e/` of a `site-data` checkout (section 1.4) |
| `rerender` | Re-render the pages in `e2e/` of a `site-data` checkout from the results it holds, with this checkout's code |

### 2.2 Run One Group with pipeline

`pipeline` tests one model/target/framework at a time and requires `--model <id>`. `--commit` is the AKLR commit to measure. The example assumes the pinned weight snapshot is already cached in `/data/hf/hub`.

```bash
python3 -m e2e_perf pipeline \
  --model glm53-fp4 \
  --framework sglang \
  --commit "$(git rev-parse HEAD)" \
  --hub /data/hf/hub \
  --out /data/e2e/local-001
```

| Option | Description |
| --- | --- |
| `--config` | Custom YAML path; defaults to `e2e.yaml` in this directory |
| `--model` | Required model ID |
| `--target` | Target ID; optional only when the model has one target |
| `--framework` | `sglang` or `vllm`; optional only when that target has one framework |
| `--commit` | Required: the AKLR commit to measure; part of the run key |
| `--hub` | Required: host HF hub cache, mounted read-only and used offline |
| `--out` | Required: a fresh run directory containing `plan/`, `results/` and `site/` |

### 2.3 Run the Stages

The example assumes the pinned weight snapshot is already cached in `/data/hf/hub`. Run, work and cache directories must be outside the source checkout, and plan and sweep must use the same `--run-id`.

```bash
python3 -m e2e_perf plan \
  --models glm53-fp4 \
  --frameworks sglang \
  --commit "$(git rev-parse HEAD)" \
  --run-id local-001 \
  --out /data/e2e/local-001/plan

python3 -m e2e_perf sweep \
  --plan /data/e2e/local-001/plan/models/glm53-fp4/targets/mi355x/frameworks/sglang/plan.json \
  --hub /data/hf/hub \
  --run-id local-001 \
  --out /data/e2e/local-001/results/models/glm53-fp4/targets/mi355x/frameworks/sglang

python3 -m e2e_perf report \
  --plan /data/e2e/local-001/plan/manifest.json \
  --results /data/e2e/local-001/results \
  --out /data/e2e/local-001/site
```

| Command | Option | Description |
| --- | --- | --- |
| `plan` | `--config` | Custom YAML path; defaults to `e2e.yaml` in this directory |
| `plan` | `--models` / `--frameworks` / `--targets` | Comma-separated IDs or `all` (default) |
| `plan` | `--commit` | Required: the AKLR commit to measure; part of the run key |
| `plan` | `--latest` | `site-data` `e2e/latest.json`; a missing or empty file means nothing published |
| `plan` | `--force` | Measure every selected group, skipping none |
| `plan` | `--run-id` | Defaults to `$GITHUB_RUN_ID`, else `local` |
| `plan` | `--pr-comments` / `--pr-labels` / `--allowlist` / `--manual-actor` / `--manual-ref` | CI authorization (sections 1.1 and 1.2); `--allowlist` defaults to `benchmarks/allowlist.yaml` |
| `sweep` | `--plan` / `--out` | Required: one group's `plan.json` and its result directory |
| `sweep` | `--hub` | Host HF hub cache, mounted read-only and used offline |
| `sweep` | `--cache` / `--work` | Host kernel cache and work directory; default to `<out>/cache` and `<out>/work` |
| `sweep` | `--run-id` | Defaults to `$GITHUB_RUN_ID`, else `local`; must match the plan's for report to accept the results |
| `report` | `--run-url` | CI run link shown in the pages |

### 2.4 Output Directory

```text
<run>/
├── plan/
│   ├── manifest.json
│   └── models/<model-id>/targets/<target-id>/frameworks/<framework>/plan.json
├── results/models/<model-id>/targets/<target-id>/frameworks/<framework>/
│   ├── launcher.log
│   ├── install.log
│   ├── results.json
│   ├── cache/                 # Default --cache
│   ├── work/                  # Default --work; holds the pinned InferenceX client
│   └── attempts/<attempt-id>/<mode>/
│       ├── server.log
│       └── <workload>/c<conc>/
│           ├── result.json
│           ├── client.log
│           └── dry-run/           # The point's unscored dry run: result.json, client.log
└── site/
    ├── index.html
    ├── manifest.json
    └── models/<model-id>/targets/<target-id>/frameworks/<framework>/
        ├── index.html
        └── results.json
```

`<mode>` is `disabled` (AKLR off) or `enabled` (AKLR on). Each point records total tok/s/GPU (`total_token_throughput` / `gpus`) and P90 tok/s/user (1000 / P90 TPOT); a point counts only when every request completed.

## 3. Configuration

### 3.1 e2e.yaml Fields

The client is InferenceX's `infx.bench_serving` at the commit [`benchmarks/inferencex.yaml`](../inferencex.yaml) pins for every benchmark. The current configuration, abridged:

```yaml
workloads:
  - id: 8k1k
    isl: 8192
    osl: 1024
    random_range_ratio: 1.0
    num_prompts_per_conc: 10
    min_num_prompts: 100
    warmups_per_conc: 2
    dry_run_prompts_per_conc: 10
    seed: 0
models:
  glm53-fp4:
    display_name: GLM-5.3 MXFP4
    family: GLM
    weights:
      repo: amd/GLM-5.3-Quark-MXFP4-AttnFP8
    concurrency: [1, 2, 8, 16, 48]
    targets:
      mi355x:
        frameworks: [sglang]
  # The other models follow the same shape
```

| Field | Description |
| --- | --- |
| `workloads[].id` | Workload ID, distinct, with the same rules as model IDs |
| `workloads[].isl` / `osl` | Random input and output lengths in tokens; positive integers |
| `workloads[].random_range_ratio` | Passed to the client's `--random-range-ratio` |
| `workloads[].num_prompts_per_conc` | Prompts per point = max(this × concurrency, `min_num_prompts`); a positive integer |
| `workloads[].min_num_prompts` | Floor on prompts per point, a positive integer, so low-concurrency points are not too noisy |
| `workloads[].warmups_per_conc` | Warm-up requests per point = this × concurrency |
| `workloads[].dry_run_prompts_per_conc` | Before each point, on the same server and unscored, a dry run sends this × concurrency prompts of seed `(seed + concurrency + 1000000) mod 2³²`, all of which must complete, so the point is not the first to compile its batches' kernels; the client's warm-ups, a wave or two that start and finish together, do not meet the mixes of prefills and decodes that drifting waves make, and its own seed keeps its prompts out of a prefix cache. An int ≥ 0; 0 is no dry run. The point records it in `dry_run_s` |
| `workloads[].seed` | Client random seed, an int; each point sends `seed + concurrency`, the same in both AKLR modes, so points with the same prompt count do not repeat prompts a prefix cache would serve |
| `models.<id>` | Model identity for CLI selection, directories and results; 1–64 lowercase letters, digits, `_` or `-`, starting with a letter or digit |
| `display_name` | Required name shown in reports |
| `family` | Required model series; its recipes live in `recipes/<family>/` |
| `weights.repo` / `weights.revision` | Hugging Face repository, and an optional commit SHA. Without one the server loads the snapshot the hub's `refs/main` names, else the repository's only snapshot, and the results record the revision it loaded; the run key then does not follow the hub's copy, so a new copy is measured on the next change to the group |
| `concurrency` | Non-empty list of distinct positive integers; every workload runs at each |
| `targets.<target-id>` | A machine in [`../targets.yaml`](../targets.yaml), such as `mi355x`. Its GPUs (every visible GPU must match the name regex and architecture, and the GPU count must equal `gpu_count`) and its runner come from there |
| Target-level `frameworks` | List of `sglang` and/or `vllm`; each is one group with its own recipe |

Every configured group is measured; there is no `enabled` flag. Plan takes the server image from the framework's CI image in [`stack.json`](../../stack.json) for the target's GPU architecture.

### 3.2 Add a Model

Add an entry under `models:` in `e2e.yaml` in the shape above, then add one recipe per framework at `recipes/<family>/<target-id>/<framework>/serving.<model-id>.json`. There is no recipe schema file; follow the existing recipes, such as [serving.glm53-fp4.json](recipes/GLM/mi355x/sglang/serving.glm53-fp4.json):

| Field | Description |
| --- | --- |
| `schema` | `1` |
| `gpus` | GPUs the server uses; must equal the single tensor-parallel size in the command (`--tp`, `--tp-size`, `--tensor-parallel-size` or `-tp`) and not exceed `gpu_count` |
| `served_model_name` | Model name the client requests |
| `aiter` | Optional: `image` (default) serves on the image's AITER; `stack` installs `stack.json`'s AITER over it |
| `launch.command` | Server argv; `${E2E_MODEL_PATH}` and `${E2E_PORT}` are replaced with the snapshot path and a free port |
| `launch.env` | Server environment. The sweep sets `AKLR_PLUGIN`, `AKLR_PLUGIN_SGLANG` / `AKLR_PLUGIN_VLLM` and `AKLR_PLUGIN_AITER` per mode |
| `runtime` | `ready_timeout_s`, `poll_s`, `point_timeout_s` |
| `notes` | Where the command comes from and what was changed |

Any change to a recipe, the weights, the workloads, the client or the target's runner changes the group's run key, so the next scheduled run measures it again.

Each group's sweep job runs on its target's runner (`targets.yaml`), in a container of the planned image, and reads the weights, and any draft model a recipe names, from the machine's HF hub cache, mounted read-only at `/mnt/hf_cache`: the host's `/mnt/hf_cache` on MI355X, the host path in the repository variable `AKLR_HF_CACHE_MI300X` on MI300X. The sweep fails when the repository, or a draft's snapshot, is missing. The cache holds one copy of a repository, which is why `e2e.yaml` pins none: the sweep loads whichever copy the cache holds.

The cache writes no `refs/`, and offline, huggingface_hub resolves a repository named without a revision only through its `refs/main`: the frameworks name draft models that way, and SGLang reads a draft's config at `main` even when the recipe pins its revision. So the e2e, mono and accuracy servers read the hub through a view in the work directory, `hf-hub/`, that links the hub's entries and gives a repository with no `refs/main` and a single snapshot a `refs/main` that names it. The hub itself stays read-only.

## 4. Repository Settings

1. Set these variables under **Settings → Secrets and variables → Actions → Variables**:

| Repository variable | Required | Value and purpose |
| --- | --- | --- |
| `AKLR_E2E_PERF_SCHEDULE_ENABLED` | To enable scheduled runs | Set to the string `true`; controls scheduled triggers only, independently of manual or PR label triggers |
| `AKLR_E2E_PERF_SCHEDULE_CRON` | Optional | Five-field cron, UTC, such as `23 2 */2 * *`. When unset, 02:23 UTC daily |
| `AKLR_HF_CACHE_MI300X` | To measure MI300X targets | The MI300X runner's HF hub cache, a host path; the sweep job of an MI300X group fails while it is unset |
| `AKLR_E2E_PERF_DISPLAY_ENABLED` | To hide the e2e section | Set to `false` (any case) to omit the e2e section from the deployed site. Unset or any other value shows it. The results stay in `site-data`. |

2. To publish reports, set the build and deployment source to **GitHub Actions** under **Settings → Pages**. The publish job runs in the `e2e-perf-bot` environment (deployment branches allow only `main`) and pushes as the `aklr-e2e-perf-ci` GitHub App:

| Name | Kind | Purpose |
| --- | --- | --- |
| `AKLR_E2E_PERF_BOT_APP_ID` | `e2e-perf-bot` environment secret | App ID for `actions/create-github-app-token` (token with `contents: write`) |
| `AKLR_E2E_PERF_BOT_PRIVATE_KEY` | `e2e-perf-bot` environment secret | The App's private key |
| `AKLR_E2E_PERF_BOT_LOGIN` | `e2e-perf-bot` environment variable | Bot login used as the commit author (`aklr-e2e-perf-ci[bot]`) |
