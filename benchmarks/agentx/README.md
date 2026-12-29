# AgentX CI Guide

[中文](README.zh.md)

This guide covers the AKLR AgentX performance pipeline, GitHub triggers, local CLI, model configuration, and GitHub runner registration.

## 1. GitHub Runner Pipeline

[agentx-ci.yaml](../../.github/workflows/agentx-ci.yaml) contains five jobs: `schedule-gate` runs only on scheduled ticks and decides whether the cron is due (section 1.3); the other four are:

```mermaid
%%{init: {"htmlLabels": false, "flowchart": {"htmlLabels": false, "wrappingWidth": 400}}}%%
flowchart TD
    T["Manual, PR label,<br>or scheduled trigger"] --> P["plan<br>check recipes, add<br>run-layer fields"]
    X["InferenceX / cookbook"] -.->|"reviewed PR"| L["serving.#lt;model#gt;.json"] --> P
    P --> S["sweep<br>prepare the environment,<br>test models and points<br>serially, save results"]
    S --> R["report<br>validate results,<br>summarize outcomes"]
    R -->|"main, publishing<br>enabled"| D["publish<br>replace this run's<br>targets in agentx/"]
    D -.->|"workflow_run"| W["site.yaml<br>deploy site-data<br>to Pages"]
    P -.->|"Upload"| A["agentx-plan artifact"]
    A -.->|"Read serving.json"| S
    A -.->|"Read manifest.json"| R
```

Solid arrows show job execution order; dashed arrows show artifact uploads and reads. `agentx-plan` is uploaded once and read by both sweep and report. The report job waits for plan and sweep to finish; it can use the plan to report failures even when sweep fails. After sweep finishes the selected points, the job completes successfully as long as at least one measurement succeeded. When other points fail, its summary says **Partial success**; sweep fails on point results only when every measurement failed.

### 1.1 Trigger with a GitHub Runner

Open the [AKLR-agentx-ci workflow](https://github.com/AMD-AGI/AKLR/actions/workflows/agentx-ci.yaml), click **Run workflow**; only the reviewers in `main`'s `allowlist.yaml` may start or re-run a manual run, and only from `main` or `refactor/main` (the GPU runners take only `refactor/main`'s jobs until it merges into `main`; only `main`'s runs publish); re-run with **Re-run all jobs**, since a re-run that reuses the plan skips the sweep. Fill in the parameters below and click **Run workflow** in the form. See section 4 for runner registration and setup.

The form has **6 workflow inputs**, plus GitHub's **Branch / Use workflow from** selector: 7 settings in total. All 6 inputs can be left at their defaults.

| Setting / input | Default | Meaning |
| --- | --- | --- |
| Branch / Use workflow from | Default branch, `main` | `main` or `refactor/main`; other branches fail the plan |
| `models` | `all` | Enabled model IDs, separated by commas, such as `glm53-fp4`; `all` selects every enabled model |
| `targets` | `all` | Enabled target IDs within the selected models, such as `mi355x`, separated by commas; selected runs execute serially in plan order |
| `frameworks` | `all` | Enabled serving frameworks within the selected targets, `sglang` and/or `vllm`, comma-separated |
| `points` | Empty | Smoke run: recipe `ARM:CONC` points, such as `tp8-ep1-none-spec-mtp:1`, separated by commas; requires exactly one selected model/target/framework run; empty runs every Pareto point in the recipe |
| `duration_s` | Empty | Override each point's measurement duration in seconds; a positive integer such as `60`; empty inherits the recipe duration, currently `3600` seconds for AgentX |
| `publish` | `false`, unchecked | When checked, replace the corresponding content on the site with this run's measured targets (section 1.4) |

### 1.2 Trigger with a PR Label

For a PR from a branch in this repository targeting `main`, add **`ci:agentx-mi355x`** under **Labels** on the PR page to trigger AgentX CI.

| Trigger | Model / target scope | Points | Duration per AKLR off/on measurement | Publish Pages |
| --- | --- | --- | --- | --- |
| PR label `ci:agentx-mi355x` | Enabled frameworks of the enabled targets, of the models an allowlisted reviewer's `/agentx-mi355x` comment names | Recipe Pareto points | 600 seconds | No |

Notes:

- Opening a PR, pushing new commits to it, or reopening it triggers a run when it carries this label. A label event starts AgentX tests only when the newly added label is `ci:agentx-mi355x`.
- Pushing new commits while keeping the label triggers a new run and automatically cancels that PR's running or queued AgentX run.
- A reviewer in `allowlist.yaml` authorizes the run and picks its models with a PR comment whose first line is `/agentx-mi355x` followed by model ids in `agentx.yaml`, ignoring case, separated by commas or spaces, such as `/agentx-mi355x glm53-fp4, glm53-fp8`; `/agentx-mi355x all`, with `all` as the only name, runs every enabled model.
- A comment does not start a run. After a reviewer comments, re-run all jobs or push a new commit. Authorization uses `main`'s `allowlist.yaml`, so a PR that edits the list takes effect only after it merges. The authorization stays with the PR, so later commits run under the same request until a reviewer comments again.

### 1.3 Scheduled Runs

Set the repository variable `AKLR_AGENTX_SCHEDULE_ENABLED` to `true` to enable scheduled runs. `AKLR_AGENTX_SCHEDULE_CRON` sets when, in GitHub Actions' five-field cron (minute hour day-of-month month day-of-week, UTC); when unset it is `17 10 * * 5` (10:17 UTC on Fridays).

| Trigger | Model / target scope | Points | Duration per AKLR off/on measurement | Publish Pages |
| --- | --- | --- | --- | --- |
| Schedule | All enabled frameworks of the enabled targets | Recipe Pareto points | 3600 seconds | Yes |

### 1.4 Publishing to the Site

Every result on the site comes from `main`. Each CI writes only its own directory of the `site-data` branch. [site.yaml](../../.github/workflows/site.yaml) is the only workflow in the repository with `pages: write`, and it deploys this branch to GitHub Pages. **site.yaml** runs after each `AKLR-agentx-ci` run on `main` completes, or manually. It deploys the newest `site-data`: every directory with a `section.json`, plus a home page built from those files. A machine switch at the top right of every page (but the kernels') shows one machine of [`../targets.yaml`](../targets.yaml) at a time; each `section.json` records its results on each machine under `machines`.

## 2. CLI Commands

### 2.1 Environment and Entry Point

Run the commands in this section from `benchmarks` in the repository.

```bash
# Start at the repository root
cd benchmarks
python3 -m pip install pyyaml==6.0.3 jsonschema==4.26.0
python3 -m agentx pipeline --help
```

| Command | Purpose |
| --- | --- |
| `pipeline` | Run one model/target/framework through plan → sweep → report → cleanup |
| `plan` | Load recipe files for one or more model/target/framework runs and generate a manifest for report validation |
| `sweep` | Install the current checkout in Docker, try once to warm up SGLang's Rust TreeCore (skipped when the image has no TreeCore registry; a failure only warns), then execute a serving plan. Before each point's server starts, it waits until `amd-smi` reads 0% VRAM use on every GPU; after 300 seconds it aborts the sweep |
| `report` | Render a single result; with `--plan`, validate the plan, build a site, and manage baselines |
| `publish` | Merge a site from `report --plan` into `agentx/` of a `site-data` checkout by model/target/framework run (section 1.4) |
| `rerender` | Re-render the pages in `agentx/` of a `site-data` checkout from the results it holds, with this checkout's code |
| `check-recipes` | Check every recipe under `recipes/` against `serving.schema.json` and `agentx.yaml`, without Docker or a registry |

### 2.2 Run the Pipeline

`pipeline` tests one model/target/framework run at a time and requires `--model <id>`. You can omit `--target` when the model has exactly one enabled target, and `--framework` when the target has exactly one enabled framework. The example assumes that pinned model weights are already cached in `/data/hf/hub`: the hub must hold the snapshot of `weights.revision`, and its `refs/main` must contain exactly that revision.

```bash
python3 -m agentx pipeline \
  --model glm53-fp4 \
  --target mi355x \
  --framework sglang \
  --hub /data/hf/hub \
  --out /data/agentx/run-001
```

`--out` must be a new directory that does not exist yet. When the run finishes, open `/data/agentx/run-001/site/index.html`.

The pipeline produces this directory structure:

```text
<out>/
├── plan/
│   ├── manifest.json
│   └── models/<model-id>/targets/<target-id>/frameworks/<framework>/serving.json
├── results/models/<model-id>/targets/<target-id>/frameworks/<framework>/
│   ├── install.log
│   ├── prepare_traces.log
│   ├── results.json
│   └── attempts/<attempt-id>/<mode>/points/<exp-name>/
│       ├── server.log
│       ├── client.log
│       └── ...
├── site/
│   ├── index.html
│   ├── manifest.json
│   └── models/<model-id>/targets/<target-id>/frameworks/<framework>/
│       ├── index.html
│       ├── results.json
│       ├── report.json
│       └── baseline-pareto.json
├── work/                  # Temporary runtime and trace caches
└── cache/                 # Temporary build and other caches
```

`<mode>` is `disabled` (AKLR off) or `enabled` (AKLR on). AKLR on turns on the framework's plugin (`AKLR_PLUGIN_SGLANG=1` or `AKLR_PLUGIN_VLLM=1`) and the aiter plugin (`AKLR_PLUGIN_AITER=1`), with `AKLR_PLUGIN=1`; AKLR off sets the three switches to `0`. Logs appear only after the corresponding stage has started. The default `work/` and `cache/` directories are removed when the local pipeline finishes. Directories supplied explicitly with `--work` and `--cache` are retained.

Common options:

| Option | Description |
| --- | --- |
| `--config` | Custom YAML path; defaults to `agentx.yaml` in this directory |
| `--model` | Required: exactly one enabled model ID; `all` and comma-separated lists are not accepted |
| `--target` | Exactly one enabled target ID; optional only when the model has one enabled target |
| `--framework` | `sglang` or `vllm`; optional only when the target has one enabled framework |
| `--points` | Smoke filter over the recipe points, as `ARM:CONC,ARM:CONC`; excludes the run from baseline promotion |
| `--duration` | Override DURATION per point in seconds; excludes the run from baseline promotion |
| `--model-path` | Use a model directory visible inside the container; does not add a mount and excludes the run from baseline promotion |
| `--git-dir` | Checkout used to generate AKLR commit history for `report.json` (the report section is temporarily hidden); defaults to this repository |

### 2.3 Run Individual Stages

First, build the plan from the recipe file:

```bash
python3 -m agentx plan \
  --models glm53-fp4 \
  --targets mi355x \
  --frameworks sglang \
  --run-id staged-001 \
  --out /data/agentx/staged-001/plan

python3 -m json.tool /data/agentx/staged-001/plan/manifest.json
```

Once the run's status in the manifest is `resolved`, run it in Docker:

```bash
python3 -m agentx sweep \
  --serving /data/agentx/staged-001/plan/models/glm53-fp4/targets/mi355x/frameworks/sglang/serving.json \
  --hub /data/hf/hub \
  --run-id staged-001 \
  --work /data/agentx/staged-work/sweep-glm53 \
  --cache /data/agentx/staged-cache \
  --out /data/agentx/staged-001/results/models/glm53-fp4/targets/mi355x/frameworks/sglang
```

Finally, generate the index and model reports:

```bash
python3 -m agentx report \
  --plan /data/agentx/staged-001/plan/manifest.json \
  --results /data/agentx/staged-001/results \
  --baseline-dir /data/agentx/run-001/site \
  --out /data/agentx/staged-001/site
```

Omit `--baseline-dir` when no baseline exists yet. `plan --models`, `--targets` and `--frameworks` support the multiple runs used by CI; this local example runs one. The report's `--results` points to the root containing `models/`, while sweep's `--out` points to the specific framework directory. Planning and execution must use the same `--run-id`. AKLR commit links point at `${GITHUB_SERVER_URL}/${GITHUB_REPOSITORY}`, which GitHub Actions sets; outside Actions they default to `https://github.com/AMD-AGI/AKLR`.

## 3. Configuration

### 3.1 agentx.yaml Fields

The current configuration is:

```yaml
models:
  glm53-fp4:
    enabled: true
    display_name: GLM-5.3 MXFP4
    family: GLM
    precision: mxfp4
    weights:
      repo: amd/GLM-5.3-Quark-MXFP4-AttnFP8
      revision: 6d884236d374188085584333d8672ec534afdc27
    targets:
      mi355x:
        frameworks:
          sglang:
            recipe_source:
              kind: inferencex
              repo: SemiAnalysisAI/InferenceX
              ref: main
              config_key: glm5.3-fp4-mi355x-sglang-agentic-mtp
              expect:
                config_file: inferencex-e2e/configs/amd-master.yaml
                recipe: inferencex-e2e/benchmarks/single_node/srt-slurm-recipes/glm5.3/sglang/mi355x-fp4-mtp/agentic.yaml
                model: amd/GLM-5.3-Quark-MXFP4-AttnFP8
                model-prefix: glm5.3
                framework: sglang
                runner_pattern: mi355x
  # The other models follow the same shape
```

| Field | Description |
| --- | --- |
| `models.<id>` | Model identity for CLI selection, directories, and separate baselines; 1–64 lowercase letters, digits, `_`, or `-`, starting with a letter or digit; `all` is reserved |
| `enabled` | Model, target or framework flag, default `true`; disabled entries cannot be selected even by explicit ID |
| `display_name` | Name shown in reports; defaults to the model ID |
| `family` | Required model series; its recipes live in `recipes/<family>/`, such as `GLM` or `MiniMax` |
| `precision` | Required weight precision of the model, such as `mxfp4` |
| `models.<id>.targets.<target-id>` | A machine in [`../targets.yaml`](../targets.yaml) the model runs on, such as `mi355x`. Its GPUs (`gpu_name_pattern`, `arch`, `gpu_count`) and the runner that measures it come from there |
| `models.<id>.targets.<target-id>.frameworks.<framework>` | Serving framework of a target: `sglang` or `vllm`. Each model/target/framework is one run with its own recipe file, directories and baselines |
| Framework-level `recipe_source.kind` | Where this framework's recipe comes from: `inferencex` or `cookbook`. Set explicitly; switching sources is a reviewed change. `plan` requires the recipe's `source` to match it: the same `kind`, plus the same `config_key` for `inferencex` or the same `url` for `cookbook` |
| Framework-level `recipe_source.*` (other keys) | Where the recipe was taken from. Recipes are written by hand, or for `inferencex` lanes with `python3 -m recipe_gen daily-recipe --agentx-points`, which also prints this block. For `inferencex`: `repo`, `ref`, `config_key` (entry key in the upstream master configuration) and `expect` (`config_file`, `recipe`, `model`, `model-prefix`, `framework`, `runner_pattern`). For `cookbook`: e.g. `framework` and `url`. Apart from `config_key`/`url` above, these keys record provenance and no code checks them |
| `weights.repo` | Hugging Face model repository, configured separately for each model |
| `weights.revision` | Pinned weight commit SHA, used for the snapshot path that the server loads; like srtctl, the server gets no `--revision` |
| `advisory_env` | Optional global additional server environment; use string values |
| `models.<id>.advisory_env` | Model-level environment overriding global values. Conflicts with keys already set in the recipe's `launch.env` are rejected; `plan` sets device variables itself |
| `models.<id>.targets.<target-id>.advisory_env` | Target-level environment overriding model and global values; conflicts with the recipe's `launch.env` keys are also rejected |
| `...frameworks.<framework>.advisory_env` | Framework-level environment overriding the levels above. Do not set AKLR's switches here (`AKLR_PLUGIN`, the framework's plugin switch and `AKLR_PLUGIN_AITER`); the executor sets them per mode. The same conflict rule applies |
| `...frameworks.<framework>.aiter` | The AITER both modes serve on: `image` (default), the serving image's own, or `stack`, the commit `stack.json` pins, installed over it. `stack` has the `aiter.plugin` interface, through which the enabled mode serves AITER's ops from AKLR's kernels |

Targets and frameworks within a model share its `weights` and `precision`. Plan takes the server image from the framework's CI image in [`stack.json`](../../stack.json).

### 3.2 Add a Model

A model is added in two steps: describe it in `agentx.yaml`, then generate its recipe file.

Add a separate entry under the existing `models:` mapping. Replace the angle-bracket placeholders below with real values before use:

```yaml
  new-model:
    enabled: true
    display_name: New Model
    family: NewFamily
    precision: <weight precision, such as bf16 or mxfp4>
    weights:
      repo: <Hugging Face owner/model>
      revision: <pinned 40-character weight commit SHA>
    targets:
      mi355x:
        frameworks:
          sglang:
            recipe_source:
              # InferenceX source
              kind: inferencex
              repo: SemiAnalysisAI/InferenceX
              ref: main
              config_key: <upstream configuration entry key>
              expect:
                config_file: inferencex-e2e/configs/amd-master.yaml
                recipe: <recipe path relative to the upstream repository root>
                model: <upstream model name>
                model-prefix: <upstream model prefix>
                framework: sglang
                runner_pattern: mi355x
          # Another framework of the same model and target goes beside it, e.g. from a cookbook:
          # vllm:
          #   recipe_source:
          #     kind: cookbook
          #     framework: vllm
          #     url: https://recipes.vllm.ai/<Hugging Face owner/model>.json
```

Then turn the InferenceX or SGLang/vLLM cookbook recipe into one file per enabled framework of the target, `recipes/<family>/<target-id>/<framework>/serving.<model-id>.json`, where `<family>` is the model's `family` in `agentx.yaml` (`GLM`, `MiniMax`, ...) and `<framework>` is `sglang` or `vllm`; every point's `client_env.FRAMEWORK` must equal that framework. The file is updated through a PR and merged after review. Its contract is [recipes/serving.schema.json](recipes/serving.schema.json):

Fill in these recipe fields by hand:

| Field | Filled in by the recipe |
| --- | --- |
| `source` | `kind` (`inferencex` or `cookbook`). Prefer an existing InferenceX config; when InferenceX has none, add the points to test from a cookbook. Fill in only `kind` and the one locator that matches `agentx.yaml` `recipe_source`: `config_key` for `inferencex`, `url` for `cookbook`; no other keys |
| `points[]` | The points to test, all of which plan runs: `arm` (each point's serving scheme, of letters, digits, `.`, `_` or `-`; plan names each point's result directory `exp_name` = `<model>-<arm>-c<conc>` from it), `conc` (concurrency), `served_model_name`, `gpus` (at most the target's `gpu_count`), `launch.command` / `launch.env` (the same as in InferenceX or the cookbook; a separate draft model in vLLM's `--speculative-config` needs a pinned 40-character `revision`, and the executor checks that its snapshot is in the hub before serving, since servers run offline), `client_env` (must include `CONC` equal to `conc` and `KV_OFFLOADING` as `none` or `dram`; when `dram`, also set `KV_OFFLOAD_DRAM_SIZE` to the total host DRAM pool across all ranks with a unit, e.g. `766GB`; plan sets `GPU_COUNT` from `gpus`), `runtime` (follow the other recipe files) |
| `notes` | Optional: why the recipe differs from its source, or how a derived value was chosen |


## 4. Register a Runner

### 4.1 Set Up the Runner

Each machine in [`../targets.yaml`](../targets.yaml) has one self-hosted runner, labeled with the target's `runner` (`aklr-gpu-mi355x`, `aklr-gpu-mi300x`), which every benchmark and `ci.yaml`'s GPU jobs share. Set one up on the machine, as a user who can use Docker, with [`scripts/setup_ci_runner.sh`](../../scripts/setup_ci_runner.sh), which reads the registration token from stdin and keeps it nowhere:

```bash
gh api -X POST repos/AMD-AGI/AKLR/actions/runners/registration-token --jq .token |
    ssh <machine> bash setup_ci_runner.sh aklr-gpu-mi355x
```

### 4.2 Configure Repository Variables and Verify

1. Set these variables under **Settings → Secrets and variables → Actions → Variables**:

| Repository variable | Required | Value and purpose |
| --- | --- | --- |
| `AKLR_AGENTX_HF_HUB_DIR` | Yes | Absolute path to the weights hub on the MI355X runner, such as `/data/hf/hub` |
| `AKLR_HF_CACHE_MI300X` | To measure MI300X targets | Absolute path to the weights hub on the MI300X runner; the sweep job of an MI300X run fails while it is unset |
| `AKLR_AGENTX_SCHEDULE_ENABLED` | To enable scheduled runs | Set to the string `true`; controls scheduled triggers only, independently of manual or PR label triggers |
| `AKLR_AGENTX_SCHEDULE_CRON` | Optional | Five-field cron, UTC, such as `17 10 * * 5`. When unset, 10:17 UTC on Fridays |
| `AKLR_AGENTX_DISPLAY_ENABLED` | To hide the AgentX section | Set to `false` (any case) to omit the AgentX section from the deployed site. Unset or any other value shows it. |

A target's runs go to the runner its `runner` in `targets.yaml` names, which must be the label the machine's runner was set up with.

2. To publish reports, set the build and deployment source to **GitHub Actions** under **Settings → Pages**. The publish job runs in the `agentx-bot` environment (deployment branches allow only `main`) and pushes as the `aklr-agentx-ci` GitHub App:

| Name | Kind | Purpose |
| --- | --- | --- |
| `AKLR_AGENTX_BOT_APP_ID` | `agentx-bot` environment secret | App ID for `actions/create-github-app-token` (token with `contents: write`) |
| `AKLR_AGENTX_BOT_PRIVATE_KEY` | `agentx-bot` environment secret | The App's private key |
| `AKLR_AGENTX_BOT_LOGIN` | `agentx-bot` environment variable | Bot login used as the commit author (`aklr-agentx-ci[bot]`) |
