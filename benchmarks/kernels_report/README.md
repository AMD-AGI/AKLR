# Kernels Report Guide

[中文](README.zh.md)

This guide covers the Kernels section of the AKLR dashboard: the `kernels_report` CLI that renders it, the data it reads, and the repository setup that publishing it needs.

## 1. GitHub Pipeline

The report measures nothing itself. It reads the kernel and results files in the operators' directories, and works out the kernel used at each workload by the runtime's rules (`aklr/core/README.md`, sections 4 and 5). `publish-aiter` of `AKLR-CI` writes the results files back through a bot PR. The flow is:

```mermaid
%%{init: {"htmlLabels": false, "flowchart": {"htmlLabels": false, "wrappingWidth": 400}}}%%
flowchart TD
    T["Push to refactor/main<br>or dispatch"] --> G["aiter-plugin-test<br>evaluate the kernels<br>on each GPU model"]
    G --> M["publish-aiter<br>bot PR<br>perf(plugins/aiter): results of run N<br>squash-merged"]
    M -.->|"dispatch<br>AKLR-site-render<br>sections=kernels"| K["kernels job<br>push the data to<br>the site-data branch"]
    K -.->|"workflow_run"| S["site.yaml<br>deploy site-data<br>to Pages"]
```

## 2. CLI Commands

### 2.1 Environment and Entry Point

Run from the repository root:

```bash
python3 -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python3 -m pip install -e .
PYTHONPATH=benchmarks python3 -m kernels_report --help
```

| Argument | Default | Description |
| --- | --- | --- |
| `SECTION` | Required | Output directory, `kernels/` in a `site-data` checkout; its contents are replaced |
| `--machine` | `MI355X` | The GPU model reported: kernels from `impls/<its arch>/`, results from `results/<its arch>/<model>/` |
| `--run-id` | `$GITHUB_RUN_ID`, else `local` | Written to `section.json` `last_run.run_id` |
| `--run-url` | Empty | Written to `last_run.run_url`; the home page links the run only for an `https://` URL |
| `--repo-url` | `$GITHUB_SERVER_URL/$GITHUB_REPOSITORY`, else `https://github.com/AMD-AGI/AKLR` | Base of commit, run and kernel source links |
| `--ref` | `$GITHUB_REF` | Written to `last_run.ref` |
| `--event` | `$GITHUB_EVENT_NAME` | Written to `last_run.event` |

The serving threshold is `MIN_SPEEDUP` of `aklr/core/kernel/result.py` (1.05), as the runtime has it.

### 2.2 Local Run

```bash
# From the repository root, in a full clone so publish-aiter's results commits are in history
PYTHONPATH=benchmarks python3 -m kernels_report /tmp/site-data/kernels
```

It prints `<N> operators, <served>/<workloads> workloads served on <machine> at <commit>: <status_counts>`. It exits with 1 and lists the errors if any kernel or results file fails to load. Open `/tmp/site-data/kernels/index.html`.

```text
<SECTION>/
├── index.html                      # Operator table, English and Chinese
├── section.json                    # Home page entry read by build_site.py
├── data.json                       # Every operator and workload as JSON
└── contracts/<operator>.html       # One page per operator; "@" in the name becomes "-"
```

The pages keep their old words: a contract is an operator, a point a workload.

## 3. Data Sources

| Source | What the report takes |
| --- | --- |
| `aklr/plugins/**/operator.py` | The operators defined there, as `aklr check` finds them. The baseline summary is the first sentence of the Baseline class's docstring, else of its `run`'s, else its class name |
| Kernel files `impls/<arch>/<id>.json` of each operator's directory | The operator's kernels for the arch, with their workloads, `language` and `requires` |
| Results files `results/<arch>/<machine>/<id>.results.json` of each operator's directory | Each workload's task results and timing. Results whose `hashes.kernel` is not the kernel's code as it is now count as none |
| `git log` of `HEAD` | The commit that last wrote each results file. If its subject has `results of run <id>` (`publish-aiter`'s commits), the run ID, the commit date in UTC and the commit; results written by hand have no run, and show "—" as measured. An operator shows the newest among its results files |

A workload's status:

| Status | Condition |
| --- | --- |
| `served` | A kernel is qualified on it (`aklr.core.kernel.qualified`). The kernel used is the runtime's: the fastest of those on a workload fixed in full, else of those on a range containing it |
| `not_qualified` | Every task passed, below 1.05x |
| `inaccurate` | A task that must pass (`static_check`, `correctness`, `cudagraph`, `torch_compile`) did not |
| `not_measured` | No results on the machine, results of other code, a task missing, or no timing |

Of several kernels at a workload none serves, the status is the one nearest to serving: `not_qualified`, then `inaccurate`, then `not_measured`.

| Operator status | Condition |
| --- | --- |
| `ok` | Every workload served |
| `partial` | Some workloads served |
| `not-measured` | No workload served, all `not_measured` |
| `not-served` | No workload served otherwise |

## 4. Repository Setup

The `kernels` job of `AKLR-site-render` runs in the `kernel-perf-bot` environment (deployment branches allow only `main`) and pushes as a GitHub App:

| Name | Kind | Purpose |
| --- | --- | --- |
| `AKLR_BOT_APP_ID` | `kernel-perf-bot` environment secret | App ID for `actions/create-github-app-token` (token with `contents: write`) |
| `AKLR_BOT_PRIVATE_KEY` | `kernel-perf-bot` environment secret | The App's private key |
| `AKLR_BOT_LOGIN` | Repository variable | Bot login used as the commit author (`aklr-perf[bot]`); a repository variable because job-level `if:` reads it; when empty, the `kernels` job is skipped |
