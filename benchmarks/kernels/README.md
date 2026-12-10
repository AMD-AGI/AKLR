# Kernels Report Guide

[中文](README.zh.md)

This guide covers the Kernels section of the AKLR dashboard: the `publish-kernels` job that publishes it, the `kernels_report` CLI that renders it, the data it reads, and the repository setup it needs.

## 1. GitHub Pipeline

The report measures nothing itself. It reads the measurements in the kernel schemas committed on `main`. The flow is:

```mermaid
%%{init: {"htmlLabels": false, "flowchart": {"htmlLabels": false, "wrappingWidth": 400}}}%%
flowchart TD
    T["Push to main"] --> G["aiter-test<br>sglang-test<br>vllm-test<br>test and validate<br>on a GPU node"]
    G -.->|"validation-report<br>artifact"| M["publish-measurement<br>bot PR<br>aklr-perf/main<br>squash-merged<br>into main"]
    M --> K["publish-kernels<br>push the data to<br>the site-data branch"]
    K -.->|"workflow_run<br>AKLR-CI push"| S["site.yaml<br>deploy site-data<br>to Pages"]
```

## 2. CLI Commands

### 2.1 Environment and Entry Point

Run from the repository root:

```bash
python3 -m pip install -r requirements.txt
python3 -m pip install torch --index-url https://download.pytorch.org/whl/cpu
PYTHONPATH=benchmarks/kernels python3 -m kernels_report --help
```

| Argument | Default | Description |
| --- | --- | --- |
| `SECTION` | Required | Output directory, `kernels/` in a `site-data` checkout; its contents are replaced, except `history/` |
| `--run-id` | `$GITHUB_RUN_ID`, else `local` | Written to `section.json` `last_run.run_id` |
| `--run-url` | Empty | Written to `last_run.run_url`; the home page links the run only for an `https://` URL |
| `--repo-url` | `$GITHUB_SERVER_URL/$GITHUB_REPOSITORY`, else `https://github.com/AMD-AGI/AKLR` | Base of commit, run and kernel source links |
| `--ref` | `$GITHUB_REF` | Written to `last_run.ref` |
| `--event` | `$GITHUB_EVENT_NAME` | Written to `last_run.event` |
| `--min-speedup` | `AKLR_MIN_SPEEDUP`, else `1.05` | Serving threshold over the baseline, as dispatch uses it; contracts without a baseline use `0` |

### 2.2 Local Run

```bash
# From the repository root, in a full clone so the bot's measurement commits are in history
PYTHONPATH=benchmarks/kernels python3 -m kernels_report /tmp/site-data/kernels
```

It prints `<N> contracts, <served>/<points> points served at <commit>: <status_counts>`. It exits with 1 and lists the errors if any committed schema fails to load. Open `/tmp/site-data/kernels/index.html`.

```text
<SECTION>/
├── index.html                      # Contract table, English and Chinese
├── section.json                    # Home page entry read by build_site.py
├── data.json                       # Every contract and point as JSON
├── contracts/<contract-id>.html    # One page per contract; "@" in the ID becomes "-"
└── history/<YYYY-MM-DD>/           # The last state of each of the 7 newest earlier days, same layout
```

Before replacing the section, a run on a new UTC day keeps the section's current `data.json` and `section.json` as the last state of their day under `history/<day>/`. Each run then re-renders the kept days from their `data.json` with its own code and removes all but the newest 7. A day whose `data.json` this code can no longer read keeps its pages. The dashboard's history menu switches between these days and the latest state.

## 3. Data Sources

| Source | What the report takes |
| --- | --- |
| `ContractRegistry.default()` | Every registered contract and its op package; the baseline summary is the first sentence of the contract baseline's `baseline` docstring, else its class name |
| Committed schemas `impls/<language>/<name>/*.json` of each op package (`language`: `flydsl`, `hip`, `hsaco`, `triton`), e.g. under `aklr/plugins/aiter/` | Only schemas with `kernel.sources` whose `kernel.targets` match `gfx950` / `MI355X`. Uses `contract_id`, `name`, `kernel.language`, `kernel.requires`, and each workload's `axes`, `accuracy`, `speedup` and `microseconds` |
| `git log` of `HEAD` | Commits whose subject starts with `perf: measurements on <hardware> (run <id>)`. Each `<sha> <path>.json` body line gives that schema file's newest measurement: run ID, commit date, measured `main` commit and hardware. A contract shows the newest one among its schema files |

| Contract status | Condition |
| --- | --- |
| `ok` | Every point served |
| `partial` | Some points served |
| `not-measured` | No point served, all `not_measured` |
| `not-served` | No point served otherwise |

## 4. Repository Setup

`publish-kernels` runs in the `bot` environment (deployment branches allow only `main`) and pushes as a GitHub App:

| Name | Kind | Purpose |
| --- | --- | --- |
| `AKLR_BOT_APP_ID` | `bot` environment secret | App ID for `actions/create-github-app-token` (token with `contents: write`) |
| `AKLR_BOT_PRIVATE_KEY` | `bot` environment secret | The App's private key |
| `AKLR_BOT_LOGIN` | Repository variable | Bot login used as the commit author (`aklr-perf[bot]`); a repository variable because job-level `if:` reads it; when empty, `publish-kernels` and `publish-measurement` are skipped |
