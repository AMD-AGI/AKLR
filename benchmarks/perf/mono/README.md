# Mono Kernel CI Guide

[中文](README.zh.md)

The mono kernel CI measures, for each model/target/framework group, AKLR's mono kernel against the serving
framework's own: one AgentX point at concurrency 1, 30 minutes a side, each side on its own server.

| Side | AKLR | What serves the decode |
| --- | --- | --- |
| `baseline` | off | The framework's own mono kernel: SGLang's `--enable-amd-monokernel` with sgl-amd-mono, or vLLM's (`--monokernel`, `latency_specialized`) |
| `aklr` | on | AKLR's: its SGLang mono kernel spec, or its layer routes on vLLM |

The two sides are one or the other, not stacked: SGLang takes one plugin's spec per architecture (`SGLANG_PLUGINS`
picks it), and vLLM has no plugin interface for its mono kernels, so AKLR serves its layer kernels through routes
on vLLM's own path, which the framework's mono kernel bypasses. A group whose framework image has no mono kernel
for it measures the AKLR side only. Each group's page shows the two sides' server launches as a diff.

## 1. GitHub Pipeline

[mono-ci.yaml](../../../.github/workflows/mono-ci.yaml) (workflow `AKLR-mono-ci`) has the jobs and triggers of
[e2e-perf-ci.yaml](../../../.github/workflows/e2e-perf-ci.yaml): plan (select groups, skip unchanged ones), sweep
(one SaFE workload per group), report and publish (site-data `mono/`, which `site.yaml` deploys).

| Trigger | Groups | Skips unchanged groups | Publishes |
| --- | --- | --- | --- |
| Manual (**Run workflow** on `main`, by a reviewer in [`allowlist.yaml`](../allowlist.yaml)) | `models` / `frameworks` inputs | Only with `force` unchecked | With `publish` checked |
| PR label `ci:mono-mi355x` | The models an allowlisted reviewer's `/mono-mi355x <model ids or all>` comment names | No | No |
| Schedule (`AKLR_MONO_SCHEDULE_ENABLED=true`) | Every group in `mono.yaml` | Yes | Yes |

A group's run key covers the AKLR commit and each side's serving plan (image, weights, recipe, client, trace).
The PR comment, `ci:priority-high` and re-run rules are e2e's ([e2e_perf/README.md](../e2e_perf/README.md), 1.2).

Publishing is e2e's (1.4), except for a run that misses a side: it replaces a group's published numbers only if
it measured every side they have. So a group whose framework side fails until an image bump still shows each run's
AKLR numbers, and a run that loses a side keeps the previous numbers, greyed under its own status.

## 2. CLI

Run from `benchmarks/perf` (`python3 -m pip install pyyaml==6.0.3`).

| Command | Purpose |
| --- | --- |
| `plan` | Select groups, build each side's serving plan from its recipe as AgentX does, compute run keys, skip unchanged groups; writes `plan.json` per group and `manifest.json` |
| `inspect-images` | Write each planned group's `execution.json`, its image as the registry reports it, for SaFE |
| `sweep` | Measure one group here, in the framework's image with AKLR installed: the baseline side with AKLR off, then the AKLR side with AKLR on; `--summarize` writes a saved measurement to the job summary |
| `report` | Pair the sides and render the index, one page per measured group and `manifest.json` |
| `publish` / `rerender` | Merge a report into site-data's `mono/`; re-render it from the results it holds |

`sweep` reuses AgentX's execution: the client's checkout and traces, its server and client run of a point. The
server and the client's tokenizer both load the pinned snapshot in `HF_HUB_CACHE`.

## 3. Configuration

[`mono.yaml`](mono.yaml) has [`agentx.yaml`](../agentx/agentx.yaml)'s shape (`recipe_source`, `aiter`,
`advisory_env` as there; `runner_label` is `aklr-safe`, the SaFE runner of the sweeps), plus `duration_s`.

Each side's recipe is `recipes/<family>/<target>/<framework>/serving.<model>.<side>.json`, an AgentX recipe
([serving.schema.json](../agentx/recipes/serving.schema.json)) of one point at concurrency 1 whose
`client_env.DURATION` is `duration_s`. Every group has an `aklr` recipe; one without a `baseline` recipe measures
the AKLR side only. The two sides of a group differ only where their mono kernels do.

Speculative decoding accepts drafts at InferenceX's golden acceptance length, as InferenceX's AgentX runs inject it;
each recipe sets it. Where InferenceX has no curve for a recipe's draft, `mono.yaml` says which value it borrows.

## 4. Repository Settings

| Name | Purpose |
| --- | --- |
| `AKLR_SHARED_HF_HUB_DIR` | The HF hub cache the SaFE pods read the weights from (shared with e2e) |
| `AKLR_MONO_SCHEDULE_ENABLED` | `true` turns scheduled runs on |
| `AKLR_MONO_SCHEDULE_CRON` | Five-field cron, UTC; 14:41 UTC daily when unset |
| `AKLR_MONO_DISPLAY_ENABLED` | `false` (any case) hides the section from the deployed site |

The publish job runs in the `e2e-perf-bot` environment and pushes as the e2e perf bot (its secrets and
`AKLR_E2E_PERF_BOT_LOGIN`).
