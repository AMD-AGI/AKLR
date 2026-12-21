# Mono Kernel CI

[中文](README.zh.md)

Compares AKLR's mono kernel with the inference framework's own: the same model and configuration, one server per
side, 30 minutes of AgentX at concurrency 1, comparing throughput and interactivity. Results are on the dashboard's
"Mono kernel" page.

## Comparison

| Framework | Framework side | AKLR side |
| --- | --- | --- |
| SGLang | sgl-amd-mono's mono kernel (`--enable-amd-monokernel`) | AKLR's mono kernel (same switch) |
| vLLM | vLLM's specialized decode (`--monokernel`) | vLLM's stock decode with AKLR's layer kernels |

vLLM has no mono kernel interface for external plugins, so on vLLM the AKLR side is not a mono kernel: it replaces
parts of the layers on the stock path.

Both sides take InferenceX's AgentX configuration, with speculative decoding simulated at InferenceX's golden
acceptance length.

## Reading the results

- **Throughput**: AKLR ÷ framework, tokens per second per GPU (input plus output).
- **Interactivity**: AKLR ÷ framework, P90 tokens per second per user.
- **Status**:
  - OK: both sides measured;
  - Partial: one side measured; the page gives the other side's failure;
  - Known failure: a side `mono.yaml` marks as not running yet (for example, the framework image's mono kernel is
    too old); it is measured again once fixed.
- A model's page lists both sides' numbers and the difference between their server launches.

## Running

| Trigger | How | Publishes |
| --- | --- | --- |
| PR | Add the `ci:mono-mi355x` label, have a reviewer in [`allowlist.yaml`](../allowlist.yaml) comment `/mono-mi355x <model ids or all>` and a member, collaborator or owner approve the current head commit, then re-run the workflow | No |
| Manual | Run workflow `AKLR-mono-ci` on any branch, optionally choosing models | From `main`, with `publish` checked |
| Schedule | Every model daily; unchanged models are skipped | Yes |

Both sides use the same framework image from the checked-out `stack.json` and share two GPU nodes with other SaFE jobs.

## Adding or changing a model

1. Add an entry to [`mono.yaml`](mono.yaml): weights, configuration source, and if needed a known-failing side with
   its reason.
2. One configuration per side: `recipes/<family>/<target>/<framework>/serving.<model>.<baseline|aklr>.json`. The two
   differ only where their mono kernels do.
3. Check locally: `cd benchmarks && python3 -m mono plan --commit $(git rev-parse HEAD) --out /tmp/mono-plan`.

## Repository settings

| Name | Purpose |
| --- | --- |
| `AKLR_MONO_SCHEDULE_ENABLED` | `true` turns scheduled runs on |
| `AKLR_MONO_SCHEDULE_CRON` | Cron of the scheduled runs (UTC), daily at 14:41 by default |
| `AKLR_MONO_DISPLAY_ENABLED` | `false` hides the mono page on the dashboard |
