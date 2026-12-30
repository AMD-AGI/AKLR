# Mono Kernel CI

[中文](README.zh.md)

Compares AKLR's mono kernel with the inference framework's own: the same model and configuration, one server per
side, 30 minutes of AgentX at concurrency 1, comparing throughput and interactivity. Results are on the dashboard's
"Mono kernel" page.

## Comparison

| Framework | Framework side | AKLR side |
| --- | --- | --- |
| SGLang | sgl-amd-mono's mono kernel (`--enable-amd-monokernel`) | AKLR's mono kernel (same switch) |
| vLLM | vLLM's specialized decode (`--monokernel` or `decode_backend: latency_specialized`) | vLLM's stock decode with AKLR's layer kernels |

vLLM has no mono kernel interface for external plugins, so on vLLM the AKLR side is not a mono kernel: it replaces
parts of the layers on the stock path.

Both sides take InferenceX's AgentX configuration, with speculative decoding simulated at InferenceX's golden
acceptance length.

## Reading the results

- **Throughput**: AKLR ÷ framework, tokens per second per GPU (input plus output).
- **Interactivity**: AKLR ÷ framework, P90 tokens per second per user.
- **Status**:
  - OK: both sides measured;
  - Partial success: one side measured (always so for a group without a framework-side recipe); the page gives
    why the other side is missing;
  - Failed: no side measured.
- A side a group's `known_failing` in `mono.yaml` names (for example, the framework image's mono kernel is too old)
  is still measured every run. When it fails, it is shown failed with its reason ("framework side, known:
  <reason>"), and the group is a partial success.
- A model's page lists both sides' numbers and the difference between their server launches.

## Running

| Trigger | How | Publishes |
| --- | --- | --- |
| PR | Add the `ci:mono` label and a machine label (`ci:mi355x`, `ci:mi300x`) for each machine to run on, have a reviewer in [`allowlist.yaml`](../allowlist.yaml) comment `/mono <model ids or all>`, then re-run the workflow | No |
| Manual | Run workflow `AKLR-mono-ci` on main or refactor/main, optionally choosing models and targets (machines) | With `publish` checked, on main |
| Schedule | Every model daily; unchanged models are skipped | Yes |

## Adding or changing a model

1. Add an entry to [`mono.yaml`](mono.yaml): weights, configuration source, and if needed a known-failing side with
   its reason.
2. Add its configuration, `recipes/<family>/<target>/<framework>/serving.<model>.json`: the server both sides share,
   and under `sides` what each side adds to it, `env` and `args` (appended to the command), only where their mono
   kernels differ. Without a `baseline` side, only AKLR's is measured. For example, on SGLang:

   ```json
   "sides": {
     "baseline": {"env": {"SGLANG_PLUGINS": "sgl_amd_mono"}},
     "aklr": {"env": {"SGLANG_PLUGINS": "aklr"}}
   }
   ```
3. Check locally: `cd benchmarks && python3 -m mono plan --commit $(git rev-parse HEAD) --out /tmp/mono-plan`.

## Repository settings

| Name | Purpose |
| --- | --- |
| `AKLR_MONO_SCHEDULE_ENABLED` | `true` turns scheduled runs on |
| `AKLR_MONO_SCHEDULE_CRON` | Cron of the scheduled runs (UTC), daily at 14:41 by default |
| `AKLR_MONO_DISPLAY_ENABLED` | `false` hides the mono page on the dashboard |
