# E2E performance by model (prototype, parked)

A per-model view for the e2e dashboard: each model's throughput vs P90 interactivity per framework, AKLR off and on,
with a table of every concurrency and the SGLang ÷ vLLM ratios. It is not wired into the pipeline; `build.py`
writes the pages into a copy of the deployed site from the published results.

![Overview](overview.png)
![Model page](model-page.png)

## What it shows

- **By model** tab next to the existing e2e page: one card per model, AKLR on, models with both frameworks first.
- **Model page**: one chart and one table per workload.
  - The chart: a curve per framework and AKLR mode; off dashed with hollow points.
  - The table: each framework's AKLR off, on and on ÷ off at every concurrency, then SGLang ÷ vLLM (AKLR on) at the
    same concurrency and at the same interactivity, and a geomean row.
  - Same interactivity: vLLM's throughput interpolated linearly between its two points around SGLang's
    interactivity, marked ≈; no value outside vLLM's curve.
  - Warnings: the frameworks' numbers come from different runs, or a framework's latest run failed.
- **Hover**: a legend entry, table row, table cell or chart point highlights the matching curve, points and cells.

## Why it is parked

The vLLM and SGLang comparison is not like for like on the Kimi models, the only ones with both frameworks:

| Model | vLLM | SGLang |
| --- | --- | --- |
| Kimi-K3 | DSpark k4, synthetic acceptance 3.36 | DSpark block 7, real acceptance |
| Kimi-K3.1-Pro | DSpark k6, synthetic acceptance 3.57 | DFlash block 5, real acceptance |

InferenceX blocks vLLM and SGLang on the same chip in one chart for every model
([InferenceX-app#1922](https://github.com/SemiAnalysisAI/InferenceX-app/pull/1922)); its one technical reason is
Kimi K3.1 Pro's different drafters and acceptance lengths.

## To ship it

- Align the spec decode of both frameworks' recipes, or detect a mismatch from the recorded launch commands and
  hide the SGLang ÷ vLLM columns with a warning.
- Render the pages in `e2e_perf publish` and `rerender` rather than after the site build.
- Move `svg_chart` to `benchmarks/utils` with the curve, point and legend marks this prototype's copy adds; check
  AgentX's charts.
- Tests: the model page's ratios, interpolation and warnings.

## Run it

From the repository root, with the `site-data` branch fetched:

```bash
mkdir -p /tmp/e2e-poc/data
git archive origin/site-data | tar -x -C /tmp/e2e-poc/data
python3 .github/scripts/build_site.py --data /tmp/e2e-poc/data --out /tmp/e2e-poc/site --commit "$(git rev-parse --short origin/site-data)"
python3 benchmarks/e2e_perf/poc_by_model/build.py /tmp/e2e-poc/site
python3 -m http.server -d /tmp/e2e-poc/site 8000   # then open /e2e/models/index.html
```
