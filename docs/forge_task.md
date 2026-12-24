# Optimizing a kernel with forge_task

`forge_task` takes an AKLR schema that has no kernel yet and hands it to KernelForge's `forge-loop` (in
`harness/kernelforge`). KernelForge's agents write and tune the kernel round by round, and `forge_task` writes the
kernel they end with back into AKLR. AKLR keeps the measurement: every candidate is checked with
`python -m aklr validate` and timed with AKLR's own timer, so a kernel that wins in the loop wins in CI too.

```
schema without a kernel ── prepare ──▶ task ── forge-loop ──▶ kept rounds
kept rounds ── forge-ablate, forge-finalize ──▶ one reviewed commit
one reviewed commit ── --stress, publish ──▶ aklr/plugins ── aklr validate ──▶ pull request
```

The manual is [`harness/scripts/forge_task/README.md`](../harness/scripts/forge_task/README.md): what to install
([Before you start](../harness/scripts/forge_task/README.md#before-you-start)), every step of a run
([Run a campaign](../harness/scripts/forge_task/README.md#run-a-campaign)), the options, how a candidate is judged,
and the error messages. The `forge-loop-campaign` skill in `harness/skills/` lets an AI agent run the whole campaign.

## Choose what one run optimizes

- **One run per regime.** A run scores the mean over its workloads, so small-M Points (decode: latency or the
  weight read) and large-M Points (prefill: compute) in one run get a kernel tuned for whichever outnumber the
  others. A GEMM splits near the M where reading the weights and computing take the same time. Write each regime's
  workloads into a schema file of its own, outside the clone, at a path shaped like AKLR's, e.g.
  `~/aklr-regimes/gemm/impls/flydsl/<name>/small_m.json`, and give it to `prepare` with `--schema-file`.
- **One idle GPU per run** (`rocm-smi --showpids`): another process on the card makes every timing meaningless.
- **Mind the dispatch floor.** AKLR's timer reads every dispatch at about 2.2 µs or more. A workload whose baseline
  runs near that reads as parity in CI, whatever the kernel does there.

## What you get

| File | What it holds |
|---|---|
| `$RUN/baseline.json` | AKLR's baseline time per workload, the time to beat |
| `$RUN/workspace/kernel.py` | the kernel; `driver.py` beside it is the measurement and the agents cannot edit it |
| `$RUN/workspace/forge_experiments/` | the dashboard, each round's lesson, `ablation.md`, `finalize.md` |
| `$RUN/knowledge_patch/` | the proposed skill patch and `distill.md`, its evidence |
| `aklr/plugins/<plugin>/.../impls/<language>/<name>/<id>.json` | the delivered kernel, written by `publish` |
