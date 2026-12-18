---
name: triton-tlx
description: >
  Write, port, debug and tune Triton kernels with triton.language.extra.tlx on gfx950
  in an AKLR forge_task campaign. Use this skill for explicit LDS buffers, async copies,
  wait groups, operand layouts and warp pipelines with uTLX on Triton 3.9.
allowed-tools: Read Edit Bash Grep Glob Agent
---

# TLX on gfx950

TLX (Triton Low-level Extensions) adds explicit control of LDS, copies and scheduling.
A TLX kernel uses `@triton.jit` and calls `tlx.*`.
[forge_task](../../scripts/forge_task/README.md#what-prepare-writes) adds this skill for
`prepare --kernel-backend tlx`, which stops when `import triton.language.extra.tlx` fails.
The [kernel language](../aklr-kernel-rules/languages.md#triton-and-gluon) stays `"triton"`.

## Rules of a tlx task

- Write the main compute in TLX for every workload, small M included: the GEMM, attention or MoE main loop.
- Tune the TLX kernel for small shapes (tile size, split-K, direct loads).
  Do not send small shapes to a plain-Triton kernel.
- Use plain Triton only for trivial helpers: elementwise work, casts, small reductions and setup.
- forge-loop keeps a round only when the entry launches a `@triton.jit` kernel with `kernel[grid]`
  that calls TLX ops, such as `tlx.local_alloc`, `tlx.async_load`, `tlx.local_load` or `tlx.warp_pipeline_stage`.
  Utilities such as `tlx.dtype_of` do not count.
  The entry must also call no library compute (a torch GEMM, convolution or attention, or an aiter op).

Use TLX when a trace or the generated code shows a schedule or layout problem.
For a launch limit, too few programs or excess global traffic, use the
[book](../kernel-optimization-book/SKILL.md#by-symptom).
For a tile that each program reads once, try direct loads first.
Add LDS only for reuse or for work that can overlap a copy.

## Probe the build

The target uses upstream Triton 3.9.0 with uTLX from
`triton-lang/triton-ext@e02b02f56c2ae2d31fe59f73a133a131800e616b`.
A package version alone cannot identify the exports.
Run these probes outside the kernel with the driver's interpreter.
Use a separate process for the import. Run the target query on the campaign GPU.

```bash
python3 - <<'PY'
import triton
import triton.language.extra.tlx as tlx
print(triton.__version__, tlx.__file__)
print(sorted(tlx.__all__))
PY
python3 -c 'import triton; print(triton.runtime.driver.active.get_current_target())'
```

Check for HIP, gfx950 and a [64-lane wave](amd_targets.md#resource-limits).
Compare the calls you need with the [API](language_api.md#exports).
If a primitive is absent, report the name. Choose a supported implementation.

## Development order

1. Probe the build.
2. Read `program.md`, the schema and the current `run`. Follow the brief's book lookup for the task shapes.
3. Find the nearest [reference](porting.md#reference-files). Compare its contract with the task.
4. Use the task table to select the relevant section. Check the [kernel rules](../aklr-kernel-rules/SKILL.md) before the edit.
5. Make the smallest correct port with one configuration per case. Check every workload before any sweep.
6. Change one thing per measurement. Test the tile and launch options first. Then test async copies, slot count and pipeline stages.
   Check the effect of stage boundaries before any further schedule change.
   Use one strategy per case class behind `run`.
7. Check correctness after each change. A wrong wait or slot can give plausible values.
8. Read the final ISA after each change. Check VGPRs, AGPRs, spills, waves per SIMD, waits and MFMA groups.
   Use the trace to locate stalls.

Report the reference, change, checks, per-workload times and ISA evidence.
If performance falls, identify the new limit before the next edit.
Stop tuning the schedule if the pipeline is full and compute or bandwidth approaches its limit.
Stop this approach if the remaining budget cannot test a useful change.
State the limit and the next Triton option.

## Campaign rules

- Edit `kernel.py` and the [sibling modules it imports relatively](../../scripts/forge_task/assets/program.md#contract).
  Preserve the exact keyword-only `run` parameters. Write the supplied outputs. Return nothing.
  Follow [the kernel section and ABI](../../../aklr/plugins/aiter/README.md#the-kernel-section-and-abi) for SA0–SA5.
- Use only `@triton.jit` on device functions. `@triton.autotune` and `@triton.heuristics` make the body fail the launch audit.
  Read no module-level value in a JIT body. Pass constants as `tl.constexpr` parameters or define them inside the body.
  See [Triton and Gluon](../aklr-kernel-rules/languages.md#triton-and-gluon).
- The [driver](../../scripts/forge_task/README.md#how-a-candidate-is-judged) requires audit and bench to pass on every workload.
  It averages the anchor-to-candidate time ratios over scored workloads. The default anchor is the AKLR baseline.
  The candidate must beat the current kernel by more than measured noise.

## CDNA rules

- Use 64 lanes per wave. Check every lane map from a different target.
- Use async copies and `tlx.warp_pipeline_stage` for overlap.
  Do not use warp specialization, mbarriers, TMA or TMEM on CDNA.
- Count one group per `tlx.async_load_commit_group` call.
  The wait argument limits outstanding groups. Bytes and individual copies do not set this count.

## By task

| Task | Read |
|---|---|
| General Triton code and launch rules | [Triton](../kernel-optimization-book/triton/SKILL.md#by-task) § By task |
| Find a reference for the op | [Porting](porting.md#reference-files) § Reference files |
| Replace missing calls | [Porting](porting.md#missing-exports) § Missing exports |
| Adapt a reference | [Porting](porting.md#port-one-case) § Port one case |
| Check a signature or target | [API](language_api.md#exports) § Exports |
| Write a producer and consumer | [Authoring](authoring.md#lds-ring) § LDS ring |
| Count commits and waits | [Authoring](authoring.md#wait-rule) § Wait rule |
| Split the loop into stages | [Authoring](authoring.md#warp-pipeline) § Warp pipeline, [example](examples/05-warp-pipelined-gemm.py) |
| Start a plain gemm task in TLX | [Seed](seeds/gemm_bf16_warp_pipeline.py): a `--starting-kernel` for bf16, N a multiple of 64, K a multiple of 64 and at least 192 |
| Budget the tile | [Targets](amd_targets.md#resource-limits) § Resource limits |
| Use scales or packed FP4 | [Targets](amd_targets.md#scaled-mfma-and-fp4-upcast) § Scaled MFMA and FP4 upcast |
| Tune copies and layouts | [Levers](levers.md#sweep-order) § Sweep order |
| Reduce decode latency | [Levers](levers.md#single-read-tiles) § Single-read tiles |
| Select a strategy in `run` | [Levers](levers.md#case-classes) § Case classes |
| Explain a failure | [Debugging](debugging.md#symptoms) § Symptoms |
| Compare builds and times | [Profiling](profiling.md#timing) § Timing |
| Check overlap in a trace | [Profiling](profiling.md#copy-and-compute) § Copy and compute |
