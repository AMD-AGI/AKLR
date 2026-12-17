# Measure a TLX change

## Timing

Use the [driver's graph timer](../../scripts/forge_task/README.md#how-a-candidate-is-judged).
Include packing, reduction and every other dispatch in the call.
Warm each configuration before capture. Keep profiler runs separate from timed comparisons.
See [AKLR timing](../aklr-kernel-rules/timing.md) for the measurement rules.

The import installs a process-wide compiler hook. Plain Triton kernels in that process also use the new AMD stage.
Use identical imports for a controlled comparison. Check the result with the driver.
Compare the same workload, specialization and launch options.
See `triton-lang/triton-ext@e02b02f56c2a:extensions/utlx/python/utlx_plugin/__init__.py:381`.

Treat `TRITON_ENABLE_LLIR_SCHED`, `TRITON_ENABLE_AMDGCN_AS` and `TRITON_PLUGIN_PATHS` as build settings.
On builds that honor them, they can change generated code or plugin selection.
The driver must see the same values. Do not read or set them in kernel sources.
See [the ABI](../../../aklr/plugins/aiter/README.md#the-kernel-section-and-abi) and
`triton-lang/triton-ext@e02b02f56c2a:extensions/utlx/python/utlx_plugin/_compat.py:3`.

## Compiler path

Check the TTIR first. The plugin recognizes `tlx.*` IR operations and a list that includes
`ttg.local_load` and `ttg.local_store`. A Python call that emits nothing need not trigger this test.
For a match, the AMD stage skips generic loop scheduling and pipelining for the module.
This includes ordinary load loops. Manage copies and waits explicitly.

On gfx950 the default enables async copy and block ping-pong.
The latter pass also requires `num_stages > 1`. Buffer conversion depends on `knobs.amd.use_buffer_ops`.
The stage passes `matrix_instr_nonkdim` and `kpack` to matmul acceleration.
It processes warp stages after cleanup.
See `triton-lang/triton-ext@e02b02f56c2a:extensions/utlx/python/utlx_plugin/custom_stages.py:13`
and the AMD pipeline at line 211.

## Copy and compute

Use [Triton debugging](../kernel-optimization-book/triton/debugging.md) §1–3 for artifacts.
Compare the same loop in TTGIR and AMDGCN with [isa_diff.py](../kernel-optimization-book/analysis/isa_diff.py).

| Question | Evidence to seek |
|---|---|
| Does the copy bypass registers? | Follow `ttg.async_copy_global_to_local` to `global_load_lds_dwordx4` or `buffer_load_dwordx4 … lds`. A load and matching `ds_write` indicate a register path. |
| Can the copy overlap work? | Mark `ttg.async_commit_group` and `ttg.async_wait`. Find useful instructions before `s_waitcnt` and the dependent `ds_read`. Hardware `vmcnt` counts memory operations. Do not infer group count from it alone. |
| Did a layout cost LDS? | Trace remaining `ttg.convert_layout` operations. Check paired LDS writes and reads near `v_mfma`. Compare `metadata.shared`. |
| Did the stage split help? | Check `s_setprio`, barriers, MFMA clusters, spills and waves per SIMD. Compare stalls on the critical path. |

Follow [the profiling guide](../kernel-optimization-book/profile.md#capture-kernel-trace) for trace capture.
Select the JIT dispatch for the case. Use [hotspot_analyzer.py](../kernel-optimization-book/analysis/hotspot_analyzer.py)
for instruction stalls and [pmc_l2_analyzer.py](../kernel-optimization-book/analysis/pmc_l2_analyzer.py) for cache and memory traffic.
Check register counts against the ISA before attributing a change to occupancy.
