# Choose a TLX change

## Sweep order

First identify the stall or conversion that the new schedule can remove.
For general launch options, see [Triton tuning](../kernel-optimization-book/triton/tuning.md) §7–12.
Measure one change at a time. Derive dependent waits again for each schedule.

| Order | Change | Check |
|---|---|---|
| 1 | Vary the tile, then `num_warps`. Match the MFMA layout to the launch. | Check [LDS and registers](amd_targets.md#resource-limits) before a sweep. Reject spills that remove the gain. |
| 2 | Compare direct loads, `tl.load` plus `tlx.local_store` and `tlx.async_load`. Try `tlx.buffer_load_to_local` for a common base. | Look for a direct LDS write in the global load. Check the vector width. |
| 3 | Try two slots, then three. Change the depth with the [wait rule](authoring.md#wait-rule). | Compare work between commit and wait. Check the occupancy cost of another live tile. |
| 4 | Request an operand layout with `tlx.local_load(layout=...)`. For bank conflicts, test a padded or linear shared encoding on `tlx.local_alloc`. | Compare LDS read widths, bank conflicts and extra conversions. Keep the copy contiguous. |
| 5 | Split compute from memory with `tlx.warp_pipeline_stage`. Then vary priority. | Check the wait position, barriers and MFMA issue order. `amd_sched_barrier` and `amd_iglp_opt` emit nothing here. |
| 6 | Test `matrix_instr_nonkdim` with compatible tiles. Try `waves_per_eu` near a register limit. | Check the actual MFMA shape, waves and scratch traffic. |
| 7 | For a loop without explicit stages, compare `num_stages=1` with a larger value. | Check for block ping-pong in the [compiler path](profiling.md#compiler-path). This option adds no explicit LDS slots. |

Use ordinary Triton for grid order, XCD locality, fusion and arithmetic.
For scheduling or register hints, check [what the plugin retains](language_api.md#stages-and-hints) before a sweep.

The HIP extension forwards four launch options to LLVM.
These are `reverse_local_assignment`, `sink_insts_to_avoid_spills`,
`regclass_priority_trumps_globalness` and `disable_unclustered_high_rp_reschedule`.
It accepts `enable_sched_group_barrier_scheduler`, `sched_group_barrier_mfma_per_dwordx4`
and `sched_group_barrier_required_region_count` without the corresponding scheduling pass.
See `triton-lang/triton-ext@e02b02f56c2a:extensions/utlx/python/utlx_plugin/_hip_options.py:8`.

## Single-read tiles

For decode or verification with few tokens, a program can finish before a ring hides its first load.
Try `tl.load` into registers. If layout conversion adds LDS traffic, request the dot layout on the loaded value.
For `tlx.buffer_load`, try the same layout on the offsets.

This example uses the four-wave layout from
`triton-lang/triton-ext@e02b02f56c2a:extensions/utlx/python/utlx_plugin/inductor/amd_bmm_shared_a.py.jinja:40`.

```python
mma: tl.constexpr = tlx.amd_mfma_layout(4, [32, 32, 16], transposed=True, warps_per_cta=[1, 4])
rhs: tl.constexpr = tlx.dot_operand_layout(1, mma, k_width=8)
b = tlx.require_layout(tl.load(b_ptrs, mask=valid, other=0.0), rhs)
```

Match the instruction, dtype and K width to your dot. Check the ISA for remaining LDS traffic.
If the pin costs registers, compare waves per SIMD and time again.

## Case classes

Use host-known shape, dtype and window attributes to choose one strategy per class behind `run`.
For short full-attention splits, try direct K and V loads.
For window tiles with independent work, commit K and then V separately.
Wait with one pending group before QK. Compute softmax while V arrives. Wait with zero before PV.
Apply boundary masks where the contract requires them.

Cover every workload. Choose one configuration per case before capture.
Inspect the [driver results](../../scripts/forge_task/README.md#how-a-candidate-is-judged) per class before the mean.
