# Port a reference to the task contract

## Reference files

Use the public fbtriton revision `7d363b280cfd14bc9b80ad98a865d08b9cb9d6a4`.
Paths below start at `third_party/tlx/ops/kernels/`.
These are gfx950 reference files. Some use ordinary Triton, delegate to helpers or provide torch entry points.
Read the selected branch and its helpers. The ops package is separate from the uTLX language plugin.

| Family | Files | What to compare |
|---|---|---|
| Dense | `mm/gfx950.py` | LocalSplitU, persistent, register and LDS paths |
| Bias and batch | `addmm/gfx950.py`, `addmm/gfx950_torch.py`, `bmm/gfx950_torch.py` | Bias broadcast, batch strides and output ownership |
| FP8 | `mm_fp8/gfx950.py` | B in N-by-K order, row and column scales in the epilogue |
| MX | `mm_mxfp/gfx950.py`, `mm_mxfp6/gfx950.py` | Block scales, FP6 format and packing |
| Grouped | `grouped_gemm/gfx950.py`, `grouped_gemm_mxfp/gfx950.py` | Group boundaries, quadrant pipeline and shared MX tile helpers |
| Router | `router_gemm/gfx950.py` | GEMV versus split K, weight precision and reduction order |
| BF16 MoE | `moe/gfx950.py`, `moe/routing_gfx950.py` | Expert alignment, gate order, SiLU and final reduction |
| MXFP4 MoE | `moe_mxfp/gfx950.py`, `moe_mxfp/gfx950_a16w4.py`, `moe_mxfp/gfx950_a16w4_decode.py` | Activation quantization versus BF16, then staged versus direct weights |
| Paged attention | `paged_attn/gfx950_decode.py`, `paged_attn/gfx950_prefill.py` | Page strides, split reduction, window edges, causal offset and KV scales |
| Flash attention | `flash_attn/gfx950.py`, `flash_attn/gfx950_bwd.py`, `flash_attn_varlen/gfx950.py`, `flash_attn_varlen/gfx950_bwd.py` | Dense versus packed sequences, forward versus backward |
| MXFP8 attention | `flash_attn_mxfp8/gfx950.py`, `flash_attn_mxfp8/gfx950_bwd.py`, `flash_attn_mxfp8/gfx950_bwd_shared.py`, `flash_attn_mxfp8/gfx950_quant.py`, `flash_attn_mxfp8/gfx950_train.py` | Scale axes and gradient formats |
| Packed MXFP8 attention | `flash_attn_varlen_mxfp8/gfx950.py`, `flash_attn_varlen_mxfp8/mxfp8_attention_core_gfx950.py` | Packed offsets and scaled core |
| Sequence attention | `hstu_attn/gfx950.py`, `hstu_cross_attn/gfx950.py` | Mask and helper selection |
| Recurrent attention | `kda/gfx950_decode.py`, `kda/gfx950_prefill.py` | Prepared inputs and state indexing |
| Norm | `norm/gfx950.py`, `fused/rmsnorm_gate/gfx950.py`, `fused/norm_residual_norm/gfx950.py` | Statistics precision and residual order |
| Fused preparation | `fused/qk_norm_rope_kv_cache/gfx950.py`, `fused/moe_router_topk_align/gfx950.py`, `fused/moe_mxfp4_sort_quant/gfx950.py` | Mutable outputs, alignment and scale order |
| Reduction | `allreduce/gfx950.py`, `collectives/all_reduce/gfx950.py` | Participant and synchronization assumptions |

For fused collectives, the following paths also start at the kernel root.
Check the communication contract before you reuse a tile strategy.

- `collectives/fused/all_reduce_norm_residual_norm/gfx950.py`
- `collectives/fused/mm_all_reduce_norm_residual_norm/gfx950.py`
- `collectives/fused/moe_finalize_sharded/gfx950.py`
- `collectives/fused/moe_mxfp4_mids_all_gather/gfx950.py`
- `collectives/fused/qkv_gemm_all_to_all/gfx950.py`
- `collectives/fused/tpmoe_mxfp4/gfx950.py`

## Missing exports

uTLX e02b02f does not export these `tlx` names. Check against [the export list](language_api.md#exports).

| Missing name | Where to check | Port decision |
|---|---|---|
| `amd_packed_dot2` | Dense MM | Rebuild the small reduction with Triton. Check accumulation order. |
| `dot_scaled` | FP8, MX, MXFP6, MXFP8 backward, QKV collective | Check `tl.dot_scaled` formats, packing and scale axes. A prefix change alone can change the contract. |
| `amd_scheduled_mfma_scaled`, `amd_concat` | MX GEMM | Rebuild the scaled dot and tile assembly. Check the final lane order. |
| `amd_scaled_downcast_fp8` | MXFP8 backward helpers | Match the quantizer's rounding and saturation. |
| `workgroup_barrier` | MX GEMM, MXFP4 MoE, MXFP8 backward and fused MoE | For a uniform workgroup rendezvous, consider `tl.debug_barrier()`. Preserve separate async waits. |
| `local_gather`, `local_scatter`, `local_reshape` | Fused tensor-parallel MoE | Redesign the indexing and exchange. A view alone cannot scatter data. |
| `amd_sched_group_barrier` | Fused MoE and `hstu_cross_attn/_forward_stream_k.py` | Rebuild stage boundaries only after the data dependencies are correct. |

The stage constructor lacks `scope` and `pair`.
Check dense MM, MX GEMM, variable-length flash attention and paged prefill.
The MFMA constructor lacks `tiles_per_warp` in `hstu_cross_attn/_backward_retained.py`.
Recheck the wave map. See [stages and hints](language_api.md#stages-and-hints) for calls that lose their effect.

Other absent names from gfx1250 include `amd_wmma_layout`, `async_amd_descriptor_load`,
`async_amd_descriptor_wait`, `amd_cluster_arrive`, `amd_cluster_wait` and `amd_scaled_upcast_fp4`.

## Port one case

1. Compare the input layout, scale order, output dtype, alias rules and tails with the schema.
2. Trace the reference selection for each case. Record one matching configuration per case outside the timed call.
3. Implement the selected path in the [kernel sources](../../scripts/forge_task/assets/program.md#contract).
   Remove catalog imports, tuning decorators and runtime dependencies on the reference package.
   Preserve the keyword-only entry and its supplied outputs.
4. Include required packing and reductions in the call. Never cache transformed weights across calls.
   See [the ABI](../../../aklr/plugins/aiter/README.md#the-kernel-section-and-abi).
5. Check every workload with the driver. Compare each case with the current kernel before a [sweep](levers.md#sweep-order).
   If a configuration misses the target, first check whether the port lost a layout or schedule.
