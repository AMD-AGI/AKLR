# Vendored kernels

## DeepSeek-V4-Pro (`deepseek_v4_pro/`)

The glue's kernels are in `deepseek_v4_pro/gfx950/`: HIP files built by SGLang's `load_jit` (their definitions in
`inline namespace aklr_v4pro`, apart from SGLang's builds of the same templates in one process) and one FlyDSL GEMM
(`c4_gemm_cat.py`, AKLR's split-K bf16 GEMM with its store routed by column range). Derived from other sources:

| file | from | change |
|---|---|---|
| `compress_c4.cuh`, `compress_c128.cuh` | SGLang v0.5.23 `kernels/jit/csrc/deepseek_v4/c4_v2.cuh`, `c128_v2.cuh` | cut to the prefill (verify) plan; the kv_score read as bf16 into the fp32 math (`SrcFloat`); compress + state write as roles of one launch, with the compressed rows' RMSNorm, RoPE and fp8 two-pool store, or the C4 indexer's fp4 index-K write |
| `smallm_fp8_bs.hip` | SGLang v0.5.23 `kernels/ops/gemm/smallm_fp8_blockscale_gfx950/smallm_fp8_blockscale_gemm.hip` | m-tiles over grid.y (`gemm_body`'s first lines); only V4-Pro wo_b's instantiations (N 7168, K 2048) |
| `gate_append.cuh` | aiter's `topk_gating_kernel_opt` (384 experts, sqrtsoftplus) and SGLang v0.5.23's `fused_append_shared_experts` | one launch: aiter's routed top-k op for op (bitwise its ids and weights), then the shared-expert columns and the padded rows the append writes; the warp max is a shuffle tree instead of a DPP chain |
| `mhc_decode_quant.cuh` | AKLR's HIP schema `mhc_fused_post_pre_has_norm_weight_hidden_size7168` (`aiter/provider/mhc`) | the RMSNorm kernel also writes the normed row as fp8 1x128 with a transposed fp32 scale; the host struct is a template over the K splits (112, 56) |

The others are new: `c4_post_gemm.cuh` and `c128_post_gemm.cuh` (a layer's post-GEMM kernels as one grid of
roles: `compress_c4.cuh` / `compress_c128.cuh`'s roles, aiter's `fuse_qk_norm_rope_finegrained_impl` and aiter's
`rope_hadamard_rotate_activation_fp4quant_kernel`, ported), `hc_head.cuh`, and the metadata
kernels (`compressed_metadata.cuh`, `fp4_kwrite_meta.cuh`, `decode_streams.cuh`, `prefill_meta.cuh`,
`swa_indices.cuh`), each doing what the SGLang function it replaces does (named in its header).
