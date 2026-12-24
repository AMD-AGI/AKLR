# aiter plugin 的清单

这份清单列出 SGLang 1.0.0 和 vLLM 0.35.0 调用的 aiter 函数，分成三节：AKLR 已经接管的；可以接管、还没有接管的；aiter 还没有适配 plugin 的。

怎么接管、规则是什么，见 [README.md](README.md)。这份清单可以随时增删。

各列的意思：

- **所在文件**：函数在 aiter 包里的路径。
- **op 和版本**：aiter 为已经适配了 plugin 的函数定义了 op。每个 op 有名字和版本号，可以被 plugin 接管。几个函数可以对应同一个 op。这一列是 op 的名字和版本号，写算子时填进 `@aiter_op`。
- **SGLang、vLLM**：打 ✓ 表示这个引擎调用了这个函数。
- **重点模型**：哪些重点模型实际调用了这个函数。模型名后面的括号说明它只在哪个引擎上调用。空着表示还没有核对，不代表没有调用。

## 1 已经接管的

| aiter 的函数 | 所在文件 | op 和版本 | SGLang | vLLM | 重点模型 | 算子目录 |
|---|---|---|---|---|---|---|
| `mla_decode_fwd` | `mla.py` | `mla_decode_fwd@1` | ✓ | ✓ | GLM-5.3（仅 vLLM） | `mla/` |
| `mla_decode_fwd_v4_nm` | `mla.py` | `mla_decode_fwd_v4_nm@1` | ✓ |  |  | `mla/` |
| `mla_decode_fwd_v4_nm_ps` | `mla.py` | `mla_decode_fwd_v4_nm_ps@1` | ✓ |  |  | `mla/` |
| `pa_fwd_asm` | `ops/attention.py` | `pa_fwd@2` |  | ✓ |  | `ops/attention/` |
| `paged_attention_common` | `ops/attention.py` | `pa_fwd@2` |  | ✓ |  | `ops/attention/` |
| `mla_prefill_ps_asm_fwd` | `ops/attention.py` | `mla_prefill_ps@1` | ✓ | ✓ |  | `ops/attention/` |
| `mla_reduce_v1` | `ops/attention.py` | `mla_reduce@1` | ✓ | ✓ | GLM-5.3（仅 vLLM） | `ops/attention/` |
| `deepgemm_fp8_paged_mqa_logits` | `ops/triton/attention/pa_mqa_logits.py` | `fp8_paged_mqa_logits@1` | ✓ | ✓ | GLM-5.3 | `ops/triton/attention/pa_mqa_logits/` |
| `pa_sparse_prefill_fp8_opus` | `ops/pa_sparse_prefill_opus.py` | `mla_sparse_prefill_v4@1` | ✓ |  |  | `ops/mla_sparse_prefill/` |
| `pa_sparse_prefill_opus` | `ops/pa_sparse_prefill_opus.py` | `mla_sparse_prefill@2` | ✓ | ✓ |  | `ops/mla_sparse_prefill/` |
| `top_k_per_row_decode` | `ops/topk.py` | `top_k_per_row_decode@1` |  | ✓ |  | `ops/topk/` |
| `gemm_a8w8_blockscale` | `ops/gemm_op_a8w8.py` | `gemm_a8w8_blockscale@1` | ✓ | ✓ | GLM-5.3（仅 vLLM） | `ops/gemm_op_a8w8/` |
| `gemm_a8w8_blockscale_bpreshuffle` | `ops/gemm_op_a8w8.py` | `gemm_a8w8_blockscale_bpreshuffle@2` | ✓ | ✓ | GLM-5.3（仅 SGLang） | `ops/gemm_op_a8w8/` |
| `gemm_a8w8_bpreshuffle` | `ops/gemm_op_a8w8.py` | `gemm_a8w8_bpreshuffle@1` | ✓ | ✓ |  | `ops/gemm_op_a8w8/` |
| `batched_gemm_a8w8_mxscale` | `ops/batched_gemm_op_a8w8.py` | `batched_gemm_a8w8_mxscale@1` | ✓ | ✓ |  | `ops/batched_gemm_op_a8w8/` |
| `batched_gemm_a8w8_mxscale_bpreshuffle` | `ops/batched_gemm_op_a8w8.py` | `batched_gemm_a8w8_mxscale_bpreshuffle@1` | ✓ | ✓ |  | `ops/batched_gemm_op_a8w8/` |
| `inverse_rope_group_quant` | `ops/inverse_rope_group_quant.py` | `inverse_rope_group_quant@2` | ✓ | ✓ |  | `ops/inverse_rope_group_quant/` |
| `mhc_fused_post_pre` | `ops/mhc.py` | `mhc_fused_post_pre@1`、`mhc_post@1`、`mhc_pre@1` | ✓ | ✓ |  | `ops/mhc/` |
| `mhc_post` | `ops/mhc.py` | `mhc_post@1` | ✓ | ✓ |  | `ops/mhc/` |
| `mhc_pre` | `ops/mhc.py` | `mhc_pre@1` | ✓ | ✓ |  | `ops/mhc/` |
| `rms_norm` | `ops/rmsnorm.py` | `rmsnorm@2` |  | ✓ | GLM-5.3（仅 vLLM） | `ops/rmsnorm/` |
| `rmsnorm2d_fwd` | `ops/rmsnorm.py` | `rmsnorm@2` | ✓ |  | GLM-5.3（仅 SGLang） | `ops/rmsnorm/` |
| `rmsnorm2d_fwd_with_add` | `ops/rmsnorm.py` | `rmsnorm_with_add@1` | ✓ | ✓ | GLM-5.3 | `ops/rmsnorm/` |
| `flash_attn_varlen_func` | `ops/mha.py` | `flash_attn_varlen@1` | ✓ | ✓ | GLM-5.3 | `ops/mha/` |
| `pertoken_quant` | `ops/quant.py` | `pertoken_quant@1` |  | ✓ |  | `ops/quant/` |
| `biased_grouped_topk` | `ops/topk.py` | `biased_grouped_topk@1` | ✓ | ✓ | GLM-5.3 | `ops/topk/` |
| `topk_gating` | `ops/topk.py` | `topk_gating@1` | ✓ | ✓ |  | `ops/topk/` |
| `fused_moe` | `fused_moe.py` | `fused_moe@2` | ✓ | ✓ | GLM-5.3 | `fused_moe/` |
| `tgemm.mm` | `tuned_gemm.py` | `gemm_a16w16@1` | ✓ | ✓ | GLM-5.3（仅 SGLang） | `tuned_gemm/` |
| `fused_recurrent_kda` | `ops/triton/attention/kda.py` | `fused_recurrent_kda@1` |  | ✓ |  | `ops/triton/attention/kda/` |
| `fused_recurrent_kda_packed_decode` | `ops/triton/attention/kda.py` | `fused_recurrent_kda_packed_decode@1` |  | ✓ |  | `ops/triton/attention/kda/` |
| `gemm_a16w16` | `ops/triton/gemm/basic/gemm_a16w16.py` | `gemm_a16w16_activation@1` | ✓ | ✓ |  | `ops/triton/gemm/basic/gemm_a16w16/` |
| `gemm_a16w16_` | `ops/triton/gemm/basic/gemm_a16w16.py` | `gemm_a16w16_activation@1` | ✓ |  |  | `ops/triton/gemm/basic/gemm_a16w16/` |
| `gemm_a8w8_blockscale` | `ops/triton/gemm/basic/gemm_a8w8_blockscale.py` | `gemm_a8w8_blockscale_out@1` | ✓ | ✓ |  | `ops/triton/gemm/basic/gemm_a8w8_blockscale/` |
| `mla_gluon` | `ops/triton/gluon/mla_gluon.py` | `mla_paged_decode@1` | ✓ | ✓ |  | `ops/triton/gluon/mla_gluon/` |
| `causal_conv1d_split_qkv_triton_tile_fn` | `ops/triton/gated_delta_net/causal_conv1d_prefill.py` | `causal_conv1d_split_qkv@1` |  | ✓ |  | `ops/triton/gated_delta_net/causal_conv1d_prefill/` |

## 2 可以接管，还没有接管的

| 类别 | aiter 的函数 | 所在文件 | op 和版本 | SGLang | vLLM | 重点模型 |
|---|---|---|---|---|---|---|
| 稀疏 / indexer | `pa_prefill_sparse` | `ops/triton/attention/pa_prefill_sparse.py` | `mla_paged_decode@1` | ✓ | ✓ |  |
| MoE | `asm_moe_tkw1` | `fused_moe_bf16_asm.py` | `fused_moe@2` |  | ✓ |  |
| MoE | `fused_dynamic_mxfp4_quant_moe_sort` | `ops/quant.py` | `per_group_quant@1` | ✓ |  |  |
| MoE | `fused_dynamic_mxfp8_quant_moe_sort` | `ops/quant.py` | `per_group_quant@1` | ✓ |  |  |
| Norm / 融合 | `mega_mhc` | `ops/mega_mhc.py` | `rmsnorm@2` |  | ✓ |  |
| 量化 | `get_hip_quant` | `ops/quant.py` | `per_group_quant@1` | ✓ | ✓ | GLM-5.3 |
| 量化 | `per_group_quant_hip` | `ops/quant.py` | `per_group_quant@1` | ✓ | ✓ | GLM-5.3 |
| 量化 | `per_1x32_f4_quant_hip` | `ops/quant.py` | `per_group_quant@1` | ✓ | ✓ |  |
| 量化 | `per_1x32_mx_quant_hip` | `ops/quant.py` | `per_group_quant@1` | ✓ | ✓ |  |

## 3 aiter 还没有适配 plugin 的

这些函数 aiter 还没有适配 plugin，所以现在接管不了。aiter 适配之后就可以接管。按类别列出。

### 3.1 注意力 MHA / 分页

| aiter 的函数 | 所在文件 | SGLang | vLLM | 重点模型 |
|---|---|---|---|---|
| `flash_attn_varlen_fp8_pertensor_func` | `ops/mha.py` | ✓ | ✓ |  |
| `flash_attn_varlen_func` | `ops/triton/attention/mha.py` |  | ✓ |  |
| `flash_attn_with_kvcache` | `ops/triton/attention/mha_v3.py` |  | ✓ |  |
| `flydsl_flash_attn_fp8_func` | `ops/flydsl/kernels/flash_attn_func_fp8_gfx950.py` |  | ✓ |  |
| `fused_attention_qk_norm_rope` | `ops/triton/attention/fused_attention_qk_norm_rope.py` | ✓ |  |  |
| `mha_batch_prefill_func` | `ops/mha.py` | ✓ |  |  |
| `mha_varlen_fwd` | `ops/mha.py` |  | ✓ |  |
| `pa_decode_gluon` | `ops/triton/gluon/pa_decode_gluon.py` | ✓ | ✓ |  |
| `paged_attention_ragged` | `ops/attention.py` | ✓ |  |  |
| `torch.ops.aiter.paged_attention_v1` |  |  | ✓ |  |
| `unified_attention` | `ops/triton/attention/unified_attention.py` | ✓ | ✓ |  |

### 3.2 MLA

| aiter 的函数 | 所在文件 | SGLang | vLLM | 重点模型 |
|---|---|---|---|---|
| `get_mla_metadata_v1` | `ops/attention.py` | ✓ | ✓ | GLM-5.3（仅 vLLM） |
| `fused_bf16_bmm_cat_quant_pad_mla` | `ops/triton/fusions/fused_bf16_bmm_cat_quant_pad_mla.py` |  | ✓ |  |
| `fused_mla_prefill_qkv_fp8` | `ops/triton/fusions/fused_mla_prefill_qkv_fp8.py` |  | ✓ |  |
| `gather_kv_b_proj` | `ops/triton/gather_kv_b_proj.py` |  | ✓ |  |
| `get_ps_metadata_v1` | `ops/attention.py` | ✓ | ✓ |  |
| `mla_decode_fwd` | `ops/triton/attention/mla.py` | ✓ | ✓ |  |
| `mla_prefill_fwd` | `mla.py` | ✓ |  |  |

### 3.3 稀疏 / indexer

| aiter 的函数 | 所在文件 | SGLang | vLLM | 重点模型 |
|---|---|---|---|---|
| `flydsl_fp8_mqa_logits` | `ops/flydsl/fp8_mqa_logits_kernels.py` | ✓ | ✓ | GLM-5.3（仅 vLLM） |
| `deepgemm_fp8_paged_mqa_logits_persistent_schedule` | `ops/triton/attention/pa_mqa_logits.py` | ✓ |  |  |
| `deepgemm_fp8_paged_mqa_logits_stage1` | `ops/triton/attention/pa_mqa_logits.py` |  | ✓ |  |
| `flydsl_pa_mqa_logits_fp4` | `ops/flydsl/kernels/mqa_logits/pa_mqa_logits_fp4.py` | ✓ |  |  |
| `flydsl_pa_mqa_logits_fp4_prefill` | `ops/flydsl/kernels/mqa_logits/pa_mqa_logits_fp4_prefill.py` | ✓ | ✓ |  |
| `flydsl_pa_mqa_logits_fp4_rowgroup` | `ops/flydsl/kernels/mqa_logits/pa_mqa_logits_fp4_rowgroup.py` | ✓ | ✓ |  |
| `fp8_mqa_logits` | `ops/triton/attention/fp8_mqa_logits.py` | ✓ | ✓ |  |
| `pa_decode_sparse` | `ops/triton/attention/pa_decode_sparse.py` | ✓ |  |  |
| `pa_sparse_block_score_decode` | `ops/msa_attention.py` |  | ✓ |  |
| `pa_sparse_block_score_prefill` | `ops/msa_attention.py` |  | ✓ |  |
| `pa_sparse_block_topk` | `ops/msa_attention.py` |  | ✓ |  |
| `pa_sparse_block_topk_cp` | `ops/msa_attention.py` |  | ✓ |  |
| `sparse_mla_fwd` | `ops/triton/attention/sparse_mla.py` |  | ✓ |  |
| `top_k_per_row_prefill` | `ops/topk.py` |  | ✓ |  |

### 3.4 KV 写入 / RoPE / QK norm

| aiter 的函数 | 所在文件 | SGLang | vLLM | 重点模型 |
|---|---|---|---|---|
| `cp_gather_indexer_k_quant_cache` | `ops/cache.py` | ✓ |  |  |
| `fused_fp8_bmm_rope_cat_and_cache_mla` | `ops/triton/fusions/fused_bmm_rope_kv_cache.py` | ✓ |  |  |
| `fused_qk_norm_mrope_3d_cache_pts_quant_shuffle` | `ops/fused_qk_norm_mrope_cache_quant.py` | ✓ | ✓ |  |
| `fused_qk_norm_rope_cache_pts_quant_shuffle` | `ops/fused_qk_norm_rope_cache_quant.py` | ✓ | ✓ |  |
| `fused_qk_norm_rope_group_quant` | `ops/fused_qk_norm_rope_cache_quant.py` | ✓ |  |  |
| `_fused_qk_rmsnorm` | `ops/fused_qk_norm_rope_cache_quant.py` |  | ✓ |  |
| `fused_qk_rmsnorm` | `ops/fused_qk_rmsnorm_group_quant.py` | ✓ |  |  |
| `fused_qk_rmsnorm_group_quant` | `ops/fused_qk_rmsnorm_group_quant.py` |  | ✓ |  |
| `fused_qk_rmsnorm_per_token_quant` | `ops/fused_qk_rmsnorm_group_quant.py` |  | ✓ |  |
| `fused_qk_rope_cat` | `ops/triton/fusions/fused_qk_concat.py` | ✓ |  |  |
| `fused_qk_rope_cat_and_cache_mla` | `ops/triton/fusions/fused_kv_cache.py` | ✓ |  |  |
| `fused_qk_rope_concat_and_cache_mla` | `ops/cache.py` |  | ✓ |  |
| `fused_qk_rope_reshape_and_cache` | `ops/triton/fusions/fused_kv_cache.py` |  | ✓ |  |
| `fused_qknorm_idxrqknorm` | `ops/fused_qknorm_idxrqknorm.py` | ✓ | ✓ |  |
| `fused_qkv_split_qk_norm_rope_cache` | `ops/triton/rope/fused_qkv_split_qk_norm_rope_cache.py` |  | ✓ |  |
| `get_rope` | `rotary_embedding.py` | ✓ |  |  |
| `indexer_k_quant_and_cache` | `ops/cache.py` | ✓ |  |  |
| `indexer_qk_rope_quant_and_cache` | `ops/cache.py` | ✓ |  |  |
| `k_norm_rope_mxfp4_cache` | `ops/triton/fusions/k_norm_rope_mxfp4_cache.py` |  | ✓ |  |
| `q_rope_mxfp4_quant` | `ops/triton/rope/q_rope_mxfp4_quant.py` |  | ✓ |  |
| `reshape_and_cache` | `ops/cache.py` |  | ✓ |  |
| `rmsnorm_rope_rotate_activation_fp4quant_kvcache` | `ops/quant.py` | ✓ |  |  |
| `rope_cached_thd_positions_2c_fwd` | `ops/triton/rope/rope.py` |  | ✓ |  |
| `rope_cached_thd_positions_offsets_2c_fwd_inplace` | `ops/triton/rope/rope.py` |  | ✓ |  |
| `rope_rotate_activation` | `ops/quant.py` | ✓ |  |  |

### 3.5 MoE

| aiter 的函数 | 所在文件 | SGLang | vLLM | 重点模型 |
|---|---|---|---|---|
| `downcast_to_static_fp8` | `ops/triton/moe/quant_moe.py` | ✓ | ✓ |  |
| `flydsl_a16w4_gemm1` | `ops/flydsl/kernels/moe_2stage_a16wmix/__init__.py` |  | ✓ |  |
| `flydsl_a16w4_gemm2` | `ops/flydsl/kernels/moe_2stage_a16wmix/__init__.py` |  | ✓ |  |
| `flydsl_moe_fused_quant_preshuffle` | `ops/flydsl/moe_kernels.py` | ✓ |  |  |
| `flydsl_moe_gather_reduce` | `ops/flydsl/grouped_moe_gfx1250.py` | ✓ |  |  |
| `flydsl_moe_stage1` | `ops/flydsl/moe_kernels.py` | ✓ |  |  |
| `flydsl_moe_stage2` | `ops/flydsl/moe_kernels.py` | ✓ | ✓ |  |
| `_flydsl_stage1_wrapper` | `fused_moe.py` |  | ✓ |  |
| `_flydsl_stage2_wrapper` | `fused_moe.py` |  | ✓ |  |
| `fused_dynamic_mx_quant_moe_sort_hip` | `ops/quant.py` |  | ✓ |  |
| `fused_moe_2stages` | `fused_moe.py` |  | ✓ |  |
| `fused_topk` | `fused_moe.py` | ✓ | ✓ |  |
| `grouped_topk` | `ops/topk.py` |  | ✓ |  |
| `MegaMoEGfx1250` | `ops/flydsl/kernels/mega_moe_gfx1250/mega_moe.py` | ✓ |  |  |
| `MegaMoEV2` | `ops/flydsl/kernels/mega_moe/mega_moe_v2.py` | ✓ | ✓ |  |
| `moe_gemm_a16w4` | `ops/triton/moe/moe_op_gemm_a16w4.py` |  | ✓ |  |
| `moe_gemm_a4w4` | `ops/triton/moe/moe_op_gemm_a4w4.py` |  | ✓ |  |
| `moe_gemm_a8w4` | `ops/triton/moe/moe_op_gemm_a8w4.py` | ✓ | ✓ |  |
| `moe_gemm_a8w8` | `ops/triton/moe/moe_op_gemm_a8w8.py` |  | ✓ |  |
| `moe_mxfp4_sort` | `utility/fp4_utils.py` | ✓ |  |  |
| `moe_situ_epilogue` | `ops/triton/moe/moe_situ_epilogue.py` |  | ✓ |  |
| `moe_sorting` | `fused_moe.py` | ✓ | ✓ |  |
| `_moe_sorting_impl` | `fused_moe.py` | ✓ |  |  |
| `moe_sum` | `ops/moe_op.py` | ✓ |  |  |
| `_mxfp4_a4w4_stage1_fw` | `fused_moe.py` |  | ✓ |  |
| `mxfp4_moe_sort_fwd` | `ops/quant.py` |  | ✓ |  |
| `mxfp4_quant` | `ops/triton/moe/moe_op_gemm_a4w4.py` |  | ✓ |  |
| `routing` | `ops/triton/moe/moe_routing/routing.py` |  | ✓ |  |
| `routing_from_hash` | `ops/triton/moe/moe_routing/routing.py` |  | ✓ |  |
| `_run_moe_reduction` | `ops/flydsl/moe_kernels.py` | ✓ |  |  |
| `topk_softmax` | `ops/moe_op.py` |  | ✓ |  |

### 3.6 GEMM

| aiter 的函数 | 所在文件 | SGLang | vLLM | 重点模型 |
|---|---|---|---|---|
| `batched_gemm_a16wfp4` | `ops/triton/gemm/batched/batched_gemm_a16wfp4.py` |  | ✓ |  |
| `batched_gemm_a8w8_a_per_token_group_prequant_w_per_batched_tensor_quant` | `ops/triton/gemm/batched/batched_gemm_a8w8_a_per_token_group_prequant_w_per_batched_tensor_quant.py` | ✓ | ✓ |  |
| `batched_gemm_afp4wfp4_pre_quant` | `ops/triton/gemm/batched/batched_gemm_afp4wfp4_pre_quant.py` | ✓ |  |  |
| `batched_gemm_bf16` | `ops/triton/gemm/batched/batched_gemm_bf16.py` | ✓ | ✓ |  |
| `fused_gemm_afp4wfp4_split_cat` | `ops/triton/gemm/fused/fused_gemm_afp4wfp4_split_cat.py` | ✓ |  |  |
| `gemm_a16w16` | `ops/flydsl/gemm_a16w16_gfx1250.py` | ✓ |  |  |
| `gemm_a16w16` | `ops/flydsl/kernels/gemm_a16w16_gfx950.py` | ✓ |  |  |
| `gemm_a4w4` | `ops/gemm_op_a4w4.py` | ✓ | ✓ |  |
| `gemm_a8w8` | `ops/triton/gemm/basic/gemm_a8w8.py` |  | ✓ |  |
| `gemm_a8w8_blockscale_preshuffle` | `ops/triton/gemm/basic/gemm_a8w8_blockscale.py` |  | ✓ |  |
| `gemm_a8w8_CK` | `ops/gemm_op_a8w8.py` | ✓ | ✓ |  |
| `gemm_a8w8_ck` | `ops/gemm_op_a8w8.py` | ✓ |  |  |
| `gemm_a8w8_mxfp8_bpreshuffle` | `ops/gemm_op_a8w8.py` |  | ✓ |  |
| `gemm_a8wfp4` | `ops/triton/gemm/basic/gemm_a8wfp4.py` |  | ✓ |  |
| `gemm_afp4wfp4` | `ops/triton/gemm/basic/gemm_afp4wfp4.py` | ✓ | ✓ |  |
| `gemm_afp4wfp4_pre_quant` | `ops/triton/gemm/basic/gemm_afp4wfp4_pre_quant_atomic.py` | ✓ |  |  |
| `gemm_afp4wfp4_preshuffle` | `ops/triton/gemm/basic/gemm_afp4wfp4.py` | ✓ | ✓ |  |
| `gemm_afp8wfp8` | `ops/triton/gemm/basic/gemm_afp8wfp8.py` |  | ✓ |  |
| `hipb_mm` | `ops/gradlib.py` |  | ✓ |  |
| `wvSpltK` | `ops/custom.py` | ✓ |  |  |

### 3.7 Norm / 融合

| aiter 的函数 | 所在文件 | SGLang | vLLM | 重点模型 |
|---|---|---|---|---|
| `add_rmsnorm_quant` | `ops/rmsnorm.py` | ✓ |  |  |
| `flydsl_gr_two_stage_combine_and_mix` | `ops/flydsl/kernels/hyper_connection_gated_residual/op.py` |  | ✓ |  |
| `fused_add_rmsnorm_pad` | `ops/triton/normalization/fused_add_rmsnorm_pad.py` | ✓ | ✓ |  |
| `fused_flatten_fp8_group_quant` | `ops/triton/quant/fused_fp8_quant.py` | ✓ |  |  |
| `fused_flatten_mxfp4_quant` | `ops/triton/quant/fused_mxfp4_quant.py` | ✓ |  |  |
| `fused_rms_fp8_group_quant` | `ops/triton/quant/fused_fp8_quant.py` | ✓ | ✓ |  |
| `fused_rms_fp8_per_tensor_static_quant` | `ops/triton/quant/fused_fp8_quant.py` |  | ✓ |  |
| `fused_rms_gated_fp8_group_quant` | `ops/triton/quant/fused_fp8_quant.py` |  | ✓ |  |
| `fused_rms_mxfp4_quant` | `ops/triton/quant/fused_mxfp4_quant.py` | ✓ |  |  |
| `fused_rmsnorm_add_rmsnorm` | `ops/triton/normalization/fused_rmsnorm_add_rmsnorm.py` |  | ✓ |  |
| `hc_mix` | `ops/flydsl/hc_mix.py` | ✓ |  |  |
| `layernorm2d_fwd` | `ops/norm.py` | ✓ |  |  |
| `mhc_fused_post_pre_delayed` | `ops/mhc.py` |  | ✓ |  |
| `mhc_fused_post_pre_delayed_rmsnorm` | `ops/triton/fusions/mhc_fused_post_pre_delayed_rmsnorm.py` |  | ✓ |  |
| `mhc_fused_post_pre_gemm_sqrsum` | `ops/mhc.py` |  | ✓ |  |
| `mhc_post_pre` | `ops/triton/fusions/mhc.py` | ✓ |  |  |
| `mhc_pre_big_fuse` | `ops/mhc.py` |  | ✓ |  |
| `mhc_pre_gemm_sqrsum` | `ops/mhc.py` |  | ✓ |  |
| `rms_norm` | `ops/triton/normalization/rmsnorm.py` | ✓ |  |  |
| `rmsnorm2d_fwd_with_add` | `ops/triton/normalization/rmsnorm.py` | ✓ |  |  |
| `rmsnorm2d_fwd_with_add_dynamicquant` | `ops/rmsnorm.py` |  | ✓ |  |
| `rmsnorm2d_fwd_with_dynamicquant` | `ops/rmsnorm.py` |  | ✓ |  |
| `rmsnorm_quant` | `ops/rmsnorm.py` | ✓ |  |  |

### 3.8 量化

| aiter 的函数 | 所在文件 | SGLang | vLLM | 重点模型 |
|---|---|---|---|---|
| `act_mul_and_fp8_group_quant` | `ops/triton/fusions/activation.py` |  | ✓ |  |
| `dynamic_mxfp4_quant` | `ops/triton/quant/quant.py` | ✓ | ✓ |  |
| `dynamic_mxfp8_quant` | `ops/triton/quant/quant.py` |  | ✓ |  |
| `dynamic_per_tensor_quant` | `ops/quant.py` | ✓ | ✓ |  |
| `dynamic_per_token_scaled_quant` | `ops/quant.py` | ✓ | ✓ |  |
| `per_token_quant_hip` | `ops/quant.py` | ✓ |  |  |
| `static_per_tensor_quant` | `ops/quant.py` | ✓ | ✓ |  |

### 3.9 线性注意力

| aiter 的函数 | 所在文件 | SGLang | vLLM | 重点模型 |
|---|---|---|---|---|
| `build_gated_delta_rule_prefill_metadata` | `ops/prefill_batch_metadata.py` |  | ✓ |  |
| `causal_conv1d_update_sglang_flydsl` | `ops/flydsl/causal_conv1d_update_kernels.py` | ✓ |  |  |
| `chunk_gated_delta_rule_fwd_h_flydsl_opt` | `ops/flydsl/linear_attention_prefill_kernels.py` |  | ✓ |  |
| `chunk_gated_delta_rule_opt_vk` | `ops/triton/gated_delta_net/gated_delta_rule.py` |  | ✓ |  |
| `chunk_kda` | `ops/triton/attention/chunk_kda.py` |  | ✓ |  |
| `flydsl_gdr_mtp_sglang` | `ops/flydsl/linear_attention_kernels.py` | ✓ |  |  |
| `fused_gdn_decode_qkvz` | `ops/triton/gated_delta_net/fused_gdn_decode_qkvz.py` |  | ✓ |  |
| `fused_rearrange_sigmoid_gated_delta_rule` | `ops/triton/gated_delta_net/fused_rearrange_sigmoid_gdr.py` |  | ✓ |  |
| `fused_reshape_causal_conv1d_update_single_token` | `ops/triton/conv/causal_conv1d_update_single_token.py` |  | ✓ |  |
| `gdn_prepare_fwd_flydsl` | `ops/flydsl/linear_attention_prefill_kernels.py` |  | ✓ |  |

### 3.10 激活

| aiter 的函数 | 所在文件 | SGLang | vLLM | 重点模型 |
|---|---|---|---|---|
| `fused_clamp_act_mul` | `ops/triton/fusions/fused_clamp_act_mul.py` | ✓ | ✓ |  |
| `fused_sigmoid_mul` | `ops/triton/fusions/fused_sigmoid_mul.py` |  | ✓ |  |
| `silu_and_mul` | `ops/activation.py` | ✓ |  |  |
| `swiglu_mul_batch` | `ops/flydsl/kernels/act.py` |  | ✓ |  |

### 3.11 采样

| aiter 的函数 | 所在文件 | SGLang | vLLM | 重点模型 |
|---|---|---|---|---|
| `greedy_sample` | `ops/sample.py` | ✓ |  |  |

### 3.12 通信

| aiter 的函数 | 所在文件 | SGLang | vLLM | 重点模型 |
|---|---|---|---|---|
| `CustomAllreduce` | `dist/device_communicators/custom_all_reduce.py` | ✓ | ✓ | GLM-5.3（仅 vLLM） |
| `qr_all_reduce_rmsnorm` | `ops/quick_all_reduce.py` |  | ✓ |  |
| `QuickAllReduceInt4` | `ops/flydsl/quick_allreduce.py` |  | ✓ |  |

### 3.13 权重重排（加载时）

| aiter 的函数 | 所在文件 | SGLang | vLLM | 重点模型 |
|---|---|---|---|---|
| `shuffle_weight` | `ops/shuffle.py` | ✓ | ✓ | GLM-5.3（仅 vLLM） |
| `e8m0_shuffle` | `utility/fp4_utils.py` | ✓ | ✓ |  |
| `mega_mhc_shuffle_fn` | `ops/mega_mhc.py` |  | ✓ |  |
| `moe_shuffle_scale` | `ops/shuffle.py` | ✓ |  |  |
| `moe_shuffle_weight` | `ops/shuffle.py` | ✓ |  |  |
| `moe_weight_decode_view` | `ops/triton/utils/shuffle.py` | ✓ | ✓ |  |
| `pack_hc_weights` | `ops/flydsl/hc_mix.py` | ✓ |  |  |
| `pack_int8_to_packed_int4` | `ops/shuffle.py` |  | ✓ |  |
| `shuffle_scale` | `ops/shuffle.py` | ✓ | ✓ |  |
| `shuffle_scale_a16w4` | `ops/shuffle.py` | ✓ | ✓ |  |
| `shuffle_scale_for_int4` | `ops/shuffle.py` |  | ✓ |  |
| `shuffle_scale_moe` | `ops/triton/utils/shuffle.py` |  | ✓ |  |
| `shuffle_weight_a16w4` | `ops/shuffle.py` | ✓ | ✓ |  |

### 3.14 其它

| aiter 的函数 | 所在文件 | SGLang | vLLM | 重点模型 |
|---|---|---|---|---|
| `conv2d` | `ops/triton/conv/conv2d.py` | ✓ |  |  |
