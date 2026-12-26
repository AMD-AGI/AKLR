# vLLM plugin 的清单

这份清单列出 vLLM plugin 的每个模块已经接管了什么，以及还可以接管什么。统计的是 vLLM 0.35.0。

怎么接管、规则是什么，见各个模块的 README。vLLM 调用的 aiter 函数不在这里，见 [../aiter/PLUGIN_LIST.md](../aiter/PLUGIN_LIST.md)。这份清单可以随时增删。

各列的意思：

- **所在文件**：类在 vLLM 包里的路径，相对于 `vllm/`。`models/` 的表里相对于 `vllm/models/`。
- **`forward` 的参数**：算子的输入要包括这些参数。“没有自己的 `forward`”是指这个类的 `forward` 是从父类继承的。
- **重点模型**：哪些重点模型用到了这个类。这一列大部分是读 vLLM 的代码标注的，没有逐个启动服务核对。空着不代表没有用到。

## 1 已经接管的

### 1.1 `custom_ops/`

| vLLM 的算子类 | 所在文件 | 重点模型 | 算子目录 |
|---|---|---|---|
| `ApplyRotaryEmb` | `model_executor/layers/rotary_embedding/common.py` | GLM-5.3、Kimi-K3、Kimi-K3.1 | `custom_ops/rotary_embedding/` |
| `BailingMRotaryEmbedding` | `model_executor/layers/rotary_embedding/bailing_mrope.py` |  | `custom_ops/rotary_embedding/` |
| `ChunkGatedDeltaRule` | `model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py` |  | `custom_ops/qwen_gdn_linear_attn/` |
| `Conv2dLayer` | `model_executor/layers/conv.py` | Kimi-K3、Kimi-K3.1 | `custom_ops/conv/` |
| `Conv3dLayer` | `model_executor/layers/conv.py` | MiniMax-M3 | `custom_ops/conv/` |
| `DeepseekScalingRotaryEmbedding` | `model_executor/layers/rotary_embedding/deepseek_scaling_rope.py` |  | `custom_ops/rotary_embedding/` |
| `DeepseekV4ScalingRotaryEmbedding` | `model_executor/layers/rotary_embedding/deepseek_scaling_rope.py` |  | `custom_ops/rotary_embedding/` |
| `DynamicNTKAlphaRotaryEmbedding` | `model_executor/layers/rotary_embedding/dynamic_ntk_alpha_rope.py` |  | `custom_ops/rotary_embedding/` |
| `DynamicNTKScalingRotaryEmbedding` | `model_executor/layers/rotary_embedding/dynamic_ntk_scaling_rope.py` |  | `custom_ops/rotary_embedding/` |
| `Ernie4_5_VLRotaryEmbedding` | `model_executor/layers/rotary_embedding/ernie45_vl_rope.py` |  | `custom_ops/rotary_embedding/` |
| `FastGELU` | `model_executor/layers/activation.py` |  | `custom_ops/activation/` |
| `FatreluAndMul` | `model_executor/layers/activation.py` |  | `custom_ops/activation/` |
| `FourierRotaryEmbedding` | `model_executor/layers/rotary_embedding/fope.py` |  | `custom_ops/rotary_embedding/` |
| `FusedMMInputNorm` | `model_executor/layers/fusion/mm_input_norm.py` | DeepSeek-V4.1 Flash | `custom_ops/mm_input_norm/` |
| `FusedRMSNormGated` | `third_party/flash_linear_attention/ops/kda.py` | Kimi-K3、Kimi-K3.1 | `custom_ops/kda/` |
| `GELUTanh` | `model_executor/layers/activation.py` |  | `custom_ops/activation/` |
| `GELU` | `model_executor/layers/activation.py` |  | `custom_ops/activation/` |
| `GeluAndMulSparse` | `model_executor/layers/activation.py` |  | `custom_ops/activation/` |
| `GeluAndMul` | `model_executor/layers/activation.py` |  | `custom_ops/activation/` |
| `Gemma4RotaryEmbedding` | `model_executor/layers/rotary_embedding/gemma4_rope.py` |  | `custom_ops/rotary_embedding/` |
| `GemmaRMSNorm` | `model_executor/layers/layernorm.py` |  | `custom_ops/layernorm/` |
| `GroupedTopk` | `model_executor/layers/fused_moe/router/grouped_topk_router.py` |  | `custom_ops/grouped_topk_router/` |
| `HCHeadOp` | `model_executor/layers/mhc.py` | DeepSeek-V4 Flash | `custom_ops/mhc/` |
| `LayerNorm` | `model_executor/layers/layernorm.py` | GLM-5.3 | `custom_ops/layernorm/` |
| `LinearScalingRotaryEmbedding` | `model_executor/layers/rotary_embedding/linear_scaling_rope.py` |  | `custom_ops/rotary_embedding/` |
| `Llama3RotaryEmbedding` | `model_executor/layers/rotary_embedding/llama3_rope.py` |  | `custom_ops/rotary_embedding/` |
| `Llama4VisionRotaryEmbedding` | `model_executor/layers/rotary_embedding/llama4_vision_rope.py` |  | `custom_ops/rotary_embedding/` |
| `MHCFusedPostPreOp` | `model_executor/layers/mhc.py` | DeepSeek-V4 Flash | `custom_ops/mhc/` |
| `MHCPostOp` | `model_executor/layers/mhc.py` | DeepSeek-V4 Flash、DeepSeek-V4.1 Flash | `custom_ops/mhc/` |
| `MHCPreDelayedOp` | `model_executor/layers/mhc.py` | DeepSeek-V4.1 Flash | `custom_ops/mhc/` |
| `MHCPreOp` | `model_executor/layers/mhc.py` | DeepSeek-V4 Flash | `custom_ops/mhc/` |
| `MMEncoderAttention` | `model_executor/layers/attention/mm_encoder_attention.py` | DeepSeek-V4.1 Flash、Kimi-K3、Kimi-K3.1、Muse | `custom_ops/mm_encoder_attention/` |
| `MRotaryEmbedding` | `model_executor/layers/rotary_embedding/mrope.py` |  | `custom_ops/rotary_embedding/` |
| `MiniMaxText01RMSNormTP` | `model_executor/layers/minimax_rms_norm/rms_norm_tp.py` |  | `custom_ops/rms_norm_tp/` |
| `Mixer2RMSNormGated` | `model_executor/layers/mamba/mamba_mixer2.py` |  | `custom_ops/mamba_mixer2/` |
| `MulAndSilu` | `model_executor/layers/activation.py` |  | `custom_ops/activation/` |
| `NTKScalingRotaryEmbedding` | `model_executor/layers/rotary_embedding/ntk_scaling_rope.py` |  | `custom_ops/rotary_embedding/` |
| `NewGELU` | `model_executor/layers/activation.py` |  | `custom_ops/activation/` |
| `QuantFP8` | `model_executor/layers/quantization/input_quant_fp8.py` | GLM-5.3 | `custom_ops/input_quant_fp8/` |
| `QuickGELU` | `model_executor/layers/activation.py` |  | `custom_ops/activation/` |
| `RMSNormGated` | `model_executor/layers/layernorm.py` |  | `custom_ops/layernorm/` |
| `RMSNorm` | `model_executor/layers/layernorm.py` | GLM-5.3、DeepSeek-V4 Flash、DeepSeek-V4.1 Flash、Kimi-K3、Kimi-K3.1、Muse | `custom_ops/layernorm/` |
| `ReLUSquaredActivation` | `model_executor/layers/activation.py` |  | `custom_ops/activation/` |
| `RocmSparseAttnIndexer` | `model_executor/layers/rocm_paged_mxfp4_indexer.py` | DeepSeek-V4 Flash、DeepSeek-V4.1 Flash | `custom_ops/rocm_paged_mxfp4_indexer/` |
| `RotaryEmbedding` | `model_executor/layers/rotary_embedding/base.py` | GLM-5.3、DeepSeek-V4 Flash、DeepSeek-V4.1 Flash、Muse | `custom_ops/rotary_embedding/` |
| `SiluAndMulWithClamp` | `model_executor/layers/activation.py` | DeepSeek-V4 Flash、DeepSeek-V4.1 Flash | `custom_ops/activation/` |
| `SiluAndMul` | `model_executor/layers/activation.py` | GLM-5.3、DeepSeek-V4 Flash、DeepSeek-V4.1 Flash、Kimi-K3、Kimi-K3.1、Muse | `custom_ops/activation/` |
| `SituAndMul` | `model_executor/layers/activation.py` | Kimi-K3、Kimi-K3.1 | `custom_ops/activation/` |
| `SparseAttnIndexer` | `model_executor/layers/sparse_attn_indexer.py` | GLM-5.3、DeepSeek-V4 Flash、DeepSeek-V4.1 Flash、Kimi-K3、Kimi-K3.1 | `custom_ops/sparse_attn_indexer/` |
| `SwigluOAIAndMul` | `model_executor/layers/activation.py` |  | `custom_ops/activation/` |
| `SwigluStepAndMul` | `model_executor/layers/activation.py` |  | `custom_ops/activation/` |
| `XIELU` | `model_executor/layers/activation.py` |  | `custom_ops/activation/` |
| `YaRNScalingRotaryEmbedding` | `model_executor/layers/rotary_embedding/yarn_scaling_rope.py` |  | `custom_ops/rotary_embedding/` |
| `_DecodeConcatQuantFP8` | `model_executor/layers/attention/mla_attention.py` | GLM-5.3 | `custom_ops/mla_attention/` |

### 1.2 `pluggable_layers/`

| vLLM 的层类 | 所在文件 | 重点模型 | 算子目录 |
|---|---|---|---|
| `AiterSharedRoutedFusedMoERouter` | `model_executor/layers/fused_moe/router/aiter_shared_routed_fused_moe_router.py` |  | `pluggable_layers/aiter_shared_routed_fused_moe_router/` |
| `BailingMoELinearAttention` | `model_executor/layers/mamba/linear/bailing_linear_attn.py` |  | `pluggable_layers/bailing_linear_attn/` |
| `ColumnParallelLinear` | `model_executor/layers/linear.py` | GLM-5.3、DeepSeek-V4 Flash、DeepSeek-V4.1 Flash、Kimi-K3、Kimi-K3.1、Muse | `pluggable_layers/linear/` |
| `DCPGroupColumnParallelLinear` | `model_executor/layers/linear.py` |  | `pluggable_layers/linear/` |
| `FusedTopKBiasRouter` | `model_executor/layers/fused_moe/router/fused_topk_bias_router.py` |  | `pluggable_layers/fused_topk_bias_router/` |
| `FusedTopKRouter` | `model_executor/layers/fused_moe/router/fused_topk_router.py` |  | `pluggable_layers/fused_topk_router/` |
| `GateLinear` | `model_executor/layers/fused_moe/router/gate_linear.py` | GLM-5.3、DeepSeek-V4 Flash、DeepSeek-V4.1 Flash、Kimi-K3、Kimi-K3.1、Muse、MiniMax-M3 | `pluggable_layers/gate_linear/` |
| `GroupedTopKRouter` | `model_executor/layers/fused_moe/router/grouped_topk_router.py` | GLM-5.3 | `pluggable_layers/grouped_topk_router/` |
| `KimiGatedDeltaNetAttention` | `model_executor/layers/mamba/gdn/kimi_gdn_linear_attn.py` | Kimi-Linear（低秩门控） | `pluggable_layers/kimi_gdn_linear_attn/` |
| `KimiK3MergedQKVGateLinear` | `model_executor/layers/linear.py` | Kimi-K3、Kimi-K3.1 | `pluggable_layers/linear/` |
| `LogitsProcessor` | `model_executor/layers/logits_processor.py` | GLM-5.3、DeepSeek-V4 Flash、DeepSeek-V4.1 Flash、Kimi-K3、Kimi-K3.1、Muse、MiniMax-M3 | `pluggable_layers/linear/` |
| `MambaMixer2` | `model_executor/layers/mamba/mamba_mixer2.py` |  | `pluggable_layers/mamba_mixer2/` |
| `MergedColumnParallelLinear` | `model_executor/layers/linear.py` | GLM-5.3、DeepSeek-V4 Flash、DeepSeek-V4.1 Flash、Kimi-K3、Kimi-K3.1、Muse、MiniMax-M3 | `pluggable_layers/linear/` |
| `MinimaxM3QKVParallelLinearWithIndexer` | `model_executor/layers/linear.py` | MiniMax-M3 | `pluggable_layers/linear/` |
| `MoERunner` | `model_executor/layers/fused_moe/runner/moe_runner.py` | GLM-5.3、Kimi-K3、Kimi-K3.1、Muse | `pluggable_layers/moe_runner/` |
| `MultiHeadLatentAttentionWrapper` | `model_executor/layers/mla.py` | Kimi-K3、Kimi-K3.1 | `pluggable_layers/mla/` |
| `OlmoHybridGatedDeltaNetAttention` | `model_executor/layers/mamba/gdn/olmo_gdn_linear_attn.py` |  | `pluggable_layers/qwen_gdn_linear_attn/` |
| `QKVParallelLinear` | `model_executor/layers/linear.py` | DeepSeek-V4.1 Flash、Kimi-K3、Kimi-K3.1、Muse、MiniMax-M3 | `pluggable_layers/linear/` |
| `QwenGatedDeltaNetAttention` | `model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py` |  | `pluggable_layers/qwen_gdn_linear_attn/` |
| `ReplicatedLinear` | `model_executor/layers/linear.py` | GLM-5.3、DeepSeek-V4 Flash、DeepSeek-V4.1 Flash、Kimi-K3、Kimi-K3.1、Muse、MiniMax-M3 | `pluggable_layers/linear/` |
| `RowParallelLinear` | `model_executor/layers/linear.py` | GLM-5.3、DeepSeek-V4 Flash、DeepSeek-V4.1 Flash、Kimi-K3、Kimi-K3.1、Muse、MiniMax-M3 | `pluggable_layers/linear/` |
| `ShortConv` | `model_executor/layers/mamba/short_conv.py` |  | `pluggable_layers/short_conv/` |
| `SubstitutedRoutedExperts` | `model_executor/layers/fused_moe/expert_substitution.py` |  | `pluggable_layers/expert_substitution/` |
| `VitMropeSetup` | `model_executor/layers/rotary_embedding/mrope_vit_setup.py` |  | `pluggable_layers/mrope_vit_setup/` |
| `VocabParallelEmbedding` | `model_executor/layers/vocab_parallel_embedding.py` | GLM-5.3、DeepSeek-V4 Flash、DeepSeek-V4.1 Flash、Kimi-K3、Kimi-K3.1、Muse、MiniMax-M3 | `pluggable_layers/vocab_parallel_embedding/` |
| `ZeroExpertRouter` | `model_executor/layers/fused_moe/router/zero_expert_router.py` | Kimi-K3、Kimi-K3.1、Muse | `pluggable_layers/zero_expert_router/` |
| `_KimiGDNMergedColumnParallelLinear` | `model_executor/layers/mamba/gdn/kimi_gdn_linear_attn.py` | Kimi-Linear（低秩门控） | `pluggable_layers/linear/` |

### 1.3 `models/`

| 架构名 | 模型 | vLLM 的模型类 | 模型目录 |
|---|---|---|---|
| `GlmMoeDsaForCausalLM` | GLM-5.2、GLM-5.3 | `DeepseekV32ForCausalLM`，`deepseek_v32/amd/model.py` | `models/glm53/` |
| `DeepseekV32MTPModel` | GLM-5.2、GLM-5.3 的 MTP | `DeepseekV32MTP`，`deepseek_v32/amd/mtp.py` | `models/glm53/` |
| `DeepseekV4ForCausalLM` | DeepSeek-V4 Flash | `DeepseekV4ForCausalLM`，`deepseek_v4/amd/model.py` | `models/deepseek_v4/` |
| `DeepSeekV4MTPModel` | DeepSeek-V4 的 MTP | `DeepSeekV4MTP`，`deepseek_v4/amd/mtp.py` | `models/deepseek_v4/` |
| `DSparkDraftModel` | DeepSeek-V4 的 DSpark | `DSparkDeepseekV4ForCausalLM`，`deepseek_v4/amd/dspark.py` | `models/deepseek_v4/` |
| `DeepseekV4ForConditionalGeneration` | DeepSeek-V4 多模态 | `DeepseekV4ForConditionalGeneration`，`deepseek_v4/common/vl_model.py` | `models/deepseek_v4/` |
| `DeepseekV41ForCausalLM` | DeepSeek-V4.1 Flash | `DeepseekV41ForCausalLM`，`deepseek_v41/amd/vl_model.py` | `models/deepseek_v41/` |
| `DSparkV41DraftModel` | DeepSeek-V4.1 的 DSpark | `DSparkDeepseekV4ForCausalLM`，`deepseek_v41/amd/dspark.py` | `models/deepseek_v41/` |
| `MiniMaxM3SparseForConditionalGeneration` | MiniMax-M3 多模态 | `MiniMaxM3SparseForConditionalGeneration`，`minimax_m3/amd/model.py` | `models/minimax_m3/` |
| `MiniMaxM3SparseForCausalLM` | MiniMax-M3 文本模型 | `MiniMaxM3SparseForCausalLM`，`minimax_m3/amd/model.py` | `models/minimax_m3/` |
| `MiniMaxM3MTP` | MiniMax-M3 的 MTP | `MiniMaxM3MTP`，`minimax_m3/amd/mtp.py` | `models/minimax_m3/` |
| `DSparkMiniMaxDraftModel` | MiniMax-M3 的 DSpark | `MiniMaxM3DSparkForCausalLM`，`minimax_m3/common/dspark.py` | `models/minimax_m3/` |
| `KimiLinearForCausalLM` | Kimi-K3、Kimi-K3.1 的文本模型 | `KimiLinearForCausalLM`，`kimi_k3/amd/linear.py` | `models/kimi_k3/` |
| `KimiK3MTPModel` | Kimi-K3、Kimi-K3.1 的 MTP | `KimiK3MTP`，`kimi_k3/amd/mtp.py` | `models/kimi_k3/` |
| `MuseSparkForConditionalGeneration` | Muse | `MuseSparkForConditionalGeneration`，`muse_spark/amd/multimodal.py` | `models/muse_spark/` |
| `MuseSparkDSparkModel` | Muse 的 DSpark | `MuseSparkDSparkForCausalLM`，`muse_spark/amd/dspark.py` | `models/muse_spark/` |

MTP 和 DSpark 是草稿模型，架构名和主模型不同，所以单独登记。其中 `MuseSparkDSparkModel` 和 `DSparkMiniMaxDraftModel` 会被 torch.compile 编译，其他的草稿模型不会。

`models/glm53/` 里已有的块：

| 块 | 算子 | 算子目录 |
|---|---|---|
| 稠密 MLP，权重是 FP8 | `vllm.glm53_mlp_fp8@1` | `models/glm53/layers/mlp/` |
| MoE，权重是 FP8 | `vllm.glm53_moe_fp8@1` | `models/glm53/layers/moe/` |
| MoE，权重是 MXFP4 | `vllm.glm53_moe_mxfp4@1` | `models/glm53/layers/moe/` |
| 整步（mono）：token embedding | `vllm.glm53_embed@1` | `models/glm53/mono/embed/` |
| 整步（mono）：层，三种 | `vllm.glm53_dense_index_layer@1`、`vllm.glm53_moe_index_layer@1`、`vllm.glm53_moe_layer@1` | `models/glm53/mono/layers/` |

`models/deepseek_v4/` 里已有的块：

| 块 | 算子 | 算子目录 |
|---|---|---|
| MoE 的 shared expert，权重是 FP8，两种 gate-up 权重布局：逐行、preshuffle | `vllm.deepseek_v4_shared_expert_fp8@1`、`vllm.deepseek_v4_shared_expert_fp8_preshuffled@1` | `models/deepseek_v4/layers/shared_expert/` |
| 视觉塔的 patch embedding，连同输入归一化 | `vllm.deepseek_v4_vision_patch_embed@1` | `models/deepseek_v4/vision/patch_embed/` |
| 视觉塔的 RMSNorm | `vllm.deepseek_v4_vision_rms_norm@1` | `models/deepseek_v4/vision/rms_norm/` |
| 视觉塔的 MLP | `vllm.deepseek_v4_vision_mlp@1` | `models/deepseek_v4/vision/mlp/` |
| 视觉塔到语言模型的 aligner | `vllm.deepseek_v4_aligner@1` | `models/deepseek_v4/vision/aligner/` |

`models/deepseek_v41/` 里已有的块：

| 块 | 算子 | 算子目录 |
|---|---|---|
| MoE 的 shared expert，权重是 MXFP8 | `vllm.deepseek_v41_shared_expert_mxfp8@1` | `models/deepseek_v41/layers/shared_expert/` |
| 视觉塔的 patch embedding，连同输入归一化 | `vllm.deepseek_v41_vision_patch_embed@1` | `models/deepseek_v41/vision/patch_embed/` |
| 视觉塔的 RMSNorm | `vllm.deepseek_v41_vision_rms_norm@1` | `models/deepseek_v41/vision/rms_norm/` |
| 视觉塔的 MLP | `vllm.deepseek_v41_vision_mlp@1` | `models/deepseek_v41/vision/mlp/` |
| 视觉塔到语言模型的 aligner | `vllm.deepseek_v41_aligner@1` | `models/deepseek_v41/vision/aligner/` |

`models/kimi_k3/` 里已有的块：

| 块 | 算子 | 算子目录 |
|---|---|---|
| latent MoE 的 shared experts | `vllm.kimi_k3_shared_experts@1` | `models/kimi_k3/layers/shared_experts/` |
| latent MoE 的 routed experts 输出变换 | `vllm.kimi_k3_routed_output_transform@1` | `models/kimi_k3/layers/routed_output_transform/` |
| attention residual，两种：输出 bf16、输出 FP8 | `vllm.kimi_k3_attn_res@1`、`vllm.kimi_k3_attn_res_fp8@1` | `models/kimi_k3/layers/attn_res/` |
| KDA attention 的草稿验证步，投影之后到 o_proj 之前，AITER 的融合 kernel 可用时 | `vllm.kimi_k3_kda_core@1` | `models/kimi_k3/layers/kda/` |
| 同上，从 f_b_proj 之后开始，AITER 的融合 kernel 不支持状态池的间距时 | `vllm.kimi_k3_kda_verify@1` | `models/kimi_k3/layers/kda/` |
| KDA 层从 attention residual 到 o_proj 之前，草稿验证步：输入投影是 bf16、是 FP8 | `vllm.kimi_k3_kda_pre@1`、`vllm.kimi_k3_kda_pre_fp8@1` | `models/kimi_k3/layers/kda/` |
| KDA attention，带 prefill 的步里草稿窗口的递推，在卷积之后 | `vllm.kimi_k3_kda_windows@1` | `models/kimi_k3/layers/kda/` |
| KDA attention，带 prefill 的步里 prompt 的递推，可以在中途存 checkpoint，在卷积之后 | `vllm.kimi_k3_kda_prefill@1` | `models/kimi_k3/layers/kda/` |
| DSA indexer 的两个投影：key 和各个 head 的权重 | `vllm.kimi_k3_dsa_indexer_kv@1` | `models/kimi_k3/layers/dsa_indexer_kv/` |
| DSA 含 prefill 的步，各卡候选 token 的合并，多卡 | `vllm.kimi_k3_dsa_topk_merge@1` | `models/kimi_k3/layers/dsa_topk_merge/` |
| 同上，候选收集完之后的选取，单卡 | `vllm.kimi_k3_dsa_topk_select@1` | `models/kimi_k3/layers/dsa_topk_merge/` |
| DSA 纯 decode 的步，从各卡的分数选出本卡要读的 KV 行 | `vllm.kimi_k3_dsa_dcp_select@1` | `models/kimi_k3/layers/dsa_dcp_select/` |
| DSA 含 prefill 的步的 sparse attention，读本卡的那部分 KV | `vllm.kimi_k3_dsa_sparse_mla@1` | `models/kimi_k3/layers/dsa_sparse_mla/` |
| DSA 的 sparse MLA 连同多卡合并和投影，prefill 的行分给各卡算，多卡 | `vllm.kimi_k3_dsa_token_shard@1` | `models/kimi_k3/layers/dsa_sparse_mla/` |
| MLA 层 attention 之前的部分：attention residual、投影、norm 和各卡的 query，KV 分在各卡时，多卡 | `vllm.kimi_k3_mla_front@1` | `models/kimi_k3/layers/mla_front/` |
| 同上，用于 DSA 层，另外输出 indexer 的输入，多卡 | `vllm.kimi_k3_dsa_front@1` | `models/kimi_k3/layers/mla_front/` |
| MLA 层和 DSA 层的 attention，KV 分在各卡时的合并，多卡 | `vllm.kimi_k3_dcp_combine@1` | `models/kimi_k3/layers/dcp_combine/` |
| 同上，连同前面的 value 投影和后面的输出 gate，只用于 DSA 层，多卡 | `vllm.kimi_k3_dcp_combine_gate@1` | `models/kimi_k3/layers/dcp_combine/` |
| latent MoE 的前段：router、选专家、routed experts 的降维投影 | `vllm.kimi_k3_latent_moe_front@1` | `models/kimi_k3/layers/latent_moe_front/` |
| latent MoE 的后段：两次多卡求和、norm、升维投影，多卡 | `vllm.kimi_k3_latent_moe_tail@1` | `models/kimi_k3/layers/latent_moe_tail/` |
| latent MoE 的后段：两次多卡求和之间的 norm 和升维投影，单卡 | `vllm.kimi_k3_latent_up_proj@1` | `models/kimi_k3/layers/latent_moe_tail/` |
| latent MoE 的后段里，长 prefill 步的多卡求和，多卡 | `vllm.kimi_k3_all_reduce@1` | `models/kimi_k3/layers/all_reduce/` |
| 带 latent MoE 的层从 o_proj 到结尾：投影、attention residual 和整个 MoE，routed experts 是 MXFP4，多卡 | `vllm.kimi_k3_layer_post@1` | `models/kimi_k3/layers/layer_post/` |

`models/minimax_m3/` 里已有的块：

| 块 | 算子 | 算子目录 |
|---|---|---|
| Gemma RMSNorm，可以连同前面的残差相加 | `vllm.minimax_m3_gemma_rms_norm@1` | `models/minimax_m3/layers/gemma_rms_norm/` |
| 视觉塔的 GELU MLP | `vllm.minimax_m3_vl_gelu_mlp@1` | `models/minimax_m3/layers/vision_mlp/` |
| MoE 前段：多卡求和、残差相加、norm、router、选专家和排序，多卡 | `vllm.minimax_m3_moe_front@1` | `models/minimax_m3/layers/moe_front/` |
| decode 的 routed experts 和 shared expert | `vllm.minimax_m3_moe_half@1` | `models/minimax_m3/layers/moe_half/` |
| MoE 后段：多卡求和、残差相加、下一层的输入 norm，多卡 | `vllm.minimax_m3_moe_tail@1` | `models/minimax_m3/layers/moe_tail/` |
| attention 之后的多卡求和、残差相加和 norm，多卡 | `vllm.minimax_m3_attention_norm@1` | `models/minimax_m3/layers/attention_norm/` |
| shared expert 融合进 routed experts 的 MoE，权重是 MXFP4 | `vllm.minimax_m3_fused_moe@1` | `models/minimax_m3/layers/fused_moe/` |
| decode 的稀疏 attention：索引打分、选块、attention | `vllm.minimax_m3_sparse_decode@1` | `models/minimax_m3/layers/sparse_attention/` |
| NVFP4 缓存的稀疏 attention：索引打分和选块，两种：单卡、多卡分着算 | `vllm.minimax_m3_nvfp4_index_topk@1`、`vllm.minimax_m3_nvfp4_index_topk_cp@1` | `models/minimax_m3/layers/nvfp4_attention/` |
| NVFP4 缓存的稀疏 attention：attention 的前段 | `vllm.minimax_m3_nvfp4_attention_front@1` | `models/minimax_m3/layers/nvfp4_attention/` |
| NVFP4 缓存的稀疏 attention：整个 decode | `vllm.minimax_m3_nvfp4_sparse_decode@1` | `models/minimax_m3/layers/nvfp4_attention/` |
| DSpark 草稿模型：MLP 的激活和 MXFP8 量化 | `vllm.minimax_m3_dspark_swiglu_mxfp8@1` | `models/minimax_m3/layers/dspark_swiglu_mxfp8/` |

`models/muse_spark/` 里已有的块：

| 块 | 算子 | 算子目录 |
|---|---|---|
| attention 之后的边界：post-norm、残差相加、FFN 的输入 norm | `vllm.muse_spark_attention_boundary@1` | `models/muse_spark/layers/attention_boundary/` |
| attention 的输出投影，连同后面的边界，多卡 | `vllm.muse_spark_attention_tail@1` | `models/muse_spark/layers/attention_tail/` |
| 整个 MoE，权重是 MXFP4，多卡 | `vllm.muse_spark_moe@1` | `models/muse_spark/layers/moe/` |
| MoE 的 routed experts，权重是 MXFP4，两种：输出全部路由、只输出本卡的路由 | `vllm.muse_spark_experts@1`、`vllm.muse_spark_owned_experts@1` | `models/muse_spark/layers/moe_experts/` |
| MoE 的 routed experts，输入已经量化成 MXFP4，只输出本卡的路由 | `vllm.muse_spark_owned_experts_mxfp4@1` | `models/muse_spark/layers/moe_experts/` |
| MoE 的 finalize，单卡部分 | `vllm.muse_spark_moe_finalize@1` | `models/muse_spark/layers/moe_finalize/` |
| MoE 专家输入的 norm 和 MXFP4 量化 | `vllm.muse_spark_row_quant@1` | `models/muse_spark/layers/row_quant/` |
| DSpark 草稿模型：子层之间的边界 | `vllm.muse_spark_dspark_boundary@1` | `models/muse_spark/layers/dspark_boundary/` |
| DSpark 草稿模型：逐轮采样，多卡 | `vllm.muse_spark_dspark_markov_sampling@1` | `models/muse_spark/layers/dspark_markov_sampling/` |

## 2 可以接管，还没有接管的

### 2.1 `custom_ops/`

vLLM 里各个模型通用的算子类。

| vLLM 的算子类 | 所在文件 | `forward` 的参数 | 重点模型 |
|---|---|---|---|
| `StaticSinkAttention` | `model_executor/layers/attention/static_sink_attention.py` | `query`、`key`、`value`、`output_shape` |  |
| `ConvLayerBase` | `model_executor/layers/conv.py` | 任意 |  |
| `FusedMoEModularMethod` | `model_executor/layers/fused_moe/fused_moe_modular_method.py` | 任意 |  |
| `UnquantizedFusedMoEMethod` | `model_executor/layers/fused_moe/unquantized_fused_moe_method.py` | `layer`、`x`、`topk_weights`、`topk_ids`、`shared_experts`、`shared_experts_input` | DeepSeek-V4 Flash、DeepSeek-V4.1 Flash、Muse |
| `HpcRopeNorm` | `model_executor/layers/hpc/rope_norm.py` | `qkv`、`layer_name` |  |
| `RotaryEmbeddingBase` | `model_executor/layers/rotary_embedding/base.py` | 任意 |  |

### 2.2 `pluggable_layers/`

vLLM 里各个模型通用的层类。

| vLLM 的层类 | 所在文件 | `forward` 的参数 | 重点模型 |
|---|---|---|---|
| `RoutedExperts` | `model_executor/layers/fused_moe/routed_experts.py` | 任意 | GLM-5.3、DeepSeek-V4 Flash、DeepSeek-V4.1 Flash、Kimi-K3、Kimi-K3.1、Muse、MiniMax-M3 |
| `BaseRouter` | `model_executor/layers/fused_moe/router/base_router.py` | 没有自己的 `forward` | Muse |
| `CPURouter` | `model_executor/layers/fused_moe/router/cpu_router.py` | 没有自己的 `forward` |  |
| `CustomRoutingRouter` | `model_executor/layers/fused_moe/router/custom_routing_router.py` | 没有自己的 `forward` |  |
| `FusedMoERouter` | `model_executor/layers/fused_moe/router/fused_moe_router.py` | 没有自己的 `forward` | Kimi-K3、Kimi-K3.1、Muse |
| `RoutingSimulatorRouter` | `model_executor/layers/fused_moe/router/routing_simulator_router.py` | 没有自己的 `forward` | Kimi-K3、Kimi-K3.1、Muse |
| `MoERunnerInterface` | `model_executor/layers/fused_moe/runner/moe_runner_interface.py` | `hidden_states`、`router_logits`、`input_ids`、`shared_experts_input` | Kimi-K3、Kimi-K3.1、Muse |
| `LinearBase` | `model_executor/layers/linear.py` | 没有自己的 `forward` | DeepSeek-V4 Flash、DeepSeek-V4.1 Flash、Kimi-K3、Kimi-K3.1、Muse |
| `StackedColumnParallelLinear` | `model_executor/layers/linear.py` | `input_` | DeepSeek-V4 Flash、DeepSeek-V4.1 Flash |
| `GatedDeltaNetAttention` | `model_executor/layers/mamba/gdn/base.py` | 没有自己的 `forward` | Kimi-K3、Kimi-K3.1 |
| `LinearAttention` | `model_executor/layers/mamba/linear/base.py` | 没有自己的 `forward` |  |
| `ParallelLMHead` | `model_executor/layers/vocab_parallel_embedding.py` | `input_` | GLM-5.3、DeepSeek-V4 Flash、DeepSeek-V4.1 Flash、Kimi-K3、Kimi-K3.1、Muse、MiniMax-M3 |

### 2.3 `models/`

还没有接管的重点模型：

| 模型 | 架构名 | ROCm 上的模型类 | vLLM 自带的 AMD mono |
|---|---|---|---|
| Kimi-K3 | `KimiK3ForConditionalGeneration`，文本模型 `KimiLinearForCausalLM` 已接管（见第 1.3 节） | `KimiK3ForConditionalGeneration`，`kimi_k3/amd/model.py`；`KimiLinearForCausalLM`，`kimi_k3/amd/linear.py` | 有 |
| Kimi-K3.1 | `KimiK31ForConditionalGeneration`，文本模型同上 | 和 Kimi-K3 是同一个类 | 有 |

各个重点模型的草稿模型都已经接管，见第 1.3 节。

vLLM 放在各个模型目录里的类。最后一列只列出了 GLM-5.2、GLM-5.3 的：

| 模型 | 算子类 | 层类 | 其他的类，只能在 `models/` 里替换 |
|---|---|---|---|
| GLM-5.2、GLM-5.3 |  | `DeepSeekV2FusedQkvAProjLinear`，在旧的 `model_executor/models/deepseek_v2.py` 里 | `DeepseekV32DecoderLayer`、`DeepseekV32MLAAttention`、`DeepseekV32ROCmIndexer`、`DeepseekV32ROCmIndexerCache`，在 `deepseek_v32/amd/` 里；`DeepseekV2MoE`、`DeepseekV2MLP`，在旧的 `model_executor/models/deepseek_v2.py` 里 |
| DeepSeek-V4 Flash |  | `DeepseekV4HeterogeneousSharedRoutedExperts`、`DeepseekV4GroupedWoA`、`DeepseekV4CompressorKVScoreLinear` |  |
| DeepSeek-V4.1 Flash | `Gfx942SparseAttnIndexer` | 用 DeepSeek-V4 Flash 的那三个 |  |
| Kimi-K3、Kimi-K3.1 |  | `KimiK3DeltaAttention`、`ROCmLatentMoERunner`、`KimiRoutedInputLinear`、`KimiK3MultiHeadLatentAttentionWrapper` |  |
| Muse | `MuseSparkUnquantizedFusedMoE` | `MuseMoERunner`、`MuseSparkRoutedExperts`、`MuseSparkQKVOGateParallelLinear`、`MuseSparkConsolidatedRoutedExperts`、`MuseSparkRouter`（没有自己的 `forward`） |  |
| MiniMax-M3 |  |  |  |
