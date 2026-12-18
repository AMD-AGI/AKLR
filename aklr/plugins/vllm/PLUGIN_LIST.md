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
| `SiluAndMul` | `model_executor/layers/activation.py` | GLM-5.3、DeepSeek-V4 Flash、DeepSeek-V4.1 Flash、Kimi-K3、Kimi-K3.1、Muse | `custom_ops/activation/` |

### 1.2 `pluggable_layers/`

| vLLM 的层类 | 所在文件 | 重点模型 | 算子目录 |
|---|---|---|---|
| `GateLinear` | `model_executor/layers/fused_moe/router/gate_linear.py` | GLM-5.3、DeepSeek-V4 Flash、DeepSeek-V4.1 Flash、Kimi-K3、Kimi-K3.1、Muse、MiniMax-M3 | `pluggable_layers/gate_linear/` |

### 1.3 `models/`

| 架构名 | 模型 | vLLM 的模型类 | 模型目录 |
|---|---|---|---|
| `GlmMoeDsaForCausalLM` | GLM-5.2、GLM-5.3 | `DeepseekV32ForCausalLM`，`deepseek_v32/amd/model.py` | `models/glm53/` |

`models/glm53/` 里已有的块：

| 块 | 算子 | 算子目录 |
|---|---|---|
| MoE，权重是 FP8 | `vllm.glm53_moe_fp8@1` | `models/glm53/layers/moe/` |
| MoE，权重是 MXFP4 | `vllm.glm53_moe_mxfp4@1` | `models/glm53/layers/moe/` |
| 整步（mono）：token embedding | `vllm.glm53_embed@1` | `models/glm53/mono/embed/` |
| 整步（mono）：层，三种 | `vllm.glm53_dense_index_layer@1`、`vllm.glm53_moe_index_layer@1`、`vllm.glm53_moe_layer@1` | `models/glm53/mono/layers/` |

## 2 可以接管，还没有接管的

### 2.1 `custom_ops/`

vLLM 里各个模型通用的算子类。

| vLLM 的算子类 | 所在文件 | `forward` 的参数 | 重点模型 |
|---|---|---|---|
| `FastGELU` | `model_executor/layers/activation.py` | `x` |  |
| `FatreluAndMul` | `model_executor/layers/activation.py` | `x` |  |
| `GELU` | `model_executor/layers/activation.py` | `x` |  |
| `GELUTanh` | `model_executor/layers/activation.py` | `x` |  |
| `GeluAndMul` | `model_executor/layers/activation.py` | `x` |  |
| `GeluAndMulSparse` | `model_executor/layers/activation.py` | `x` |  |
| `MulAndSilu` | `model_executor/layers/activation.py` | `x` |  |
| `NewGELU` | `model_executor/layers/activation.py` | `x` |  |
| `QuickGELU` | `model_executor/layers/activation.py` | `x` |  |
| `ReLUSquaredActivation` | `model_executor/layers/activation.py` | `x` |  |
| `SiluAndMulWithClamp` | `model_executor/layers/activation.py` | `x` | DeepSeek-V4 Flash、DeepSeek-V4.1 Flash |
| `SituAndMul` | `model_executor/layers/activation.py` | `x` | Kimi-K3、Kimi-K3.1 |
| `SwigluOAIAndMul` | `model_executor/layers/activation.py` | `x` |  |
| `SwigluStepAndMul` | `model_executor/layers/activation.py` | `x` |  |
| `XIELU` | `model_executor/layers/activation.py` | `input` |  |
| `_DecodeConcatQuantFP8` | `model_executor/layers/attention/mla_attention.py` | `decode_ql_nope`、`decode_q_pe`、`scale`、`scale_ub` | GLM-5.3 |
| `MMEncoderAttention` | `model_executor/layers/attention/mm_encoder_attention.py` | `query`、`key`、`value`、`cu_seqlens`、`max_seqlen`、`sequence_lengths` | DeepSeek-V4.1 Flash、Kimi-K3、Kimi-K3.1、Muse |
| `StaticSinkAttention` | `model_executor/layers/attention/static_sink_attention.py` | `query`、`key`、`value`、`output_shape` |  |
| `Conv2dLayer` | `model_executor/layers/conv.py` | `x` | Kimi-K3、Kimi-K3.1 |
| `Conv3dLayer` | `model_executor/layers/conv.py` | `x` |  |
| `ConvLayerBase` | `model_executor/layers/conv.py` | 任意 |  |
| `FusedMoEModularMethod` | `model_executor/layers/fused_moe/fused_moe_modular_method.py` | 任意 |  |
| `GroupedTopk` | `model_executor/layers/fused_moe/router/grouped_topk_router.py` | `hidden_states`、`gating_output`、`e_score_correction_bias` |  |
| `UnquantizedFusedMoEMethod` | `model_executor/layers/fused_moe/unquantized_fused_moe_method.py` | `layer`、`x`、`topk_weights`、`topk_ids`、`shared_experts`、`shared_experts_input` | DeepSeek-V4 Flash、DeepSeek-V4.1 Flash、Muse |
| `FusedMMInputNorm` | `model_executor/layers/fusion/mm_input_norm.py` | `pixel_values`、`visual_dtype` | DeepSeek-V4.1 Flash |
| `HpcRopeNorm` | `model_executor/layers/hpc/rope_norm.py` | `qkv`、`layer_name` |  |
| `GemmaRMSNorm` | `model_executor/layers/layernorm.py` | `x`、`residual` |  |
| `LayerNorm` | `model_executor/layers/layernorm.py` | `x` | GLM-5.3 |
| `RMSNorm` | `model_executor/layers/layernorm.py` | `x`、`residual` | GLM-5.3、DeepSeek-V4 Flash、DeepSeek-V4.1 Flash、Kimi-K3、Kimi-K3.1、Muse |
| `RMSNormGated` | `model_executor/layers/layernorm.py` | `x`、`z` |  |
| `ChunkGatedDeltaRule` | `model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py` | `q`、`k`、`v`、`g` 等 13 个 |  |
| `Mixer2RMSNormGated` | `model_executor/layers/mamba/mamba_mixer2.py` | `x`、`gate` |  |
| `HCHeadOp` | `model_executor/layers/mhc.py` | 任意 | DeepSeek-V4 Flash |
| `MHCFusedPostPreOp` | `model_executor/layers/mhc.py` | `x`、`residual`、`post_layer_mix`、`comb_res_mix` 等 16 个 | DeepSeek-V4 Flash |
| `MHCPostOp` | `model_executor/layers/mhc.py` | `x`、`residual`、`post_layer_mix`、`comb_res_mix` | DeepSeek-V4 Flash、DeepSeek-V4.1 Flash |
| `MHCPreDelayedOp` | `model_executor/layers/mhc.py` | `residual`、`fn`、`hc_scale`、`hc_base` 等 17 个 | DeepSeek-V4.1 Flash |
| `MHCPreOp` | `model_executor/layers/mhc.py` | `residual`、`fn`、`hc_scale`、`hc_base` 等 12 个 | DeepSeek-V4 Flash |
| `MiniMaxText01RMSNormTP` | `model_executor/layers/minimax_rms_norm/rms_norm_tp.py` | 任意 |  |
| `QuantFP8` | `model_executor/layers/quantization/input_quant_fp8.py` | `x`、`scale`、`scale_ub`、`use_triton` | GLM-5.3 |
| `RocmSparseAttnIndexer` | `model_executor/layers/rocm_paged_mxfp4_indexer.py` | `hidden_states`、`q_quant`、`k`、`weights` | DeepSeek-V4 Flash、DeepSeek-V4.1 Flash |
| `BailingMRotaryEmbedding` | `model_executor/layers/rotary_embedding/bailing_mrope.py` | `positions`、`query`、`key`、`offsets` |  |
| `RotaryEmbedding` | `model_executor/layers/rotary_embedding/base.py` | `positions`、`query`、`key` | GLM-5.3、DeepSeek-V4 Flash、DeepSeek-V4.1 Flash、Muse |
| `RotaryEmbeddingBase` | `model_executor/layers/rotary_embedding/base.py` | 任意 |  |
| `ApplyRotaryEmb` | `model_executor/layers/rotary_embedding/common.py` | `x`、`cos`、`sin` | GLM-5.3、Kimi-K3、Kimi-K3.1 |
| `DeepseekScalingRotaryEmbedding` | `model_executor/layers/rotary_embedding/deepseek_scaling_rope.py` | `positions`、`query`、`key`、`offsets` |  |
| `DeepseekV4ScalingRotaryEmbedding` | `model_executor/layers/rotary_embedding/deepseek_scaling_rope.py` | `positions`、`query`、`key`、`offsets`、`inverse` |  |
| `DynamicNTKAlphaRotaryEmbedding` | `model_executor/layers/rotary_embedding/dynamic_ntk_alpha_rope.py` | `positions`、`query`、`key` |  |
| `DynamicNTKScalingRotaryEmbedding` | `model_executor/layers/rotary_embedding/dynamic_ntk_scaling_rope.py` | `positions`、`query`、`key` |  |
| `Ernie4_5_VLRotaryEmbedding` | `model_executor/layers/rotary_embedding/ernie45_vl_rope.py` | `positions`、`query`、`key` |  |
| `FourierRotaryEmbedding` | `model_executor/layers/rotary_embedding/fope.py` | `positions`、`query`、`key`、`offsets` |  |
| `Gemma4RotaryEmbedding` | `model_executor/layers/rotary_embedding/gemma4_rope.py` | `positions`、`query`、`key` |  |
| `LinearScalingRotaryEmbedding` | `model_executor/layers/rotary_embedding/linear_scaling_rope.py` | `positions`、`query`、`key` |  |
| `Llama3RotaryEmbedding` | `model_executor/layers/rotary_embedding/llama3_rope.py` | `positions`、`query`、`key` |  |
| `Llama4VisionRotaryEmbedding` | `model_executor/layers/rotary_embedding/llama4_vision_rope.py` | `query`、`key` |  |
| `MRotaryEmbedding` | `model_executor/layers/rotary_embedding/mrope.py` | `positions`、`query`、`key`、`offsets` |  |
| `NTKScalingRotaryEmbedding` | `model_executor/layers/rotary_embedding/ntk_scaling_rope.py` | `positions`、`query`、`key` |  |
| `YaRNScalingRotaryEmbedding` | `model_executor/layers/rotary_embedding/yarn_scaling_rope.py` | `positions`、`query`、`key` |  |
| `SparseAttnIndexer` | `model_executor/layers/sparse_attn_indexer.py` | `hidden_states`、`q_quant`、`k`、`weights` | GLM-5.3、DeepSeek-V4 Flash、DeepSeek-V4.1 Flash、Kimi-K3、Kimi-K3.1 |
| `FusedRMSNormGated` | `third_party/flash_linear_attention/ops/kda.py` | `x`、`g`、`residual`、`prenorm`、`residual_in_fp32` | Kimi-K3、Kimi-K3.1 |

### 2.2 `pluggable_layers/`

vLLM 里各个模型通用的层类。

| vLLM 的层类 | 所在文件 | `forward` 的参数 | 重点模型 |
|---|---|---|---|
| `SubstitutedRoutedExperts` | `model_executor/layers/fused_moe/expert_substitution.py` | 任意 |  |
| `RoutedExperts` | `model_executor/layers/fused_moe/routed_experts.py` | 任意 | GLM-5.3、DeepSeek-V4 Flash、DeepSeek-V4.1 Flash、Kimi-K3、Kimi-K3.1、Muse、MiniMax-M3 |
| `AiterSharedRoutedFusedMoERouter` | `model_executor/layers/fused_moe/router/aiter_shared_routed_fused_moe_router.py` | 没有自己的 `forward` |  |
| `BaseRouter` | `model_executor/layers/fused_moe/router/base_router.py` | 没有自己的 `forward` | Muse |
| `CPURouter` | `model_executor/layers/fused_moe/router/cpu_router.py` | 没有自己的 `forward` |  |
| `CustomRoutingRouter` | `model_executor/layers/fused_moe/router/custom_routing_router.py` | 没有自己的 `forward` |  |
| `FusedMoERouter` | `model_executor/layers/fused_moe/router/fused_moe_router.py` | 没有自己的 `forward` | Kimi-K3、Kimi-K3.1、Muse |
| `FusedTopKBiasRouter` | `model_executor/layers/fused_moe/router/fused_topk_bias_router.py` | 没有自己的 `forward` |  |
| `FusedTopKRouter` | `model_executor/layers/fused_moe/router/fused_topk_router.py` | 没有自己的 `forward` |  |
| `GroupedTopKRouter` | `model_executor/layers/fused_moe/router/grouped_topk_router.py` | 没有自己的 `forward` | GLM-5.3 |
| `RoutingSimulatorRouter` | `model_executor/layers/fused_moe/router/routing_simulator_router.py` | 没有自己的 `forward` | Kimi-K3、Kimi-K3.1、Muse |
| `ZeroExpertRouter` | `model_executor/layers/fused_moe/router/zero_expert_router.py` | 没有自己的 `forward` | Kimi-K3、Kimi-K3.1、Muse |
| `MoERunner` | `model_executor/layers/fused_moe/runner/moe_runner.py` | `hidden_states`、`router_logits`、`input_ids`、`shared_experts_input` | GLM-5.3、Kimi-K3、Kimi-K3.1、Muse |
| `MoERunnerInterface` | `model_executor/layers/fused_moe/runner/moe_runner_interface.py` | `hidden_states`、`router_logits`、`input_ids`、`shared_experts_input` | Kimi-K3、Kimi-K3.1、Muse |
| `ColumnParallelLinear` | `model_executor/layers/linear.py` | `input_` | GLM-5.3、DeepSeek-V4 Flash、DeepSeek-V4.1 Flash、Kimi-K3、Kimi-K3.1、Muse |
| `DCPGroupColumnParallelLinear` | `model_executor/layers/linear.py` | `input_` |  |
| `KimiK3MergedQKVGateLinear` | `model_executor/layers/linear.py` | `input_` | Kimi-K3、Kimi-K3.1 |
| `LinearBase` | `model_executor/layers/linear.py` | 没有自己的 `forward` | DeepSeek-V4 Flash、DeepSeek-V4.1 Flash、Kimi-K3、Kimi-K3.1、Muse |
| `MergedColumnParallelLinear` | `model_executor/layers/linear.py` | `input_` | GLM-5.3、DeepSeek-V4 Flash、DeepSeek-V4.1 Flash、Kimi-K3、Kimi-K3.1、Muse、MiniMax-M3 |
| `MinimaxM3QKVParallelLinearWithIndexer` | `model_executor/layers/linear.py` | `input_` | MiniMax-M3 |
| `QKVParallelLinear` | `model_executor/layers/linear.py` | `input_` | DeepSeek-V4.1 Flash、Kimi-K3、Kimi-K3.1、Muse、MiniMax-M3 |
| `ReplicatedLinear` | `model_executor/layers/linear.py` | `x` | GLM-5.3、DeepSeek-V4 Flash、DeepSeek-V4.1 Flash、Kimi-K3、Kimi-K3.1、Muse、MiniMax-M3 |
| `RowParallelLinear` | `model_executor/layers/linear.py` | `input_` | GLM-5.3、DeepSeek-V4 Flash、DeepSeek-V4.1 Flash、Kimi-K3、Kimi-K3.1、Muse、MiniMax-M3 |
| `StackedColumnParallelLinear` | `model_executor/layers/linear.py` | `input_` | DeepSeek-V4 Flash、DeepSeek-V4.1 Flash |
| `LogitsProcessor` | `model_executor/layers/logits_processor.py` | `lm_head`、`hidden_states`、`embedding_bias`、`skip_gather` | GLM-5.3、DeepSeek-V4 Flash、DeepSeek-V4.1 Flash、Kimi-K3、Kimi-K3.1、Muse、MiniMax-M3 |
| `GatedDeltaNetAttention` | `model_executor/layers/mamba/gdn/base.py` | 没有自己的 `forward` | Kimi-K3、Kimi-K3.1 |
| `KimiGatedDeltaNetAttention` | `model_executor/layers/mamba/gdn/kimi_gdn_linear_attn.py` | `hidden_states`、`positions` | Kimi-K3、Kimi-K3.1 |
| `_KimiGDNMergedColumnParallelLinear` | `model_executor/layers/mamba/gdn/kimi_gdn_linear_attn.py` | `input_` | Kimi-K3、Kimi-K3.1 |
| `OlmoHybridGatedDeltaNetAttention` | `model_executor/layers/mamba/gdn/olmo_gdn_linear_attn.py` | `hidden_states` |  |
| `QwenGatedDeltaNetAttention` | `model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py` | `hidden_states` |  |
| `BailingMoELinearAttention` | `model_executor/layers/mamba/linear/bailing_linear_attn.py` | `hidden_states`、`output`、`positions` |  |
| `LinearAttention` | `model_executor/layers/mamba/linear/base.py` | 没有自己的 `forward` |  |
| `MambaMixer2` | `model_executor/layers/mamba/mamba_mixer2.py` | `hidden_states`、`mup_vector` |  |
| `ShortConv` | `model_executor/layers/mamba/short_conv.py` | `hidden_states`、`output` |  |
| `MultiHeadLatentAttentionWrapper` | `model_executor/layers/mla.py` | `positions`、`hidden_states`、`llama_4_scaling`、`skip_o_proj` | Kimi-K3、Kimi-K3.1 |
| `VitMropeSetup` | `model_executor/layers/rotary_embedding/mrope_vit_setup.py` | `inv_freq_t`、`inv_freq_h`、`inv_freq_w`、`grid_thw`、`spatial_merge_size` |  |
| `ParallelLMHead` | `model_executor/layers/vocab_parallel_embedding.py` | `input_` | GLM-5.3、DeepSeek-V4 Flash、DeepSeek-V4.1 Flash、Kimi-K3、Kimi-K3.1、Muse、MiniMax-M3 |
| `VocabParallelEmbedding` | `model_executor/layers/vocab_parallel_embedding.py` | `input_` | GLM-5.3、DeepSeek-V4 Flash、DeepSeek-V4.1 Flash、Kimi-K3、Kimi-K3.1、Muse、MiniMax-M3 |

### 2.3 `models/`

还没有接管的重点模型：

| 模型 | 架构名 | ROCm 上的模型类 | vLLM 自带的 AMD mono |
|---|---|---|---|
| DeepSeek-V4 Flash | `DeepseekV4ForCausalLM` | `DeepseekV4ForCausalLM`，`deepseek_v4/amd/model.py` | 有 |
| DeepSeek-V4.1 Flash | `DeepseekV41ForCausalLM`（按类名推断，没有核实） | `DeepseekV41ForCausalLM`，`deepseek_v41/amd/vl_model.py` | 有 |
| Kimi-K3 | `KimiK3ForConditionalGeneration`，里面的文本模型是 `KimiLinearForCausalLM` | `KimiK3ForConditionalGeneration`，`kimi_k3/amd/model.py`；`KimiLinearForCausalLM`，`kimi_k3/amd/linear.py` | 有 |
| Kimi-K3.1 | `KimiK31ForConditionalGeneration`，文本模型同上 | 和 Kimi-K3 是同一个类 | 有 |
| Muse | `MuseSparkForConditionalGeneration` | `MuseSparkForConditionalGeneration`，`muse_spark/amd/multimodal.py` | 有 |
| MiniMax-M3 | `MiniMaxM3SparseForCausalLM`、`MiniMaxM3SparseForConditionalGeneration` | 同名的两个类，`minimax_m3/amd/model.py` | 有 |

草稿模型是另一个架构名，要接管它需要另外登记一个类。各个重点模型的草稿模型都还没有接管：

| 模型 | 草稿模型的架构名 | ROCm 上的类 | 是否被 torch.compile 编译 |
|---|---|---|---|
| GLM-5.2、GLM-5.3 | `DeepseekV32MTPModel` | `DeepseekV32MTP`，`deepseek_v32/amd/mtp.py` | 否 |
| DeepSeek-V4 Flash | `DeepSeekV4MTPModel`、`DSparkDraftModel` | `DeepSeekV4MTP`，`deepseek_v4/amd/mtp.py`；`DSparkDeepseekV4ForCausalLM`，`deepseek_v4/amd/dspark.py` | 否 |
| DeepSeek-V4.1 Flash | `DSparkV41DraftModel` | `DSparkDeepseekV4ForCausalLM`，`deepseek_v41/amd/dspark.py` | 否 |
| Kimi-K3、Kimi-K3.1 | `KimiK3MTPModel` | `KimiK3MTP`，`kimi_k3/amd/mtp.py` | 否 |
| Muse | `MuseSparkDSparkModel` | `MuseSparkDSparkForCausalLM`，`muse_spark/amd/dspark.py` | 是 |
| MiniMax-M3 | `MiniMaxM3MTP`、`DSparkMiniMaxDraftModel` | `MiniMaxM3MTP`，`minimax_m3/amd/mtp.py`；`MiniMaxM3DSparkForCausalLM`，`minimax_m3/common/dspark.py` | MTP 否，DSpark 是 |

vLLM 放在各个模型目录里的类。最后一列只列出了 GLM-5.2、GLM-5.3 的：

| 模型 | 算子类 | 层类 | 其他的类，只能在 `models/` 里替换 |
|---|---|---|---|
| GLM-5.2、GLM-5.3 |  | `DeepSeekV2FusedQkvAProjLinear`，在旧的 `model_executor/models/deepseek_v2.py` 里 | `DeepseekV32DecoderLayer`、`DeepseekV32MLAAttention`、`DeepseekV32ROCmIndexer`、`DeepseekV32ROCmIndexerCache`，在 `deepseek_v32/amd/` 里；`DeepseekV2MoE`、`DeepseekV2MLP`，在旧的 `model_executor/models/deepseek_v2.py` 里 |
| DeepSeek-V4 Flash |  | `DeepseekV4HeterogeneousSharedRoutedExperts`、`DeepseekV4GroupedWoA`、`DeepseekV4CompressorKVScoreLinear` |  |
| DeepSeek-V4.1 Flash | `Gfx942SparseAttnIndexer` | 用 DeepSeek-V4 Flash 的那三个 |  |
| Kimi-K3、Kimi-K3.1 |  | `KimiK3DeltaAttention`、`ROCmLatentMoERunner`、`KimiRoutedInputLinear`、`KimiK3MultiHeadLatentAttentionWrapper` |  |
| Muse | `MuseSparkUnquantizedFusedMoE` | `MuseMoERunner`、`MuseSparkRoutedExperts`、`MuseSparkQKVOGateParallelLinear`、`MuseSparkConsolidatedRoutedExperts`、`MuseSparkRouter`（没有自己的 `forward`） |  |
| MiniMax-M3 |  |  |  |
