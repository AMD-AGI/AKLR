# SGLang plugin 的清单

这份清单列出 SGLang plugin 的每个模块已经接管了什么，以及还可以接管什么。统计的是 SGLang 1.0.0。

怎么接管、规则是什么，见各个模块的 README。SGLang 调用的 aiter 函数不在这里，见 [../aiter/PLUGIN_LIST.md](../aiter/PLUGIN_LIST.md)。这份清单可以随时增删。

“重点模型”一列是指哪些重点模型实际用到了它。空着表示还没有核对，不代表没有用到。

## 1 `kernels/`

可以接管的是 `sglang.kernels.ops` 下名字不以下划线开头的函数。数量很多，这里不逐个列出。

已经接管的：

| SGLang 的函数 | 重点模型 | 算子 | 算子目录 |
|---|---|---|---|
| `sglang.kernels.ops.attention.attn_res_hip.attn_res_hip` | Kimi-K3 | `sglang.attn_res_hip@1` | `kernels/attention/attn_res_hip/` |
| `sglang.kernels.ops.attention.dsa.triton_sparse_mla.triton_sparse_mla_fwd` | GLM-5.3 | `sglang.triton_sparse_mla_fwd@1` | `kernels/attention/dsa/triton_sparse_mla/` |
| `sglang.kernels.ops.attention.dsv4.metadata_kernel.init_compression_metadata` | | `sglang.init_compression_metadata@1` | `kernels/attention/dsv4/metadata_kernel/` |
| `sglang.kernels.ops.attention.linear.gdn_replayssm_spec_decode.commit_gdn_replayssm_circular` | | `sglang.commit_gdn_replayssm_circular@1` | `kernels/attention/linear/gdn_replayssm_spec_decode/` |
| `sglang.kernels.ops.gemm.mxfp8_amd_gfx95.dot_scaled_mxfp8_blockscaled_linear` | MiniMax-M3 | `sglang.dot_scaled_mxfp8_blockscaled_linear@1` | `kernels/gemm/mxfp8_amd_gfx95/` |
| `sglang.kernels.ops.moe.mxfp8_moe_amd_gfx95.fused_moe_mxfp8_native` | MiniMax-M3 | `sglang.fused_moe_mxfp8_native@1` | `kernels/moe/mxfp8_moe_amd_gfx95/` |
| `sglang.kernels.ops.sampling.argmax` | DeepSeek-V4.1-Flash | `sglang.argmax@1` | `kernels/sampling/` |

## 2 `layers/`

可以接管的是 `sglang.srt.layers` 下名字不以下划线开头的类。数量很多，这里不逐个列出。

已经接管的：

| SGLang 的类 | 重点模型 | 算子 | 算子目录 |
|---|---|---|---|
| `sglang.srt.layers.activation.SiluAndMul` | GLM-5.3 | `sglang.silu_and_mul@1` | `layers/activation/` |
| `sglang.srt.layers.attention.linear.kda_backend.KDAAttnBackend` | Kimi-K3 | `sglang.kda_convolve_prefill@1` | `layers/attention/linear/kda_backend/` |

## 3 `models/`

已经接管的：

| 架构名 | 模型 | 模型目录 |
|---|---|---|
| `GlmMoeDsaForCausalLM` | GLM-5.2、GLM-5.3 | `models/glm53/` |
| `GlmMoeDsaForCausalLMNextN` | GLM-5.2、GLM-5.3 的草稿模型 | `models/glm53/` |
| `Qwen3MoeForCausalLM` | Qwen3-Coder-480B | `models/qwen3_coder/` |
| `MiniMaxM2ForCausalLM` | MiniMax-M2 | `models/minimax_m2/` |
| `Qwen4ExpForConditionalGeneration` | Qwen3.8-Flash-Next | `models/qwen38_flash_next/` |
| `Qwen4ExpForCausalLMMTP` | Qwen3.8-Flash-Next 的草稿模型 | `models/qwen38_flash_next/` |

`models/glm53/` 里已有的块：

| 块 | 算子 | 算子目录 |
|---|---|---|
| MoE，权重是 FP8 | `sglang.glm53_moe_fp8@1` | `models/glm53/moe/` |
| MoE，权重是 MXFP4 | `sglang.glm53_moe_mxfp4@1` | `models/glm53/moe/` |
| MoE，权重是 MXFP4，8 张卡各有各的请求和专家（DPA + EP）。graph 里的 verify 和 decode、graph 外的 prefill 各一个 | `sglang.glm53_moe_ep_verify@1`、`sglang.glm53_moe_ep_prefill@1` | `models/glm53/moe_ep/` |
| 注意力的准备。不选 token 的层、选 token 的层各有两个：verify 和 decode 用一个，prefill 用一个 | `sglang.glm53_dsa_prepare_verify@1`、`sglang.glm53_dsa_prepare_prefill@1`、`sglang.glm53_dsa_prepare_index_verify@1`、`sglang.glm53_dsa_prepare_index_prefill@1` | `models/glm53/dsa/prepare/` |
| 选 token。verify 和 decode 用一个，prefill 用一个 | `sglang.glm53_dsa_select_verify@1`、`sglang.glm53_dsa_select_prefill@1` | `models/glm53/dsa/select/` |
| 注意力和输出投影。verify 和 decode 用一个，prefill 用一个 | `sglang.glm53_dsa_attend_verify@1`、`sglang.glm53_dsa_attend_prefill@1` | `models/glm53/dsa/attend/` |

`models/qwen3_coder/` 里已有的块：

| 块 | 算子 | 算子目录 |
|---|---|---|
| MoE，权重是 FP8 | `sglang.qwen3_moe_fp8@1` | `models/qwen3_coder/moe/` |

`models/minimax_m2/` 里已有的块：

| 块 | 算子 | 算子目录 |
|---|---|---|
| MoE，权重是 FP8 | `sglang.minimax_m2_moe_fp8@1` | `models/minimax_m2/moe/` |
| MoE，权重是 MXFP4 | `sglang.minimax_m2_moe_mxfp4@1` | `models/minimax_m2/moe/` |

`models/qwen38_flash_next/` 里已有的块：

| 块 | 算子 | 算子目录 |
|---|---|---|
| MoE，权重是 MXFP4 | `sglang.qwen38_moe_mxfp4@1` | `models/qwen38_flash_next/moe/` |
| 块与块之间的残差（mHC） | `sglang.qwen38_hyper_connection@1` | `models/qwen38_flash_next/hyper_connection/` |
| GDN，verify | `sglang.qwen38_gdn_verify@1` | `models/qwen38_flash_next/gdn/` |
| GDN，prefill | `sglang.qwen38_gdn_prefill@1` | `models/qwen38_flash_next/gdn/` |
| QSA，算 q、k、v，verify | `sglang.qwen38_qsa_prepare@1` | `models/qwen38_flash_next/qsa/prepare/` |
| QSA，算 q、k、v，prefill | `sglang.qwen38_qsa_prepare_prefill@1` | `models/qwen38_flash_next/qsa/prepare/` |
| QSA，选 token，verify | `sglang.qwen38_qsa_select_verify@1` | `models/qwen38_flash_next/qsa/select_verify/` |
| QSA，选 token，prefill | `sglang.qwen38_qsa_select_prefill@1` | `models/qwen38_flash_next/qsa/select_prefill/` |
| QSA，attention，verify | `sglang.qwen38_qsa_attend_verify@1` | `models/qwen38_flash_next/qsa/attend_verify/` |
| QSA，attention，prefill | `sglang.qwen38_qsa_attend_prefill@1` | `models/qwen38_flash_next/qsa/attend_prefill/` |

## 4 `monokernels/`

已经接管的：

| 架构名 | 模型 | 模型目录 |
|---|---|---|
| `GlmMoeDsaForCausalLM` | GLM-5.3 | `monokernels/glm53/` |
| `GlmMoeDsaForCausalLMNextN` | GLM-5.3 的草稿模型 | `monokernels/glm53/` |
| `KimiK3ForConditionalGeneration` | Kimi-K3 | `monokernels/kimi_k3/` |
| `Qwen4ExpForConditionalGeneration` | Qwen3.8-Flash-Next | `monokernels/qwen38_flash_next/` |
| `Qwen4ExpForCausalLMMTP` | Qwen3.8-Flash-Next 的草稿模型 | `monokernels/qwen38_flash_next/` |
| `DeepseekV4ForCausalLM` | DeepSeek-V4.1-Flash | `monokernels/deepseek_v41_flash/` |
| `DeepseekV4ForCausalLMDSpark` | DeepSeek-V4.1-Flash 的草稿模型 | `monokernels/deepseek_v41_flash/` |

`monokernels/glm53/` 里已有的块：

| 块 | 算子 | 算子目录 |
|---|---|---|
| token embedding | `sglang.glm53_embed@1` | `monokernels/glm53/embed/` |
| 层，三种 | `sglang.glm53_dense_index_layer@1`、`sglang.glm53_moe_index_layer@1`、`sglang.glm53_moe_layer@1` | `monokernels/glm53/layers/` |
| 草稿模型那一层的输入 | `sglang.glm53_nextn_entry@1` | `monokernels/glm53/nextn_entry/` |

`monokernels/kimi_k3/` 里已有的块：

| 块 | 算子 | 算子目录 |
|---|---|---|
| KDA 层的注意力，到 `o_proj` 的输入 | `sglang.kimi_k3_kda@1` | `monokernels/kimi_k3/kda/` |
| MLA 层的注意力，到 `o_proj` 的输入 | `sglang.kimi_k3_mla@1` | `monokernels/kimi_k3/mla/` |
| 一层里从 `o_proj` 的输入到这一层结束（MoE） | `sglang.kimi_k3_moe@1` | `monokernels/kimi_k3/moe/` |

`monokernels/qwen38_flash_next/` 里已有的块：

| 块 | 算子 | 算子目录 |
|---|---|---|
| 层，三种：GDN 层，自己选块的稀疏注意力层，用给定选择的稀疏注意力层（草稿模型用） | `sglang.qwen38_gdn_layer@1`、`sglang.qwen38_qsa_index_layer@1`、`sglang.qwen38_qsa_layer@1` | `monokernels/qwen38_flash_next/layers/` |

`monokernels/deepseek_v41_flash/` 里已有的块：

| 块 | 算子 | 算子目录 |
|---|---|---|
| 层，五种：只看窗口的（草稿模型的层也是），用前面的层选好的压缩 KV 的，在候选块里选的，两个 token 合成一条压缩 KV 并选的，写压缩 KV 并给出候选块的 | `sglang.deepseek_v41_window_layer@1`、`sglang.deepseek_v41_sparse_layer@1`、`sglang.deepseek_v41_index_layer@1`、`sglang.deepseek_v41_pair_source_layer@1`、`sglang.deepseek_v41_candidate_source_layer@1` | `monokernels/deepseek_v41_flash/layers/` |
| token embedding，展开成 4 条流（草稿模型也用） | `sglang.deepseek_v41_embed@1` | `monokernels/deepseek_v41_flash/embed/` |
| Engram，第 1、14 层之前，连同上一层输出的跨卡求和 | `sglang.deepseek_v41_engram@1` | `monokernels/deepseek_v41_flash/engram/` |
| 最后一层之后的合并和 norm（草稿模型也用，没有 norm） | `sglang.deepseek_v41_final@1` | `monokernels/deepseek_v41_flash/final/` |
