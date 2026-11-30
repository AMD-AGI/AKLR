# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
# Created by OpenAI

"""The small Points of the sglang plugin's contracts (``tests.op_case.OpCase``)."""

from aklr.core.contract.spec import PointSpec

# full PointSpec literals; each contract's base Point first
SMALL_POINTS: tuple[PointSpec, ...] = (
    # GLM-5.2-MXFP4's DeepseekV2MoE: the shared expert fused last, as sglang holds the
    # experts for aiter
    PointSpec(
        contract_id="deepseek_v2_mxfp4_moe@1.0",
        axes={"n_tokens": 4, "model_dim": 256, "n_routed": 8, "inter_dim": 256},
        dtypes={
            "hidden_states": "bfloat16",
            "router_weight": "bfloat16",
            "correction_bias": "float32",
            "w1": "float4_e2m1",
            "w1_scale": "float8_e8m0",
            "w2": "float4_e2m1",
            "w2_scale": "float8_e8m0",
            "out": "bfloat16",
        },
        attrs={
            "topk": 8,
            "num_expert_group": 1,
            "topk_group": 1,
            "renormalize": True,
            "scoring_func": "sigmoid",
        },
        layout_variant_name="shuffled_16x16",
    ),
    # DeepSeek-R1-FP8's DeepseekV2MoE shrunk: its 8 expert groups of 4 experts, the shared
    # expert fused last, the experts fp8 and shuffled as sglang holds them for aiter
    PointSpec(
        contract_id="deepseek_v2_fp8_moe@1.0",
        axes={"n_tokens": 4, "model_dim": 256, "n_routed": 32, "inter_dim": 256},
        dtypes={
            "hidden_states": "bfloat16",
            "router_weight": "bfloat16",
            "correction_bias": "bfloat16",
            "w1": "float8_e4m3fn",
            "w1_scale": "float32",
            "w2": "float8_e4m3fn",
            "w2_scale": "float32",
            "out": "bfloat16",
        },
        attrs={
            "topk": 8,
            "num_expert_group": 8,
            "topk_group": 4,
            "renormalize": True,
            "scoring_func": "sigmoid",
        },
        layout_variant_name="shuffled_16x16",
    ),
    # GLM-5.2-FP8's DeepseekV2MoE shrunk: its routed experts in one group, the shared expert
    # fused last, the experts fp8 and shuffled as sglang holds them for aiter
    PointSpec(
        contract_id="deepseek_v2_fp8_moe@1.0",
        axes={"n_tokens": 4, "model_dim": 256, "n_routed": 32, "inter_dim": 256},
        dtypes={
            "hidden_states": "bfloat16",
            "router_weight": "bfloat16",
            "correction_bias": "bfloat16",
            "w1": "float8_e4m3fn",
            "w1_scale": "float32",
            "w2": "float8_e4m3fn",
            "w2_scale": "float32",
            "out": "bfloat16",
        },
        attrs={
            "topk": 8,
            "num_expert_group": 1,
            "topk_group": 1,
            "renormalize": True,
            "scoring_func": "sigmoid",
        },
        layout_variant_name="shuffled_16x16",
    ),
    # The verified daily preserves GLM's FP32 correction bias through routing.
    PointSpec(
        contract_id="deepseek_v2_fp8_moe@1.0",
        axes={"n_tokens": 4, "model_dim": 256, "n_routed": 32, "inter_dim": 256},
        dtypes={
            "hidden_states": "bfloat16",
            "router_weight": "bfloat16",
            "correction_bias": "float32",
            "w1": "float8_e4m3fn",
            "w1_scale": "float32",
            "w2": "float8_e4m3fn",
            "w2_scale": "float32",
            "out": "bfloat16",
        },
        attrs={
            "topk": 8,
            "num_expert_group": 1,
            "topk_group": 1,
            "renormalize": True,
            "scoring_func": "sigmoid",
        },
        layout_variant_name="shuffled_16x16",
    ),
    # GLM-5.2's RoPE part; four heads (16 at TP4) and a short top-k
    PointSpec(
        contract_id="dsa_sparse_mla_decode@1.0",
        axes={
            "n_tokens": 4,
            "n_heads": 4,
            "kv_dim": 192,
            "topk": 64,
            "n_slots": 512,
        },
        dtypes={
            "q": "float8_e4m3fn",
            "kv_cache": "float8_e4m3fn",
            "topk_indices": "int32",
            "output": "bfloat16",
        },
        attrs={"native": "triton"},
        layout_variant_name="row_major",
    ),
    # the same shrunk, a new sequence longer than the top-k
    PointSpec(
        contract_id="dsa_sparse_mla_prefill@1.0",
        axes={
            "n_tokens": 96,
            "n_heads": 4,
            "kv_dim": 192,
            "topk": 64,
            "n_slots": 512,
        },
        dtypes={
            "q": "float8_e4m3fn",
            "kv_cache": "float8_e4m3fn",
            "topk_indices": "int32",
            "output": "bfloat16",
        },
        attrs={"native": "triton"},
        layout_variant_name="row_major",
    ),
    # GLM-5's sparse MLA at TP8 (8 heads) with a short top-k, against tilelang and triton
    PointSpec(
        contract_id="sparse_mla_verify@1.0",
        axes={
            "n_tokens": 4,
            "n_heads": 8,
            "kv_dim": 576,
            "topk": 128,
            "n_slots": 512,
        },
        dtypes={
            "q": "float8_e4m3fn",
            "kv_cache": "float8_e4m3fn",
            "topk_indices": "int32",
            "output": "bfloat16",
        },
        attrs={"native": "tilelang"},
        layout_variant_name="row_major",
    ),
    PointSpec(
        contract_id="sparse_mla_verify@1.0",
        axes={
            "n_tokens": 4,
            "n_heads": 8,
            "kv_dim": 576,
            "topk": 128,
            "n_slots": 512,
        },
        dtypes={
            "q": "float8_e4m3fn",
            "kv_cache": "float8_e4m3fn",
            "topk_indices": "int32",
            "output": "bfloat16",
        },
        attrs={"native": "triton"},
        layout_variant_name="row_major",
    ),
    # GLM-5.2's DSA indexer shrunk: 16 heads (32 on GLM-5.2) and narrow projections, its
    # 128-value heads and keys, 64-value RoPE part and one index-K page as sglang holds them on
    # aiter
    PointSpec(
        contract_id="dsa_indexer_prepare@1.0",
        axes={
            "n_tokens": 4,
            "model_dim": 256,
            "n_positions": 64,
            "n_pages": 1,
            "q_lora_rank": 256,
            "n_heads": 16,
        },
        dtypes={
            "x": "bfloat16",
            "q_lora": "bfloat16",
            "wq_b": "bfloat16",
            "wk": "bfloat16",
            "weights_proj": "bfloat16",
            "k_norm_weight": "bfloat16",
            "k_norm_bias": "bfloat16",
            "cos_cache": "bfloat16",
            "sin_cache": "bfloat16",
            "positions": "int64",
            "out_cache_loc": "int64",
            "index_k_cache": "float8_e4m3fn",
            "q_fp8": "float8_e4m3fn",
            "head_weights": "float32",
        },
        attrs={},
        layout_variant_name="row_major",
    ),
    PointSpec(
        contract_id="dsa_indexer_key_prepare@1.0",
        axes={"n_tokens": 4, "model_dim": 256, "n_positions": 64, "n_pages": 1},
        dtypes={
            "x": "bfloat16",
            "wk": "bfloat16",
            "k_norm_weight": "bfloat16",
            "k_norm_bias": "bfloat16",
            "cos_cache": "bfloat16",
            "sin_cache": "bfloat16",
            "positions": "int64",
            "out_cache_loc": "int64",
            "index_k_cache": "float8_e4m3fn",
            "no_values": "float32",
        },
        attrs={},
        layout_variant_name="row_major",
    ),
    # the DSA indexer's top-k over a short pool: two sequences, rows above and below topk
    PointSpec(
        contract_id="dsa_topk_transform@1.0",
        axes={
            "n_tokens": 4,
            "n_candidates": 4096,
            "n_seqs": 2,
            "n_starts": 3,
            "n_slots": 4096,
            "topk": 2048,
        },
        dtypes={
            "score": "float32",
            "lengths": "int32",
            "page_table_size_1": "int32",
            "cu_seqlens_q": "int32",
            "out_page_indices": "int32",
        },
        attrs={},
        layout_variant_name="row_major",
    ),
    # Kimi-K3's latent MoE shrunk: 32 routed experts of latent size 256 in their
    # gate-up-interleaved layout, as sglang holds them for aiter's a8w4 path
    PointSpec(
        contract_id="kimi_k3_latent_moe@1.0",
        axes={
            "n_tokens": 4,
            "model_dim": 256,
            "latent_dim": 256,
            "n_routed": 32,
            "inter_dim": 128,
            "shared_inter_dim": 128,
        },
        dtypes={
            "hidden_states": "bfloat16",
            "front_weight": "bfloat16",
            "correction_bias": "float32",
            "w1": "float4_e2m1",
            "w1_scale": "float8_e8m0",
            "w2": "float4_e2m1",
            "w2_scale": "float8_e8m0",
            "shared_w2": "bfloat16",
            "latent": "bfloat16",
            "shared": "bfloat16",
        },
        attrs={"topk": 16},
        layout_variant_name="gate_up_interleaved",
    ),
    # Kimi-K3's MLA decode: two heads over a small latent cache
    PointSpec(
        contract_id="kimi_k3_mla_decode@1.0",
        axes={"n_seqs": 4, "n_heads": 2, "n_slots": 64, "n_offsets": 5, "n_kv_tokens": 40},
        dtypes={
            "q": "bfloat16",
            "kv_cache": "float8_e4m3fn",
            "kv_indptr": "int32",
            "kv_indices": "int64",
            "output": "bfloat16",
        },
        attrs={},
        layout_variant_name="row_major",
    ),
    PointSpec(
        contract_id="kimi_k3_mla_vc_output_gate@1.0",
        axes={"n_tokens": 4, "n_heads": 2, "v_head_dim": 32},
        dtypes={"latent": "bfloat16", "vc_weight": "bfloat16", "gate": "bfloat16", "output": "bfloat16"},
        attrs={},
        layout_variant_name="row_major",
    ),
    PointSpec(
        contract_id="kimi_k3_mla_prefill_gate@1.0",
        axes={"n_tokens": 1536, "n_offsets": 3, "n_heads": 2},
        dtypes={
            "q": "bfloat16",
            "k": "bfloat16",
            "v": "bfloat16",
            "gate": "bfloat16",
            "qo_indptr": "int32",
            "output": "bfloat16",
        },
        attrs={"max_seq_len": 1024},
        layout_variant_name="row_major",
    ),
    # DeepSeek-V4.1-Flash's sparse MLA at TP2 shrunk: 32 heads on the rank, the window pool and
    # the compressed one, the inverse RoPE folded in; sglang's pool pages start every 576 bytes
    PointSpec(
        contract_id="deepseekv41_sparse_mla@1.0",
        axes={
            "n_tokens": 4,
            "n_heads": 32,
            "n_pages": 2,
            "page_size": 64,
            "n_indices": 64,
            "n_extra_pages": 2,
            "extra_page_size": 64,
            "n_extra_indices": 64,
            "n_positions": 16,
        },
        dtypes={
            "q": "bfloat16",
            "kv_cache": "uint8",
            "indices": "int32",
            "sinks": "float32",
            "extra_kv_cache": "uint8",
            "extra_indices": "int32",
            "rope_freqs": "float32",
            "positions": "int64",
            "output": "bfloat16",
        },
        attrs={
            "has_extra_kv_cache": True,
            "has_extra_indices": True,
            "has_rope_freqs": True,
            "has_positions": True,
        },
        layout_variant_name="padded_pages",
    ),
    # a DeepSeek-V4.1 MXFP8 linear shrunk: a bf16 input sglang quantizes, then one it holds quantized
    PointSpec(
        contract_id="deepseekv41_mxfp8_linear@1.0",
        axes={"m": 4, "n": 64, "k": 128},
        dtypes={
            "x": "bfloat16",
            "weight": "float8_e4m3fn",
            "weight_scale": "float8_e8m0",
            "x_scale": None,
            "output": "bfloat16",
        },
        attrs={"has_x_scale": False},
        layout_variant_name="row_major",
    ),
    PointSpec(
        contract_id="deepseekv41_mxfp8_linear@1.0",
        axes={"m": 4, "n": 64, "k": 128},
        dtypes={
            "x": "float8_e4m3fn",
            "weight": "float8_e4m3fn",
            "weight_scale": "float8_e8m0",
            "x_scale": "float8_e8m0",
            "output": "bfloat16",
        },
        attrs={"has_x_scale": True},
        layout_variant_name="row_major",
    ),
    # a group of DeepSeek-V4.1's wo_a projection shrunk: quantized rows, the weight in aiter's 16 x 16 tiles
    PointSpec(
        contract_id="deepseekv41_mxfp8_linear@1.0",
        axes={"m": 4, "n": 64, "k": 128},
        dtypes={
            "x": "float8_e4m3fn",
            "weight": "float8_e4m3fn",
            "weight_scale": "float8_e8m0",
            "x_scale": "float8_e8m0",
            "output": "bfloat16",
        },
        attrs={"has_x_scale": True},
        layout_variant_name="shuffled_16x16",
    ),
    # MiniMax-M2's MoE shrunk: every routed expert on the rank, then half of them (expert
    # parallelism); the experts as sglang holds them for aiter
    *(
        PointSpec(
            contract_id=f"minimax_m2_{precision}_moe@1.0",
            axes={
                "n_tokens": 4,
                "model_dim": 256,
                "n_routed": n_routed,
                "n_experts": 8,
                "inter_dim": 256,
            },
            dtypes={
                "hidden_states": "bfloat16",
                "router_weight": "float32",
                "correction_bias": "float32",
                "w1": weight,
                "w1_scale": scale,
                "w2": weight,
                "w2_scale": scale,
                "out": "bfloat16",
            },
            attrs={"topk": 8},
            layout_variant_name="shuffled_16x16",
        )
        for precision, weight, scale in (
            ("fp8", "float8_e4m3fn", "float32"),
            ("mxfp4", "float4_e2m1", "float8_e8m0"),
        )
        for n_routed in (8, 16)
    ),
    # Kimi-K3.1's KDA chain verify shrunk: two heads (12 at TP8), chains of 3 tokens (5), a ring of 4
    # rows (16); then the softplus gate on one head. No padding request is drawn: sglang's kernel
    # leaves a padding request's output rows unwritten, which the GPU baseline test would compare.
    *(
        PointSpec(
            contract_id="kda_chain_verify_ring@1.0",
            axes={
                "n_requests": n_requests,
                "n_tokens": n_requests * n_verify_tokens,
                "n_verify_tokens": n_verify_tokens,
                "n_heads": n_heads,
                "n_slots": n_slots,
                "n_lines": n_lines,
                "ring_len": ring_len,
            },
            dtypes={
                "mixed_qkv": "bfloat16",
                "conv_weight": "float32",
                "conv_state": "bfloat16",
                "cache_indices": "int32",
                "conv_window": "bfloat16",
                "window_indices": "int32",
                "a": "bfloat16",
                "b": "bfloat16",
                "a_log": "float32",
                "dt_bias": "float32",
                "ssm_state": "float32",
                "ring_v": "bfloat16",
                "ring_k": "bfloat16",
                "ring_g": "float32",
                "ring_beta": "float32",
                "output": "bfloat16",
            },
            attrs={"has_lower_bound": has_lower_bound},
            layout_variant_name="row_major",
        )
        for n_requests, n_verify_tokens, n_heads, n_slots, n_lines, ring_len, has_lower_bound in (
            (4, 3, 2, 8, 4, 4, True),
            (3, 2, 1, 5, 3, 2, False),
        )
    ),
    PointSpec(
        contract_id="gdn_prefill_group_fp8_quant@1.0",
        axes={
            "n_tokens": 4,
            "n_sequences": 2,
            "n_slots": 4,
            "n_v_heads": 4,
            "key_dim": 16,
            "value_dim": 128,
            "conv_dim": 544,
            "n_starts": 3,
        },
        dtypes={
            "projected_qkvz": "bfloat16",
            "projected_ba": "bfloat16",
            "conv_state": "bfloat16",
            "delta_state": "float32",
            "cache_indices": "int32",
            "cu_seqlens": "int32",
            "has_initial_state": "bool",
            "conv_weight": "bfloat16",
            "conv_bias": "bfloat16",
            "a_log": "float32",
            "dt_bias": "bfloat16",
            "norm_weight": "bfloat16",
            "normalized": "bfloat16",
            "values": "float8_e4m3fn",
            "scales": "float32",
        },
        attrs={"max_seq_len": 2},
        layout_variant_name="row_major",
    ),
    # the BF16 prefill of an unquantized out_proj: the FP8 op's Point without its FP8 outputs
    PointSpec(
        contract_id="gdn_prefill@1.0",
        axes={
            "n_tokens": 4,
            "n_sequences": 2,
            "n_slots": 4,
            "n_v_heads": 4,
            "key_dim": 16,
            "value_dim": 128,
            "conv_dim": 544,
            "n_starts": 3,
        },
        dtypes={
            "projected_qkvz": "bfloat16",
            "projected_ba": "bfloat16",
            "conv_state": "bfloat16",
            "delta_state": "float32",
            "cache_indices": "int32",
            "cu_seqlens": "int32",
            "has_initial_state": "bool",
            "conv_weight": "bfloat16",
            "conv_bias": "bfloat16",
            "a_log": "float32",
            "dt_bias": "bfloat16",
            "norm_weight": "bfloat16",
            "normalized": "bfloat16",
        },
        attrs={"max_seq_len": 2},
        layout_variant_name="row_major",
    ),
    # Qwen3.5's MoE block shrunk: 16 routed experts of hidden and intermediate size 256,
    # the shared one fused in last, the experts fp8 and shuffled as sglang holds them
    PointSpec(
        contract_id="qwen2_moe_fp8_experts@1.0",
        axes={
            "n_tokens": 4,
            "model_dim": 256,
            "n_experts": 17,
            "inter_dim": 256,
            "topk": 10,
        },
        dtypes={
            "hidden_states": "bfloat16",
            "topk_weights": "float32",
            "topk_ids": "int32",
            "shared_gate_weight": "bfloat16",
            "w1": "float8_e4m3fn",
            "w1_scale": "float32",
            "w2": "float8_e4m3fn",
            "w2_scale": "float32",
            "out": "bfloat16",
        },
        attrs={},
        layout_variant_name="shuffled_16x16",
    ),
    PointSpec(
        contract_id="qwen2_moe_fp8_router_experts@1.0",
        axes={"n_tokens": 4, "model_dim": 256, "n_routed": 16, "inter_dim": 256},
        dtypes={
            "hidden_states": "bfloat16",
            "router_weight": "bfloat16",
            "shared_gate_weight": "bfloat16",
            "w1": "float8_e4m3fn",
            "w1_scale": "float32",
            "w2": "float8_e4m3fn",
            "w2_scale": "float32",
            "out": "bfloat16",
        },
        attrs={"topk": 10},
        layout_variant_name="shuffled_16x16",
    ),
    # Qwen3.5's MXFP4 MoE block shrunk: 16 routed experts of hidden and intermediate size
    # 256, shuffled as sglang holds them, and a narrower BF16 shared expert apart from them
    PointSpec(
        contract_id="qwen2_moe_mxfp4_moe@1.0",
        axes={
            "n_tokens": 4,
            "model_dim": 256,
            "n_routed": 16,
            "inter_dim": 256,
            "shared_inter_dim": 128,
        },
        dtypes={
            "hidden_states": "bfloat16",
            "router_weight": "bfloat16",
            "w1": "float4_e2m1",
            "w1_scale": "float8_e8m0",
            "w2": "float4_e2m1",
            "w2_scale": "float8_e8m0",
            "shared_w1": "bfloat16",
            "shared_w2": "bfloat16",
            "shared_gate_weight": "bfloat16",
            "out": "bfloat16",
        },
        attrs={"topk": 10},
        layout_variant_name="shuffled_16x16",
    ),
    # Qwen3.5's AttnFP8-V2 MoE block shrunk: 16 routed experts and the MXFP4 shared one fused
    # in after them, hidden and intermediate size 256, shuffled as sglang holds them
    PointSpec(
        contract_id="qwen2_moe_mxfp4_router_experts@1.0",
        axes={"n_tokens": 4, "model_dim": 256, "n_routed": 16, "inter_dim": 256},
        dtypes={
            "hidden_states": "bfloat16",
            "router_weight": "bfloat16",
            "shared_gate_weight": "bfloat16",
            "w1": "float4_e2m1",
            "w1_scale": "float8_e8m0",
            "w2": "float4_e2m1",
            "w2_scale": "float8_e8m0",
            "out": "bfloat16",
        },
        attrs={"topk": 10},
        layout_variant_name="shuffled_16x16",
    ),
    PointSpec(
        contract_id="qwen2_moe_router@1.0",
        axes={"n_tokens": 4, "model_dim": 256, "n_routed": 16, "topk": 10},
        dtypes={
            "hidden_states": "bfloat16",
            "router_weight": "bfloat16",
            "topk_weights": "float32",
            "topk_ids": "int32",
        },
        attrs={},
        layout_variant_name="row_major",
    ),
    # Qwen3-Coder's MoE block shrunk: 16 experts of hidden and intermediate size 256, top-8,
    # the experts fp8 and shuffled as sglang holds them
    PointSpec(
        contract_id="qwen3_moe_fp8_moe@1.0",
        axes={"n_tokens": 4, "model_dim": 256, "n_experts": 16, "inter_dim": 256},
        dtypes={
            "hidden_states": "bfloat16",
            "router_weight": "bfloat16",
            "w1": "float8_e4m3fn",
            "w1_scale": "float32",
            "w2": "float8_e4m3fn",
            "w2_scale": "float32",
            "out": "bfloat16",
        },
        attrs={"topk": 8},
        layout_variant_name="shuffled_16x16",
    ),
    # a slot more than rows: the drawn indices hold one -1 padding row
    PointSpec(
        contract_id="gdn_decode_group_fp8_quant@1.0",
        axes={
            "n_tokens": 4,
            "n_slots": 4,
            "n_v_heads": 4,
            "key_dim": 16,
            "value_dim": 128,
            "conv_dim": 544,
        },
        dtypes={
            "projected_qkvz": "bfloat16",
            "projected_ba": "bfloat16",
            "conv_state": "bfloat16",
            "delta_state": "float32",
            "cache_indices": "int32",
            "conv_weight": "bfloat16",
            "a_log": "float32",
            "dt_bias": "bfloat16",
            "norm_weight": "bfloat16",
            "values": "float8_e4m3fn",
            "scales": "float32",
        },
        attrs={},
        layout_variant_name="row_major",
    ),
    # a slot more than rows: the drawn indices hold one -1 padding row
    PointSpec(
        contract_id="gdn_decode@1.0",
        axes={
            "n_tokens": 4,
            "n_slots": 4,
            "n_v_heads": 4,
            "key_dim": 16,
            "value_dim": 128,
            "conv_dim": 544,
        },
        dtypes={
            "projected_qkvz": "bfloat16",
            "projected_ba": "bfloat16",
            "conv_state": "bfloat16",
            "delta_state": "float32",
            "cache_indices": "int32",
            "conv_weight": "bfloat16",
            "a_log": "float32",
            "dt_bias": "bfloat16",
            "norm_weight": "bfloat16",
            "normalized": "bfloat16",
        },
        attrs={},
        layout_variant_name="row_major",
    ),
    # Qwen3-Next's GDN shrunk: two key heads, so that the grouped projections differ from
    # contiguous ones
    PointSpec(
        contract_id="qwen3_next_gdn_prefill_group_fp8_quant@1.0",
        axes={
            "n_tokens": 4,
            "n_sequences": 2,
            "n_slots": 4,
            "n_v_heads": 4,
            "key_dim": 16,
            "value_dim": 128,
            "conv_dim": 576,
            "n_starts": 3,
        },
        dtypes={
            "projected_qkvz": "bfloat16",
            "projected_ba": "bfloat16",
            "conv_state": "bfloat16",
            "delta_state": "float32",
            "cache_indices": "int32",
            "cu_seqlens": "int32",
            "has_initial_state": "bool",
            "conv_weight": "bfloat16",
            "conv_bias": "bfloat16",
            "a_log": "float32",
            "dt_bias": "bfloat16",
            "norm_weight": "bfloat16",
            "normalized": "bfloat16",
            "values": "float8_e4m3fn",
            "scales": "float32",
        },
        attrs={"max_seq_len": 2},
        layout_variant_name="row_major",
    ),
    # a slot more than rows: the drawn indices hold one -1 padding row
    PointSpec(
        contract_id="qwen3_next_gdn_decode_group_fp8_quant@1.0",
        axes={
            "n_tokens": 4,
            "n_slots": 4,
            "n_v_heads": 4,
            "key_dim": 16,
            "value_dim": 128,
            "conv_dim": 576,
        },
        dtypes={
            "projected_qkvz": "bfloat16",
            "projected_ba": "bfloat16",
            "conv_state": "bfloat16",
            "delta_state": "float32",
            "cache_indices": "int32",
            "conv_weight": "bfloat16",
            "conv_bias": "bfloat16",
            "a_log": "float32",
            "dt_bias": "bfloat16",
            "norm_weight": "bfloat16",
            "normalized": "bfloat16",
            "values": "float8_e4m3fn",
            "scales": "float32",
        },
        attrs={},
        layout_variant_name="row_major",
    ),
    # Qwen3.5's full-attention heads at TP8: four query heads and one KV head of 256, a few
    # dozen pool slots and context tokens
    PointSpec(
        contract_id="gated_attention_decode_group_fp8_quant@1.0",
        axes={
            "n_tokens": 4,
            "qkv_dim": 2560,
            "n_kv_heads": 1,
            "head_dim": 256,
            "n_slots": 64,
            "n_positions": 64,
            "n_offsets": 5,
            "n_kv_tokens": 40,
        },
        dtypes={
            "projected_qkv": "bfloat16",
            "q_norm_weight": "bfloat16",
            "k_norm_weight": "bfloat16",
            "positions": "int64",
            "cos_sin_cache": "float32",
            "cache_locations": "int64",
            "key_cache": "float8_e4m3fn",
            "value_cache": "float8_e4m3fn",
            "kv_indptr": "int32",
            "kv_indices": "int32",
            "values": "float8_e4m3fn",
            "scales": "float32",
        },
        attrs={},
        layout_variant_name="row_major",
    ),
    # Qwen3-Next-80B's full-attention heads at TP4, the same widths; at the 8192-token
    # capacity, its longest row at it and the other three a few dozen tokens
    PointSpec(
        contract_id="qwen3_next_gated_attention_decode_group_fp8_quant@1.0",
        axes={
            "n_tokens": 4,
            "qkv_dim": 2560,
            "n_kv_heads": 1,
            "head_dim": 256,
            "n_slots": 64,
            "n_positions": 64,
            "n_offsets": 5,
            "n_kv_tokens": 8288,
        },
        dtypes={
            "projected_qkv": "bfloat16",
            "q_norm_weight": "bfloat16",
            "k_norm_weight": "bfloat16",
            "positions": "int64",
            "cos_sin_cache": "float32",
            "cache_locations": "int64",
            "key_cache": "float8_e4m3fn",
            "value_cache": "float8_e4m3fn",
            "kv_indptr": "int32",
            "kv_indices": "int32",
            "values": "float8_e4m3fn",
            "scales": "float32",
        },
        attrs={"max_context": 8192},
        layout_variant_name="row_major",
    ),
    # the same heads, the gated output left in BF16; 64 context tokens a row on average,
    # where a 128**-0.5 scale or another wrong kernel falls under the bound
    PointSpec(
        contract_id="gated_attention_decode@1.0",
        axes={
            "n_tokens": 4,
            "qkv_dim": 2560,
            "n_kv_heads": 1,
            "head_dim": 256,
            "n_slots": 320,
            "n_positions": 64,
            "n_offsets": 5,
            "n_kv_tokens": 256,
        },
        dtypes={
            "projected_qkv": "bfloat16",
            "q_norm_weight": "bfloat16",
            "k_norm_weight": "bfloat16",
            "positions": "int64",
            "cos_sin_cache": "float32",
            "cache_locations": "int64",
            "key_cache": "float8_e4m3fn",
            "value_cache": "float8_e4m3fn",
            "kv_indptr": "int32",
            "kv_indices": "int32",
            "gated": "bfloat16",
        },
        attrs={},
        layout_variant_name="row_major",
    ),
    # the decode Points' heads prefilling two fresh sequences of up to 32 rows
    *(
        PointSpec(
            contract_id=contract_id,
            axes={
                "n_tokens": 48,
                "qkv_dim": 2560,
                "n_kv_heads": 1,
                "head_dim": 256,
                "n_slots": 320,
                "n_positions": 64,
                "n_starts": 3,
            },
            dtypes={
                "projected_qkv": "bfloat16",
                "q_norm_weight": "bfloat16",
                "k_norm_weight": "bfloat16",
                "positions": "int64",
                "cos_sin_cache": "float32",
                "cache_locations": "int64",
                "key_cache": "float8_e4m3fn",
                "value_cache": "float8_e4m3fn",
                "cu_seqlens": "int32",
                **outputs,
            },
            attrs={"max_seq_len": 32},
            layout_variant_name="row_major",
        )
        for contract_id, outputs in (
            ("gated_attention_prefill_group_fp8_quant@1.0", {"values": "float8_e4m3fn", "scales": "float32"}),
            ("gated_attention_prefill@1.0", {"gated": "bfloat16"}),
        )
    ),
    # Kimi-K3's attention-residual aggregation shrunk: a bank of 4 rows, 3 written; the
    # layer that also stores its prefix as the next bank row
    PointSpec(
        contract_id="attn_res@1.0",
        axes={"n_tokens": 4, "hidden_size": 256, "n_bank_rows": 4},
        dtypes={
            "prefix": "bfloat16",
            "bank": "bfloat16",
            "score_weight": "float32",
            "norm_weight": "bfloat16",
            "normalized": "bfloat16",
        },
        attrs={"n_valid_rows": 3, "write_bank": True},
        layout_variant_name="row_major",
    ),
    PointSpec(
        contract_id="add_attn_res@1.0",
        axes={"n_tokens": 4, "hidden_size": 256, "n_bank_rows": 4},
        dtypes={
            "prefix": "bfloat16",
            "addend": "bfloat16",
            "bank": "bfloat16",
            "score_weight": "float32",
            "norm_weight": "bfloat16",
            "normalized": "bfloat16",
            "prefix_out": "bfloat16",
        },
        attrs={"n_valid_rows": 2, "write_bank": False},
        layout_variant_name="row_major",
    ),
    # GLM-5.2's qkv_a projection shrunk: a 512-wide hidden state into a 512-wide q latent, a
    # 128-wide KV latent and its 64-wide RoPE key
    PointSpec(
        contract_id="mla_qkv_a_norm@1.0",
        axes={
            "n_tokens": 4,
            "hidden_dim": 512,
            "q_lora_rank": 512,
            "kv_lora_rank": 128,
            "latent_dim": 704,
        },
        dtypes={
            "hidden_states": "bfloat16",
            "w_qkv_a": "bfloat16",
            "q_norm_weight": "bfloat16",
            "kv_norm_weight": "bfloat16",
            "q_latent": "bfloat16",
            "kv_latent": "bfloat16",
            "k_rope": "bfloat16",
        },
        attrs={},
        layout_variant_name="row_major",
    ),
    PointSpec(
        contract_id="mla_v_absorb@1.0",
        axes={"n_tokens": 4, "n_heads": 2, "v_head_dim": 32},
        dtypes={"attn_output": "bfloat16", "w_vc": "bfloat16", "output": "bfloat16"},
        attrs={},
        layout_variant_name="row_major",
    ),
    # DeepSeek-V4's sqrtsoftplus router shrunk to aiter topk_gating's smallest expert count:
    # three routed experts and the fused shared one, then with padded rows (DP attention)
    *(
        PointSpec(
            contract_id="deepseek_v4_router@1.0",
            axes={"n_tokens": 5, "n_experts": 64, "n_slots": 4},
            dtypes={
                "router_logits": "bfloat16",
                "correction_bias": "bfloat16",
                "num_token_non_padded": "int32" if padded else None,
                "topk_weights": "float32",
                "topk_ids": "int32",
            },
            attrs={"n_shared": 1, "renormalize": True, "has_num_token_non_padded": padded},
            layout_variant_name="row_major",
        )
        for padded in (False, True)
    ),
    # Kimi-K3's KDA prefill on sglang's Triton backend shrunk to two heads: two sequences in sglang's state pool,
    # beta a column slice of the [f_a | b] projection
    PointSpec(
        contract_id="kimi_k3_sgl_kda_prefill@1.0",
        axes={"n_tokens": 70, "n_seqs": 2, "n_offsets": 3, "n_slots": 4, "n_heads": 2, "head_dim": 128},
        dtypes={
            "qkv": "bfloat16",
            "raw_g": "bfloat16",
            "raw_beta": "bfloat16",
            "a_log": "float32",
            "g_bias": "float32",
            "state_cache": "float32",
            "state_indices": "int32",
            "cu_seqlens": "int32",
            "out": "bfloat16",
        },
        attrs={},
        layout_variant_name="strided_beta",
    ),
    # and with its prefix-cache snapshots (the mamba radix cache's extra buffer)
    PointSpec(
        contract_id="kimi_k3_sgl_kda_prefill_track@1.0",
        axes={"n_tokens": 70, "n_seqs": 2, "n_offsets": 3, "n_slots": 4, "n_heads": 2, "head_dim": 128},
        dtypes={
            "qkv": "bfloat16",
            "raw_g": "bfloat16",
            "raw_beta": "bfloat16",
            "a_log": "float32",
            "g_bias": "float32",
            "state_cache": "float32",
            "state_indices": "int32",
            "cu_seqlens": "int32",
            "track_chunk_idx": "int32",
            "track_state": "float32",
            "out": "bfloat16",
        },
        attrs={},
        layout_variant_name="strided_beta",
    ),
)
# test_backend_matches_reference's: aiter runs Kimi-K3's latent MoE only at the expert shapes it has
# tuned (kimik3_a8w4_tuned_fmoe.csv), any other on a CK build that has no SiTU
BACKEND_POINTS: tuple[PointSpec, ...] = tuple(
    point.model_copy(update={"axes": {**point.axes, "latent_dim": 3584, "n_routed": 896, "inter_dim": 384}})
    if point.contract_id == "kimi_k3_latent_moe@1.0"
    else point
    for point in SMALL_POINTS
    # shortcut: the shuffled linear's baseline is the BMM of the nightly's aiter, which sglang-test's 0.5.23 image
    # does not ship; check it here once stack.json's sglang image is a build that runs wo_a on it
    if (point.contract_id, point.layout_variant_name) != ("deepseekv41_mxfp8_linear@1.0", "shuffled_16x16")
)
# whose baseline runs only on gfx950
GFX950_CONTRACT_IDS = frozenset(
    {
        "add_attn_res@1.0",
        "attn_res@1.0",
        "deepseek_v2_fp8_moe@1.0",
        "deepseek_v2_mxfp4_moe@1.0",
        "deepseekv41_mxfp8_linear@1.0",
        "deepseekv41_sparse_mla@1.0",
        "dsa_indexer_key_prepare@1.0",
        "dsa_indexer_prepare@1.0",
        "dsa_sparse_mla_decode@1.0",
        "dsa_sparse_mla_prefill@1.0",
        "dsa_topk_transform@1.0",
        "gdn_prefill_group_fp8_quant@1.0",
        "gdn_prefill@1.0",
        "kimi_k3_latent_moe@1.0",
        "kimi_k3_mla_decode@1.0",
        "kimi_k3_mla_prefill_gate@1.0",
        "kimi_k3_mla_vc_output_gate@1.0",
        "minimax_m2_fp8_moe@1.0",
        "minimax_m2_mxfp4_moe@1.0",
        "qwen2_moe_fp8_experts@1.0",
        "qwen2_moe_fp8_router_experts@1.0",
        "qwen2_moe_mxfp4_moe@1.0",
        "qwen2_moe_mxfp4_router_experts@1.0",
        "qwen2_moe_router@1.0",
        "sparse_mla_verify@1.0",
        "qwen3_moe_fp8_moe@1.0",
        "gdn_decode_group_fp8_quant@1.0",
        "qwen3_next_gdn_prefill_group_fp8_quant@1.0",
        "qwen3_next_gdn_decode_group_fp8_quant@1.0",
        "gated_attention_decode_group_fp8_quant@1.0",
        "qwen3_next_gated_attention_decode_group_fp8_quant@1.0",
        "gated_attention_decode@1.0",
        "gated_attention_prefill_group_fp8_quant@1.0",
        "gated_attention_prefill@1.0",
        "mla_qkv_a_norm@1.0",
        "kda_chain_verify_ring@1.0",
        "deepseek_v4_router@1.0",
    }
)
