# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3 (MXFP4 experts) on gfx950: the spec in ``spec.py``, the layer ops in this package."""

# Kimi-K3's shapes and routing, which the kernels build in: its text config's values
HF_CONFIG = dict(
    hidden_size=7168,
    num_attention_heads=96,
    v_head_dim=128,
    kv_lora_rank=512,
    qk_rope_head_dim=64,
    routed_expert_hidden_size=3584,
    latent_moe_use_norm=True,
    num_experts=896,
    num_experts_per_token=16,
    num_expert_group=1,
    topk_group=1,
    num_shared_experts=2,
    moe_intermediate_size=3072,
    moe_router_activation_func="sigmoid",
    moe_renormalize=True,
    routed_scaling_factor=1.0,
    first_k_dense_replace=1,
    moe_layer_freq=1,
    hidden_act="situ",
    activation_situ_beta=4.0,
    activation_situ_linear_beta=25.0,
    attn_res_block_size=12,
    rms_norm_eps=1e-5,
)

# Kimi-K3's monokernel is on for a server started without --enable-amd-monokernel (``monokernels/flag.py``): the
# model type SGLang keys the spec by where its registry has model types, and the function that says, before the
# flag is resolved on, what the spec would refuse the server for after the load
ON_WITHOUT_FLAG = {
    "model_type": "kimi_k3",
    "reasons": "aklr.plugins.sglang.monokernels.kimik3.spec:without_flag_reasons",
}
