# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""DeepSeek-V4-Pro's decode monokernel (RFC #43949) on gfx950 at TP8: SGLang's own forward for a routed
DSpark verify step, with the glue pieces (``glue/``) fusing its small kernels. ``spec`` is the spec,
``draft`` the DSpark draft's, ``glue`` the pieces and ``gfx950`` their kernels (HIP, built by SGLang's JIT, and
one FlyDSL GEMM)."""

# DeepSeek-V4-Pro's shapes, routing and activation, which the kernels are built for
HF_CONFIG = dict(
    hidden_size=7168,
    num_attention_heads=128,
    head_dim=512,
    qk_rope_head_dim=64,
    q_lora_rank=1536,
    o_lora_rank=1024,
    o_groups=16,
    n_routed_experts=384,
    num_experts_per_tok=6,
    n_shared_experts=1,
    moe_intermediate_size=3072,
    scoring_func="sqrtsoftplus",
    topk_method="noaux_tc",
    norm_topk_prob=True,
    hidden_act="silu",
    hc_mult=4,
    index_n_heads=64,
    index_head_dim=128,
    index_topk=1024,
    sliding_window=128,
    num_hash_layers=3,
)
