# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Muse Spark (Quark MXFP4 experts) on gfx950 at TP8: the spec in ``spec.py``, the layer op in this package."""

# Muse Spark's text config (config.json, text_config), which the kernel builds in
HF_CONFIG = dict(
    hidden_size=8192,
    num_hidden_layers=62,
    num_attention_heads=128,
    num_key_value_heads=16,
    head_dim=64,
    num_local_experts=256,
    num_experts_per_tok=8,
    num_shared_experts=0,
    moe_hidden_size=4096,
    moe_intermediate_size=4096,
    routed_scaling_factor=1.0,
    output_multiplier=0.17677669529663687,
    rms_norm_eps=1e-5,
    post_norm_eps=1e-8,
    residual_gate_temperature=0.3,
    qk_scale_factor=5.4730064863875,
    sliding_window=2048,
)
# attention TP and expert EP: the kernel shards both over 8 ranks
TP = 8
# DFlash verifies 8 rows a request: the op's rows are its multiples
DRAFT_TOKENS = 8
