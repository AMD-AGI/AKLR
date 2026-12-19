# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Ergo on ROCm (vLLM's ``models/ergo/amd``) with DSpark speculation."""

from aklr.plugins.vllm.models.ergo import (
    attn_proj_prefill,
    attn_wo,
    aux_once,
    boundary_router,
    boundary_rows,
    context_kv,
    draft_attn_g,
    draft_cache_shard,
    draft_context_kv,
    draft_fc_shard,
    draft_front,
    draft_layers,
    draft_mlp,
    input_prep,
    lm_head_rows,
    markov_bias,
    qkv_insert,
    routed_experts,
    routed_experts_bf16,
    spec_counts,
    verify_fp8kv,
    verify_greedy,
)

__all__ = [
    "attn_proj_prefill",
    "attn_wo",
    "aux_once",
    "boundary_router",
    "boundary_rows",
    "context_kv",
    "draft_attn_g",
    "draft_cache_shard",
    "draft_context_kv",
    "draft_fc_shard",
    "draft_front",
    "draft_layers",
    "draft_mlp",
    "input_prep",
    "lm_head_rows",
    "markov_bias",
    "qkv_insert",
    "routed_experts",
    "routed_experts_bf16",
    "spec_counts",
    "verify_fp8kv",
    "verify_greedy",
]
