# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3 on ROCm (vLLM's ``models/kimi_k3/amd``), whose forward vLLM runs uncompiled under
full CUDA graphs."""

from aklr.plugins.vllm.models.kimi_k3 import (
    attn_res,
    dsa_attention,
    dsa_combine,
    dsa_dcp_select,
    dsa_front,
    dsa_indexer_kv,
    dsa_sparse_mla,
    dsa_token_shard,
    dsa_topk_merge,
    dsa_topk_select,
    kda_core,
    kda_decode,
    kda_pre,
    kda_prefill,
    kda_spec_fused,
    kda_spec_meta,
    latent_moe,
    latent_moe_front,
    latent_up_proj,
    layer_post,
    mla_dcp_combine,
    mla_front,
    mla_page_indices,
    prefill_ar,
)

__all__ = [
    "attn_res",
    "dsa_attention",
    "dsa_combine",
    "dsa_dcp_select",
    "dsa_front",
    "dsa_indexer_kv",
    "dsa_sparse_mla",
    "dsa_token_shard",
    "dsa_topk_merge",
    "dsa_topk_select",
    "kda_core",
    "kda_decode",
    "kda_pre",
    "kda_prefill",
    "kda_spec_fused",
    "kda_spec_meta",
    "latent_moe",
    "latent_moe_front",
    "latent_up_proj",
    "layer_post",
    "mla_dcp_combine",
    "mla_front",
    "mla_page_indices",
    "prefill_ar",
]
