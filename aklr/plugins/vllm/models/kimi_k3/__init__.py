# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3 on ROCm (vLLM's ``models/kimi_k3/amd``), whose forward vLLM runs uncompiled under
full CUDA graphs."""

from aklr.plugins.vllm.models.kimi_k3 import (
    attn_res,
    dcp_topk_merge,
    dsa_back,
    dsa_mid,
    dsa_pre,
    dsa_prologue,
    fp4_indexer_decode_prep,
    indexer_decode_meta,
    kda_core,
    kda_decode,
    kda_pre,
    kda_prefill,
    kda_spec_meta,
    latent_moe,
    latent_moe_front,
    latent_up_proj,
    layer_post,
    mla_front,
    prefill_ar,
)

__all__ = [
    "attn_res",
    "dcp_topk_merge",
    "dsa_back",
    "dsa_mid",
    "dsa_pre",
    "dsa_prologue",
    "fp4_indexer_decode_prep",
    "indexer_decode_meta",
    "kda_core",
    "kda_decode",
    "kda_pre",
    "kda_prefill",
    "kda_spec_meta",
    "latent_moe",
    "latent_moe_front",
    "latent_up_proj",
    "layer_post",
    "mla_front",
    "prefill_ar",
]
