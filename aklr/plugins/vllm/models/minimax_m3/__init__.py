# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""MiniMax-M3 on ROCm (vLLM's ``models/minimax_m3/amd``), whose forward vLLM runs uncompiled under breakable CUDA
graphs."""

from aklr.plugins.vllm.models.minimax_m3 import (
    attn_ar_norm,
    glue_front,
    moe_half,
    moe_half384,
    moe_wide,
    msa,
    post_moe,
    prefill_ar,
)

__all__ = [
    "attn_ar_norm",
    "block_sparse_moe",
    "glue_front",
    "moe_half",
    "moe_half384",
    "moe_wide",
    "msa",
    "post_moe",
    "prefill_ar",
]
