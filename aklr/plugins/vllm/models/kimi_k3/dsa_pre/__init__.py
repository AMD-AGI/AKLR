# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""A Kimi-K3.1 DSA layer's head in one launch: the attention side's attention residual, the extended qkv_a
projection, the q and kv norms with the KV insert and the index key's LayerNorm, and the output gate's projection
(vLLM's ``KimiDecoderLayer.forward_attn_residual`` and ``KimiK3DSAMultiStreamMLAWrapper.forward``,
``models/kimi_k3/amd``)."""

from aklr.plugins.vllm.models.kimi_k3.dsa_pre.api import kimi_k3_dsa_pre

__all__ = ["kimi_k3_dsa_pre"]
