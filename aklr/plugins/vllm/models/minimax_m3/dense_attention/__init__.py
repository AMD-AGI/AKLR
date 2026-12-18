# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""MiniMax-M3's dense attention layers (vLLM's ``MiniMaxM3Attention``): the fused QK norm, RoPE and KV-cache insert,
then the paged causal attention."""

from aklr.plugins.vllm.models.minimax_m3.dense_attention.api import minimax_m3_dense_attention

__all__ = ["minimax_m3_dense_attention"]
