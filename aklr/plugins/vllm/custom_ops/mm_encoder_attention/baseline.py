# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import functools
from typing import Any

import torch

from aklr.core.operator import Baseline


@functools.cache
def _attention(heads: int, width: int, scale: float, kv_heads: int) -> tuple[Any, Any]:
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.attention.mm_encoder_attention import MMEncoderAttention

    with set_current_vllm_config(VllmConfig()):
        default = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.bfloat16)
            layer = MMEncoderAttention(heads, width, scale, kv_heads)
        finally:
            torch.set_default_dtype(default)
    return layer, MMEncoderAttention.forward_cuda


class AttentionBaseline(Baseline):
    """Use the engine's default ROCm vision attention backend for bf16."""

    def run(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        num_heads: int,
        num_kv_heads: int,
        head_size: int,
        scale: float,
        fp8_enabled: bool,
        *args: Any,
        **kwargs: Any,
    ) -> torch.Tensor:
        layer, forward = _attention(num_heads, head_size, scale, num_kv_heads)
        return forward(layer, query, key, value)
