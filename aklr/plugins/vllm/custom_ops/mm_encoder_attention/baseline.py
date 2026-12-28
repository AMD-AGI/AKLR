# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import functools
from contextlib import ExitStack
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
    """vLLM's MMEncoderAttention.forward_cuda on the bf16 backend a ROCm server with AITER on picks."""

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
        # on use: AKLR also loads without vLLM
        from vllm._aiter_ops import rocm_aiter_ops
        from vllm.utils.system_utils import set_env_var

        # vLLM caches what it reads: restore the environment, then refresh the cache
        with ExitStack() as stack:
            stack.callback(rocm_aiter_ops.refresh_env_variables)
            stack.enter_context(set_env_var("VLLM_ROCM_USE_AITER", "1"))
            rocm_aiter_ops.refresh_env_variables()
            layer, forward = _attention(num_heads, head_size, scale, num_kv_heads)
            return forward(layer, query, key, value)
