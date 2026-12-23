# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch
from vllm.model_executor.layers.attention.mm_encoder_attention import MMEncoderAttention

from aklr.core.runtime import dispatcher
from aklr.plugins.vllm.custom_ops import vllm_custom_op
from aklr.plugins.vllm.custom_ops.mm_encoder_attention import operator


@vllm_custom_op(
    target="vllm.model_executor.layers.attention.mm_encoder_attention.MMEncoderAttention", version="==0.35.0"
)
class AklrMMEncoderAttention(MMEncoderAttention):  # type: ignore[misc]  # vLLM is absent at lint time
    """Serve dense vision attention while preserving the original backend for packed sequences."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)

        def original(
            query: torch.Tensor,
            key: torch.Tensor,
            value: torch.Tensor,
            num_heads: int,
            num_kv_heads: int,
            head_size: int,
            scale: float,
            fp8_enabled: bool,
            cu_seqlens: torch.Tensor | None = None,
            max_seqlen: torch.Tensor | None = None,
            sequence_lengths: torch.Tensor | None = None,
        ) -> torch.Tensor:
            return MMEncoderAttention.forward_cuda(
                self, query, key, value, cu_seqlens, max_seqlen, sequence_lengths
            )

        self._dispatch = dispatcher(operator.MMEncoderAttention, fallback=original)

    def forward_cuda(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        cu_seqlens: torch.Tensor | None = None,
        max_seqlen: torch.Tensor | None = None,
        sequence_lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self._dispatch(
            query,
            key,
            value,
            self.num_heads,
            self.num_kv_heads,
            self.head_size,
            self.scale,
            self.fp8_enabled,
            cu_seqlens,
            max_seqlen,
            sequence_lengths,
        )
