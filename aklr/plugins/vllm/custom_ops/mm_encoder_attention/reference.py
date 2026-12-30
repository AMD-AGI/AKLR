# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Reference
from aklr.core.operator.criteria import BF16_SNR


class AttentionReference(Reference):
    """Expand grouped heads explicitly and compute non-causal attention in float32."""

    criteria = {"out": {torch.bfloat16: BF16_SNR}}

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
        groups = num_heads // num_kv_heads
        keys = key.float().repeat_interleave(groups, dim=2)
        values = value.float().repeat_interleave(groups, dim=2)
        scores = torch.einsum("bthd,bshd->bhts", query.float(), keys) * scale
        out = torch.einsum("bhts,bshd->bthd", scores.softmax(-1), values)
        return out.to(query.dtype)
