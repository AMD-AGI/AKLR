# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Baseline


class FusedRecurrentKdaBaseline(Baseline):
    """aiter's fused_recurrent_kda."""

    def run(self, beta: torch.Tensor, v: torch.Tensor, **inputs: Any) -> tuple[torch.Tensor, Any]:
        from aiter.ops.triton.attention.kda import (
            fused_recurrent_kda,
        )  # on use: AKLR also loads without aiter

        if beta.dim() == 3 and beta.shape[2] != v.shape[2]:  # a strength each value, its axes as one
            beta = beta.unflatten(2, v.shape[2:])
        return fused_recurrent_kda(beta=beta, v=v, **inputs)


class FusedRecurrentKdaPackedDecodeBaseline(Baseline):
    """aiter's fused_recurrent_kda_packed_decode."""

    def run(self, beta: torch.Tensor, g: torch.Tensor, **inputs: Any) -> torch.Tensor:
        # on use: AKLR also loads without aiter
        from aiter.ops.triton.attention.kda import fused_recurrent_kda_packed_decode

        if beta.dim() == 2 and beta.shape[1] != g.shape[1]:  # a strength each value, its axes as one
            beta = beta.unflatten(1, g.shape[1:])
        return fused_recurrent_kda_packed_decode(beta=beta, g=g, **inputs)
