# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.operator import Baseline


class PerTokenQuantBaseline(Baseline):
    """aiter's pertoken_quant."""

    def run(
        self,
        x: torch.Tensor,
        scale: torch.Tensor | None = None,
        x_scale: torch.Tensor | None = None,
        scale_dtype: torch.dtype = torch.float32,
        quant_dtype: torch.dtype = torch.int8,
        dtypeMax: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from aiter.ops.quant import pertoken_quant  # on use: AKLR also loads without aiter

        return pertoken_quant(x, scale, x_scale, scale_dtype, quant_dtype, dtypeMax)
