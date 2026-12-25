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


class PerGroupQuantBaseline(Baseline):
    """aiter's per_group_quant_hip, which every caller of its op per_group_quant computes as."""

    def run(
        self,
        x: torch.Tensor,
        scale: torch.Tensor | None = None,
        quant_dtype: torch.dtype = torch.int8,
        group_size: int = 128,
        transpose_scale: bool = False,
        num_rows: torch.Tensor | None = None,
        num_rows_factor: int = 1,
        scale_type: torch.dtype = torch.float32,
        scale_layout_m32k4: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from aiter.ops.quant import per_group_quant_hip  # on use: AKLR also loads without aiter

        return per_group_quant_hip(
            x,
            scale,
            quant_dtype,
            group_size,
            transpose_scale,
            num_rows,
            num_rows_factor,
            scale_type,
            scale_layout_m32k4,
        )
