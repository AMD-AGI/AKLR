# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.operator import Baseline


class PerGroupQuantBaseline(Baseline):
    """Run aiter's HIP quantizer for the requested scale format."""

    def run(
        self,
        x: torch.Tensor,
        scale: torch.Tensor | None = None,
        quant_dtype: torch.dtype | None = None,
        group_size: int = 128,
        transpose_scale: bool = False,
        num_rows: torch.Tensor | None = None,
        num_rows_factor: int = 1,
        scale_type: torch.dtype | None = None,
        scale_layout_m32k4: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from aiter.ops.quant import per_1x32_mx_quant_hip, per_group_quant_hip

        # per_1x32_mx_quant_hip pads the scales it shuffles, so only row-major ones go through it.
        if group_size == 32 and scale_type == torch.float8_e8m0fnu and not transpose_scale:
            return per_1x32_mx_quant_hip(
                x,
                scale=scale,
                quant_dtype=quant_dtype,
                shuffle=False,
                num_rows=num_rows,
                num_rows_factor=num_rows_factor,
                scale_type=scale_type,
                scale_layout_m32k4=scale_layout_m32k4,
            )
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
