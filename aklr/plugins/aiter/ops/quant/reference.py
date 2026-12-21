# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.operator import EqualCriterion, Reference, ToleranceCriterion
from aklr.core.operator.criteria import FP32_TOLERANCE


class PerGroupQuantReference(Reference):
    """Compute per-group scales in FP32 and round the scaled activations to E4M3FN."""

    criteria = {
        # Compare the quantized FP8 values themselves, not dequantized activations.
        "quantized": {torch.float8_e4m3fn: ToleranceCriterion(atol=0.1, rtol=0.1)},
        "scales": {torch.float32: FP32_TOLERANCE, torch.float8_e8m0fnu: EqualCriterion()},
    }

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
        grouped = x.float().reshape(x.shape[0], -1, group_size)
        maximum = grouped.abs().amax(-1).clamp_min(1e-10)
        scales = maximum * (1.0 / 448.0)
        if scale_type == torch.float8_e8m0fnu:
            bits = scales.view(torch.int32)
            exponent = (bits >> 23) + ((bits & 0x7FFFFF) != 0).to(torch.int32)
            rounded = (exponent << 23).view(torch.float32)
            values = grouped / rounded.unsqueeze(-1)
            scales = exponent.to(torch.uint8).view(torch.float8_e8m0fnu)
        else:
            # Rounding the reciprocal separately matters at FP8 ties.
            values = grouped * (1.0 / scales).unsqueeze(-1)
            if transpose_scale:
                # The public shape is still (rows, groups) over group-major bytes.
                scales = scales.t().contiguous().view_as(scales)
        quantized = values.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).reshape_as(x)
        return quantized, scales
