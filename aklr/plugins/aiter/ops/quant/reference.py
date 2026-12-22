# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.operator import EqualCriterion, Reference, ToleranceCriterion
from aklr.core.operator.criteria import FP32_TOLERANCE


def _transposed(scales: torch.Tensor, mx_tiles: bool) -> torch.Tensor:
    """Lay the scales out as aiter's transpose_scale does, keeping their (rows, groups) shape.

    The bytes are group-major, except with mx_tiles (E8M0 scales of groups of 32): those go in MX tiles
    of 32 rows by 8 groups, at aiter's mx_scale_shuffle_idx.
    """
    rows, groups = scales.shape
    if not mx_tiles:
        return scales.t().contiguous().view(rows, groups)
    row = torch.arange(rows, device=scales.device).unsqueeze(1)
    group = torch.arange(groups, device=scales.device)
    position = (
        row // 32 * groups * 32
        + group // 8 * 256
        + group % 4 * 64
        + row % 16 * 4
        + group % 8 // 4 * 2
        + row % 32 // 16
    )
    shuffled = torch.empty(rows * groups, dtype=scales.dtype, device=scales.device)
    shuffled[position.reshape(-1)] = scales.reshape(-1)
    return shuffled.view(rows, groups)


class PerGroupQuantReference(Reference):
    """Compute per-group scales in FP32, round the scaled activations to E4M3FN or truncate them to INT8,
    and order the scales as aiter's transpose_scale does.
    """

    criteria = {
        # Compare the quantized FP8 values themselves, not dequantized activations.
        "quantized": {
            torch.float8_e4m3fn: ToleranceCriterion(atol=0.1, rtol=0.1),
            # One step: a reciprocal computed another way moves values across an integer.
            torch.int8: ToleranceCriterion(atol=1, rtol=0),
        },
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
        rows, width = x.shape
        grouped = x.float().reshape(rows, width // group_size, group_size)
        maximum = grouped.abs().amax(-1).clamp_min(1e-10)
        if quant_dtype == torch.int8:
            scales = maximum * (1.0 / 127.0)
            # aiter truncates toward zero.
            quantized = (grouped * (1.0 / scales).unsqueeze(-1)).trunc().to(torch.int8).reshape_as(x)
            return quantized, scales
        scales = maximum * (1.0 / 448.0)
        e8m0 = scale_type == torch.float8_e8m0fnu
        if e8m0:
            bits = scales.view(torch.int32)
            exponent = (bits >> 23) + ((bits & 0x7FFFFF) != 0).to(torch.int32)
            rounded = (exponent << 23).view(torch.float32)
            values = grouped / rounded.unsqueeze(-1)
            scales = exponent.to(torch.uint8)
        else:
            # Rounding the reciprocal separately matters at FP8 ties.
            values = grouped * (1.0 / scales).unsqueeze(-1)
        if transpose_scale:
            scales = _transposed(scales, mx_tiles=e8m0 and group_size == 32)
        if e8m0:
            scales = scales.view(torch.float8_e8m0fnu)
        quantized = values.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).reshape_as(x)
        return quantized, scales
