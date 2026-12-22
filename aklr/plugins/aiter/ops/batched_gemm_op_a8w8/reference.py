# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.operator import Reference
from aklr.core.operator.criteria import BF16_SNR, FP32_TOLERANCE, Criterion


def _unshuffle(weight: torch.Tensor) -> torch.Tensor:
    groups, n, k = weight.shape
    tiles = weight.reshape(groups, n // 16, k // 32, 2, 16, 16)
    return tiles.permute(0, 1, 4, 2, 3, 5).reshape(groups, n, k)


def _dequantize(values: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Expand E8M0 scales over their blocks without materializing a full scale tensor."""
    batch, rows, cols = values.shape
    if rows == 0:
        return values.float()
    _, row_blocks, col_blocks = scales.shape
    blocks = values.float().reshape(batch, row_blocks, rows // row_blocks, col_blocks, cols // col_blocks)
    factors = scales.view(torch.float8_e8m0fnu).float()
    return (blocks * factors[:, :, None, :, None]).reshape(values.shape)


class BatchedGemmA8W8MxscaleReference(Reference):
    """Dequantize both operands and accumulate each group's product in float32."""

    preshuffled = False
    criteria: dict[str, dict[torch.dtype, Criterion]] = {
        "out": {torch.bfloat16: BF16_SNR, torch.float32: FP32_TOLERANCE}
    }

    def run(
        self,
        x: torch.Tensor,
        wo_a: torch.Tensor,
        x_scale: torch.Tensor,
        w_scale: torch.Tensor,
        dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        weight = _unshuffle(wo_a) if self.preshuffled else wo_a
        a = _dequantize(x, x_scale)
        b = _dequantize(weight, w_scale)
        return torch.einsum("mgk,gnk->mgn", a, b).to(dtype).contiguous()


class BatchedGemmA8W8MxscaleBpreshuffleReference(BatchedGemmA8W8MxscaleReference):
    """Restore the logical weight rows before applying their scales."""

    preshuffled = True
