# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import math

import torch

from aklr.core.operator import Criterion, Reference
from aklr.core.operator.criteria import BF16_SNR


class DeepseekV41AlignerReference(Reference):
    """The merge by indexing, then the projection in float32, rounded to bfloat16 once. It calls neither
    F.pad nor F.unfold.

    vLLM rounds w1's output and the GELU result to bfloat16 before the second projection.
    In the original double-precision comparison, individual errors reached 1.15 times BF16_TOLERANCE.
    Use SNR to measure the resulting accumulation error.
    """

    criteria: dict[str, dict[torch.dtype, Criterion]] = {"out": {torch.bfloat16: BF16_SNR}}

    def run(
        self,
        x: torch.Tensor,
        n_vit_h: int,
        n_vit_w: int,
        w1_weight: torch.Tensor,
        w1_bias: torch.Tensor,
        w2_weight: torch.Tensor,
        w2_bias: torch.Tensor,
        downsample_ratio: int,
    ) -> torch.Tensor:
        ratio, dim = downsample_ratio, x.shape[1]
        cell_rows, cell_columns = math.ceil(n_vit_h / ratio), math.ceil(n_vit_w / ratio)
        grid = x.new_zeros((cell_rows * ratio, cell_columns * ratio, dim), dtype=torch.float32)
        grid[:n_vit_h, :n_vit_w] = x.reshape(n_vit_h, n_vit_w, dim)
        # (cell row, row in the cell, cell column, column in the cell, channel) -> one row per cell
        cells = grid.reshape(cell_rows, ratio, cell_columns, ratio, dim).permute(0, 2, 4, 1, 3)
        merged = cells.reshape(cell_rows * cell_columns, dim * ratio**2)
        hidden = torch.nn.functional.gelu(merged @ w1_weight.float().T + w1_bias.float())
        return (hidden @ w2_weight.float().T + w2_bias.float()).to(x.dtype)
