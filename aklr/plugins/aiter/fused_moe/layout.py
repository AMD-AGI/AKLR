# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

SILU = 0
SWIGLU = 2
SITUV2 = 3
RELU2 = 5
PER_1X32 = 3
SWIGLU_BF16_ROWS = 256
SWIGLU_LIMIT = 7.0


def flat_scales(activation: int, gate_mode: str) -> bool:
    """The 64-byte tiles use one scale matrix spanning all local experts."""
    return activation == SITUV2 or gate_mode == "interleave"


def unshuffle_weight(packed: torch.Tensor, flat: bool, gate_up: bool) -> torch.Tensor:
    """Restore an expert's rows of packed pairs, gate rows before up rows."""
    data = packed.view(torch.uint8)
    rows, cols = data.shape
    if gate_up:
        return data.view(rows // 32, 2, cols // 64, 4, 16, 16).permute(1, 0, 4, 2, 3, 5).reshape(rows, cols)
    tile = 64 if flat else 32
    return data.view(rows // 16, cols // tile, tile // 16, 16, 16).permute(0, 3, 1, 2, 4).reshape(rows, cols)


def unshuffle_scale(scales: torch.Tensor, gate_up: bool) -> torch.Tensor:
    """Restore an expert's E8M0 bytes, including the padded columns."""
    data = scales.view(torch.uint8)
    rows, cols = data.shape
    tiles = data.view(rows // 32, cols // 8, 4, 16, 2, 2)
    order = (5, 0, 3, 1, 4, 2) if gate_up else (0, 5, 3, 1, 4, 2)
    return tiles.permute(order).reshape(rows, cols)
