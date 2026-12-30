# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import math
from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, ScalarValue, Workload

BLOCK = 32
TILE = 16
# the spread of gate_up_proj's output over that of x: wide enough that the clamp at a swiglu_limit of 10
# takes about 1 in 7 of the up's values, so a kernel that leaves it out fails
GATE_UP_GAIN = 6.0


class DeepseekV41SharedExpertMxfp8Initializer(Initializer):
    """x as N(0, 1) in bfloat16, and each weight quantized as a DeepSeek-V4.1 checkpoint's are."""

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        if workload.traces:
            raise NotImplementedError(f"{type(self).__name__} makes only a workload fixed in full")
        sizes = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
        scalars = {
            name: value.value for name, value in workload.inputs.items() if isinstance(value, ScalarValue)
        }
        missing = {"gate_up_preshuffled", "down_preshuffled", "swiglu_limit"} - set(scalars)
        if missing:
            raise ValueError(f"{workload.operator}: a workload writes {sorted(missing)}")
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        x = torch.randn(sizes["tokens"], sizes["hidden"], generator=generator).to(torch.bfloat16)
        gate_up_weight, gate_up_scale = _mxfp8_weight(
            sizes["gate_up"], sizes["hidden"], GATE_UP_GAIN, scalars["gate_up_preshuffled"], generator
        )
        down_weight, down_scale = _mxfp8_weight(
            sizes["hidden"], sizes["intermediate"], 1.0, scalars["down_preshuffled"], generator
        )
        return [
            {
                "x": x,
                "gate_up_weight": gate_up_weight,
                "gate_up_scale": gate_up_scale,
                "gate_up_preshuffled": scalars["gate_up_preshuffled"],
                "down_weight": down_weight,
                "down_scale": down_scale,
                "down_preshuffled": scalars["down_preshuffled"],
                "swiglu_limit": scalars["swiglu_limit"],
            }
        ]


def _mxfp8_weight(
    rows: int, columns: int, gain: float, preshuffled: bool, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """A weight's fp8 codes, in aiter's 16 x 16 tiles where preshuffled, and its e8m0 exponents per block."""
    fp8 = torch.float8_e4m3fn
    values = torch.randn(rows, columns, generator=generator) * (gain / math.sqrt(columns))
    spread = torch.exp2(torch.rand(rows // BLOCK, 1, columns // BLOCK, 1, generator=generator) * 2 - 1)
    blocks = values.reshape(rows // BLOCK, BLOCK, columns // BLOCK, BLOCK) * spread
    exponent = torch.ceil(torch.log2(blocks.abs().amax(dim=(1, 3)) / torch.finfo(fp8).max))
    codes = (blocks / torch.exp2(exponent)[:, None, :, None]).to(fp8).reshape(rows, columns)
    if preshuffled:
        tiles = codes.reshape(rows // TILE, TILE, columns // TILE, TILE).permute(0, 2, 1, 3)
        codes = tiles.reshape(rows, columns).contiguous()
    return codes, (exponent + 127).to(torch.uint8)
