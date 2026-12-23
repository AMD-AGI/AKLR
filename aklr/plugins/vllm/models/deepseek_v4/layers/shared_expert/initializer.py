# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import math
from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, ScalarValue, TensorValue, Workload

BLOCK = 128
TILE = 16
# the spread of gate_up_proj's output over that of x: wide enough that the clamp at a swiglu_limit of 10
# takes about 1 in 7 of the up's values, so a kernel that leaves it out fails
GATE_UP_GAIN = 6.0


class DeepseekV4SharedExpertFp8Initializer(Initializer):
    """x as N(0, 1) in bfloat16, and each weight quantized as a DeepSeek-V4 checkpoint's are: values drawn
    as N(0, gain^2 / fan-in) times 2^u per 128 x 128 block, u uniform in [-1, 1], so the blocks' scales
    differ; then per block an e8m0 scale, the least power of two at which the block's largest magnitude
    fits the fp8, and the values over it rounded to the fp8. The gain is GATE_UP_GAIN for gate_up_proj, 1
    for down_proj. The scales are float32, as aiter's linear kernel widens them. One group, of a workload
    fixed in full without a trace.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        if workload.traces:
            raise NotImplementedError(f"{type(self).__name__} makes only a workload fixed in full")
        sizes = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
        dtypes = {
            name: value.dtype for name, value in workload.inputs.items() if isinstance(value, TensorValue)
        }
        swiglu_limit = workload.inputs["swiglu_limit"]
        if not isinstance(swiglu_limit, ScalarValue):
            raise ValueError(f"{workload.operator}: a workload writes swiglu_limit")
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        x = torch.randn(sizes["tokens"], sizes["hidden"], generator=generator).to(torch.bfloat16)
        gate_up_weight, gate_up_scale = _fp8_weight(
            sizes["gate_up"], sizes["hidden"], GATE_UP_GAIN, dtypes["gate_up_weight"], generator
        )
        down_weight, down_scale = _fp8_weight(
            sizes["hidden"], sizes["intermediate"], 1.0, dtypes["down_weight"], generator
        )
        return [
            {
                "x": x,
                "gate_up_weight": self.gate_up_layout(gate_up_weight),
                "gate_up_scale": gate_up_scale,
                "down_weight": down_weight,
                "down_scale": down_scale,
                "swiglu_limit": swiglu_limit.value,
            }
        ]

    def gate_up_layout(self, weight: torch.Tensor) -> torch.Tensor:
        """The gate-up weight as the layer holds it: row by row."""
        return weight


class DeepseekV4SharedExpertFp8PreshuffledInitializer(DeepseekV4SharedExpertFp8Initializer):
    """As DeepseekV4SharedExpertFp8Initializer, the gate-up weight in aiter's shuffle_weight layout
    (16, 16).
    """

    def gate_up_layout(self, weight: torch.Tensor) -> torch.Tensor:
        """In tiles of 16 x 16, a row of tiles after another, each tile row by row."""
        rows, columns = weight.shape
        tiles = weight.reshape(rows // TILE, TILE, columns // TILE, TILE).permute(0, 2, 1, 3)
        return tiles.reshape(rows, columns).contiguous()


def _fp8_weight(
    rows: int, columns: int, gain: float, fp8: torch.dtype | None, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """A weight's fp8 codes [rows, columns] and its float32 scale per 128 x 128 block."""
    if fp8 is None:
        raise ValueError("a workload writes the dtype of each weight")
    values = torch.randn(rows, columns, generator=generator) * (gain / math.sqrt(columns))
    spread = torch.exp2(torch.rand(rows // BLOCK, 1, columns // BLOCK, 1, generator=generator) * 2 - 1)
    blocks = values.reshape(rows // BLOCK, BLOCK, columns // BLOCK, BLOCK) * spread
    largest = blocks.abs().amax(dim=(1, 3))
    scale = torch.exp2(torch.ceil(torch.log2(largest / torch.finfo(fp8).max)))
    codes = (blocks / scale[:, None, :, None]).to(fp8).reshape(rows, columns)
    return codes, scale
