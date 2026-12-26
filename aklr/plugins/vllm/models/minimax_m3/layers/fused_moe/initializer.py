# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import math
from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, ScalarValue, Workload

GROUP = 32  # the columns an e8m0 scale covers
E8M0_BIAS = 127
FP4_RMS = 2.9  # of fp4 codes drawn evenly


class MiniMaxM3FusedMoEInitializer(Initializer):
    """Rows N(0, 1), a router N(0, 1 / fan-in), a bias N(0, 1 / 32), which puts some experts ahead as a served
    step's routes have them, and weights of random codes at scales that give them the spread of
    N(0, 1 / fan-in), times 0.5 to 2 by powers of two.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        sizes = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        h, n, i = sizes["h"], sizes["n"], 2 * sizes["i_bytes"]
        w1, w1_scale = _mxfp4_weight(sizes["e"], sizes["g"], h, generator)
        w2, w2_scale = _mxfp4_weight(sizes["e"], h, i, generator)
        made: dict[str, Any] = {
            "hidden_states": torch.randn(sizes["m"], h, generator=generator).to(torch.bfloat16),
            "router_weight": torch.randn(n, h, generator=generator) / h**0.5,
            "expert_bias": torch.randn(n, generator=generator) / 32**0.5,
            "w1": w1,
            "w1_scale": w1_scale,
            "w2": w2,
            "w2_scale": w2_scale,
        }
        return [made | {name: v.value for name, v in workload.inputs.items() if isinstance(v, ScalarValue)}]


def _mxfp4_weight(
    experts: int, rows: int, columns: int, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    # drawn evenly, the bytes are as even in tiles as row by row: no shuffle is needed for the values
    weight = torch.randint(256, (experts, rows, columns // 2), generator=generator, dtype=torch.uint8)
    weight = weight.view(torch.float4_e2m1fn_x2)
    weight.is_shuffled = True  # type: ignore[attr-defined]  # aiter's mark, not a field of a tensor
    return weight, _scales((experts, rows, columns // GROUP), FP4_RMS, columns, generator)


def _scales(
    shape: tuple[int, ...], codes_rms: float, fan_in: int, generator: torch.Generator
) -> torch.Tensor:
    """e8m0 bytes that give codes of this root mean square values about 1 / sqrt(fan_in), 0.5 to 2 times."""
    exponent = round(-math.log2(codes_rms * fan_in**0.5))
    return (E8M0_BIAS + exponent + torch.randint(-1, 2, shape, generator=generator)).to(torch.uint8)
