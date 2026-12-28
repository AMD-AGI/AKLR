# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import math
from typing import Any

import torch
import torch.distributed as dist

from aklr.core.operator import FixedValue, Initializer, ScalarValue, Workload

GROUP = 32
E8M0_BIAS = 127


class MuseSparkMoEBlockInitializer(Initializer):
    """Rows and norm weights N(0, 1), the router's, the pooler's and the unpooler's weights N(0, 1 / fan-in)
    and a bias N(0, 1 / 32), which has some experts taken more than others: the same on every rank.

    Each rank's experts are its own, the ranks holding them in blocks one after another: fp4 codes drawn
    evenly, shuffled and marked as aiter's shuffle_weight leaves them, at scales in the order of its
    e8m0_shuffle that give their values the spread of N(0, 1 / fan-in), times 0.5 to 2 by powers of two.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        sizes = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
        device, rank = torch.get_default_device(), dist.get_rank()
        draw = torch.Generator(device=device).manual_seed(seed)  # the same on every rank
        own = torch.Generator(device=device).manual_seed(seed + 1 + rank)
        m, h, d, held, experts = (sizes[name] for name in ("m", "h", "d", "e", "experts"))
        mask = torch.zeros(sizes["n"], dtype=torch.int32)
        mask[rank * held : (rank + 1) * held] = 1
        w1, w1_scale = _mxfp4_weight(held, sizes["g"], d, own)
        w2, w2_scale = _mxfp4_weight(held, d, sizes["g"] // 2, own)
        made = {
            "hidden_states": torch.randn(m, h, generator=draw).to(torch.bfloat16),
            "router_weight": torch.randn(experts, h, generator=draw) / h**0.5,
            "expert_bias": torch.randn(experts, generator=draw) / 32**0.5,
            "pooler_weight": (torch.randn(d, h, generator=draw) / h**0.5).to(torch.bfloat16),
            "w1": w1,
            "w1_scale": w1_scale,
            "w2": w2,
            "w2_scale": w2_scale,
            "pre_norm_weight": torch.randn(d, generator=draw).to(torch.bfloat16),
            "expert_mask": mask,
            "post_norm_weight": torch.randn(d, generator=draw).to(torch.bfloat16),
            "unpooler_weight": (torch.randn(h, d, generator=draw) / d**0.5).to(torch.bfloat16),
        }
        made |= {name: v.value for name, v in workload.inputs.items() if isinstance(v, ScalarValue)}
        return [{name: made[name] for name in self.definition.inputs}]


def _mxfp4_weight(
    experts: int, rows: int, cols: int, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    # drawn evenly, the bytes are as even in tiles as row by row: no shuffle is needed for the values
    weight = torch.randint(256, (experts, rows, cols // 2), generator=generator, dtype=torch.uint8)
    weight = weight.view(torch.float4_e2m1fn_x2)
    weight.is_shuffled = True  # type: ignore[attr-defined]  # aiter's mark, not a field of a tensor
    # codes drawn evenly have a root mean square of 2.9: at the exponent of 1 / (2.9 sqrt(fan-in)) the values
    # are of 1 / sqrt(fan-in), and the group's own of -1, 0 or 1 more makes that 0.5 to 2 times
    exponent = round(-math.log2(2.9 * cols**0.5))
    spread = torch.randint(-1, 2, (experts, rows, cols // GROUP), generator=generator)
    return weight, (E8M0_BIAS + exponent + spread).to(torch.uint8)
