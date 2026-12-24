# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import math
from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, ScalarValue, Workload

TILE = 16
GROUP = 32
E8M0_BIAS = 127


class MuseSparkExpertsInitializer(Initializer):
    """Pooled rows and a norm weight as N(0, 1), a token's experts drawn evenly without a repeat, a mask of
    one GPU's block of the experts, and weights of fp4 codes drawn evenly, shuffled and marked as aiter's
    shuffle_weight leaves them, at scales in the order of its e8m0_shuffle that give their values the spread
    of N(0, 1 / fan-in), times 0.5 to 2 by powers of two.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        sizes = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        made = self.rows(sizes, generator) | routing(sizes, generator) | experts_weights(sizes, generator)
        scalars = {name: v.value for name, v in workload.inputs.items() if isinstance(v, ScalarValue)}
        return [{name: (made | scalars)[name] for name in self.definition.inputs}]

    def rows(self, sizes: dict[str, int], generator: torch.Generator) -> dict[str, torch.Tensor]:
        """The operator's inputs before the routing."""
        return {
            "hidden_states": torch.randn(sizes["m"], sizes["d"], generator=generator).to(torch.bfloat16),
            "norm_weight": torch.randn(sizes["d"], generator=generator).to(torch.bfloat16),
        }


class MuseSparkOwnedExpertsMxfp4Initializer(MuseSparkExpertsInitializer):
    """As MuseSparkExpertsInitializer, but for rows in MXFP4: fp4 codes drawn evenly, at scales that give them
    the magnitudes of a normalized row, 0.5 to 2 times by powers of two.
    """

    def rows(self, sizes: dict[str, int], generator: torch.Generator) -> dict[str, torch.Tensor]:
        shape = (sizes["m"], sizes["d_bytes"])
        spread = torch.randint(-2, 1, (sizes["m"], sizes["d_groups"]), generator=generator)
        return {
            "a1": torch.randint(256, shape, generator=generator, dtype=torch.uint8).view(
                torch.float4_e2m1fn_x2
            ),
            "a1_scale": (E8M0_BIAS + spread).to(torch.uint8).view(torch.float8_e8m0fnu),
        }


def routing(sizes: dict[str, int], generator: torch.Generator) -> dict[str, torch.Tensor]:
    experts, held = sizes["n"] - 1, sizes["e"]
    ids = torch.rand(sizes["m"], experts, generator=generator).argsort(dim=-1)[:, : sizes["r"]]
    gpu = int(torch.randint(experts // held, (1,), generator=generator))
    mask = torch.zeros(sizes["n"], dtype=torch.int32)
    mask[gpu * held : (gpu + 1) * held] = 1
    return {"topk_ids": ids.to(torch.int32).contiguous(), "expert_mask": mask}


def experts_weights(sizes: dict[str, int], generator: torch.Generator) -> dict[str, torch.Tensor]:
    w1, w1_scale = _mxfp4_weight(sizes["e"], sizes["g"], sizes["d"], generator)
    w2, w2_scale = _mxfp4_weight(sizes["e"], sizes["d"], sizes["g"] // 2, generator)
    return {"w1": w1, "w1_scale": w1_scale, "w2": w2, "w2_scale": w2_scale}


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
