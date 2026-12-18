# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import json
import math
from pathlib import Path
from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, RangeValue, ScalarValue, Workload

BLOCK = 128
TILE = 16
GROUP = 32
FP8 = torch.float8_e4m3fnuz
FP4X2 = torch.float4_e2m1fn_x2
E8M0_BIAS = 127
# A token's last expert in and first expert out differ by this much at least, in score plus bias. Two right
# implementations may pick differently where the two differ by less than their rounding, about 1e-6.
MARGIN = 1e-4


class _Glm53MoEInitializer(Initializer):
    """A layer's weights, the same for every point of a workload, and hidden states as N(0, 1) in bf16 at
    each point.

    The points are the workload's own sizes if fixed in full. Else they are the fixed sizes with each point
    of its traces: files beside this one that give the axes written as ranges, such as
    [{"m": 17}, {"m": 25}].

    The gate's weight is N(0, 0.02) in bf16 and its bias 8 + N(0, 0.01), as the checkpoint's is a layer's
    offset with a narrow spread. The experts' weights are a subclass's. A row of hidden states is drawn
    again until its experts are clear by MARGIN.
    """

    def experts(self, sizes: dict[str, int], generator: torch.Generator) -> dict[str, torch.Tensor]:
        """The experts' weights and scales of a layer of these sizes, by the operator's names."""
        raise NotImplementedError

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        fixed = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
        ranges = {name for name, value in workload.axes.items() if isinstance(value, RangeValue)}
        points = []
        for trace in workload.traces:
            for point in json.loads((Path(__file__).parent / trace).read_text()):
                if set(point) != ranges:
                    raise ValueError(
                        f"{trace}: {point} names {sorted(point)}, not the ranges' axes {sorted(ranges)}"
                    )
                points.append(fixed | point)
        scalars = {
            name: value.value for name, value in workload.inputs.items() if isinstance(value, ScalarValue)
        }
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        groups = []
        weights: dict[str, torch.Tensor] = {}
        for sizes in points or [fixed]:  # no trace: fixed in full, which Operator.workload_from_json sees to
            if not weights:  # every point has the sizes of the weights fixed, the tokens alone in a range
                weights = _gate(sizes, generator) | self.experts(sizes, generator)
            hidden_states = _clear_rows(sizes["m"], weights, scalars["top_k"], generator)
            groups.append({"hidden_states": hidden_states} | weights | scalars)
        return groups


class Glm53MoEFp8Initializer(_Glm53MoEInitializer):
    """An expert's weight is fp8 codes of N(0, 80), shuffled and marked as aiter's shuffle_weight leaves
    it, with a scale per block that makes its values N(0, 1 / fan-in) times 0.5 to 2.
    """

    def experts(self, sizes: dict[str, int], generator: torch.Generator) -> dict[str, torch.Tensor]:
        k, e, g, i = (sizes[name] for name in ("k", "e", "g", "i"))
        w13, w13_scale = _fp8_weight(e, g, k, generator)
        w2, w2_scale = _fp8_weight(e, k, i, generator)
        return {
            "w13_weight": w13,
            "w13_weight_scale_inv": w13_scale,
            "w2_weight": w2,
            "w2_weight_scale_inv": w2_scale,
        }


class Glm53MoEMxfp4Initializer(_Glm53MoEInitializer):
    """An expert's weight is fp4 codes drawn evenly of the 16, two a byte, shuffled and marked as aiter's
    shuffle_weight leaves it, with an e8m0 scale per 32 columns, in the order of aiter's e8m0_shuffle, that
    gives its values the spread of N(0, 1 / fan-in), times 0.5 to 2 by powers of two.
    """

    def experts(self, sizes: dict[str, int], generator: torch.Generator) -> dict[str, torch.Tensor]:
        k, e, g = (sizes[name] for name in ("k", "e", "g"))
        w13, w13_scale = _mxfp4_weight(e, g, k, generator)
        w2, w2_scale = _mxfp4_weight(e, k, g // 2, generator)
        return {
            "w13_weight": w13,
            "w13_weight_scale": w13_scale,
            "w2_weight": w2,
            "w2_weight_scale": w2_scale,
        }


def _gate(sizes: dict[str, int], generator: torch.Generator) -> dict[str, torch.Tensor]:
    n, k = sizes["n"], sizes["k"]
    gate_weight = (torch.randn(n, k, generator=generator) * 0.02).to(torch.bfloat16)
    bias = 8 + 0.01 * torch.randn(n, generator=generator)
    return {"gate_weight": gate_weight, "e_score_correction_bias": bias}


def _fp8_weight(
    experts: int, rows: int, cols: int, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    largest = torch.finfo(FP8).max
    codes = (torch.randn(experts, rows, cols, generator=generator) * 80).clamp(-largest, largest).to(FP8)
    tiles = codes.reshape(experts, rows // TILE, TILE, cols // TILE, TILE).permute(0, 1, 3, 2, 4)
    shuffled = tiles.reshape(experts, rows, cols).contiguous()
    shuffled.is_shuffled = True  # type: ignore[attr-defined]  # aiter's mark, not a field of a tensor
    spread = 2 ** (torch.rand(experts, rows // BLOCK, cols // BLOCK, generator=generator) * 2 - 1)
    return shuffled, spread / (80 * cols**0.5)


def _mxfp4_weight(
    experts: int, rows: int, cols: int, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    packed = torch.randint(256, (experts, rows, cols // 2), generator=generator, dtype=torch.uint8)
    tiles = packed.reshape(experts, rows // TILE, TILE, cols // 2 // TILE, TILE).permute(0, 1, 3, 2, 4)
    shuffled = tiles.reshape(experts, rows, cols // 2).contiguous().view(FP4X2)
    shuffled.is_shuffled = True  # type: ignore[attr-defined]  # aiter's mark, not a field of a tensor
    # codes drawn evenly have a root mean square of 2.9: at the exponent of 1 / (2.9 sqrt(fan-in)) the
    # values are of 1 / sqrt(fan-in), and the group's own of -1, 0 or 1 more makes that 0.5 to 2 times
    groups = cols // GROUP
    exponent = round(-math.log2(2.9 * cols**0.5))
    spread = torch.randint(-1, 2, (experts, rows, groups), generator=generator)
    scale = (E8M0_BIAS + exponent + spread).to(torch.uint8)
    # aiter's e8m0_shuffle, of all the experts' rows as one: 32 rows x 8 scales turned at a time
    bands = scale.reshape(experts * rows // 32, 2, 16, groups // 8, 2, 4).permute(0, 3, 5, 2, 4, 1)
    return shuffled, bands.reshape(experts, rows, groups).contiguous()


def _clear_rows(
    m: int, weights: dict[str, torch.Tensor], top_k: int, generator: torch.Generator
) -> torch.Tensor:
    gate_weight = weights["gate_weight"].double()
    bias = weights["e_score_correction_bias"].double()
    hidden_states = torch.randn(m, gate_weight.shape[1], generator=generator).to(torch.bfloat16)
    while True:
        biased = (hidden_states.double() @ gate_weight.T).sigmoid() + bias
        best = biased.topk(top_k + 1, dim=-1).values
        close = (best[:, -2] - best[:, -1]) < MARGIN
        if not close.any():
            return hidden_states
        again = torch.randn(int(close.sum()), gate_weight.shape[1], generator=generator)
        hidden_states[close] = again.to(torch.bfloat16)
