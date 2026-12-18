# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import json
from pathlib import Path
from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, RangeValue, ScalarValue, Workload

BLOCK = 128
TILE = 16
FP8 = torch.float8_e4m3fnuz
# a token's routed experts' logits are drawn in this span and the others' are 0: no rounding changes a route
ROUTE_LOGITS = (2.5, 4.5)


class Glm53MoEFp8Initializer(Initializer):
    """A layer's weights, the same for every point of a workload, and hidden states in bf16 at each point.

    The points are the workload's own sizes if fixed in full. Else they are the fixed sizes with each point
    of its traces: files beside this one that give the axes written as ranges, such as
    [{"m": 17}, {"m": 25}].

    The gate's weight is N(0, 0.02) in bf16 and its bias 8 + N(0, 0.01), as the checkpoint's is a layer's
    offset with a narrow spread. An expert's weight is fp8 codes of N(0, 80), shuffled and marked as aiter's
    shuffle_weight leaves it, with a scale per block that makes its values N(0, 1 / fan-in) times 0.5 to 2.
    Hidden states are N(0, 1) but for their part in the gate's rows' span, which gives each token top_k
    experts of its own draw (ROUTE_LOGITS), routes with a margin no rounding crosses.
    """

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
                weights = _weights(sizes, generator)
                gate = weights["gate_weight"].float()
                onto = torch.linalg.solve(
                    gate @ gate.T, gate
                )  # turns logits into hidden states that have them
            hidden_states = _routed_rows(sizes["m"], gate, onto, scalars["top_k"], generator)
            groups.append({"hidden_states": hidden_states} | weights | scalars)
        return groups


def _weights(sizes: dict[str, int], generator: torch.Generator) -> dict[str, torch.Tensor]:
    n, k, e, g, i = (sizes[name] for name in ("n", "k", "e", "g", "i"))
    gate_weight = (torch.randn(n, k, generator=generator) * 0.02).to(torch.bfloat16)
    bias = 8 + 0.01 * torch.randn(n, generator=generator)
    w13, w13_scale = _fp8_weight(e, g, k, generator)
    w2, w2_scale = _fp8_weight(e, k, i, generator)
    return {
        "gate_weight": gate_weight,
        "e_score_correction_bias": bias,
        "w13_weight": w13,
        "w13_weight_scale_inv": w13_scale,
        "w2_weight": w2,
        "w2_weight_scale_inv": w2_scale,
    }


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


def _routed_rows(
    m: int, gate: torch.Tensor, onto: torch.Tensor, top_k: int, generator: torch.Generator
) -> torch.Tensor:
    """Hidden states [m, k] in bf16 whose logits by gate are drawn in ROUTE_LOGITS for top_k experts of
    each row's own, and 0 for the others.
    """
    n, k = gate.shape
    hidden_states = torch.randn(m, k, generator=generator)
    experts = torch.rand(m, n, generator=generator).topk(top_k, dim=-1).indices
    least, most = ROUTE_LOGITS
    drawn = least + (most - least) * torch.rand(m, top_k, generator=generator)
    logits = torch.zeros(m, n).scatter_(1, experts, drawn)
    return (hidden_states - (hidden_states @ gate.T - logits) @ onto).to(torch.bfloat16)
