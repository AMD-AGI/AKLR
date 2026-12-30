# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import json
import math
from pathlib import Path
from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, RangeValue, ScalarValue, TensorValue, Workload
from aklr.plugins.sglang.models.glm53.moe.reference import BLOCK, GROUP, TILE

E2M1_RMS = 2.93  # of MXFP4's 16 values, each as likely
# a token's routed experts' logits are drawn in this span and the others' are 0: no rounding changes a route
ROUTE_LOGITS = (2.5, 4.5)


class _Glm53MoEInitializer(Initializer):
    """A layer's weights, the same for every point of a workload, and hidden states in bf16 at each point.

    The points are the workload's own sizes if fixed in full. Else they are the fixed sizes with each point
    of its traces: files beside this one that give the axes written as ranges, such as
    [{"m": 17}, {"m": 25}].

    The gate's weight is N(0, 0.02) in bf16 and its bias 8 + N(0, 0.01), as the checkpoint's is a layer's
    offset with a narrow spread. The experts' weights are the format's (_experts). Hidden states are N(0, 1)
    but for their part in the gate's rows' span, which gives each token top_k experts of its own draw
    (ROUTE_LOGITS), routes with a margin no rounding crosses.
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
        dtypes = {
            name: value.dtype
            for name, value in workload.inputs.items()
            if isinstance(value, TensorValue) and value.dtype is not None
        }
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        points = points or [fixed]  # no trace: fixed in full, which Operator.workload_from_json sees to
        weights = self._weights(points[0], dtypes["w13_weight"], generator)  # the tokens alone are in a range
        gate = weights["gate_weight"].float()
        onto = torch.linalg.solve(gate @ gate.T, gate)  # turns logits into hidden states that have them
        return [
            {"hidden_states": _routed_rows(sizes["m"], gate, onto, scalars["top_k"], generator)}
            | weights
            | scalars
            for sizes in points
        ]

    def _weights(
        self, sizes: dict[str, int], dtype: torch.dtype, generator: torch.Generator
    ) -> dict[str, torch.Tensor]:
        n, k = sizes["n"], sizes["k"]
        gate_weight = (torch.randn(n, k, generator=generator) * 0.02).to(torch.bfloat16)
        bias = 8 + 0.01 * torch.randn(n, generator=generator)
        experts = self._experts(sizes["e"], sizes["g"], k, dtype, generator)
        return {"gate_weight": gate_weight, "e_score_correction_bias": bias} | experts

    def _experts(
        self, e: int, g: int, k: int, dtype: torch.dtype, generator: torch.Generator
    ) -> dict[str, torch.Tensor]:
        """The weights in dtype and the scales of e experts of g gate-up rows and k columns, as the Operator
        names them.
        """
        raise NotImplementedError


class Glm53MoEFp8Initializer(_Glm53MoEInitializer):
    """An expert's weight is fp8 codes of N(0, 80), shuffled and marked as aiter's shuffle_weight leaves it,
    with a scale per block that makes its values N(0, 1 / fan-in) times 0.5 to 2.
    """

    def _experts(
        self, e: int, g: int, k: int, dtype: torch.dtype, generator: torch.Generator
    ) -> dict[str, torch.Tensor]:
        w13, w13_scale = _fp8_weight(e, g, k, dtype, generator)
        w2, w2_scale = _fp8_weight(e, k, g // 2, dtype, generator)
        return {
            "w13_weight": w13,
            "w13_weight_scale_inv": w13_scale,
            "w2_weight": w2,
            "w2_weight_scale_inv": w2_scale,
        }


class Glm53MoEMxfp4Initializer(_Glm53MoEInitializer):
    """An expert's weight is random bytes, two MXFP4 values each, with an e8m0 scale per 32 values that makes
    them about 1 / sqrt(fan-in), half to twice it; both are drawn as sglang holds them after aiter's shuffles,
    and the weights marked so.
    """

    def _experts(
        self, e: int, g: int, k: int, dtype: torch.dtype, generator: torch.Generator
    ) -> dict[str, torch.Tensor]:
        w13, w13_scale = mxfp4_weight(e, g, k, dtype, generator)
        w2, w2_scale = mxfp4_weight(e, k, g // 2, dtype, generator)
        return {
            "w13_weight": w13,
            "w13_weight_scale": w13_scale,
            "w2_weight": w2,
            "w2_weight_scale": w2_scale,
        }


def _fp8_weight(
    experts: int, rows: int, cols: int, dtype: torch.dtype, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    largest = torch.finfo(dtype).max
    codes = torch.empty(experts, rows, cols, dtype=dtype)
    if torch.cuda.is_available():  # compiling ahead, without one, reads no values
        values = torch.randn(codes.shape, generator=generator) * 80
        codes.copy_(values.clamp(-largest, largest))
    tiles = codes.reshape(experts, rows // TILE, TILE, cols // TILE, TILE).permute(0, 1, 3, 2, 4)
    shuffled = tiles.reshape(experts, rows, cols).contiguous()
    shuffled.is_shuffled = True  # type: ignore[attr-defined]  # aiter's mark, not a field of a tensor
    spread = 2 ** (torch.rand(experts, rows // BLOCK, cols // BLOCK, generator=generator) * 2 - 1)
    return shuffled, spread / (80 * cols**0.5)


def mxfp4_weight(
    experts: int, rows: int, cols: int, dtype: torch.dtype, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    weight = torch.randint(0, 256, (experts, rows, cols // 2), generator=generator, dtype=dtype)
    weight.is_shuffled = True  # type: ignore[attr-defined]  # aiter's mark, not a field of a tensor
    exponent = 127 - round(math.log2(E2M1_RMS * cols**0.5))
    spread = torch.randint(-1, 2, (experts, rows, cols // GROUP), generator=generator)
    return weight, (exponent + spread).to(torch.uint8)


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
