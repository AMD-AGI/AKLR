# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import json
import math
from pathlib import Path
from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, RangeValue, Scalar, ScalarValue, Workload
from aklr.plugins.sglang.models.minimax_m2.moe.reference import BLOCK, FP8_DTYPE, GROUP, TILE

FP4_MIDPOINTS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)  # between e2m1's magnitudes, a code's below it
# a token's routed experts' logits are drawn in this span and the others' are 0: no rounding changes a route
ROUTE_LOGITS = (2.5, 4.5)


class _MiniMaxM2MoEInitializer(Initializer):
    """A layer's weights, the same for every point of a workload, and hidden states in bf16 at each point.

    The points are the workload's own if fixed in full. Else they are what is fixed with each point of its
    traces: files beside this one that give what is left open, the axes written as ranges and the inputs
    not written, such as [{"m": 17, "expert_offset": 64}, {"m": 25, "expert_offset": 128}].

    The gate's weight is N(0, 0.02) in float32 and its bias N(0, 0.01). Hidden states are N(0, 1) but for
    their part in the gate's rows' span, which gives each token top_k experts of its own draw
    (ROUTE_LOGITS), routes with a margin no rounding crosses. The experts' weights are the format's
    (_experts).
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        fixed: dict[str, Any] = {}
        for name, value in (workload.axes | workload.inputs).items():
            if isinstance(value, FixedValue):
                fixed[name] = value.size
            elif isinstance(value, ScalarValue):
                fixed[name] = value.value
        left_open = {name for name, value in workload.axes.items() if isinstance(value, RangeValue)}
        left_open |= set(self.definition.inputs) - set(workload.inputs)
        points = []
        for trace in workload.traces:
            for point in json.loads((Path(__file__).parent / trace).read_text()):
                if set(point) != left_open:
                    raise ValueError(
                        f"{trace}: {point} names {sorted(point)}, not what is left open, {sorted(left_open)}"
                    )
                points.append(fixed | point)
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        points = points or [fixed]  # no trace: fixed in full, which Operator.workload_from_json sees to
        n, k = points[0]["n"], points[0]["k"]  # the tokens and expert_offset alone are left open
        gate = torch.randn(n, k, generator=generator) * 0.02
        weights = {"gate_weight": gate, "e_score_correction_bias": 0.01 * torch.randn(n, generator=generator)}
        weights |= self._experts(points[0], generator)
        onto = torch.linalg.solve(gate @ gate.T, gate)  # turns logits into hidden states that have them
        scalars = [name for name, arg in self.definition.inputs.items() if isinstance(arg, Scalar)]
        return [
            {"hidden_states": _routed_rows(point["m"], gate, onto, point["top_k"], generator)}
            | weights
            | {name: point[name] for name in scalars}
            for point in points
        ]

    def _experts(self, point: dict[str, Any], generator: torch.Generator) -> dict[str, torch.Tensor]:
        """The experts' weights and scales, as the Operator names them."""
        raise NotImplementedError


class MiniMaxM2MoEFp8Initializer(_MiniMaxM2MoEInitializer):
    """An expert's weight is fp8 codes of N(0, 80), shuffled and marked as aiter's shuffle_weight leaves it,
    with a scale per block that makes its values N(0, 1 / fan-in) times 0.5 to 2.
    """

    def _experts(self, point: dict[str, Any], generator: torch.Generator) -> dict[str, torch.Tensor]:
        e, g, k, i = (point[name] for name in ("e", "g", "k", "i"))
        w13, w13_scale = _fp8_weight(e, g, k, generator)
        w2, w2_scale = _fp8_weight(e, k, i, generator)
        return {
            "w13_weight": w13,
            "w13_weight_scale_inv": w13_scale,
            "w2_weight": w2,
            "w2_weight_scale_inv": w2_scale,
        }


class MiniMaxM2MoEMxfp4Initializer(_MiniMaxM2MoEInitializer):
    """An expert's weight is MXFP4 as sglang holds it for aiter: codes of N(0, 2) rounded to e2m1's values,
    two a byte, shuffled and marked as shuffle_weight leaves them; scale bytes, one per 32 values of a row, in
    e8m0_shuffle's order, that make the values N(0, 1 / fan-in) times 0.5 to 2.
    The last intermediate_pad of an expert's gate rows, up rows and down columns are 0, codes and scale
    bytes, as sglang's loader pads a GPU's share of a checkpoint.
    """

    def _experts(self, point: dict[str, Any], generator: torch.Generator) -> dict[str, torch.Tensor]:
        e, g, k, i = point["e"], point["g"], point["k"], point["g"] // 2
        kept = i - point["intermediate_pad"]
        w13, w13_scale = _mxfp4_weight(e, g, k, k, generator)
        w2, w2_scale = _mxfp4_weight(e, k, i, kept, generator)
        for padded in (w13.unflatten(1, (2, i)), w13_scale.unflatten(1, (2, i))):
            padded[:, :, kept:] = 0
        w2[:, :, kept // 2 :] = 0
        w2_scale[:, :, kept // GROUP :] = 0
        return {
            "w13_weight": _shuffled(w13),
            "w13_weight_scale": _shuffled_scale(w13_scale),
            "w2_weight": _shuffled(w2),
            "w2_weight_scale": _shuffled_scale(w2_scale),
        }


def _fp8_weight(
    experts: int, rows: int, cols: int, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    largest = torch.finfo(FP8_DTYPE).max
    values = torch.randn(experts, rows, cols, generator=generator) * 80
    codes = values.clamp(-largest, largest).to(FP8_DTYPE)
    spread = 2 ** (torch.rand(experts, rows // BLOCK, cols // BLOCK, generator=generator) * 2 - 1)
    return _shuffled(codes), spread / (80 * cols**0.5)


def _mxfp4_weight(
    experts: int, rows: int, cols: int, fan_in: int, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bytes [experts, rows, cols / 2] of two codes each, the lower four bits first, and scale bytes
    [experts, rows, cols / 32], row by row.
    """
    midpoints = torch.tensor(FP4_MIDPOINTS)
    packed = torch.empty(experts, rows, cols // 2, dtype=torch.uint8)
    for index in range(experts):  # an expert at a time: its values are float32
        values = torch.randn(rows, cols, generator=generator) * 2
        codes = (torch.bucketize(values.abs(), midpoints) + 8 * (values < 0)).to(torch.uint8)
        packed[index] = codes[:, 0::2] | codes[:, 1::2] << 4
    spread = torch.randint(-1, 2, (experts, rows, cols // GROUP), generator=generator)
    scale = 127 + round(math.log2(1 / (2 * fan_in**0.5))) + spread
    return packed, scale.to(torch.uint8)


def _shuffled_scale(scale: torch.Tensor) -> torch.Tensor:
    """Scale bytes [experts, rows, groups] as aiter's e8m0_shuffle leaves them."""
    experts, rows, groups = scale.shape
    tiles = scale.reshape(experts * rows // 32, 2, 16, groups // 8, 2, 4).permute(0, 3, 5, 2, 4, 1)
    return tiles.reshape(experts, rows, groups).contiguous()


def _shuffled(weight: torch.Tensor) -> torch.Tensor:
    """Weights [experts, rows, cols] as aiter's shuffle_weight leaves them, and marked as it marks them."""
    experts, rows, cols = weight.shape
    tiles = weight.reshape(experts, rows // TILE, TILE, cols // TILE, TILE).permute(0, 1, 3, 2, 4)
    out = tiles.reshape(experts, rows, cols).contiguous()
    out.is_shuffled = True  # type: ignore[attr-defined]  # aiter's mark, not a field of a tensor
    return out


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
