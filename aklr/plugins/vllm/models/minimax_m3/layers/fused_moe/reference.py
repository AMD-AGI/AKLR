# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Reference, SNRCriterion
from aklr.core.operator.reference import Correctness

TILE = 16  # the rows and bytes of a tile of aiter's shuffle_weight
GROUP = 32  # the columns an e8m0 scale covers
E8M0_BIAS = 127  # an e8m0 scale is 2 ** (its byte - 127)
ALPHA = 1.702  # of the SwiGLU's sigmoid
MXFP4_ROWS = 256  # the rows from which aiter's fused MoE quantizes the activations
# the value of each fp4 code: a sign bit, two of exponent, one of mantissa
FP4_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


class MiniMaxM3FusedMoEReference(Reference):
    """The router in float64, then the experts one by one in float32, rounded where aiter rounds."""

    # Measured over 6 seeds a size. Without the quantization a right kernel is 46 dB or more, and one that
    # quantizes, leaves out a route or the shared expert or writes a row of zeros 21 or less.
    criteria = {"out": {torch.bfloat16: SNRCriterion(min_db=40)}}
    # An activation two right kernels round apart may take another fp4 code, in either projection: 28 dB or
    # more. A quantization, a route or the shared expert left out gives 17 or less.
    quantized_criterion = SNRCriterion(min_db=25)

    def check(self, actual: dict[str, Any], expected: dict[str, Any]) -> Correctness:
        is_quantized = len(expected["hidden_states"]) >= MXFP4_ROWS
        criterion = self.quantized_criterion if is_quantized else type(self).criteria["out"][torch.bfloat16]
        self.criteria = {"out": {torch.bfloat16: criterion}}
        return super().check(actual, expected)

    def run(
        self,
        hidden_states: torch.Tensor,
        router_weight: torch.Tensor,
        expert_bias: torch.Tensor,
        w1: torch.Tensor,
        w1_scale: torch.Tensor,
        w2: torch.Tensor,
        w2_scale: torch.Tensor,
        top_k: int,
        route_scale: float,
        swiglu_limit: float,
    ) -> torch.Tensor:
        scores = (hidden_states.double() @ router_weight.double().T).sigmoid()
        ids = (scores + expert_bias.double()).sort(dim=-1, descending=True, stable=True).indices[:, :top_k]
        weights = scores.gather(1, ids)
        weights = (weights / weights.sum(-1, keepdim=True) * route_scale).float()
        is_quantized = len(hidden_states) >= MXFP4_ROWS
        rows = hidden_states.float()
        rows = _mxfp4_quantized(rows) if is_quantized else rows
        total = torch.zeros_like(rows)
        for expert in [*ids.unique().tolist(), len(router_weight)]:
            if expert == len(router_weight):  # the shared expert
                tokens, weight = slice(None), rows.new_ones(len(rows))
            else:
                tokens, routes = (ids == expert).nonzero(as_tuple=True)
                weight = weights[tokens, routes]
            gate, up = (rows[tokens] @ _routed_weight(w1[expert], w1_scale[expert]).T).chunk(2, dim=-1)
            gate, up = gate.clamp(max=swiglu_limit), up.clamp(-swiglu_limit, swiglu_limit)
            inner = (gate * torch.sigmoid(ALPHA * gate) * (up + 1)).to(torch.bfloat16).float()
            inner = _mxfp4_quantized(inner) if is_quantized else inner
            total[tokens] += inner @ _routed_weight(w2[expert], w2_scale[expert]).T * weight.unsqueeze(-1)
        return total.to(hidden_states.dtype)


def _row_major(weight: torch.Tensor) -> torch.Tensor:
    """A weight of a byte an element whose tiles aiter's shuffle_weight laid flat, row by row again."""
    rows, columns = weight.shape
    tiles = weight.reshape(rows // TILE, columns // TILE, TILE, TILE)
    return tiles.transpose(1, 2).reshape(rows, columns)


def _routed_weight(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """The float32 values [rows, columns] of a routed expert's weight. Its scales are as aiter's e8m0_shuffle
    leaves them: each band of 32 rows laid flat in another order, a scale placed by the 8 of its row it is
    among, then its place in a half of them, its row in a half of the 32, which half of the 8, which half of
    the rows.
    """
    packed = _row_major(weight.view(torch.uint8))
    codes = torch.stack([packed & 0xF, packed >> 4], dim=-1).flatten(-2)
    rows, groups = scale.shape
    bands = scale.reshape(rows // 32, groups // 8, 4, 16, 2, 2)
    values = torch.tensor(FP4_VALUES, device=packed.device)[codes.long()]
    return _scaled(values, bands.permute(0, 5, 3, 1, 4, 2).reshape(rows, groups))


def _scaled(values: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return torch.ldexp(values, (scale.int() - E8M0_BIAS).repeat_interleave(GROUP, dim=-1))


def _mxfp4_quantized(x: torch.Tensor) -> torch.Tensor:
    """x as aiter quantizes a linear's input to MXFP4 in its fused MoE: each 32 columns of a row at a scale of
    the least power of two not under their largest magnitude / 6, each value over its scale to the nearest fp4
    value, the even code of two as near, at most 6.
    """
    groups = x.unflatten(-1, (-1, GROUP))
    mantissa, exponent = torch.frexp(groups.abs().amax(-1, keepdim=True) / FP4_VALUES[7])
    exponent = exponent - (mantissa == 0.5).int()  # frexp's mantissa is in [0.5, 1): 0.5 is a power of two
    scaled = torch.ldexp(groups, -exponent)
    magnitude = scaled.abs()
    # fp4's steps: 0.5 below 2, 1 below 4, 2 above; torch.round takes a half to the even, the even code's
    nearest = torch.where(
        magnitude < 2,
        (magnitude * 2).round() / 2,
        torch.where(magnitude < 4, magnitude.round(), (magnitude / 2).round() * 2),
    ).clamp(max=FP4_VALUES[7])
    return torch.ldexp(nearest.copysign(scaled), exponent).flatten(-2)
