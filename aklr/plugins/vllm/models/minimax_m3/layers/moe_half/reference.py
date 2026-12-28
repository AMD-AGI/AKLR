# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from dataclasses import dataclass

import torch

from aklr.core.operator import Reference, SNRCriterion

TILE = 16  # the rows and bytes of a tile of aiter's shuffle_weight
GROUP = 32  # the columns an e8m0 scale covers
E8M0_BIAS = 127  # an e8m0 scale is 2 ** (its byte - 127)
ALPHA = 1.702  # of the SwiGLU's sigmoid
# the value of each fp4 code: a sign bit, two of exponent, one of mantissa
FP4_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


@dataclass(frozen=True, kw_only=True)
class WorstRowSNRCriterion(SNRCriterion):
    """The SNR of the row furthest off: over all the rows, one wrong row of many would pass."""

    def measure(self, actual: torch.Tensor, expected: torch.Tensor) -> float:
        measure = super().measure
        rows = [measure(*pair) for pair in zip(actual, expected, strict=True)]
        return torch.tensor(rows).min().item()  # NaN if any is


class MiniMaxM3MoEHalfReference(Reference):
    """The experts one by one in float32 on the bf16 rows, each SwiGLU's output rounded to bf16, their sum
    rounded once.
    """

    # vLLM's shared expert quantizes its input and its intermediate to MXFP8, which are not quantized here:
    # that alone leaves its output at 28 dB, its worst row at 26. Without the shared expert it is at 3 dB.
    criteria = {"out": {torch.bfloat16: WorstRowSNRCriterion(min_db=20)}}

    def run(
        self,
        hidden_states: torch.Tensor,
        x_q: torch.Tensor,
        x_scale: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        sorted_ids: torch.Tensor,
        sorted_weights: torch.Tensor,
        sorted_expert_ids: torch.Tensor,
        num_valid_ids: torch.Tensor,
        moe_buf: torch.Tensor,
        w1: torch.Tensor,
        w1_scale: torch.Tensor,
        w2: torch.Tensor,
        w2_scale: torch.Tensor,
        shared_w1: torch.Tensor,
        shared_w1_scale: torch.Tensor,
        shared_w2: torch.Tensor,
        shared_w2_scale: torch.Tensor,
        swiglu_limit: float,
    ) -> torch.Tensor:
        rows = hidden_states.float()
        gate_up = _scaled(_row_major(shared_w1).float(), shared_w1_scale)
        down = _scaled(_row_major(shared_w2).float(), shared_w2_scale)
        total = _expert(rows, gate_up, down, swiglu_limit)
        for expert in topk_ids.unique().tolist():
            tokens, routes = (topk_ids == expert).nonzero(as_tuple=True)
            gate_up = _routed_weight(w1[expert], w1_scale[expert])
            down = _routed_weight(w2[expert], w2_scale[expert])
            routed = _expert(rows[tokens], gate_up, down, swiglu_limit)
            total.index_add_(0, tokens, routed * topk_weights[tokens, routes].unsqueeze(-1))
        return total.to(hidden_states.dtype)


def _expert(rows: torch.Tensor, gate_up: torch.Tensor, down: torch.Tensor, limit: float) -> torch.Tensor:
    gate, up = (rows @ gate_up.T).chunk(2, dim=-1)
    gate, up = gate.clamp(max=limit), up.clamp(-limit, limit)
    inner = (gate * torch.sigmoid(ALPHA * gate) * (up + 1)).to(torch.bfloat16)
    return inner.float() @ down.T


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
