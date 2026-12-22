# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from collections.abc import Callable

import torch

from aklr.core.operator import Reference
from aklr.core.operator.criteria import FP8_E4M3_SNR, SNRCriterion

BLOCK = 128  # the rows and columns an fp8 weight's scale covers, and the columns an fp8 input's does
GROUP = 32  # the values of a row an MXFP4 scale is for
TILE = 16  # the rows, and the columns or bytes, of a tile of aiter's shuffle_weight
FP8_DTYPE = torch.float8_e4m3fn
FP4_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)  # e2m1's magnitudes by code; a code's bit 3 is its sign


class MiniMaxM2MoEFp8Reference(Reference):
    """The MoE in torch, in float32 but where sglang rounds: a token's experts and their weights are
    _routes'; an expert is down(silu(gate(x)) * up(x)), each of its two linears taking its input as
    the checkpoint's FP8 scheme quantizes it (_fp8_linear); output is the weighted sum of a token's
    experts among those this GPU holds, in bf16.
    """

    criteria = {"output": {torch.bfloat16: FP8_E4M3_SNR}}

    def run(
        self,
        hidden_states: torch.Tensor,
        gate_weight: torch.Tensor,
        e_score_correction_bias: torch.Tensor,
        w13_weight: torch.Tensor,
        w13_weight_scale_inv: torch.Tensor,
        w2_weight: torch.Tensor,
        w2_weight_scale_inv: torch.Tensor,
        top_k: int,
        expert_offset: int,
    ) -> torch.Tensor:
        def expert(index: int, x: torch.Tensor) -> torch.Tensor:
            gate, up = _fp8_linear(
                x, _unshuffled(w13_weight[index]).float(), w13_weight_scale_inv[index]
            ).chunk(2, dim=-1)
            return _fp8_linear(
                torch.nn.functional.silu(gate) * up,
                _unshuffled(w2_weight[index]).float(),
                w2_weight_scale_inv[index],
            )

        ids, weights = _routes(hidden_states, gate_weight, e_score_correction_bias, top_k)
        held = range(expert_offset, expert_offset + w13_weight.shape[0])
        return _weighted_sum(hidden_states.float(), ids, weights, held, expert).to(hidden_states.dtype)


class MiniMaxM2MoEMxfp4Reference(Reference):
    """The MoE in torch, in float32 but where sglang rounds: a token's experts and their weights are
    _routes'; an expert is down(silu(gate(x)) * up(x)) of its MXFP4 weights, each of its two linears
    taking its input as aiter quantizes it (_mxfp4); output is the weighted sum of a token's experts among
    those this GPU holds, in bf16. The last intermediate_pad of an expert's gate rows, up rows and down
    columns are padding, left out as sglang has aiter leave them out: the output does not depend on them.
    """

    # sglang's own is 46 dB or more from this, and one that quantizes by another rule than aiter's under 30
    criteria = {"output": {torch.bfloat16: SNRCriterion(min_db=30)}}

    def run(
        self,
        hidden_states: torch.Tensor,
        gate_weight: torch.Tensor,
        e_score_correction_bias: torch.Tensor,
        w13_weight: torch.Tensor,
        w13_weight_scale: torch.Tensor,
        w2_weight: torch.Tensor,
        w2_weight_scale: torch.Tensor,
        intermediate_pad: int,
        top_k: int,
        expert_offset: int,
    ) -> torch.Tensor:
        kept = w13_weight.shape[1] // 2 - intermediate_pad

        def expert(index: int, x: torch.Tensor) -> torch.Tensor:
            w13 = _mxfp4_values(w13_weight[index], w13_weight_scale[index])
            gate, up = (_mxfp4(x) @ w13.T).chunk(2, dim=-1)
            w2 = _mxfp4_values(w2_weight[index], w2_weight_scale[index])[:, :kept]
            return _mxfp4((torch.nn.functional.silu(gate) * up)[:, :kept]) @ w2.T

        ids, weights = _routes(hidden_states, gate_weight, e_score_correction_bias, top_k)
        held = range(expert_offset, expert_offset + w13_weight.shape[0])
        return _weighted_sum(hidden_states.float(), ids, weights, held, expert).to(hidden_states.dtype)


def _routes(
    hidden_states: torch.Tensor, gate_weight: torch.Tensor, e_score_correction_bias: torch.Tensor, top_k: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Each token's top_k experts [m, top_k] and their weights: the experts of the largest sigmoid of the
    float32 logits hidden_states @ gate_weight.T plus e_score_correction_bias, the lower index first among
    equals, weighed by their sigmoids over their sum.
    """
    scores = (hidden_states.float() @ gate_weight.T).sigmoid()
    biased = scores + e_score_correction_bias
    ids = torch.sort(biased, dim=-1, descending=True, stable=True).indices[:, :top_k]
    weights = scores.gather(-1, ids)
    return ids, weights / weights.sum(dim=-1, keepdim=True)


def _weighted_sum(
    x: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    held: range,
    expert: Callable[[int, torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    """The sum over each row's experts, of those held alone, of its weight times expert(index, rows), in
    float32. index is the expert's place among those held.
    """
    output = torch.zeros_like(x)
    for routed in ids.unique().tolist():
        if routed in held:
            tokens, slots = (ids == routed).nonzero(as_tuple=True)
            value = expert(routed - held.start, x[tokens])
            output.index_add_(0, tokens, weights[tokens, slots, None] * value)
    return output


def _unshuffled(weight: torch.Tensor) -> torch.Tensor:
    """A weight [n, k] row by row, of one held as aiter's shuffle_weight leaves it: in tiles of 16 x 16, a
    row of tiles after another, each tile row by row.
    """
    n, k = weight.shape
    return weight.reshape(n // TILE, k // TILE, TILE, TILE).permute(0, 2, 1, 3).reshape(n, k)


def _fp8_linear(x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """x @ weight.T of an fp8 weight's values [n, k] times its scale per 128 x 128 block, x taken as the
    FP8 scheme quantizes an activation: rounded to bf16, then each 128 columns of a row to fp8 at a scale
    of their largest magnitude / 448.
    """
    weight = weight * scale.repeat_interleave(BLOCK, 0).repeat_interleave(BLOCK, 1)
    groups = x.bfloat16().float().unflatten(-1, (-1, BLOCK))
    group_scale = groups.abs().amax(-1, keepdim=True) / torch.finfo(FP8_DTYPE).max
    group_scale = group_scale.clamp(min=torch.finfo(torch.float32).tiny)
    x = ((groups / group_scale).to(FP8_DTYPE).float() * group_scale).flatten(-2)
    return x @ weight.T


def _mxfp4_values(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """An expert's MXFP4 weight [n, k] in float32, of its bytes [n, k / 2] and scale bytes [n, k / 32] as
    sglang holds them for aiter: two codes a byte, the lower four bits first, in shuffle_weight's tiles;
    a scale 2 ** (byte - 127) per 32 values of a row, in e8m0_shuffle's order.
    """
    packed = _unshuffled(weight)
    codes = torch.stack((packed & 0xF, packed >> 4), dim=-1).flatten(-2).long()
    values = torch.tensor(FP4_VALUES + tuple(-value for value in FP4_VALUES))[codes]
    n, groups = scale.shape
    scale = scale.reshape(n // 32, groups // 8, 4, 16, 2, 2).permute(0, 5, 3, 1, 4, 2).reshape(n, groups)
    return values * torch.exp2(scale.float() - 127).repeat_interleave(GROUP, dim=1)


def _mxfp4(x: torch.Tensor) -> torch.Tensor:
    """x as aiter quantizes an MXFP4 linear's input: rounded to bf16, then each 32 columns of a row at a
    scale of a power of two, the least no smaller than their largest magnitude / 6, the values rounded to
    e2m1's, to even at a tie.
    """
    groups = x.bfloat16().float().unflatten(-1, (-1, GROUP))
    mantissa, exponent = torch.frexp(groups.abs().amax(-1, keepdim=True) / 6)
    scale = torch.exp2(exponent - (mantissa == 0.5).int())  # 2 ** ceil(log2(amax / 6)); 1 for a group of 0s
    magnitude = groups.abs() / scale
    step = torch.where(magnitude < 2, 0.5, torch.where(magnitude < 4, 1.0, 2.0))
    return (torch.round(magnitude / step) * step * scale).copysign(groups).flatten(-2)
