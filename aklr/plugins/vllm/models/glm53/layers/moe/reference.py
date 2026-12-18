# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from collections.abc import Callable

import torch

from aklr.core.operator import Reference, SNRCriterion

BLOCK = 128  # the rows and columns an fp8 weight's scale covers, and the columns an fp8 input's does
TILE = 16  # the rows and columns of a tile of aiter's shuffle_weight: fp8 values, or bytes of two fp4 codes
GROUP = 32  # the columns an MXFP4 scale covers, of a weight and of an input
# the value of each fp4 code: a sign bit, two of exponent, one of mantissa
FP4_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
E8M0_BIAS = 127  # an e8m0 scale is 2 ** (its byte - 127)


class Glm53MoEFp8Reference(Reference):
    """The MoE in torch, in float32 but where vLLM rounds: the gate's logits x @ gate_weight.T and their
    sigmoid scores are float32; a token's top_k experts are those of the largest score plus
    e_score_correction_bias, the lower index first among equals, weighed by their scores divided by their
    sum, times routed_scaling_factor; the shared expert, the last slot, is every token's at weight 1; an
    expert is down(silu(gate(x)) * up(x)), each of its two linears taking its input as the checkpoint's
    FP8 scheme quantizes it (_fp8_linear); output is the weighted sum, in bf16.
    """

    # two right kernels round an expert's fp8 inputs at other points: vLLM's own is 35 to 41 dB from this
    criteria = {"output": {torch.bfloat16: SNRCriterion(min_db=30)}}

    def run(
        self,
        hidden_states: torch.Tensor,
        already_sequence_parallel: bool,
        gate_weight: torch.Tensor,
        e_score_correction_bias: torch.Tensor,
        w13_weight: torch.Tensor,
        w13_weight_scale_inv: torch.Tensor,
        w2_weight: torch.Tensor,
        w2_weight_scale_inv: torch.Tensor,
        top_k: int,
        routed_scaling_factor: float,
    ) -> torch.Tensor:
        def expert(index: int, x: torch.Tensor) -> torch.Tensor:
            gate, up = _fp8_linear(x, _unshuffled(w13_weight[index]), w13_weight_scale_inv[index]).chunk(
                2, dim=-1
            )
            return _fp8_linear(
                torch.nn.functional.silu(gate) * up, _unshuffled(w2_weight[index]), w2_weight_scale_inv[index]
            )

        return _routed_sum(
            hidden_states, gate_weight, e_score_correction_bias, top_k, routed_scaling_factor, expert
        )


class Glm53MoEMxfp4Reference(Reference):
    """The MoE in torch, in float32 but where vLLM rounds: routed as Glm53MoEFp8Reference has it; an expert
    is down(silu(gate(x)) * up(x)), each of its two linears taking its input as aiter quantizes it to MXFP4
    (_mxfp4_quantized): the first the bf16 hidden states, the second silu(gate) * up as float32 has it, not
    rounded to bf16 between; output is the weighted sum, in bf16.
    """

    # vLLM's own output is 47 to 51 dB from this reference
    criteria = {"output": {torch.bfloat16: SNRCriterion(min_db=40)}}

    def run(
        self,
        hidden_states: torch.Tensor,
        already_sequence_parallel: bool,
        gate_weight: torch.Tensor,
        e_score_correction_bias: torch.Tensor,
        w13_weight: torch.Tensor,
        w13_weight_scale: torch.Tensor,
        w2_weight: torch.Tensor,
        w2_weight_scale: torch.Tensor,
        top_k: int,
        routed_scaling_factor: float,
    ) -> torch.Tensor:
        def expert(index: int, x: torch.Tensor) -> torch.Tensor:
            w13 = _mxfp4_values(w13_weight[index], w13_weight_scale[index])
            gate, up = (_mxfp4_quantized(x) @ w13.T).chunk(2, dim=-1)
            w2 = _mxfp4_values(w2_weight[index], w2_weight_scale[index])
            return _mxfp4_quantized(torch.nn.functional.silu(gate) * up) @ w2.T

        return _routed_sum(
            hidden_states, gate_weight, e_score_correction_bias, top_k, routed_scaling_factor, expert
        )


def _routed_sum(
    hidden_states: torch.Tensor,
    gate_weight: torch.Tensor,
    e_score_correction_bias: torch.Tensor,
    top_k: int,
    routed_scaling_factor: float,
    expert: Callable[[int, torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    """The MoE around its experts: each token's routed experts and the shared one, the last slot, weighed
    and summed. expert(index, x) is expert index's output for the rows x, float32 of bf16 hidden states.
    """
    x = hidden_states.float()
    scores = (x @ gate_weight.float().T).sigmoid()
    biased = scores + e_score_correction_bias.float()
    ids = torch.sort(biased, dim=-1, descending=True, stable=True).indices[:, :top_k]
    weights = scores.gather(-1, ids)
    weights = weights / weights.sum(dim=-1, keepdim=True) * routed_scaling_factor
    shared = gate_weight.shape[0]
    ids = torch.cat([ids, torch.full_like(ids[:, :1], shared)], dim=-1)
    weights = torch.cat([weights, torch.ones_like(weights[:, :1])], dim=-1)
    output = torch.zeros_like(x)
    for index in ids.unique().tolist():
        tokens, slots = (ids == index).nonzero(as_tuple=True)
        output.index_add_(0, tokens, weights[tokens, slots, None] * expert(index, x[tokens]))
    return output.to(hidden_states.dtype)


def _unshuffled(weight: torch.Tensor) -> torch.Tensor:
    """The float32 values, row by row, of an fp8 weight [n, k] held as aiter's shuffle_weight leaves it:
    in tiles of 16 x 16, a row of tiles after another, each tile row by row.
    """
    n, k = weight.shape
    tiles = weight.reshape(n // TILE, k // TILE, TILE, TILE)
    return tiles.permute(0, 2, 1, 3).reshape(n, k).float()


def _fp8_linear(x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """x @ weight.T of an fp8 weight's values [n, k] times its scale per 128 x 128 block, x taken as the
    FP8 scheme quantizes an activation on a GPU whose fp8 is e4m3fnuz: rounded to bf16, then each 128
    columns of a row to fp8 at a scale of their largest magnitude / 240.
    """
    n, k = weight.shape
    weight = weight * scale.repeat_interleave(BLOCK, 0)[:n].repeat_interleave(BLOCK, 1)[:, :k]
    fp8 = torch.float8_e4m3fnuz
    groups = x.bfloat16().float().unflatten(-1, (-1, BLOCK))
    group_scale = groups.abs().amax(-1, keepdim=True) / torch.finfo(fp8).max
    group_scale = group_scale.clamp(min=torch.finfo(torch.float32).tiny)
    x = ((groups / group_scale).to(fp8).float() * group_scale).flatten(-2)
    return x @ weight.T


def _mxfp4_values(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """The float32 values [n, k] of an expert's MXFP4 weight as vLLM holds it for aiter. weight is bytes
    [n, k / 2] of two fp4 codes, the low nibble the first column, in tiles of 16 rows x 16 bytes as aiter's
    shuffle_weight leaves them. scale is an e8m0 byte per 32 columns [n, k / 32] as aiter's e8m0_shuffle
    leaves it: each band of 32 rows laid flat in another order, a scale placed by the 8 of its row it is
    among, then its place in a half of them, its row in a half of the 32, which half of the 8, which half
    of the rows.
    """
    n, k_bytes = weight.shape
    tiles = weight.view(torch.uint8).reshape(n // TILE, k_bytes // TILE, TILE, TILE)
    packed = tiles.permute(0, 2, 1, 3).reshape(n, k_bytes)
    codes = torch.stack([packed & 0xF, packed >> 4], dim=-1).flatten(-2)
    values = torch.tensor(FP4_VALUES, device=weight.device)[codes.long()]
    groups = scale.shape[-1]
    bands = scale.reshape(n // 32, groups // 8, 4, 16, 2, 2)
    exponent = bands.permute(0, 5, 3, 1, 4, 2).reshape(n, groups).int() - E8M0_BIAS
    return torch.ldexp(values, exponent.repeat_interleave(GROUP, dim=1))


def _mxfp4_quantized(x: torch.Tensor) -> torch.Tensor:
    """x as aiter quantizes a linear's input to MXFP4 in its fused MoE: each 32 columns of a row at a scale
    of the least power of two not under their largest magnitude / 6, each value over its scale to the
    nearest fp4 value, the even code of two as near, at most 6. The checkpoint names another rounding of the
    scale (Quark's even: up from 1.75 times a power of two, not from 1.5).
    """
    groups = x.float().unflatten(-1, (-1, GROUP))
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
