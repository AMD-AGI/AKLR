# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from collections.abc import Callable

import torch

from aklr.core.operator import Reference
from aklr.core.operator.criteria import FP8_E4M3_SNR, SNRCriterion

BLOCK = 128  # the rows and columns an fp8 weight's scale covers, and the columns an fp8 input's does
GROUP = 32  # the values of a row an MXFP4 scale is for
TILE = 16  # the rows, and the columns or bytes, of a tile of aiter's shuffle_weight
FP8_DTYPE = torch.float8_e4m3fnuz
# an MXFP4 value's magnitude by its low 3 bits; bit 3 is its sign
E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


class Glm53MoEFp8Reference(Reference):
    """The MoE (_moe) of fp8 experts, each of an expert's two linears taking its input as the checkpoint's
    FP8 scheme quantizes it (_fp8_linear).
    """

    # two right kernels round an expert's fp8 inputs at other points: sglang's own is 34 to 46 dB from this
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
        routed_scaling_factor: float,
    ) -> torch.Tensor:
        return _moe(
            hidden_states,
            gate_weight,
            e_score_correction_bias,
            top_k,
            routed_scaling_factor,
            gate_up=lambda slot, x: _fp8_linear(x, w13_weight[slot], w13_weight_scale_inv[slot]),
            down=lambda slot, x: _fp8_linear(x, w2_weight[slot], w2_weight_scale_inv[slot]),
        )


class Glm53MoEMxfp4Reference(Reference):
    """The MoE (_moe) of MXFP4 experts, each of an expert's two linears taking its input as aiter's fused MoE
    quantizes it (_mxfp4_linear).
    """

    # sglang's own is 46 to 52 dB from this, and a kernel that quantizes the shared expert's inputs by another
    # rule than the routed ones' 18 to 24 dB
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
        top_k: int,
        routed_scaling_factor: float,
    ) -> torch.Tensor:
        return _moe(
            hidden_states,
            gate_weight,
            e_score_correction_bias,
            top_k,
            routed_scaling_factor,
            gate_up=lambda slot, x: _mxfp4_linear(x, w13_weight[slot], w13_weight_scale[slot]),
            down=lambda slot, x: _mxfp4_linear(x, w2_weight[slot], w2_weight_scale[slot]),
        )


def _moe(
    hidden_states: torch.Tensor,
    gate_weight: torch.Tensor,
    e_score_correction_bias: torch.Tensor,
    top_k: int,
    routed_scaling_factor: float,
    gate_up: Callable[[int, torch.Tensor], torch.Tensor],
    down: Callable[[int, torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    """The MoE in torch, in float32 but where sglang rounds: the gate's logits x @ gate_weight.T are
    rounded to bf16, their sigmoid scores float32; a token's top_k experts are those of the largest score
    plus e_score_correction_bias, the lower index first among equals, weighed by their scores divided by
    their sum, times routed_scaling_factor; the shared expert, the last slot, is every token's at weight 1;
    an expert is down(silu(gate(x)) * up(x)), its two linears those of its slot; output is the weighted
    sum, in bf16.
    """
    x = hidden_states.float()
    scores = (x @ gate_weight.float().T).bfloat16().float().sigmoid()
    biased = scores + e_score_correction_bias.float()
    ids = torch.sort(biased, dim=-1, descending=True, stable=True).indices[:, :top_k]
    weights = scores.gather(-1, ids)
    weights = weights / weights.sum(dim=-1, keepdim=True) * routed_scaling_factor
    shared = gate_weight.shape[0]
    ids = torch.cat([ids, torch.full_like(ids[:, :1], shared)], dim=-1)
    weights = torch.cat([weights, torch.ones_like(weights[:, :1])], dim=-1)
    output = torch.zeros_like(x)
    for slot in ids.unique().tolist():
        tokens, ranks = (ids == slot).nonzero(as_tuple=True)
        gate, up = gate_up(slot, x[tokens]).chunk(2, dim=-1)
        expert = down(slot, torch.nn.functional.silu(gate) * up)
        output.index_add_(0, tokens, weights[tokens, ranks, None] * expert)
    return output.to(hidden_states.dtype)


def _unshuffled(weight: torch.Tensor) -> torch.Tensor:
    """A weight [n, k] row by row, of one held as aiter's shuffle_weight leaves it: in tiles of 16 x 16, a
    row of tiles after another, each tile row by row.
    """
    n, k = weight.shape
    return weight.reshape(n // TILE, k // TILE, TILE, TILE).permute(0, 2, 1, 3).reshape(n, k)


def _fp8_linear(x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """x @ weight.T of a shuffled fp8 weight's values [n, k] times its scale per 128 x 128 block, x taken as
    the FP8 scheme quantizes an activation on a GPU whose fp8 is e4m3fnuz: rounded to bf16, then each 128
    columns of a row to fp8 at a scale of their largest magnitude / 240.
    """
    n, k = weight.shape
    values = _unshuffled(weight).float()
    values = values * scale.repeat_interleave(BLOCK, 0)[:n].repeat_interleave(BLOCK, 1)[:, :k]
    groups = x.bfloat16().float().unflatten(-1, (-1, BLOCK))
    group_scale = groups.abs().amax(-1, keepdim=True) / torch.finfo(FP8_DTYPE).max
    group_scale = group_scale.clamp(min=torch.finfo(torch.float32).tiny)
    x = ((groups / group_scale).to(FP8_DTYPE).float() * group_scale).flatten(-2)
    return x @ values.T


def _mxfp4_linear(x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """x @ weight.T of an MXFP4 weight and its scales as sglang holds them (_mxfp4_values), x taken as
    aiter's fused MoE takes a linear's input: each 32 values of a row in MXFP4, a value the nearest of E2M1
    times the group's scale, the even one of two as near. The scale is the least power of 2 that is not
    less than the group's largest magnitude / 6 (aiter's RoundUp), so no value is clamped.
    """
    groups = x.unflatten(-1, (-1, GROUP))
    mantissa, exponent = torch.frexp(groups.abs().amax(-1, keepdim=True) / 6)  # mantissa in [0.5, 1)
    group_scale = torch.exp2((exponent - (mantissa == 0.5).int()).float())
    magnitude = groups.abs() / group_scale
    step = torch.where(magnitude < 2, 0.5, torch.where(magnitude < 4, 1.0, 2.0))
    x = (torch.copysign(torch.round(magnitude / step) * step, groups) * group_scale).flatten(-2)
    return x @ _mxfp4_values(weight, scale).T


def _mxfp4_values(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """The float32 values [n, k] of an MXFP4 weight [n, k / 2] and its e8m0 scales [n, k / 32]: a byte is two
    values, the low 4 bits first, the bytes shuffled, and the scales as aiter's e8m0_shuffle leaves them.
    """
    packed = _unshuffled(weight).long()
    codes = torch.stack([packed & 15, packed >> 4], dim=-1).flatten(-2)
    table = torch.tensor(E2M1 + tuple(-value for value in E2M1), device=weight.device)
    n, groups = scale.shape
    exponents = scale.reshape(n // 32, groups // 8, 4, 16, 2, 2).permute(0, 5, 3, 1, 4, 2).reshape(n, groups)
    return table[codes] * torch.exp2(exponents.float() - 127).repeat_interleave(GROUP, dim=1)
