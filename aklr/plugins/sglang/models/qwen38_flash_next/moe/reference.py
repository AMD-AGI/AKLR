# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.operator import Reference
from aklr.core.operator.criteria import SNRCriterion

GROUP = 32  # the values of a row an MXFP4 scale is for
TILE = 16  # the rows, and the bytes, of a tile of aiter's shuffle_weight
FP4_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)  # e2m1's magnitudes by code; a code's bit 3 is its sign


class Qwen38MoEMxfp4Reference(Reference):
    """The MoE in torch, in float32 but where sglang rounds: a token's experts and their weights are
    _routes'; an expert is down(silu(gate(x)) * up(x)) of its MXFP4 weights, each of its two linears taking
    its input as aiter quantizes it (_mxfp4); output is the weighted sum of a token's experts, in bf16. The
    last intermediate_pad of an expert's gate rows, up rows and down columns are padding, left out as sglang
    has aiter leave them out: the output does not depend on them. With padding silu(gate(x)) * up(x) is
    rounded to bf16 before it is quantized and without it is not, as aiter's kernels for each of the two do.
    """

    # sglang's own is 41 dB or more from this, and one that quantizes by another of aiter's rules 17 to 33
    criteria = {"output": {torch.bfloat16: SNRCriterion(min_db=35)}}

    def run(
        self,
        hidden_states: torch.Tensor,
        gate_weight: torch.Tensor,
        shared_expert_gate_weight: torch.Tensor,
        w13_weight: torch.Tensor,
        w13_weight_scale: torch.Tensor,
        w2_weight: torch.Tensor,
        w2_weight_scale: torch.Tensor,
        intermediate_pad: int,
        top_k: int,
    ) -> torch.Tensor:
        x = hidden_states.float()
        kept = w13_weight.shape[1] // 2 - intermediate_pad
        ids, weights = _routes(x, gate_weight, shared_expert_gate_weight, top_k)
        output = torch.zeros_like(x)
        for routed in ids.unique().tolist():
            tokens, slots = (ids == routed).nonzero(as_tuple=True)
            w13 = _mxfp4_values(w13_weight[routed], w13_weight_scale[routed])
            gate, up = (_mxfp4(x[tokens]) @ w13.T).chunk(2, dim=-1)
            w2 = _mxfp4_values(w2_weight[routed], w2_weight_scale[routed])[:, :kept]
            product = (torch.nn.functional.silu(gate) * up)[:, :kept]
            value = _mxfp4(product.bfloat16().float() if intermediate_pad else product) @ w2.T
            output.index_add_(0, tokens, weights[tokens, slots, None] * value)
        return output.to(hidden_states.dtype)


def _routes(
    x: torch.Tensor, gate_weight: torch.Tensor, shared_expert_gate_weight: torch.Tensor, top_k: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Each token's experts [m, top_k + 1] and their weights. First the top_k of the largest logits
    x @ gate_weight.T rounded to bf16, the lower index first among equals, weighed by the softmax of these
    logits. Then the shared expert, the slot after the routed ones, weighed by the sigmoid of its own logit.
    """
    logits = (x @ gate_weight.float().T).bfloat16().float()
    ids = torch.sort(logits, dim=-1, descending=True, stable=True).indices[:, :top_k]
    weights = logits.gather(-1, ids).softmax(dim=-1)
    shared_weight = (x @ shared_expert_gate_weight.float().T).sigmoid()
    shared_id = torch.full_like(ids[:, :1], gate_weight.shape[0])
    return torch.cat((ids, shared_id), dim=-1), torch.cat((weights, shared_weight), dim=-1)


def _mxfp4_values(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """An expert's MXFP4 weight [n, k] in float32, of its bytes [n, k / 2] and scale bytes as sglang holds
    them for aiter: two codes a byte, the lower four bits first, in shuffle_weight's tiles; a scale
    2 ** (byte - 127) per 32 values of a row, in e8m0_shuffle's order, the columns rounded up to 8.
    """
    n, row_bytes = weight.shape
    packed = (
        weight.reshape(n // TILE, row_bytes // TILE, TILE, TILE).permute(0, 2, 1, 3).reshape(n, row_bytes)
    )
    codes = torch.stack((packed & 0xF, packed >> 4), dim=-1).flatten(-2).long()
    values = torch.tensor(FP4_VALUES + tuple(-value for value in FP4_VALUES))[codes]
    groups = scale.shape[1]
    scale = scale.reshape(n // 32, groups // 8, 4, 16, 2, 2).permute(0, 5, 3, 1, 4, 2).reshape(n, groups)
    scale = scale[:, : values.shape[1] // GROUP]
    return values * torch.exp2(scale.float() - 127).repeat_interleave(GROUP, dim=1)


def _mxfp4(x: torch.Tensor) -> torch.Tensor:
    """x as aiter quantizes an MXFP4 linear's input: each 32 columns of a row at a scale of a power of two,
    the least no smaller than their largest magnitude / 6, the values rounded to e2m1's, to even at a tie. The
    checkpoint names another rule for the scale, which sglang does not read.
    """
    groups = x.unflatten(-1, (-1, GROUP))
    mantissa, exponent = torch.frexp(groups.abs().amax(-1, keepdim=True) / 6)
    scale = torch.exp2(exponent - (mantissa == 0.5).int())  # 2 ** ceil(log2(amax / 6)); 1 for a group of 0s
    magnitude = groups.abs() / scale
    step = torch.where(magnitude < 2, 0.5, torch.where(magnitude < 4, 1.0, 2.0))
    return (torch.round(magnitude / step) * step * scale).copysign(groups).flatten(-2)
