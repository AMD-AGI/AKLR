# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Reference, SNRCriterion
from aklr.core.operator.criteria import BF16_SNR
from aklr.core.operator.reference import Correctness

TILE = 16  # the rows and bytes of a tile of aiter's shuffle_weight
GROUP = 32  # the columns an MXFP4 scale covers, of a weight and of an input
# the value of each fp4 code: a sign bit, two of exponent, one of mantissa
FP4_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
E8M0_BIAS = 127  # an e8m0 scale is 2 ** (its byte - 127)


class MuseSparkExpertsReference(Reference):
    """The experts in torch, in float32 but where vLLM rounds: the norm's output is bf16, and each linear's
    input is quantized to MXFP4. Routes to experts of other GPUs are zeros.
    """

    # The activations are quantized to MXFP4 twice, and a value two right kernels round apart may take another
    # fp4 code.
    criteria = {"out": {torch.bfloat16: SNRCriterion(min_db=10)}}

    def run(
        self,
        hidden_states: torch.Tensor,
        norm_weight: torch.Tensor,
        topk_ids: torch.Tensor,
        expert_mask: torch.Tensor,
        w1: torch.Tensor,
        w1_scale: torch.Tensor,
        w2: torch.Tensor,
        w2_scale: torch.Tensor,
        eps: float,
        gain_center: float,
    ) -> torch.Tensor:
        x = hidden_states.float()
        x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * (norm_weight.float() + gain_center)
        x = _mxfp4_quantized(x.to(hidden_states.dtype).float())
        routed = _routes(x, topk_ids, expert_mask, w1, w1_scale, w2, w2_scale, torch.float32)
        return routed.to(hidden_states.dtype)


class _OwnedRoutesReference(Reference):
    """Of routes this GPU's experts write alone: the others are not checked, as they may hold anything."""

    # MuseSparkExpertsReference's
    criteria = {"out": {torch.bfloat16: SNRCriterion(min_db=10)}}

    def check(self, actual: dict[str, Any], expected: dict[str, Any]) -> Correctness:
        """As Reference's, of the routes to this GPU's experts."""
        out, right = actual["out"], expected["out"]
        if out.shape == right.shape:
            owned = expected["expert_mask"][expected["topk_ids"].long()] != 0
            out, right = out[owned], right[owned]
        return super().check(actual | {"out": out}, expected | {"out": right})


class MuseSparkOwnedExpertsReference(_OwnedRoutesReference):
    """MuseSparkExpertsReference's output, checked at the routes to this GPU's experts."""

    def run(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        return MuseSparkExpertsReference().run(*args, **kwargs)


class MuseSparkOwnedExpertsMxfp4Reference(_OwnedRoutesReference):
    """MuseSparkExpertsReference's experts on rows given in MXFP4."""

    # the reference quantizes as the kernels do, so the error of MXFP4 is not in it
    criteria = {"out": {torch.bfloat16: BF16_SNR}}

    def run(
        self,
        a1: torch.Tensor,
        a1_scale: torch.Tensor,
        topk_ids: torch.Tensor,
        expert_mask: torch.Tensor,
        w1: torch.Tensor,
        w1_scale: torch.Tensor,
        w2: torch.Tensor,
        w2_scale: torch.Tensor,
    ) -> torch.Tensor:
        x = _values(a1.contiguous().view(torch.uint8), a1_scale.contiguous().view(torch.uint8))
        routed = _routes(x, topk_ids, expert_mask, w1, w1_scale, w2, w2_scale, torch.bfloat16)
        return routed.to(torch.bfloat16)


def _routes(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    expert_mask: torch.Tensor,
    w1: torch.Tensor,
    w1_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    inner_dtype: torch.dtype,
) -> torch.Tensor:
    """Each route's float32 output [m, r, d] of the rows x, quantized already; zeros off this GPU. inner_dtype
    is what vLLM holds the activation's output in before its quantization: float32 where aiter's fused_moe
    does both in one kernel, bf16 where vLLM runs aiter's stages one by one.
    """
    out = x.new_zeros((*topk_ids.shape, x.shape[-1]))
    for slot, expert in enumerate(expert_mask.nonzero().flatten().tolist()):
        tokens, routes = (topk_ids == expert).nonzero(as_tuple=True)
        if len(tokens) == 0:
            continue
        gate, up = (x[tokens] @ _weight(w1[slot], w1_scale[slot]).T).chunk(2, dim=-1)
        inner = _mxfp4_quantized((torch.nn.functional.silu(gate) * up).to(inner_dtype).float())
        out[tokens, routes] = inner @ _weight(w2[slot], w2_scale[slot]).T
    return out


def _weight(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """The float32 values [rows, columns] of an expert's MXFP4 weight as vLLM holds it for aiter: its bytes in
    tiles of 16 rows x 16 bytes, as aiter's shuffle_weight leaves them, and its scales as aiter's e8m0_shuffle
    does: each band of 32 rows laid flat in another order, a scale placed by the 8 of its row it is among,
    then its place in a half of them, its row in a half of the 32, which half of the 8, which half of the
    rows.
    """
    rows, row_bytes = weight.shape
    tiles = weight.view(torch.uint8).reshape(rows // TILE, row_bytes // TILE, TILE, TILE)
    groups = scale.shape[-1]
    bands = scale.reshape(rows // 32, groups // 8, 4, 16, 2, 2)
    return _values(
        tiles.permute(0, 2, 1, 3).reshape(rows, row_bytes),
        bands.permute(0, 5, 3, 1, 4, 2).reshape(rows, groups),
    )


def _values(packed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """The float32 values of rows of fp4 codes, two a byte and the low nibble the first, at an e8m0 byte per
    32 of them.
    """
    codes = torch.stack([packed & 0xF, packed >> 4], dim=-1).flatten(-2)
    values = torch.tensor(FP4_VALUES, device=packed.device)[codes.long()]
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
