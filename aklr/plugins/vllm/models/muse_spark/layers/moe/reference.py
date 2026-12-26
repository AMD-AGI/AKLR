# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch
import torch.distributed as dist

from aklr.core.operator import DistReference, EqualCriterion, SNRCriterion
from aklr.core.operator.reference import Correctness

# Two biased scores closer than this, absolute and relative, are a float32 rounding of a logit apart: a right
# kernel that sums the logit in another order may rank them the other way
TIE = 2e-6
TILE = 16  # the rows and bytes of a tile of aiter's shuffle_weight
GROUP = 32  # the columns an MXFP4 scale covers, of a weight and of an input
# the value of each fp4 code: a sign bit, two of exponent, one of mantissa
FP4_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
E8M0_BIAS = 127  # an e8m0 scale is 2 ** (its byte - 127)

# The reference quantizes as the kernels do, so the error of MXFP4 is not in it: only a value that rounds to
# another fp4 code is. Measured on 8 to 256 tokens, a right kernel is 31 dB or more, and 24 or less with one
# row wrong. vLLM is 17 to 20: aiter's split-K pooler, which vLLM notes is less exact than torch's linear, is
# 48 to 51 dB from the pooled rows, and the quantization enlarges that.
OUT_SNR = SNRCriterion(min_db=27)


class MuseSparkMoEBlockReference(DistReference):
    """The pooler and the routing, this rank's experts, the finalize, the sum over the ranks and the unpooler
    in float32, with vLLM's roundings.
    """

    criteria = {"out": {torch.bfloat16: OUT_SNR}, "topk_ids": {torch.int32: EqualCriterion()}}

    def run(self, *args: Any, **kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
        call = _by_name(args, kwargs)
        ids = _ranked(_scores(call) + call["expert_bias"]).indices[:, : call["top_k"]]
        return _output(call, ids), ids.to(torch.int32)

    def check(self, actual: dict[str, Any], expected: dict[str, Any]) -> Correctness:
        """As Reference's, but two experts whose biased scores are within TIE may be taken for one another: a
        token's experts are to be distinct, each within TIE of the score the reference has in its place, and
        its out is judged as that of its own experts.
        """
        ids, right = actual["topk_ids"], expected["topk_ids"]
        if (ids.shape, ids.dtype) == (right.shape, right.dtype):
            biased = _scores(expected) + expected["expert_bias"]
            known = ids.clamp(0, biased.shape[1] - 1)
            largest = biased.gather(1, right.long())
            near = (biased.gather(1, known.long()) - largest).abs() <= TIE * (1 + largest.abs())
            distinct = (ids.sort(-1).values.diff(dim=-1) != 0).all(-1)
            own = ((ids == known) & near).all(-1) & distinct
            taken = torch.where(own.unsqueeze(-1), ids, right)
            # whatever the ids: _output is a call of every rank, and a wrong kernel's may differ by rank
            expected = expected | {"topk_ids": taken, "out": _output(expected, taken.long())}
        return _check_on_every_rank(super().check(actual, expected), actual, ("out", "topk_ids"))


def _by_name(args: tuple[Any, ...], kwargs: dict[str, Any]) -> dict[str, Any]:
    names = (
        "hidden_states router_weight expert_bias pooler_weight pre_norm_weight expert_mask w1 w1_scale w2"
        " w2_scale post_norm_weight unpooler_weight top_k division_eps route_scale pre_eps pre_gain_center"
        " post_eps post_gain_center"
    ).split()
    return dict(zip(names, args, strict=False)) | kwargs


def _scores(call: dict[str, Any]) -> torch.Tensor:
    return _expert_scores(call["hidden_states"], call["router_weight"])


def _output(call: dict[str, Any], ids: torch.Tensor) -> torch.Tensor:
    """The MoE's output with the experts ids for each token."""
    hidden_states = call["hidden_states"]
    pooled = (hidden_states.float() @ call["pooler_weight"].float().T).to(hidden_states.dtype)
    weights = _route_weights(_scores(call), ids, call["division_eps"], call["route_scale"])
    x = pooled.float()
    gain = call["pre_norm_weight"].float() + call["pre_gain_center"]
    x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + call["pre_eps"]) * gain
    x = _mxfp4_quantized(x.to(pooled.dtype).float())
    held = (call[name] for name in ("expert_mask", "w1", "w1_scale", "w2", "w2_scale"))
    routed = _routes(x, ids, *held).to(pooled.dtype)
    y = routed.float() * (call["post_norm_weight"].float() + call["post_gain_center"])
    scale = torch.rsqrt(y.square().mean(-1, keepdim=True) + call["post_eps"]) * weights.unsqueeze(-1)
    summed = _sum_over_ranks((y * scale).sum(1).to(pooled.dtype))
    return (summed.float() @ call["unpooler_weight"].float().T).to(pooled.dtype)


def _expert_scores(hidden_states: torch.Tensor, router_weight: torch.Tensor) -> torch.Tensor:
    return (hidden_states.float() @ router_weight.T).sigmoid()


def _ranked(biased: torch.Tensor) -> Any:
    """The experts by their biased scores, the largest first, of two alike the lower: the sort is stable."""
    return biased.sort(dim=-1, descending=True, stable=True)


def _route_weights(
    scores: torch.Tensor, ids: torch.Tensor, division_eps: float, route_scale: float
) -> torch.Tensor:
    picked = scores.gather(1, ids)
    return picked / (picked.sum(-1, keepdim=True) + division_eps) * route_scale


def _routes(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    expert_mask: torch.Tensor,
    w1: torch.Tensor,
    w1_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
) -> torch.Tensor:
    """Each route's float32 output [m, r, d] of the rows x, quantized already; zeros off this GPU."""
    out = x.new_zeros((*topk_ids.shape, x.shape[-1]))
    for slot, expert in enumerate(expert_mask.nonzero().flatten().tolist()):
        tokens, routes = (topk_ids == expert).nonzero(as_tuple=True)
        if len(tokens) == 0:
            continue
        gate, up = (x[tokens] @ _weight(w1[slot], w1_scale[slot]).T).chunk(2, dim=-1)
        # vLLM's decode MoE stores this in bf16 before the quantization
        inner = _mxfp4_quantized((torch.nn.functional.silu(gate) * up).to(torch.bfloat16).float())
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


def _sum_over_ranks(partial: torch.Tensor) -> torch.Tensor:
    """The ranks' partials summed in float32 and rounded to their dtype, the same bits on every rank."""
    total = partial.float()
    dist.all_reduce(total)
    return total.to(partial.dtype)


def _check_on_every_rank(judged: Correctness, actual: dict[str, Any], names: tuple[str, ...]) -> Correctness:
    """judged, and that every rank's outputs of these names are the first rank's to the bit: ranks apart by a
    bit go on to route or to sample apart. Every rank calls this at once.
    """
    failures = dict(judged.failures)
    for name in names:
        mine = actual[name].contiguous().view(torch.uint8)
        first = mine.clone()
        dist.broadcast(first, src=0)
        differ = (mine != first).any().int()
        dist.all_reduce(differ, op=dist.ReduceOp.MAX)
        if differ.item():
            failures.setdefault(name, "the ranks return different values")
    return Correctness(metrics=judged.metrics, failures=failures)
