# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch
import torch.distributed as dist

from aklr.core.operator import DistReference, SNRCriterion
from aklr.core.operator.reference import Correctness

BF16, FP8 = torch.bfloat16, torch.float8_e4m3fn
FP8_MAX = 448.0
MX_GROUP = 32  # the values, or the rows and columns of an fp8 weight, a scale is for
TILE = 16  # the rows, and the columns, of a tile of aiter's shuffle_weight
EPS = 1e-20  # the model's rms_norm_eps
LEAST_DOT = 1e-6  # what the gate takes the root of at least


def bf16(t: torch.Tensor) -> torch.Tensor:
    """t rounded to bf16, in fp32."""
    return t.to(BF16).float()


def group_sum(own: torch.Tensor) -> torch.Tensor:
    """The ranks' tensors summed in rank order, in bf16."""
    of_ranks = [torch.empty_like(own) for _ in range(dist.get_world_size())]
    dist.all_gather(of_ranks, own)
    return bf16(torch.stack(of_ranks).sum(dim=0))


def entering(c: dict[str, Any]) -> torch.Tensor:
    """The streams [rows, 4, hidden] with the output of the layer before added."""
    output = group_sum(c["mlp_out"].float())[:, None]
    carried = torch.einsum("rji,rjd->rid", c["comb"], c["residual"].float())
    return bf16(c["post"][:, :, None] * output + carried)


def entries(c: dict[str, Any]) -> torch.Tensor:
    """Each row's entries of the table side by side, [rows, looked_up]: each is one rank's, exact in bf16."""
    local = c["hash_ids"] - c["row_start"]
    held = (local >= 0) & (local < len(c["table_weight"]))
    local = local * held
    scale = torch.exp2(c["table_codes"][local].float() - 127).repeat_interleave(MX_GROUP, dim=-1)
    return group_sum(c["table_weight"][local].float() * scale * held[..., None]).flatten(1)


def mxfp8(x: torch.Tensor) -> torch.Tensor:
    """x as an fp8 linear takes it, in fp32: E4M3 at a power of two for each 32 values of a row."""
    groups = x.unflatten(-1, (-1, MX_GROUP))
    largest = groups.abs().amax(-1, keepdim=True).clamp(min=torch.finfo(torch.float32).tiny)
    mantissa, exponent = torch.frexp(largest / FP8_MAX)  # mantissa in [0.5, 1)
    scale = torch.ldexp(torch.ones_like(mantissa), exponent - (mantissa == 0.5).int())
    return ((groups / scale).to(FP8).float() * scale).flatten(-2)


def projected(c: dict[str, Any], x: torch.Tensor) -> torch.Tensor:
    """wkv of x, in bf16."""
    weight = c["wkv_weight"]
    if c["shuffled"]:
        rows, cols = weight.shape
        weight = weight.view(rows // TILE, cols // TILE, TILE, TILE).transpose(1, 2).reshape(rows, cols)
    scale = torch.exp2(c["wkv_codes"].float() - 127)
    scale = scale.repeat_interleave(MX_GROUP, 0).repeat_interleave(MX_GROUP, 1)
    return bf16(mxfp8(x) @ (weight.float() * scale).T)


def inverse_rms(x: torch.Tensor) -> torch.Tensor:
    return (x.square().mean(-1) + EPS).rsqrt()


class DeepseekV41EngramReference(DistReference):
    """The sum the layer before left, the lookup, wkv and the gate, each rounded to bf16 where sglang rounds
    it; the gate is in fp32 and rounded once, with the sum.
    """

    # of what is added to the streams (check). sglang's own functions give 59 and more over 128 of the
    # initializer's steps; one scale code of wkv's 153600 off by one 42 to 48
    criteria = {"residual_new": {BF16: SNRCriterion(min_db=55)}}

    def run(self, **c: Any) -> torch.Tensor:
        streams = entering(c)
        keys, value = projected(c, entries(c)).split(streams[0].numel(), dim=1)
        keys = keys.view_as(streams)
        weight = c["q_weight"].float() * c["k_weight"].float()
        dot = (streams * weight * keys).sum(-1) * inverse_rms(streams) * inverse_rms(keys)
        dot = dot * streams.shape[-1] ** -0.5
        gate = torch.sigmoid(torch.copysign(dot.abs().clamp(min=LEAST_DOT).sqrt(), dot))
        if c["image_token_id"] is not None:
            gate = gate * (c["input_ids"] != c["image_token_id"])[:, None]
        return (streams + gate[..., None] * value[:, None]).to(BF16)

    def check(self, actual: dict[str, Any], expected: dict[str, Any]) -> Correctness:
        """Of what is added to the streams, which residual_new carries: as Reference.check. Every rank has to
        call it at once.
        """
        streams = entering(expected)
        actual, expected = (
            {"residual_new": (each["residual_new"].float() - streams).to(BF16)} for each in (actual, expected)
        )
        return super().check(actual, expected)
