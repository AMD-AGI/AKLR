# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch
import torch.distributed as dist

from aklr.core.operator import DistReference, ToleranceCriterion
from aklr.core.operator.criteria import BF16_SNR
from aklr.core.operator.reference import Correctness

GROUP = 32  # the columns an MXFP8 scale covers
E8M0_BIAS = 127  # an e8m0 scale is 2 ** (its byte - 127)


class MiniMaxM3AttentionNormReference(DistReference):
    """The norm in float32, rounded where vLLM rounds: the sum over the ranks, the normed rows and the
    residual to bf16, and the normed rows to MXFP8.
    """

    # x_q by the values it stands for. The reference quantizes as the kernels do, so the error of MXFP8 is not
    # in it.
    criteria = {
        "x_q": {torch.float32: BF16_SNR},
        "x_scale": {torch.uint8: ToleranceCriterion(atol=1, rtol=0)},
        "normed": {torch.bfloat16: BF16_SNR},
        "residual_out": {torch.bfloat16: BF16_SNR},
    }

    def run(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor,
        norm_weight: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, ...]:
        total = _sum_over_ranks(hidden_states).float() + residual.float()
        rstd = torch.rsqrt(total.square().mean(-1, keepdim=True) + eps)
        normed = (total * rstd * (1.0 + norm_weight.float())).to(hidden_states.dtype)
        x_q, x_scale = _mxfp8(normed.float())
        return x_q, x_scale, normed, total.to(hidden_states.dtype)

    def check(self, actual: dict[str, Any], expected: dict[str, Any]) -> Correctness:
        """x_q is judged by the values it stands for with x_scale: a group whose largest value is where the
        scale goes up may have the next scale, and its codes with it.
        """
        judged = super().check(
            actual | {"x_q": _values(actual["x_q"], actual["x_scale"])},
            expected | {"x_q": _values(expected["x_q"], expected["x_scale"])},
        )
        return _check_on_every_rank(judged, actual, ("x_q", "x_scale", "normed", "residual_out"))


def _sum_over_ranks(partial: torch.Tensor) -> torch.Tensor:
    """The ranks' partials summed in float32 in the ranks' order and rounded to their dtype."""
    parts = [torch.empty_like(partial) for _ in range(dist.get_world_size())]
    dist.all_gather(parts, partial.contiguous())
    total = parts[0].float()
    for part in parts[1:]:
        total = total + part.float()
    return total.to(partial.dtype)


def _mxfp8(rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Float32 rows in MXFP8 as vLLM quantizes them: the scale of 32 columns is 2 ** (e - 8), 2 ** e their
    largest magnitude rounded up from 1.75 * 2 ** e, else down, as an e8m0 byte e - 8 + 127.
    """
    groups = rows.unflatten(-1, (-1, GROUP))
    largest = groups.abs().amax(-1)
    mantissa, exponent = torch.frexp(largest)  # mantissa in [0.5, 1)
    exponent = exponent - 1 + (mantissa >= 0.875).int()
    scale = (exponent - 8 + E8M0_BIAS).clamp(0, 254).where(largest > 0, 0)
    codes = torch.ldexp(groups, (E8M0_BIAS - scale).unsqueeze(-1)).flatten(-2)
    return codes.to(torch.float8_e4m3fn), scale.to(torch.uint8)


def _values(codes: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """The float32 values of MXFP8 rows, 2 ** (scale - 127) the scale of 32 columns. Codes of another dtype
    than e4m3 come back in float64, which no criterion here takes.
    """
    if codes.dtype != torch.float8_e4m3fn:
        return codes.double()
    groups = codes.float().unflatten(-1, (-1, GROUP))
    return torch.ldexp(groups, scale.int().unsqueeze(-1) - E8M0_BIAS).flatten(-2)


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
