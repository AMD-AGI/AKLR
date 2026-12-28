# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch
import torch.distributed as dist

from aklr.core.operator import DistReference
from aklr.core.operator.criteria import BF16_SNR, EqualCriterion, ToleranceCriterion
from aklr.core.operator.reference import Correctness

GROUP = 32  # the columns an MXFP8 scale covers
E8M0_BIAS = 127  # an e8m0 scale is 2 ** (its byte - 127)
BLOCK = 16  # the entries of a block of the sort
TIE = 1e-5  # two selection values nearer than this may be told apart either way


class MiniMaxM3MoEFrontReference(DistReference):
    """The front in float32, rounded where vLLM rounds: the sum over the ranks, the normed rows and the
    residual to bf16, and the normed rows to MXFP8; the router in float64.
    """

    # What follows the normed rows is judged for the kernel's own: check puts it in expected. The weights'
    # tolerance is a float32 router's.
    criteria = {
        "residual_out": {torch.bfloat16: BF16_SNR},
        "normed": {torch.bfloat16: BF16_SNR},
        "x_q": {torch.float32: EqualCriterion()},
        "x_scale": {torch.uint8: EqualCriterion()},
        "topk_ids": {torch.int32: EqualCriterion()},
        "topk_weights": {torch.float32: ToleranceCriterion(atol=1e-7, rtol=1e-5)},
        "sorted_ids": {torch.int32: EqualCriterion()},
        "sorted_weights": {torch.float32: EqualCriterion()},
        "sorted_expert_ids": {torch.int32: EqualCriterion()},
        "num_valid_ids": {torch.int32: EqualCriterion()},
        "moe_buf": {torch.bfloat16: EqualCriterion()},
    }

    def run(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor,
        norm_weight: torch.Tensor,
        router_weight: torch.Tensor,
        expert_bias: torch.Tensor,
        eps: float,
        top_k: int,
        route_scale: float,
    ) -> tuple[torch.Tensor, ...]:
        total = _sum_over_ranks(hidden_states).float() + residual.float()
        rstd = torch.rsqrt(total.square().mean(-1, keepdim=True) + eps)
        normed = (total * rstd * (1.0 + norm_weight.float())).to(torch.bfloat16)
        scores = _scores(normed, router_weight)
        ids = (scores + expert_bias.double()).sort(dim=-1, descending=True, stable=True).indices[:, :top_k]
        weights = _route_weights(scores, ids, route_scale)
        return (
            total.to(torch.bfloat16),
            normed,
            *_mxfp8(normed.float()),
            ids.int(),
            weights,
            *_sort(ids.int(), weights, router_weight.shape[0]),
            torch.zeros_like(normed),
        )

    def check(self, actual: dict[str, Any], expected: dict[str, Any]) -> Correctness:
        """A value of the normed rows two right kernels round apart moves what follows it: the MXFP8 rows, the
        routes and the sort are judged against those of the kernel's own normed rows, and its weights and its
        sort against those of its own routes.
        """
        ids, count = actual["topk_ids"], expected["router_weight"].shape[0]
        failures = {
            name: "of another shape or dtype"
            for name in ("normed", "topk_ids", "topk_weights", "sorted_ids", "sorted_weights")
            if (actual[name].shape, actual[name].dtype) != (expected[name].shape, expected[name].dtype)
        }
        if failures:  # alike on every rank
            return Correctness(metrics={}, failures=failures)
        ids = ids.clamp(0, count - 1)  # one out of range then differs from the kernel's, and fails
        scores = _scores(actual["normed"], expected["router_weight"])
        x_q, x_scale = _mxfp8(actual["normed"].float())
        entries = _sort(ids, actual["topk_weights"], count)
        valid = int(entries[3][0])
        written = {"sorted_ids": valid, "sorted_weights": valid, "sorted_expert_ids": valid // BLOCK}
        own = dict(zip((*written, "num_valid_ids"), entries, strict=True))
        wrong = _wrong_routes(scores + expected["expert_bias"].double(), ids.long())
        judged = super().check(
            actual
            | {"x_q": _values(actual["x_q"], actual["x_scale"])}
            | {name: actual[name][:size] for name, size in written.items()},
            expected
            | {"x_q": _values(x_q, x_scale), "x_scale": x_scale}
            | {"topk_ids": expected["topk_ids"] if wrong else ids}
            | {"topk_weights": _route_weights(scores, ids.long(), expected["route_scale"])}
            | own
            | {name: own[name][:size] for name, size in written.items()},
        )
        return _check_on_every_rank(
            judged,
            actual,
            ("residual_out", "normed", "x_q", "x_scale", "topk_ids", "topk_weights", "num_valid_ids"),
        )


def _scores(normed: torch.Tensor, router_weight: torch.Tensor) -> torch.Tensor:
    return (normed.double() @ router_weight.double().T).sigmoid()


def _route_weights(scores: torch.Tensor, ids: torch.Tensor, route_scale: float) -> torch.Tensor:
    picked = scores.gather(1, ids)
    return (picked / picked.sum(-1, keepdim=True) * route_scale).float()


def _wrong_routes(selection: torch.Tensor, ids: torch.Tensor) -> int:
    """The tokens whose ids are not as many distinct experts of the largest selection values: none of them may
    be more than TIE under the least of the right ones, nor may an expert more than TIE over it be left out.
    """
    least = selection.sort(-1, descending=True).values[:, ids.shape[1] - 1 : ids.shape[1]]
    chosen = torch.zeros_like(selection, dtype=torch.bool).scatter_(1, ids, True)
    right = (
        (chosen.sum(-1) == ids.shape[1])
        & (selection.gather(1, ids) >= least - TIE).all(-1)
        & (chosen | (selection <= least + TIE)).all(-1)
    )
    return int((~right).sum())


def _sort(ids: torch.Tensor, weights: torch.Tensor, experts: int) -> tuple[torch.Tensor, ...]:
    """The routes [tokens, top_k] as aiter's moe_sorting lays them out: the entries, their weights, each
    block's expert, and the count of entries with their padding, then of tokens.
    """
    tokens, top_k = ids.shape
    size = (tokens * top_k + experts * BLOCK - top_k + BLOCK - 1) // BLOCK * BLOCK
    sorted_ids = torch.full((size,), top_k << 24 | tokens, dtype=torch.int32, device=ids.device)
    sorted_weights = torch.zeros(size, dtype=torch.float32, device=ids.device)
    block_experts = torch.zeros(size // BLOCK, dtype=torch.int32, device=ids.device)
    end = 0
    for expert in ids.unique().tolist():
        token, route = (ids == expert).nonzero(as_tuple=True)
        blocks = -(-len(token) // BLOCK)
        sorted_ids[end : end + len(token)] = (route << 24 | token).int()
        sorted_weights[end : end + len(token)] = weights[token, route]
        block_experts[end // BLOCK : end // BLOCK + blocks] = expert
        end += blocks * BLOCK
    counts = torch.tensor([end, tokens], dtype=torch.int32, device=ids.device)
    return sorted_ids, sorted_weights, block_experts, counts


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
