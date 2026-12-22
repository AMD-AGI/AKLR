# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import math

import torch

from aklr.core.operator import Reference
from aklr.core.operator.criteria import FP32_TOLERANCE, EqualCriterion

_LOG2E = 1.4426950408889634
_LN2 = 0.6931471805599453
# topk_gating divides the weights by at least this, so a zero sum does not divide
_RENORM_SUM_FLOOR = 1e-20


def _scores(gating_output: torch.Tensor, score_func: str) -> torch.Tensor:
    """aiter's scores of the experts, in float32."""
    logits = gating_output.float()
    if score_func == "sigmoid":
        scores = logits.sigmoid()
        # aiter's reciprocal instruction flushes a subnormal result to zero
        return scores.masked_fill(scores < torch.finfo(torch.float32).tiny, 0.0)
    # sqrt(softplus), as aiter computes it. +inf counts as the largest float: it ranks first, yet its weight
    # still sums to a finite value.
    logits = logits.clamp(max=torch.finfo(torch.float32).max)
    softplus = torch.log2(1 + torch.exp2(logits * _LOG2E)) * _LN2
    return torch.where(logits > 20, logits, softplus).sqrt()


def _keep_groups(choice: torch.Tensor, groups: int, kept: int) -> torch.Tensor:
    """choice with the experts of every group but the kept ones at -inf. A group ranks by the sum of its two
    best choices, ties to the lower group.
    """
    if kept == groups:
        return choice
    tokens, experts = choice.shape
    size = experts // groups
    best_two = choice.view(tokens, groups, size).topk(2, dim=-1).values.sum(dim=-1)
    dropped = best_two.sort(dim=-1, descending=True, stable=True).indices[:, kept:]
    mask = torch.zeros(tokens, groups, dtype=torch.bool, device=choice.device).scatter_(1, dropped, True)
    return choice.masked_fill(mask.repeat_interleave(size, dim=1), -math.inf)


def _pick(scores: torch.Tensor, choice: torch.Tensor, picks: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The ids picked by choice, ties to the lower id, and their scores. As in aiter, a pick with no finite
    choice left weighs zero and takes the lowest id not yet picked, past the last expert if need be.
    """
    padding = max(picks - choice.shape[1], 0)
    choice = torch.nn.functional.pad(choice, (0, padding), value=-math.inf)
    scores = torch.nn.functional.pad(scores, (0, padding))
    ids = choice.sort(dim=-1, descending=True, stable=True).indices[:, :picks]
    live = choice.gather(1, ids) > -math.inf
    return ids, torch.where(live, scores.gather(1, ids), 0.0)


def _as_float32(value: float, device: torch.device) -> torch.Tensor:
    """A Python number as aiter's float takes it: past the largest float, it is infinite."""
    return torch.tensor(value, dtype=torch.float64, device=device).float()


def _write(
    weights: torch.Tensor,
    ids: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    num_valid_rows: torch.Tensor | None,
) -> None:
    """Writes the weights and ids. Rows at or past the first element of num_valid_rows are padding, which
    aiter writes as id -1 and weight 0.
    """
    ids = ids.int()
    if num_valid_rows is not None:
        rows = max(int(num_valid_rows.reshape(-1)[0]), 0)
        weights[rows:] = 0
        ids[rows:] = -1
    topk_weights.copy_(weights)
    topk_ids.copy_(ids)


class BiasedGroupedTopkReference(Reference):
    """Pick experts of the kept groups by sigmoid score plus bias, weighted by score."""

    criteria = {"topk_weights": {torch.float32: FP32_TOLERANCE}, "topk_ids": {torch.int32: EqualCriterion()}}

    def run(
        self,
        gating_output: torch.Tensor,
        correction_bias: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        num_expert_group: int,
        topk_group: int,
        need_renorm: bool,
        routed_scaling_factor: float = 1.0,
        num_valid_rows: torch.Tensor | None = None,
    ) -> None:
        if not gating_output.shape[0]:  # aiter returns before it reads anything
            return
        scores = _scores(gating_output, "sigmoid")
        choice = _keep_groups(scores + correction_bias.float(), num_expert_group, topk_group)
        ids, weights = _pick(scores, choice, topk_ids.shape[1])
        scale = _as_float32(routed_scaling_factor, weights.device)
        if need_renorm:
            total = weights.sum(dim=-1, keepdim=True)
            # a row whose weights sum to no more than zero weighs zero
            scale = torch.where(total > 0, scale / total, 0.0)
        _write(weights * scale, ids, topk_weights, topk_ids, num_valid_rows)


class TopkGatingReference(Reference):
    """Pick experts by score plus bias, weighted by score."""

    criteria = {
        "topk_weights": {torch.float32: FP32_TOLERANCE},
        "topk_indices": {torch.int32: EqualCriterion()},
    }

    def run(
        self,
        topk_weights: torch.Tensor,
        topk_indices: torch.Tensor,
        gating_output: torch.Tensor,
        correction_bias: torch.Tensor | None = None,
        need_renorm: bool = True,
        routed_scaling_factor: float = 1.0,
        score_func: str = "sqrtsoftplus",
        num_shared_experts: int = 0,
        num_valid_rows: torch.Tensor | None = None,
    ) -> None:
        assert correction_bias is not None
        scores = _scores(gating_output, score_func)
        ids, weights = _pick(scores, scores + correction_bias.float(), topk_indices.shape[1])
        scale = _as_float32(routed_scaling_factor, weights.device)
        if need_renorm:
            total = weights.sum(dim=-1, keepdim=True)
            # fmax, as aiter's, also floors a NaN sum
            scale = scale / torch.fmax(total, total.new_tensor(_RENORM_SUM_FLOOR))
        _write(weights * scale, ids, topk_weights, topk_indices, num_valid_rows)
