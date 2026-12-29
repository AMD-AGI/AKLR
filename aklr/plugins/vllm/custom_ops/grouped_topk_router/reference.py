# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Correctness, EqualCriterion, Reference
from aklr.core.operator.criteria import FP32_TOLERANCE

_READ_ONLY = ("hidden_states", "gating_output", "e_score_correction_bias")


class GroupedTopkReference(Reference):
    """The grouped routing in float32."""

    criteria = {
        "topk_weights": {torch.float32: FP32_TOLERANCE},
        "topk_ids": {torch.int32: EqualCriterion()},
    }

    def run(
        self,
        hidden_states: torch.Tensor,
        gating_output: torch.Tensor,
        e_score_correction_bias: torch.Tensor,
        topk: int,
        renormalize: bool,
        num_expert_group: int,
        topk_group: int,
        scoring_func: str,
        routed_scaling_factor: float,
        num_fused_shared_experts: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        scores = gating_output.float().sigmoid()
        tokens, experts = scores.shape
        choice = scores + e_score_correction_bias.float()
        grouped = choice.view(tokens, num_expert_group, experts // num_expert_group)
        group_scores = grouped.topk(2, dim=-1).values.sum(dim=-1)
        groups = group_scores.topk(topk_group, dim=-1).indices
        group_mask = torch.zeros_like(group_scores, dtype=torch.bool).scatter(1, groups, True)
        expert_mask = group_mask.repeat_interleave(experts // num_expert_group, dim=1)
        ids = choice.masked_fill(~expert_mask, float("-inf")).topk(topk, dim=-1).indices
        weights = scores.gather(1, ids)
        if renormalize:
            weights = weights / weights.sum(dim=-1, keepdim=True)
        weights = weights * routed_scaling_factor
        return weights, ids.int()

    def check(self, actual: dict[str, Any], expected: dict[str, Any]) -> Correctness:
        """As Reference's, after each side's routes are put in the order of their expert ids."""
        result = super().check(_by_expert_id(actual), _by_expert_id(expected))
        metrics, failures = dict(result.metrics), dict(result.failures)
        for name in _READ_ONLY:
            value, failure = EqualCriterion().compare(actual[name], expected[name])
            if value is not None:
                metrics[name] = value
            if failure:
                failures[name] = failure
        return Correctness(metrics=metrics, failures=failures)


def _by_expert_id(values: dict[str, Any]) -> dict[str, Any]:
    """values with each token's ids and weights in the order of its ids."""
    ids, order = values["topk_ids"].sort(dim=-1)
    return values | {"topk_ids": ids, "topk_weights": values["topk_weights"].gather(1, order)}
