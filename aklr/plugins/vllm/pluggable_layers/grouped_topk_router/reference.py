# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Correctness, EqualCriterion, Reference, ToleranceCriterion

# vLLM v0.35.0 tests/kernels/moe/test_routing.py: test_grouped_topk compares
# GroupedTopKRouter.select_experts with baseline_grouped_topk through assert_routing_results_close,
# sorted by expert id, ids exact and weights at (1e-3, 1e-3).
ROUTING_WEIGHTS_TOLERANCE = ToleranceCriterion(atol=1e-3, rtol=1e-3)


class GroupedTopKRouterReference(Reference):
    """The grouped routing in float32. A token's routes are compared as
    a set: both sides are put in the order of their expert ids before the criteria are applied.
    """

    criteria = {
        "topk_weights": {torch.float32: ROUTING_WEIGHTS_TOLERANCE},
        "topk_ids": {torch.int32: EqualCriterion()},
    }

    def run(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        top_k: int,
        renormalize: bool,
        num_expert_group: int,
        topk_group: int,
        scoring_func: str,
        routed_scaling_factor: float,
        e_score_correction_bias: torch.Tensor,
        num_fused_shared_experts: int,
        masks_padding: bool,
        indices_type: torch.dtype | None = None,
        input_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        scores = router_logits.float().sigmoid()
        tokens, experts = scores.shape
        group_size = experts // num_expert_group
        choice = scores + e_score_correction_bias.float()
        grouped = choice.view(tokens, num_expert_group, group_size)
        group_scores = grouped.topk(2, dim=-1).values.sum(dim=-1)
        groups = group_scores.topk(topk_group, dim=-1).indices
        group_mask = torch.zeros_like(group_scores, dtype=torch.bool).scatter(1, groups, True)
        expert_mask = group_mask.repeat_interleave(group_size, dim=1)
        ids = choice.masked_fill(~expert_mask, float("-inf")).topk(top_k, dim=-1).indices
        weights = scores.gather(1, ids)
        if renormalize:
            weights = weights / weights.sum(dim=-1, keepdim=True)
        weights = weights * routed_scaling_factor
        return weights, ids.int()

    def check(self, actual: dict[str, Any], expected: dict[str, Any]) -> Correctness:
        """As Reference's, after each side's routes are put in the order of their expert ids."""
        return super().check(_by_expert_id(actual), _by_expert_id(expected))


def _by_expert_id(values: dict[str, Any]) -> dict[str, Any]:
    """values with each token's ids and weights in the order of its ids."""
    ids, order = values["topk_ids"].sort(dim=-1)
    return values | {"topk_ids": ids, "topk_weights": values["topk_weights"].gather(1, order)}
