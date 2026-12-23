# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Correctness, EqualCriterion, Reference, ToleranceCriterion

# vLLM v0.35.0 tests/kernels/moe/test_routing.py: test_fused_topk_bias compares
# FusedTopKBiasRouter.select_experts with baseline_fused_topk_bias through
# assert_routing_results_close, sorted by expert id, ids exact and weights at (1e-3, 1e-3).
ROUTING_WEIGHTS_TOLERANCE = ToleranceCriterion(atol=1e-3, rtol=1e-3)


class FusedTopKBiasRouterReference(Reference):
    """The bias-corrected routing in float32, the fused shared experts
    after it. A token's routes are compared as a set: both sides are put in the order of their expert ids
    before the criteria are applied.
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
        global_num_experts: int,
        scoring_func: str,
        e_score_correction_bias: torch.Tensor,
        renormalize: bool,
        routed_scaling_factor: float,
        image_sentinel_lo: int,
        num_fused_shared_experts: int,
        shared_expert_weight: float,
        masks_padding: bool,
        indices_type: torch.dtype | None = None,
        input_ids: torch.Tensor | None = None,
        hash_indices_table: torch.Tensor | None = None,
        bias_vl: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits = router_logits.float()
        scores = logits.softmax(dim=-1) if scoring_func == "softmax" else logits.sigmoid()
        ids = (scores + e_score_correction_bias.float()).topk(top_k, dim=-1).indices
        weights = scores.gather(1, ids)
        if renormalize:
            weights = weights / weights.sum(dim=-1, keepdim=True)
        weights = weights * routed_scaling_factor
        tokens = scores.shape[0]
        shared_ids = torch.arange(global_num_experts, global_num_experts + num_fused_shared_experts)
        shared_ids = shared_ids.to(ids.device).expand(tokens, num_fused_shared_experts)
        shared_weights = torch.full_like(shared_ids, shared_expert_weight, dtype=torch.float32)
        return torch.cat([weights, shared_weights], dim=-1), torch.cat([ids, shared_ids], dim=-1).int()

    def check(self, actual: dict[str, Any], expected: dict[str, Any]) -> Correctness:
        """As Reference's, after each side's routes are put in the order of their expert ids."""
        return super().check(_by_expert_id(actual), _by_expert_id(expected))


def _by_expert_id(values: dict[str, Any]) -> dict[str, Any]:
    """values with each token's ids and weights in the order of its ids."""
    ids, order = values["topk_ids"].sort(dim=-1)
    return values | {"topk_ids": ids, "topk_weights": values["topk_weights"].gather(1, order)}
