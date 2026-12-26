# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Correctness, EqualCriterion, Reference, ToleranceCriterion
from aklr.core.operator.criteria import FP16_TOLERANCE, FP32_TOLERANCE

# vLLM v0.35.0 tests/kernels/moe/test_routing.py: test_fused_topk_bias checks fused_topk_bias, the
# routing ZeroExpertRouter calls, sorted by expert id, ids exact and weights at (1e-3, 1e-3).
ROUTING_WEIGHTS_TOLERANCE = ToleranceCriterion(atol=1e-3, rtol=1e-3)
# vLLM v0.35.0 tests/kernels/moe/test_zero_expert_moe.py:
# test_zero_expert_moe_zero_expert_is_identity compares the router's bf16 zero_expert_output with
# (hidden_states.float() * zero_weight).to(hidden_states.dtype) at (1e-3, 1e-3).
ZERO_EXPERT_OUTPUT_BF16_TOLERANCE = ToleranceCriterion(atol=1e-3, rtol=1e-3)


class ZeroExpertRouterReference(Reference):
    """The routing and the zero experts' output in float32, each rounded once to its dtype. A token's routes
    are compared as a set: both sides are put in the order of their expert ids, and of their weights among
    equal ids, the zero experts' routes all being expert 0, before the criteria are applied.
    """

    criteria = {
        "topk_weights": {torch.float32: ROUTING_WEIGHTS_TOLERANCE},
        "topk_ids": {torch.int32: EqualCriterion()},
        "zero_expert_output": {
            torch.bfloat16: ZERO_EXPERT_OUTPUT_BF16_TOLERANCE,
            torch.float16: FP16_TOLERANCE,
            torch.float32: FP32_TOLERANCE,
        },
    }

    def run(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        top_k: int,
        e_score_correction_bias: torch.Tensor,
        num_logical_experts: int,
        zero_expert_type: str,
        scoring_func: str,
        renormalize: bool,
        routed_scaling_factor: float,
        aiter_fused_moe: bool,
        indices_type: torch.dtype | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = router_logits.float()
        scores = logits.softmax(dim=-1) if scoring_func == "softmax" else logits.sigmoid()
        ids = (scores + e_score_correction_bias.float()).topk(top_k, dim=-1).indices
        weights = scores.gather(1, ids)
        if renormalize:
            weights = weights / weights.sum(dim=-1, keepdim=True)
        weights = weights * routed_scaling_factor
        zero = ids >= num_logical_experts
        zero_weight = weights.masked_fill(~zero, 0.0).sum(dim=-1, keepdim=True)
        zero_expert_output = (hidden_states.float() * zero_weight).to(hidden_states.dtype)
        return weights.masked_fill(zero, 0.0), ids.masked_fill(zero, 0).int(), zero_expert_output

    def check(self, actual: dict[str, Any], expected: dict[str, Any]) -> Correctness:
        """As Reference's, after each side's routes are put in order."""
        return super().check(_in_order(actual), _in_order(expected))


def _in_order(values: dict[str, Any]) -> dict[str, Any]:
    """values with each token's routes ordered by id, and by weight among equal ids."""
    by_weight = values["topk_weights"].argsort(dim=-1, stable=True)
    ids = values["topk_ids"].gather(1, by_weight)
    weights = values["topk_weights"].gather(1, by_weight)
    ids, by_id = ids.sort(dim=-1, stable=True)
    return values | {"topk_ids": ids, "topk_weights": weights.gather(1, by_id)}
