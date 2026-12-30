# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Correctness, EqualCriterion, Reference
from aklr.core.operator.criteria import FP32_TOLERANCE


class FusedTopKRouterReference(Reference):
    """Compare routes by expert ID."""

    # Accept distinct experts tied at the boundary only when the full set of sorted scores matches the
    # reference top-k. Check weights against the selected experts.

    criteria = {
        "topk_weights": {torch.float32: FP32_TOLERANCE},
        "topk_ids": {torch.int32: EqualCriterion()},
    }

    def run(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        top_k: int,
        renormalize: bool,
        scoring_func: str,
        masks_padding: bool,
        indices_type: torch.dtype | None = None,
        input_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        weights, ids = router_logits.float().softmax(dim=-1).topk(top_k, dim=-1)
        if renormalize:
            weights = weights / weights.sum(dim=-1, keepdim=True)
        return weights, ids.int()

    def check(self, actual: dict[str, Any], expected: dict[str, Any]) -> Correctness:
        """As Reference's, with boundary ties resolved as the kernel chose and routes put in id order."""
        expected = _with_boundary_ties(actual, expected)
        actual_routes = _by_expert_id(actual)
        expected_routes = _by_expert_id(expected)
        return super().check(actual_routes, expected_routes)


def _with_boundary_ties(actual: dict[str, Any], expected: dict[str, Any]) -> dict[str, Any]:
    """expected, with the kernel's routes where vLLM's topk_gating test accepts them."""
    actual_ids = actual["topk_ids"]
    expected_ids = expected["topk_ids"]
    if actual_ids.shape != expected_ids.shape or actual_ids.dtype != expected_ids.dtype:
        return expected
    scores = expected["router_logits"].float().softmax(dim=-1)
    experts = scores.shape[1]
    top_scores = scores.topk(expected["top_k"], dim=-1).values
    in_range = (actual_ids >= 0) & (actual_ids < experts)
    selected = scores.gather(1, actual_ids.long().clamp(0, experts - 1))
    sorted_ids = actual_ids.sort(dim=-1).values
    distinct = (sorted_ids[:, 1:] != sorted_ids[:, :-1]).all(dim=-1)
    # Checking the cutoff alone can drop a better expert in favor of two tied ones.
    same_scores = (selected.sort(dim=-1, descending=True).values == top_scores).all(dim=-1)
    accepted = in_range.all(dim=-1) & distinct & same_scores
    weights = selected
    if expected["renormalize"]:
        weights = weights / weights.sum(dim=-1, keepdim=True)
    accepted = accepted.unsqueeze(1)
    return expected | {
        "topk_ids": torch.where(accepted, actual_ids, expected_ids),
        "topk_weights": torch.where(accepted, weights, expected["topk_weights"]),
    }


def _by_expert_id(values: dict[str, Any]) -> dict[str, Any]:
    """values with each token's ids and weights in the order of its ids."""
    ids, order = values["topk_ids"].sort(dim=-1)
    return values | {"topk_ids": ids, "topk_weights": values["topk_weights"].gather(1, order)}
