# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Correctness, EqualCriterion, Reference, ToleranceCriterion

# vLLM v0.35.0 tests/kernels/moe/test_rocm_aiter_topk.py: test_rocm_aiter_shared_routed_router, without a
# gate (mistral_large_4, deepseek_v2_lite), checks the routed slots with _assert_softmax_topk and the shared
# slots with torch.testing.assert_close: float32's defaults, atol 1e-5 and rtol 1.3e-6, ids exact.
FLOAT32_ASSERT_CLOSE = ToleranceCriterion(atol=1e-5, rtol=1.3e-6)


class AiterSharedRoutedFusedMoERouterReference(Reference):
    """The softmax top-k in float32, written to the routed slots of the first m rows of both buffers.

    A token's routed slots are compared as a set, in the order of their ids. Since BF16 logits can tie at the
    boundary, a kernel's set whose ids are distinct and in range and whose reference scores, sorted, equal the
    reference top_k scores is checked against the reference scores of those ids. Every other element of both
    buffers, written by no one here, must be left exactly as it was.
    """

    criteria = {
        "topk_weights_buffer": {torch.float32: FLOAT32_ASSERT_CLOSE},
        "topk_ids_buffer": {torch.int32: EqualCriterion()},
    }

    def run(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        topk_weights_buffer: torch.Tensor,
        topk_ids_buffer: torch.Tensor,
        top_k: int,
        renormalize: bool,
        num_fused_shared_experts: int,
        has_shared_expert_gate: bool,
    ) -> None:
        tokens = router_logits.shape[0]
        weights, ids = router_logits.float().softmax(dim=-1).topk(top_k, dim=-1)
        if renormalize:
            weights = weights / weights.sum(dim=-1, keepdim=True)
        topk_weights_buffer[:tokens, :top_k] = weights
        topk_ids_buffer[:tokens, :top_k] = ids.int()

    def check(self, actual: dict[str, Any], expected: dict[str, Any]) -> Correctness:
        """As Reference's, after boundary ties are resolved as the kernel chose and each token's routed slots
        are put in the order of their ids; then the weights outside the routed slots must be equal.
        """
        actual_weights = actual["topk_weights_buffer"]
        expected_weights = expected["topk_weights_buffer"]
        if actual_weights.shape != expected_weights.shape or actual_weights.dtype != expected_weights.dtype:
            return super().check(actual, expected)
        tokens = expected["router_logits"].shape[0]
        top_k = expected["top_k"]
        checked = super().check(_routes_in_order(actual, tokens, top_k), _with_ties(actual, expected))
        untouched = torch.ones_like(expected_weights, dtype=torch.bool)
        untouched[:tokens, :top_k] = False
        changed = int((actual_weights[untouched] != expected_weights[untouched]).sum())
        if not changed:
            return checked
        failure = f"{changed} elements outside the routed slots written"
        if "topk_weights_buffer" in checked.failures:
            failure = f"{checked.failures['topk_weights_buffer']}; {failure}"
        failures = checked.failures | {"topk_weights_buffer": failure}
        return Correctness(metrics=checked.metrics, failures=failures)


def _with_ties(actual: dict[str, Any], expected: dict[str, Any]) -> dict[str, Any]:
    """expected, the kernel's routed slots taken for each token whose set has the reference top_k scores,
    then put in order. Other tokens keep the reference's set, so their ids fail the exact check.
    """
    tokens = expected["router_logits"].shape[0]
    top_k = expected["top_k"]
    actual_ids = actual["topk_ids_buffer"][:tokens, :top_k]
    scores = expected["router_logits"].float().softmax(dim=-1)
    experts = scores.shape[1]
    top_scores = scores.topk(top_k, dim=-1).values
    selected = scores.gather(1, actual_ids.long().clamp(0, experts - 1))
    sorted_ids = actual_ids.sort(dim=-1).values
    # vLLM's _assert_softmax_topk checks only the cutoff, which admits two tied experts in place of a
    # better one
    same_scores = (selected.sort(dim=-1, descending=True).values == top_scores).all(dim=-1)
    accepted = (
        ((actual_ids >= 0) & (actual_ids < experts)).all(dim=-1)
        & (sorted_ids[:, 1:] != sorted_ids[:, :-1]).all(dim=-1)
        & same_scores
    ).unsqueeze(1)
    weights = selected
    if expected["renormalize"]:
        weights = weights / weights.sum(dim=-1, keepdim=True)
    weights_buffer = expected["topk_weights_buffer"].clone()
    ids_buffer = expected["topk_ids_buffer"].clone()
    weights_buffer[:tokens, :top_k] = torch.where(accepted, weights, weights_buffer[:tokens, :top_k])
    ids_buffer[:tokens, :top_k] = torch.where(accepted, actual_ids, ids_buffer[:tokens, :top_k])
    tied = expected | {"topk_weights_buffer": weights_buffer, "topk_ids_buffer": ids_buffer}
    return _routes_in_order(tied, tokens, top_k)


def _routes_in_order(values: dict[str, Any], tokens: int, top_k: int) -> dict[str, Any]:
    """values with copies of both buffers, each token's routed slots in the order of their ids."""
    weights_buffer = values["topk_weights_buffer"].clone()
    ids_buffer = values["topk_ids_buffer"].clone()
    ids, order = ids_buffer[:tokens, :top_k].sort(dim=-1)
    weights_buffer[:tokens, :top_k] = weights_buffer[:tokens, :top_k].gather(1, order)
    ids_buffer[:tokens, :top_k] = ids
    return values | {"topk_weights_buffer": weights_buffer, "topk_ids_buffer": ids_buffer}
