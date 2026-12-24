# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import DistReference, EqualCriterion
from aklr.core.operator.criteria import BF16_SNR, FP32_TOLERANCE
from aklr.core.operator.reference import Correctness
from aklr.plugins.vllm.models.muse_spark.layers.moe_tail.reference import check_on_every_rank

# Two biased scores closer than this, absolute and relative, are a float32 rounding of a logit apart: a right
# kernel that sums the logit in another order may rank them the other way
TIE = 2e-6


class MuseSparkMoEFrontReference(DistReference):
    """The pooler, the router and the routing in float32."""

    criteria = {
        "pooled": {torch.bfloat16: BF16_SNR},
        "topk_weights": {torch.float32: FP32_TOLERANCE},
        "topk_ids": {torch.int32: EqualCriterion()},
    }

    def run(
        self,
        hidden_states: torch.Tensor,
        router_weight: torch.Tensor,
        expert_bias: torch.Tensor,
        pooler_weight: torch.Tensor,
        top_k: int,
        division_eps: float,
        route_scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        scores = expert_scores(hidden_states, router_weight)
        ids = ranked(scores + expert_bias).indices[:, :top_k]
        pooled = (hidden_states.float() @ pooler_weight.float().T).to(hidden_states.dtype)
        return pooled, route_weights(scores, ids, division_eps, route_scale), ids.to(torch.int32)

    def check(self, actual: dict[str, Any], expected: dict[str, Any]) -> Correctness:
        """As Reference's, but two experts whose biased scores are within TIE may be taken for one another:
        the kernel's are to be distinct, each within TIE of the score the reference has in its place, and its
        weights are judged as those of its own experts.
        """
        ids, right = actual["topk_ids"], expected["topk_ids"]
        if (ids.shape, ids.dtype) == (right.shape, right.dtype):
            scores = expert_scores(expected["hidden_states"], expected["router_weight"])
            biased = scores + expected["expert_bias"]
            if bool(((ids < 0) | (ids >= scores.shape[1])).any()):
                return Correctness(metrics={}, failures={"topk_ids": "an expert the server has not"})
            largest = biased.gather(1, right.long())
            near = (biased.gather(1, ids.long()) - largest).abs() <= TIE * (1 + largest.abs())
            distinct = (ids.sort(-1).values.diff(dim=-1) != 0).all(-1, keepdim=True)
            weights = route_weights(scores, ids.long(), expected["division_eps"], expected["route_scale"])
            expected = expected | {
                "topk_ids": torch.where(near & distinct, ids, right),
                "topk_weights": weights,
            }
        judged = super().check(actual, expected)
        return check_on_every_rank(judged, actual, ("pooled", "topk_weights", "topk_ids"))


def expert_scores(hidden_states: torch.Tensor, router_weight: torch.Tensor) -> torch.Tensor:
    return (hidden_states.float() @ router_weight.T).sigmoid()


def ranked(biased: torch.Tensor) -> Any:
    """The experts by their biased scores, the largest first, of two alike the lower: the sort is stable."""
    return biased.sort(dim=-1, descending=True, stable=True)


def route_weights(
    scores: torch.Tensor, ids: torch.Tensor, division_eps: float, route_scale: float
) -> torch.Tensor:
    picked = scores.gather(1, ids)
    return picked / (picked.sum(-1, keepdim=True) + division_eps) * route_scale
