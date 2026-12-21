# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.operator import Reference
from aklr.core.operator.criteria import FP32_TOLERANCE, EqualCriterion


def _biased_topk(
    gating_output: torch.Tensor,
    correction_bias: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    need_renorm: bool,
    routed_scaling_factor: float,
) -> None:
    """Rank by biased score, breaking ties in favor of lower expert ids, but use unbiased weights."""
    scores = gating_output.float().sigmoid()
    ranked = (scores + correction_bias.float()).sort(dim=-1, descending=True, stable=True).indices
    chosen = ranked[..., : topk_ids.shape[-1]]
    weights = scores.gather(-1, chosen)
    if need_renorm:
        weights = weights / weights.sum(dim=-1, keepdim=True)
    topk_weights.copy_(weights * routed_scaling_factor)
    topk_ids.copy_(chosen)


class BiasedGroupedTopkReference(Reference):
    """Choose experts across all groups, since no group is dropped."""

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
        _biased_topk(
            gating_output, correction_bias, topk_weights, topk_ids, need_renorm, routed_scaling_factor
        )


class TopkGatingReference(Reference):
    """Choose experts in one group by sigmoid score plus bias."""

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
        _biased_topk(
            gating_output, correction_bias, topk_weights, topk_indices, need_renorm, routed_scaling_factor
        )
