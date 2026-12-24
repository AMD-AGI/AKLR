# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The finalize of Muse Spark's routed experts on one GPU, served by AKLR."""

from collections.abc import Callable
from typing import Any

import torch
from vllm.models.muse_spark.amd.muse_moe_runner import MuseSparkTopKWeightAndReduce

from aklr.core.runtime import select
from aklr.plugins.vllm.models.muse_spark.layers.moe_finalize import operator


class AklrMuseSparkTopKWeightAndReduce(MuseSparkTopKWeightAndReduce):  # type: ignore[misc]  # vLLM's class
    """vLLM's reducer of the routes, the kernel picked for a call, else vLLM's own apply. experts is what
    wrote the routes, AKLR's MuseSparkAiterExperts: it holds them, and the mask of the experts of this GPU.
    """

    def __init__(
        self, post_expert_norm_fn: Callable[..., torch.Tensor], *, pre_norm_all_reduce: bool, experts: Any
    ) -> None:
        super().__init__(
            post_expert_norm_fn,
            pre_norm_all_reduce=pre_norm_all_reduce,
            take_route_output=experts._take_route_output,
            take_route_expert_map=experts._take_route_expert_map,
        )
        self._experts = experts

    def apply(
        self,
        output: torch.Tensor | None,
        fused_expert_output: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        apply_router_weight_on_input: bool,
    ) -> torch.Tensor:
        """vLLM's MuseSparkTopKWeightAndReduce.apply."""
        mask = self._experts.take_expert_mask()
        routed, norm = self._experts._route_output, self.fused_norm
        # the layer's kernel reads every route: not where the experts left some unwritten
        if self._experts.leave_finalize and routed is not None and self._experts._route_expert_map is None:
            self._experts.unfinalized = (self._experts._take_route_output(), topk_weights)
            return output  # unwritten: the layer does not read it
        choice = None
        if (
            not (apply_router_weight_on_input or self.pre_norm_all_reduce or output is None)
            and not (mask is None or routed is None or norm is None)
            and norm.has_weight
            and norm.applies_weight_before_norm
        ):
            inputs = (
                output,
                routed,
                topk_weights,
                topk_ids,
                mask,
                norm.weight,
                norm.variance_epsilon,
                norm.fused_gain_center,
            )
            # select: vLLM's apply takes the routes from the experts itself, not from the operator's inputs
            choice = select(operator.MuseSparkMoEFinalize, inputs, {})
        if choice is None:
            return super().apply(  # type: ignore[no-any-return]  # vLLM's
                output, fused_expert_output, topk_weights, topk_ids, apply_router_weight_on_input
            )
        # taken, as vLLM's apply takes them
        self._experts._take_route_output()
        self._experts._take_route_expert_map()
        choice.run(*inputs)
        return output
