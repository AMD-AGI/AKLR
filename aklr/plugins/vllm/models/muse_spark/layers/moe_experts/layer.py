# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Muse Spark's MXFP4 routed experts, served by AKLR: the classes vLLM builds them of, down to the one that
runs them. The kernels take the pooled rows before the pre-expert norm, which vLLM runs ahead of the experts,
so AklrMuseSparkMoE leaves the norm to them (defer_norm).
"""

from typing import Any

import torch
from vllm.models.muse_spark.amd.muse_moe_runner import (
    MuseSparkAiterExperts,
    MuseSparkQuarkOCPMXFusedMoE,
    MuseSparkRoutedExperts,
    MuseSparkTopKWeightAndReduce,
)
from vllm.models.muse_spark.amd.ops.fused_norm_expand import fused_rmsnorm_expand
from vllm.models.muse_spark.amd.ulysses_sp import attach_prequant, take_prequant
from vllm.models.muse_spark.common.layers import MuseSparkRMSNorm

from aklr.core.runtime import select
from aklr.plugins.vllm.models.muse_spark.layers.moe_experts import operator
from aklr.plugins.vllm.models.muse_spark.layers.moe_finalize.layer import AklrMuseSparkTopKWeightAndReduce


class AklrMuseSparkAiterExperts(MuseSparkAiterExperts):  # type: ignore[misc]  # vLLM's class
    """vLLM's experts with one output a route, the kernel picked for a call, else vLLM's own apply."""

    def __init__(self, moe_config: Any, quant_config: Any) -> None:
        super().__init__(moe_config, quant_config)
        self._deferred: tuple[torch.Tensor, MuseSparkRMSNorm] | None = None
        self._expert_mask: torch.Tensor | None = None
        # whether the finalize is to leave its work to the layer, then the routes and their weights it left
        self.leave_finalize = False
        self.unfinalized: tuple[torch.Tensor, torch.Tensor] | None = None

    def defer_norm(self, rows: torch.Tensor, norm: MuseSparkRMSNorm) -> None:
        """Leaves the pre-expert norm of rows, the next apply's hidden_states, to that apply."""
        self._deferred = (rows, norm)

    def take_expert_mask(self) -> torch.Tensor | None:
        """The mask of the experts whose routes the last apply left, given once."""
        mask, self._expert_mask = self._expert_mask, None
        return mask

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: Any,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: Any,
        apply_router_weight_on_input: bool,
    ) -> None:
        """vLLM's MuseSparkAiterExperts.apply. expert_map is aiter's mask here: 1 for this GPU's experts."""
        deferred, self._deferred = self._deferred, None
        if deferred is not None and not _same_rows(deferred[0], hidden_states):
            raise RuntimeError("Muse Spark's experts got other rows than those whose norm was left to them")
        self._expert_mask = expert_map
        weights = (topk_ids, expert_map, w1, self.quant_config.w1_scale, w2, self.quant_config.w2_scale)
        if not apply_router_weight_on_input and self._kernel(hidden_states, deferred, weights):
            return
        if deferred is not None:
            rows, norm = deferred
            # as vLLM's MuseSparkMoE._pool runs it
            hidden_states = fused_rmsnorm_expand(
                rows,
                norm.weight,
                norm.variance_epsilon,
                norm.fused_gain_center,
                False,
                topk_ids.shape[1],
            )
        super().apply(
            output,
            hidden_states,
            w1,
            w2,
            topk_weights,
            topk_ids,
            activation,
            global_num_experts,
            expert_map,
            a1q_scale,
            a2_scale,
            workspace13,
            workspace2,
            expert_tokens_meta,
            apply_router_weight_on_input,
        )

    def _kernel(
        self,
        hidden_states: torch.Tensor,
        deferred: tuple[torch.Tensor, MuseSparkRMSNorm] | None,
        weights: tuple[Any, ...],
    ) -> bool:
        """Whether a kernel ran the experts and left their routes for the finalize. The operators that write
        this GPU's routes alone come first, as they write an eighth of the other's.
        """
        # select: vLLM's apply returns nothing and leaves the routes on this object
        if deferred is not None:
            rows, norm = deferred
            inputs = (rows, norm.weight, *weights, norm.variance_epsilon, norm.fused_gain_center)
            owned = select(operator.MuseSparkOwnedExperts, inputs, {})
            if owned is None:
                every = select(operator.MuseSparkExperts, inputs, {})
                if every is None:
                    return False
                self._park_route_output(every.run(*inputs))
                return True
        else:
            prequant = take_prequant(hidden_states)
            if prequant is None:
                return False
            inputs = (*prequant, *weights)
            owned = select(operator.MuseSparkOwnedExpertsMxfp4, inputs, {})
            if owned is None:
                attach_prequant(hidden_states, *prequant)  # vLLM's apply takes them
                return False
        # vLLM's own finalize leaves out the routes whose entry is negative
        mask = weights[1][:-1]
        self._park_route_output(owned.run(*inputs), torch.where(mask > 0, 0, -1).to(torch.int32))
        return True

    def finalize_weight_and_reduce_impl(self) -> MuseSparkTopKWeightAndReduce:
        """vLLM's, but for the reducer's class."""
        norm = self.quant_config.post_expert_norm_fn
        assert norm is not None
        return AklrMuseSparkTopKWeightAndReduce(
            norm, pre_norm_all_reduce=self.moe_config.moe_parallel_config.tp_size > 1, experts=self
        )


class AklrMuseSparkQuarkOCPMXFusedMoE(MuseSparkQuarkOCPMXFusedMoE):  # type: ignore[misc]  # vLLM's class
    """vLLM's quantization method of a Quark MXFP4 checkpoint's experts, but for the class that runs them."""

    def __init__(self, moe: Any, weight_quant_key: Any, activation_quant_key: Any) -> None:
        super().__init__(moe, weight_quant_key, activation_quant_key)
        self.experts_cls = AklrMuseSparkAiterExperts


class AklrMuseSparkRoutedExperts(MuseSparkRoutedExperts):  # type: ignore[misc]  # vLLM's class
    """vLLM's routed experts, but for the quantization method of a Quark MXFP4 checkpoint's. The layers in
    other formats, such as the first and the last in bf16, are vLLM's.
    """

    def _get_quant_method(self, prefix: str, quant_config: Any, moe_config: Any) -> Any:
        method = super()._get_quant_method(prefix, quant_config, moe_config)
        if type(method) is not MuseSparkQuarkOCPMXFusedMoE:
            return method
        return AklrMuseSparkQuarkOCPMXFusedMoE(
            moe_config, method.weight_quant_key, method.activation_quant_key
        )


def _same_rows(rows: torch.Tensor, others: torch.Tensor) -> bool:
    return (
        rows.data_ptr() == others.data_ptr()
        and rows.shape == others.shape
        and rows.stride() == others.stride()
    )
