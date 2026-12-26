# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch
from vllm.model_executor.layers.fused_moe.expert_substitution import (
    ConstantExpertSubstitution,
    SubstitutedRoutedExperts,
)
from vllm.model_executor.layers.fused_moe.oracle.unquantized import UnquantizedMoeBackend

from aklr.core.runtime import dispatcher
from aklr.plugins.vllm.pluggable_layers import vllm_pluggable_layer
from aklr.plugins.vllm.pluggable_layers.expert_substitution import operator


def _supported_substitution(substitution: Any, w13_weight: torch.Tensor) -> bool:
    """Whether substitution is vLLM's constant substitution whose route table maps every retained expert to
    its compact row and every substituted expert to its constant row.
    """
    if not isinstance(substitution, ConstantExpertSubstitution):
        return False
    logical_routes = substitution._routes  # the host copy that vLLM builds beside expert_substitution_routes
    retained_rows = [route for route in logical_routes if route >= 0]
    constant_rows = [-1 - route for route in logical_routes if route < 0]
    route_tensor = substitution.expert_substitution_routes
    return (
        retained_rows == list(range(substitution.num_compute_experts))
        and constant_rows == list(range(substitution.values.shape[0]))
        and substitution.num_compute_experts == w13_weight.shape[0]
        and route_tensor.shape == (len(logical_routes),)
        and route_tensor.dtype == torch.int32
        and route_tensor.device == w13_weight.device
    )


@vllm_pluggable_layer(
    target="vllm.model_executor.layers.fused_moe.expert_substitution.SubstitutedRoutedExperts",
    version="==0.35.0",
)
class AklrSubstitutedRoutedExperts(SubstitutedRoutedExperts):  # type: ignore[misc]  # vLLM's class
    """vLLM's SubstitutedRoutedExperts with forward_modular served by AKLR for unquantized TRITON experts
    without bias, expert map or shared experts. Other calls keep vLLM's method.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._dispatch = dispatcher(
            operator.SubstitutedRoutedExperts,
            fallback=lambda x, topk_weights, topk_ids, *held: SubstitutedRoutedExperts.forward_modular(
                self, x, topk_weights, topk_ids
            ),
        )

    def forward_modular(
        self,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: Any | None = None,
        shared_experts_input: torch.Tensor | None = None,
    ) -> Any:
        if (
            shared_experts is not None
            or shared_experts_input is not None
            or getattr(self.quant_method, "unquantized_backend", None) != UnquantizedMoeBackend.TRITON
            or self.moe_config.has_bias
            or self.expert_map is not None
            or not _supported_substitution(self.expert_substitution, self.w13_weight)
        ):
            return SubstitutedRoutedExperts.forward_modular(
                self, x, topk_weights, topk_ids, shared_experts, shared_experts_input
            )
        substitution = self.expert_substitution
        return self._dispatch(
            x,
            topk_weights,
            topk_ids,
            self.w13_weight,
            self.w2_weight,
            substitution.values,
            substitution.expert_substitution_routes,
            self.moe_config.tp_rank,
            self.activation.value,
        )
