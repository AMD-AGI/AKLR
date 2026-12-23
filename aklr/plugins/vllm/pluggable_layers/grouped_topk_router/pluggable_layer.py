# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch
from vllm.model_executor.layers.fused_moe.router.grouped_topk_router import GroupedTopKRouter

from aklr.core.runtime import dispatcher
from aklr.plugins.vllm.pluggable_layers import vllm_pluggable_layer
from aklr.plugins.vllm.pluggable_layers.grouped_topk_router import operator


@vllm_pluggable_layer(
    target="vllm.model_executor.layers.fused_moe.router.grouped_topk_router.GroupedTopKRouter",
    version="==0.35.0",
)
class AklrGroupedTopKRouter(GroupedTopKRouter):  # type: ignore[misc]  # vLLM's class, not installed where lint runs
    """vLLM's GroupedTopKRouter with its _compute_routing served by AKLR: the kernel picked for a call the
    operator supports, else vLLM's own.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)

        # under torch.compile the dispatcher's custom op leaves out the optional inputs that are None
        def vllm_compute_routing(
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
        ) -> Any:
            return GroupedTopKRouter._compute_routing(
                self, hidden_states, router_logits, indices_type, input_ids=input_ids
            )

        self._dispatch = dispatcher(operator.GroupedTopKRouter, fallback=vllm_compute_routing)

    def _compute_routing(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        indices_type: torch.dtype | None,
        *,
        input_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        call = (
            hidden_states,
            router_logits,
            self.top_k,
            self.renormalize,
            self.num_expert_group,
            self.topk_group,
            self.scoring_func,
            self.routed_scaling_factor,
            self.e_score_correction_bias,
            self.num_fused_shared_experts,
            self.masks_padding,
            indices_type,
            input_ids,
        )
        # Elsewhere vLLM's outputs need not be what the dispatcher's custom op declares: int64 or wider ids,
        # padding rows from the forward context, or views of AITER's shared top-k buffer. vLLM computes those
        # calls outside the dispatcher.
        if not operator.GroupedTopKRouter.supports(operator.GroupedTopKRouter.definition.bind(call, {})):
            return GroupedTopKRouter._compute_routing(  # type: ignore[no-any-return]  # vLLM's method
                self, hidden_states, router_logits, indices_type, input_ids=input_ids
            )
        return self._dispatch(*call)  # type: ignore[no-any-return]  # the dispatcher returns the outputs
