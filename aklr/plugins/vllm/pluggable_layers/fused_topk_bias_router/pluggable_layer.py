# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch
from vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router import FusedTopKBiasRouter

from aklr.core.runtime import dispatcher
from aklr.plugins.vllm.pluggable_layers import vllm_pluggable_layer
from aklr.plugins.vllm.pluggable_layers.fused_topk_bias_router import operator


@vllm_pluggable_layer(
    target="vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router.FusedTopKBiasRouter",
    version="==0.35.0",
)
class AklrFusedTopKBiasRouter(FusedTopKBiasRouter):  # type: ignore[misc]  # vLLM's class, not installed where lint runs
    """vLLM's FusedTopKBiasRouter with its _compute_routing served by AKLR: the kernel picked for a call the
    operator supports, else vLLM's own.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)

        # under torch.compile the dispatcher's custom op leaves out the optional inputs that are None
        def vllm_compute_routing(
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
        ) -> Any:
            return FusedTopKBiasRouter._compute_routing(
                self, hidden_states, router_logits, indices_type, input_ids=input_ids
            )

        self._dispatch = dispatcher(operator.FusedTopKBiasRouter, fallback=vllm_compute_routing)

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
            self.global_num_experts,
            self.scoring_func,
            self.e_score_correction_bias,
            self.renormalize,
            self.routed_scaling_factor,
            self.image_sentinel_lo,
            self.num_fused_shared_experts,
            self.shared_expert_weight,
            self.masks_padding,
            indices_type,
            input_ids,
            self._hash_indices_table,
            self.bias_vl,
        )
        # Elsewhere vLLM's outputs need not be what the dispatcher's custom op declares: int64 ids, padding
        # rows from the forward context, or hash and vision routing. vLLM computes those calls outside the
        # dispatcher.
        if not operator.FusedTopKBiasRouter.supports(operator.FusedTopKBiasRouter.definition.bind(call, {})):
            return FusedTopKBiasRouter._compute_routing(  # type: ignore[no-any-return]  # vLLM's method
                self, hidden_states, router_logits, indices_type, input_ids=input_ids
            )
        return self._dispatch(*call)  # type: ignore[no-any-return]  # the dispatcher returns the outputs
