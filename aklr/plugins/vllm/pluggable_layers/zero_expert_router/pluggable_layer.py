# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch
from vllm._aiter_ops import rocm_aiter_ops
from vllm.model_executor.layers.fused_moe.router.zero_expert_router import ZeroExpertRouter

from aklr.core.runtime.dispatch import select
from aklr.plugins.vllm.pluggable_layers import vllm_pluggable_layer
from aklr.plugins.vllm.pluggable_layers.zero_expert_router import operator


@vllm_pluggable_layer(
    target="vllm.model_executor.layers.fused_moe.router.zero_expert_router.ZeroExpertRouter",
    version="==0.35.0",
)
class AklrZeroExpertRouter(ZeroExpertRouter):  # type: ignore[misc]  # vLLM's class, not installed where lint runs
    """vLLM's ZeroExpertRouter with its _compute_routing served by AKLR: the kernel picked for a call, which
    gives the zero experts' output that this assigns to the router as vLLM does, else vLLM's own method.

    It picks with select itself rather than through a dispatcher: the zero experts' output is state on the
    router, which a dispatcher's custom op cannot assign. vLLM calls this inside its moe_forward op, so
    a compiled model still picks a kernel at each call.
    """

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
            self.e_score_correction_bias.data,
            self.num_logical_experts,
            self.zero_expert_type,
            self.scoring_func,
            self.renormalize,
            self.routed_scaling_factor,
            # vLLM's routing reads the forward context's padding rows unless AITER's fused MoE is on
            rocm_aiter_ops.is_fused_moe_enabled(),
            indices_type,
        )
        choice = select(operator.ZeroExpertRouter, call, {})
        if choice is None:
            return ZeroExpertRouter._compute_routing(  # type: ignore[no-any-return]  # vLLM's method
                self, hidden_states, router_logits, indices_type, input_ids=input_ids
            )
        topk_weights, topk_ids, self._zero_expert_output = choice.run(*call)
        return topk_weights, topk_ids
