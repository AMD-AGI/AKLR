# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch
from vllm.model_executor.layers.fused_moe.router.aiter_shared_routed_fused_moe_router import (
    AiterSharedRoutedFusedMoERouter,
)

from aklr.core.runtime.dispatch import select
from aklr.plugins.vllm.pluggable_layers import vllm_pluggable_layer
from aklr.plugins.vllm.pluggable_layers.aiter_shared_routed_fused_moe_router import operator


@vllm_pluggable_layer(
    target=(
        "vllm.model_executor.layers.fused_moe.router.aiter_shared_routed_fused_moe_router."
        "AiterSharedRoutedFusedMoERouter"
    ),
    version="==0.35.0",
)
class AklrAiterSharedRoutedFusedMoERouter(AiterSharedRoutedFusedMoERouter):  # type: ignore[misc]  # vLLM's class
    """vLLM's AiterSharedRoutedFusedMoERouter with its _compute_routing served by AKLR: the kernel picked for
    a call, which writes the routed slots of vLLM's shared AITER top-k buffer in place, else vLLM's method.

    It picks with select itself rather than through a dispatcher: vLLM's method returns views of the buffer
    it writes, which a dispatcher's custom op cannot return. vLLM calls this inside its moe_forward op, so
    a compiled model still picks a kernel at each call. The buffer is read at each call from vLLM's module
    global, which vLLM owns.
    """

    def _compute_routing(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        indices_type: torch.dtype | None,
        *,
        input_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from vllm.model_executor.layers.fused_moe.experts import rocm_aiter_moe

        buffers = rocm_aiter_moe.aiter_topK_meta_data
        # a router with a gate, and one routing before vLLM made the buffer, which vLLM's method rejects
        if buffers is None or self.has_shared_expert_gate:
            return AiterSharedRoutedFusedMoERouter._compute_routing(  # type: ignore[no-any-return]  # vLLM's
                self, hidden_states, router_logits, indices_type, input_ids=input_ids
            )
        topk_weights_buffer, topk_ids_buffer = buffers
        call = (
            hidden_states,
            router_logits,
            topk_weights_buffer,
            topk_ids_buffer,
            self.top_k,
            self.renormalize,
            self.num_fused_shared_experts,
            self.has_shared_expert_gate,
        )
        choice = select(operator.AiterSharedRoutedFusedMoERouter, call, {})
        if choice is None:
            return AiterSharedRoutedFusedMoERouter._compute_routing(  # type: ignore[no-any-return]  # vLLM's
                self, hidden_states, router_logits, indices_type, input_ids=input_ids
            )
        choice.run(*call)
        # the views of the buffer that vLLM's method returns
        tokens = router_logits.shape[0]
        return topk_weights_buffer[:tokens], topk_ids_buffer[:tokens]
