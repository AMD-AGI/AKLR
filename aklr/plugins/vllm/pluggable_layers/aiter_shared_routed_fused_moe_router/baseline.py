# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import contextlib
import functools
from collections.abc import Iterator
from typing import Any

import torch

from aklr.core.operator import Baseline


class AiterSharedRoutedFusedMoERouterBaseline(Baseline):
    """vLLM's AiterSharedRoutedFusedMoERouter._compute_routing on a router built with the settings given,
    with vLLM's module global aiter_topK_meta_data bound to the buffers given and AITER's fused MoE and
    shared-expert fusion switched on, as they are wherever vLLM builds this router. Both are restored after
    the call: AITER's topk_gating for at most 4096 contiguous rows on gfx942 and gfx950, else topk_softmax.
    """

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
        router, compute_routing = _vllm_router(
            top_k, router_logits.shape[1], num_fused_shared_experts, renormalize, has_shared_expert_gate
        )
        with _aiter_shared_expert_fusion((topk_weights_buffer, topk_ids_buffer)):
            compute_routing(router, hidden_states, router_logits, None)

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """GB/s read and written: router_logits, and the routed slots of both buffers."""
        tokens = inputs["router_logits"].shape[0]
        return {"GB/s": (inputs["router_logits"].nbytes + 8 * tokens * inputs["top_k"]) / ms / 1e6}


@contextlib.contextmanager
def _aiter_shared_expert_fusion(buffers: tuple[torch.Tensor, torch.Tensor]) -> Iterator[None]:
    """vLLM's AITER switches for fused MoE with shared-expert fusion on and aiter_topK_meta_data bound to
    buffers, each restored on exit, also on an exception.
    """
    # on use: AKLR also loads without vLLM
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.model_executor.layers.fused_moe.experts import rocm_aiter_moe

    switches = ("_AITER_ENABLED", "_FMOE_ENABLED", "_MOE_SHARED_EXPERTS_ENABLED")
    saved_switches = {name: getattr(rocm_aiter_ops, name) for name in switches}
    saved_buffers = rocm_aiter_moe.aiter_topK_meta_data
    try:
        for name in switches:
            setattr(rocm_aiter_ops, name, True)
        rocm_aiter_moe.aiter_topK_meta_data = buffers
        yield
    finally:
        rocm_aiter_moe.aiter_topK_meta_data = saved_buffers
        for name, value in saved_switches.items():
            setattr(rocm_aiter_ops, name, value)


@functools.cache
def _vllm_router(
    top_k: int,
    num_experts: int,
    num_fused_shared_experts: int,
    renormalize: bool,
    has_shared_expert_gate: bool,
) -> tuple[Any, Any]:
    """A router of vLLM's AiterSharedRoutedFusedMoERouter without EPLB, and vLLM's _compute_routing of the
    class, which runs vLLM's own code on the router also where AKLR's plugin has vLLM build its subclass.
    """
    # on use: AKLR also loads without vLLM
    from vllm.model_executor.layers.fused_moe.router.aiter_shared_routed_fused_moe_router import (
        AiterSharedRoutedFusedMoERouter,
    )

    router = AiterSharedRoutedFusedMoERouter(
        top_k=top_k,
        global_num_experts=num_experts,
        num_fused_shared_experts=num_fused_shared_experts,
        renormalize=renormalize,
        has_shared_expert_gate=has_shared_expert_gate,
    )
    return router, AiterSharedRoutedFusedMoERouter._compute_routing
