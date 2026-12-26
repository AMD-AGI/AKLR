# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import functools
from contextlib import ExitStack
from typing import Any

import torch

from aklr.core.operator import Baseline


class FusedTopKBiasRouterBaseline(Baseline):
    """vLLM's FusedTopKBiasRouter._compute_routing on a router built with the settings given and holding the
    bias given: AITER's biased grouped top-k or topk_gating as a server with AITER on runs,
    where the shape suits them, else vLLM's own kernels or torch, which find no forward context here and
    so mask no rows.
    """

    def run(
        self,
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
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # on use: AKLR also loads without vLLM
        from vllm._aiter_ops import rocm_aiter_ops
        from vllm.utils.system_utils import set_env_var

        # vLLM caches what it reads: restore the environment, then refresh the cache
        with ExitStack() as stack:
            stack.callback(rocm_aiter_ops.refresh_env_variables)
            stack.enter_context(set_env_var("VLLM_ROCM_USE_AITER", "1"))
            rocm_aiter_ops.refresh_env_variables()
            router, compute_routing = _vllm_fused_topk_bias_router(
                top_k,
                global_num_experts,
                scoring_func,
                renormalize,
                routed_scaling_factor,
                image_sentinel_lo,
                num_fused_shared_experts,
                shared_expert_weight,
            )
            # one router for its settings, a call's bias
            router.e_score_correction_bias = e_score_correction_bias
            return compute_routing(router, hidden_states, router_logits, indices_type, input_ids=input_ids)

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """GB/s read and written: router_logits, the bias, and the two outputs."""
        tokens = inputs["router_logits"].shape[0]
        routes = inputs["top_k"] + inputs["num_fused_shared_experts"]
        moved = (
            inputs["router_logits"].nbytes + inputs["e_score_correction_bias"].nbytes + 8 * tokens * routes
        )
        return {"GB/s": moved / ms / 1e6}


@functools.cache
def _vllm_fused_topk_bias_router(
    top_k: int,
    global_num_experts: int,
    scoring_func: str,
    renormalize: bool,
    routed_scaling_factor: float,
    image_sentinel_lo: int,
    num_fused_shared_experts: int,
    shared_expert_weight: float,
) -> tuple[Any, Any]:
    """A router of vLLM's FusedTopKBiasRouter without EPLB, a hash table or a vision bias, and vLLM's
    _compute_routing of the class, which runs vLLM's own code on the router also where AKLR's plugin has
    vLLM build its subclass.
    """
    # on use: AKLR also loads without vLLM
    from vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router import FusedTopKBiasRouter

    router = FusedTopKBiasRouter(
        top_k=top_k,
        global_num_experts=global_num_experts,
        renormalize=renormalize,
        routed_scaling_factor=routed_scaling_factor,
        scoring_func=scoring_func,
        num_fused_shared_experts=num_fused_shared_experts,
        shared_expert_weight=shared_expert_weight,
        image_sentinel_lo=image_sentinel_lo,
    )
    return router, FusedTopKBiasRouter._compute_routing
