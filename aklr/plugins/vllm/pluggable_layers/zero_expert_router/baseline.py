# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import functools
from contextlib import ExitStack
from typing import Any

import torch

from aklr.core.operator import Baseline


class ZeroExpertRouterBaseline(Baseline):
    """vLLM's ZeroExpertRouter._compute_routing on a router built with the settings given and holding the
    bias given, and the zero experts' output it leaves on the router, taken off it as vLLM's MoE runner
    does: AITER's top-k where the call has aiter_fused_moe, else vLLM's kernels, which find no
    forward context here and so mask no rows; the zero experts' output from vLLM's Triton kernel.
    """

    def run(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        top_k: int,
        e_score_correction_bias: torch.Tensor,
        num_logical_experts: int,
        zero_expert_type: str,
        scoring_func: str,
        renormalize: bool,
        routed_scaling_factor: float,
        aiter_fused_moe: bool,
        indices_type: torch.dtype | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # on use: AKLR also loads without vLLM
        from vllm._aiter_ops import rocm_aiter_ops
        from vllm.utils.system_utils import set_env_var

        # vLLM caches what it reads: restore the environment, then refresh the cache
        with ExitStack() as stack:
            stack.callback(rocm_aiter_ops.refresh_env_variables)
            stack.enter_context(set_env_var("VLLM_ROCM_USE_AITER", "1" if aiter_fused_moe else "0"))
            rocm_aiter_ops.refresh_env_variables()
            router, compute_routing = _vllm_zero_expert_router(
                top_k,
                router_logits.shape[1],
                num_logical_experts,
                zero_expert_type,
                scoring_func,
                renormalize,
                routed_scaling_factor,
                aiter_fused_moe,
            )
            # one router for its settings, a call's bias
            router.e_score_correction_bias = e_score_correction_bias
            topk_weights, topk_ids = compute_routing(router, hidden_states, router_logits, indices_type)
            return topk_weights, topk_ids, router.zero_expert_output

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """GB/s read and written: router_logits, the bias, hidden_states, and the three outputs."""
        tokens = inputs["router_logits"].shape[0]
        moved = (
            inputs["router_logits"].nbytes
            + inputs["e_score_correction_bias"].nbytes
            + 2 * inputs["hidden_states"].nbytes
            + 8 * tokens * inputs["top_k"]
        )
        return {"GB/s": moved / ms / 1e6}


@functools.cache
def _vllm_zero_expert_router(
    top_k: int,
    num_experts: int,
    num_logical_experts: int,
    zero_expert_type: str,
    scoring_func: str,
    renormalize: bool,
    routed_scaling_factor: float,
    aiter_fused_moe: bool,
) -> tuple[Any, Any]:
    """A router of vLLM's ZeroExpertRouter without EPLB, and vLLM's _compute_routing of the class, which
    runs vLLM's own code on the router also where AKLR's plugin has vLLM build its subclass. Its bias is a
    placeholder: run sets each call's. aiter_fused_moe, the setting the caller has made, keys the cache.
    """
    # on use: AKLR also loads without vLLM
    from vllm.model_executor.layers.fused_moe.router.zero_expert_router import ZeroExpertRouter

    router = ZeroExpertRouter(
        top_k=top_k,
        global_num_experts=num_logical_experts,
        e_score_correction_bias=torch.zeros(num_experts),
        num_logical_experts=num_logical_experts,
        zero_expert_type=zero_expert_type,
        scoring_func=scoring_func,
        renormalize=renormalize,
        routed_scaling_factor=routed_scaling_factor,
    )
    return router, ZeroExpertRouter._compute_routing
