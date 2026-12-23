# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import functools
from contextlib import ExitStack
from typing import Any

import torch

from aklr.core.operator import Baseline


class GroupedTopKRouterBaseline(Baseline):
    """vLLM's GroupedTopKRouter._compute_routing on a router built with the settings given and holding the
    bias given: AITER's grouped top-k, as a server with AITER on runs.
    """

    def run(
        self,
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
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # on use: AKLR also loads without vLLM
        from vllm._aiter_ops import rocm_aiter_ops
        from vllm.utils.system_utils import set_env_var

        # vLLM caches what it reads: restore the environment, then refresh the cache
        with ExitStack() as stack:
            stack.callback(rocm_aiter_ops.refresh_env_variables)
            stack.enter_context(set_env_var("VLLM_ROCM_USE_AITER", "1"))
            rocm_aiter_ops.refresh_env_variables()
            router, compute_routing = _vllm_grouped_topk_router(
                top_k,
                router_logits.shape[1],
                num_expert_group,
                topk_group,
                renormalize,
                scoring_func,
                routed_scaling_factor,
                num_fused_shared_experts,
            )
            # one router for its settings, a call's bias
            router.e_score_correction_bias = e_score_correction_bias
            return compute_routing(router, hidden_states, router_logits, indices_type, input_ids=input_ids)

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """GB/s read and written: router_logits, the bias, and the two outputs."""
        tokens = inputs["router_logits"].shape[0]
        moved = (
            inputs["router_logits"].nbytes
            + inputs["e_score_correction_bias"].nbytes
            + 8 * tokens * inputs["top_k"]
        )
        return {"GB/s": moved / ms / 1e6}


@functools.cache
def _vllm_grouped_topk_router(
    top_k: int,
    num_experts: int,
    num_expert_group: int,
    topk_group: int,
    renormalize: bool,
    scoring_func: str,
    routed_scaling_factor: float,
    num_fused_shared_experts: int,
) -> tuple[Any, Any]:
    """A router of vLLM's GroupedTopKRouter without EPLB, and vLLM's _compute_routing of the class, which
    runs vLLM's own code on the router also where AKLR's plugin has vLLM build its subclass.
    """
    # on use: AKLR also loads without vLLM
    from vllm.model_executor.layers.fused_moe.router.grouped_topk_router import GroupedTopKRouter

    router = GroupedTopKRouter(
        top_k=top_k,
        global_num_experts=num_experts,
        num_expert_group=num_expert_group,
        topk_group=topk_group,
        renormalize=renormalize,
        scoring_func=scoring_func,
        routed_scaling_factor=routed_scaling_factor,
        num_fused_shared_experts=num_fused_shared_experts,
    )
    return router, GroupedTopKRouter._compute_routing
