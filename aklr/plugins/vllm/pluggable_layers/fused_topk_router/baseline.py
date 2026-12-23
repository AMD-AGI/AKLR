# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import functools
from contextlib import ExitStack
from typing import Any

import torch

from aklr.core.operator import Baseline


class FusedTopKRouterBaseline(Baseline):
    """vLLM's FusedTopKRouter._compute_routing on a router built with the settings given: AITER's
    topk_gating or topk_softmax, as a server with AITER on runs. Where AITER takes no call, vLLM's own, which
    finds no forward context here and so masks no rows.
    """

    def run(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        top_k: int,
        renormalize: bool,
        scoring_func: str,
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
            router, compute_routing = _vllm_fused_topk_router(
                top_k, router_logits.shape[1], renormalize, scoring_func
            )
            return compute_routing(router, hidden_states, router_logits, indices_type, input_ids=input_ids)

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """GB/s read and written: router_logits and the two outputs."""
        tokens = inputs["router_logits"].shape[0]
        return {"GB/s": (inputs["router_logits"].nbytes + 8 * tokens * inputs["top_k"]) / ms / 1e6}


@functools.cache
def _vllm_fused_topk_router(
    top_k: int, num_experts: int, renormalize: bool, scoring_func: str
) -> tuple[Any, Any]:
    """A router of vLLM's FusedTopKRouter without EPLB, and vLLM's _compute_routing of the class, which runs
    vLLM's own code on the router also where AKLR's plugin has vLLM build its subclass.
    """
    # on use: AKLR also loads without vLLM
    from vllm.model_executor.layers.fused_moe.router.fused_topk_router import FusedTopKRouter

    router = FusedTopKRouter(
        top_k=top_k, global_num_experts=num_experts, scoring_func=scoring_func, renormalize=renormalize
    )
    return router, FusedTopKRouter._compute_routing
