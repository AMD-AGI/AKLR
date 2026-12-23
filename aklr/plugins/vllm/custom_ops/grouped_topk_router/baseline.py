# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import functools
from contextlib import ExitStack
from typing import Any

import torch

from aklr.core.operator import Baseline


class GroupedTopkBaseline(Baseline):
    """The forward of vLLM's GroupedTopk, of an object built with the routing settings given under vLLM's
    default config with AITER on: forward_hip, AITER's grouped top-k.
    """

    def run(
        self,
        hidden_states: torch.Tensor,
        gating_output: torch.Tensor,
        e_score_correction_bias: torch.Tensor,
        topk: int,
        renormalize: bool,
        num_expert_group: int,
        topk_group: int,
        scoring_func: str,
        routed_scaling_factor: float,
        num_fused_shared_experts: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # on use: AKLR also loads without vLLM
        from vllm._aiter_ops import rocm_aiter_ops
        from vllm.utils.system_utils import set_env_var

        # vLLM caches what it reads: restore the environment, then refresh the cache
        with ExitStack() as stack:
            stack.callback(rocm_aiter_ops.refresh_env_variables)
            stack.enter_context(set_env_var("VLLM_ROCM_USE_AITER", "1"))
            rocm_aiter_ops.refresh_env_variables()
            router, forward = _vllm_grouped_topk(
                topk,
                renormalize,
                num_expert_group,
                topk_group,
                scoring_func,
                routed_scaling_factor,
                num_fused_shared_experts,
            )
            return forward(router, hidden_states, gating_output, e_score_correction_bias)

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """GB/s read and written: gating_output, the bias, and the two outputs."""
        tokens = inputs["gating_output"].shape[0]
        moved = (
            inputs["gating_output"].nbytes
            + inputs["e_score_correction_bias"].nbytes
            + 8 * tokens * inputs["topk"]
        )
        return {"GB/s": moved / ms / 1e6}


@functools.cache
def _vllm_grouped_topk(
    topk: int,
    renormalize: bool,
    num_expert_group: int,
    topk_group: int,
    scoring_func: str,
    routed_scaling_factor: float,
    num_fused_shared_experts: int,
) -> tuple[Any, Any]:
    """An object of vLLM's GroupedTopk, and vLLM's forward of the class, which runs vLLM's own code on the
    object also where AKLR's plugin has vLLM build its subclass. It is built under a default config.
    """
    # on use: AKLR also loads without vLLM
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.fused_moe.router.grouped_topk_router import GroupedTopk

    with set_current_vllm_config(VllmConfig()):
        router = GroupedTopk(
            topk=topk,
            renormalize=renormalize,
            num_expert_group=num_expert_group,
            topk_group=topk_group,
            scoring_func=scoring_func,
            routed_scaling_factor=routed_scaling_factor,
            num_fused_shared_experts=num_fused_shared_experts,
        )
    return router, GroupedTopk.forward
