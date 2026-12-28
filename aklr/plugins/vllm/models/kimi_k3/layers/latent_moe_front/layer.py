# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The front of a latent MoE layer of Kimi-K3, one launch where AKLR has a kernel: the router, the choice of
the experts and the routed experts' down projection.
"""

from typing import Any

import torch
from vllm import envs
from vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router import FusedTopKBiasRouter
from vllm.model_executor.layers.fused_moe.router.grouped_topk_router import GroupedTopKRouter
from vllm.model_executor.layers.linear import UnquantizedLinearMethod

from aklr.core.runtime import select
from aklr.plugins.vllm.models.kimi_k3.layers.latent_moe_front.operator import KimiK3LatentMoEFront
from aklr.plugins.vllm.models.kimi_k3.layers.latent_moe_tail.layer import AklrLatentMoERunner

MERGED_ROWS = 4096  # the most rows vLLM computes the front of in one GEMM of its merged weights


class AklrLatentMoEFront:
    """The front of a KimiMoE, and the rest of its forward by its runner."""

    def __init__(self, moe: Any) -> None:
        self._moe = moe

    def run(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        """KimiMoE.forward's output; None where the layer is vLLM's, before anything is launched."""
        moe = self._moe
        if self._is_merged(len(hidden_states)) or not self.is_the_operators():
            return None
        router = moe.experts.router
        call = (
            hidden_states.contiguous(),
            moe.gate.weight,
            moe.gate.e_score_correction_bias,
            moe.routed_expert_down_proj.weight,
            router.top_k,
            float(router.routed_scaling_factor),
        )
        # select, not a dispatcher: compiled code would take the None of a dispatcher's fallback for tensors
        choice = select(KimiK3LatentMoEFront, call, {})
        if choice is None:
            return None
        _, weights, ids, latent_rows = choice.run(*call)
        return moe.experts.forward_routed(  # type: ignore[no-any-return]  # untyped here
            latent_rows, hidden_states, weights, ids
        )

    def _is_merged(self, rows: int) -> bool:
        """Whether KimiMoE._merged_front_core computes the front in one GEMM of the merged weights."""
        if self._moe.merged_front_weight is None or rows > MERGED_ROWS:
            return False
        threshold = envs.VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD
        return bool(envs.VLLM_DISABLE_SHARED_EXPERTS_STREAM or rows > threshold)

    def is_the_operators(self) -> bool:
        """Whether what vLLM computes for this layer is what the operator does, and its runner goes on from it
        as forward_routed does. Read at the call: the experts' kernel is picked after the weights are loaded.
        """
        moe, runner = self._moe, self._moe.experts
        router, down = runner.router, moe.routed_expert_down_proj
        parallel = runner.moe_config.moe_parallel_config
        return (
            isinstance(runner, AklrLatentMoERunner)
            and runner.can_forward_routed()
            and parallel.dp_size == parallel.pcp_size == parallel.ep_size == 1
            and not envs.VLLM_BATCH_INVARIANT
            and moe.gate.is_unquantized
            and moe.gate.weight.dtype == torch.bfloat16
            and isinstance(down.quant_method, UnquantizedLinearMethod)
            and runner.moe_config.hidden_dim == down.output_size
            and _chooses_as_the_operator(router)
            and router.e_score_correction_bias is moe.gate.e_score_correction_bias
        )


def _chooses_as_the_operator(router: Any) -> bool:
    """Whether the router's experts are those of the largest sigmoid + bias, all in one group."""
    if isinstance(router, GroupedTopKRouter):
        is_flat = router.num_expert_group == router.topk_group == 1 and not router.masks_padding
    elif isinstance(router, FusedTopKBiasRouter):
        is_flat = router._hash_indices_table is None and router.bias_vl is None
    else:
        return False
    return (
        is_flat
        and router.scoring_func == "sigmoid"
        and router.renormalize
        and router.num_fused_shared_experts == 0
        and router.eplb_state is None
    )
