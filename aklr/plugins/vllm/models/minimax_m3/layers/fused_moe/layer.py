# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The MoE of a MiniMax-M3 decoder layer in a server of several GPUs."""

from typing import Any

import torch
from vllm import envs
from vllm.distributed import tensor_model_parallel_all_reduce
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.models.minimax_m3.amd.model import MiniMaxM3MoE

from aklr.core.runtime import dispatcher
from aklr.plugins.vllm.models.minimax_m3.choose import tp_disable_reasons
from aklr.plugins.vllm.models.minimax_m3.layers.fused_moe.operator import MiniMaxM3FusedMoE


class AklrMiniMaxM3MoE(MiniMaxM3MoE):  # type: ignore[misc]  # vLLM's class
    """vLLM's MoE of MiniMax-M3, whose output can also be had before the sum over the GPUs. With the shared
    expert fused into the routed ones, it is AKLR's where that has a kernel.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.experts.moe_config.skip_final_all_reduce = True
        self._fused = dispatcher(
            MiniMaxM3FusedMoE,
            fallback=lambda hidden_states, *held: MiniMaxM3MoE.forward(self, hidden_states),
        )

    def partial(
        self, hidden_states: torch.Tensor, shared_prequant: QuantizedActivation | None = None
    ) -> torch.Tensor:
        """This GPU's part of forward's output."""
        held = self._held() if shared_prequant is None else None
        if held is None:
            return super().forward(hidden_states, shared_prequant)  # type: ignore[no-any-return]  # vLLM's
        return self._fused(hidden_states, *held)  # type: ignore[no-any-return]  # a kernel's

    def forward(
        self, hidden_states: torch.Tensor, shared_prequant: QuantizedActivation | None = None
    ) -> torch.Tensor:
        """vLLM's MiniMaxM3MoE.forward."""
        partial = self.partial(hidden_states, shared_prequant)
        return tensor_model_parallel_all_reduce(partial)  # type: ignore[no-any-return]  # vLLM's

    def _held(self) -> tuple[Any, ...] | None:
        """The operator's inputs after the rows; None where this MoE is not the operator's."""
        routed, router = self.experts.routed_experts, self.experts.router
        experts = getattr(getattr(routed.quant_method, "moe_kernel", None), "fused_experts", None)
        if (
            not self.use_aiter_moe_fse
            or envs.VLLM_BATCH_INVARIANT
            or experts is None
            or not experts.quant_config.use_mxfp4_w4a4
            or routed.activation != MoEActivation.SWIGLUOAI_UNINTERLEAVE
            # the server returns the routed experts
            or router.capture_fn is not None
            or router._routing_replay_out is not None
        ):
            return None
        w1, w2, quant = routed.w13_weight, routed.w2_weight, experts.quant_config
        return (
            self.gate.weight,
            self.e_score_correction_bias,
            w1,
            quant.w1_scale.view(torch.uint8).view(*w1.shape[:2], -1),
            w2,
            quant.w2_scale.view(torch.uint8).view(*w2.shape[:2], -1),
            self.experts.moe_config.experts_per_token,
            self.routed_scaling_factor,
            self.experts.moe_config.swiglu_limit,
        )

    @classmethod
    def config_disable_reasons(cls, vllm_config: Any) -> list[str]:
        """Reasons why this class does not support a server of this config."""
        parallel = vllm_config.parallel_config
        reasons = tp_disable_reasons(vllm_config)
        if parallel.enable_expert_parallel or parallel.enable_eplb:
            reasons.append("expert parallel is on")
        if parallel.use_sequence_parallel_moe:
            reasons.append("the MoE is sequence-parallel")
        return reasons
