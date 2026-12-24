# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The MoE of a GLM-5.3 decoder layer, AKLR's in the place of vLLM's DeepseekV2MoE in the servers it is
written for: AklrGlm53MoE, what AKLR's MoEs share, and a subclass a format of the experts' weights.
"""

from typing import Any

import torch
from vllm._aiter_ops import rocm_aiter_ops
from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp4Dynamic, kMxfp4Static
from vllm.model_executor.models.deepseek_v2 import DeepseekV2MoE
from vllm.platforms import current_platform
from vllm.platforms.rocm import on_gfx950

from aklr.core.runtime import dispatcher
from aklr.plugins.vllm.models.glm53.layers.moe import operator
from aklr.plugins.vllm.models.glm53.server_config import (
    expert_parallel_disable_reasons,
    fp8_weights_disable_reasons,
    routed_experts_disable_reasons,
    tensor_parallel_disable_reasons,
)

TP_SIZES = (8,)
# How GLM-5.3 routes, as its config.json has it.
ROUTING = {
    "scoring_func": "sigmoid",
    "topk_method": "noaux_tc",
    "n_group": 1,
    "topk_group": 1,
    "norm_topk_prob": True,
    "n_shared_experts": 1,
    "moe_router_dtype": "float32",
}


class AklrGlm53MoE(DeepseekV2MoE):  # type: ignore[misc]  # vLLM's class, not installed where lint runs
    """What AKLR's MoEs of a decoder layer share. A subclass is the MoE for one format of the experts'
    weights, and the one built into a model.
    """

    @classmethod
    def config_disable_reasons(cls, vllm_config: Any) -> list[str]:
        """Reasons why this class does not support a server of this config, such as "the model's n_group
        is 2, not 1". With any, the server is built with vLLM's MoE.

        Here: the model does not route as GLM-5.3 does, or the server returns the routed experts. A subclass
        adds its own.
        """
        config = vllm_config.model_config.hf_config
        return routed_experts_disable_reasons(vllm_config) + [
            f"the model's {name} is {getattr(config, name, None)}, not {value}"
            for name, value in ROUTING.items()
            if getattr(config, name, None) != value
        ]


class AklrGlm53MoEFp8(AklrGlm53MoE):
    """The MoE of fp8 weights with a scale per 128 x 128 block at tensor parallel size 8, its forward served
    by AKLR: the kernel picked for a call, else vLLM's own.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._dispatch = dispatcher(
            operator.Glm53MoEFp8,
            fallback=lambda hidden_states, already_sequence_parallel, *held: DeepseekV2MoE.forward(
                self, hidden_states, already_sequence_parallel
            ),
        )

    def forward(self, hidden_states: torch.Tensor, already_sequence_parallel: bool = False) -> torch.Tensor:
        return self._dispatch(
            hidden_states,
            already_sequence_parallel,
            self.gate.weight,
            self.gate.e_score_correction_bias,
            self.experts.routed_experts.w13_weight,
            self.experts.routed_experts.w13_weight_scale_inv,
            self.experts.routed_experts.w2_weight,
            self.experts.routed_experts.w2_weight_scale_inv,
            self.experts.router.top_k,
            self.experts.router.routed_scaling_factor,
        )

    @classmethod
    def config_disable_reasons(cls, vllm_config: Any) -> list[str]:
        """Adds the parallel settings, the weights' format, the GPU and vLLM's settings for aiter."""
        reasons = _parallel_disable_reasons(vllm_config) + fp8_weights_disable_reasons(vllm_config)
        if not current_platform.is_fp8_fnuz():
            reasons.append("the GPU's fp8 is not e4m3fnuz")
        return reasons + _aiter_disable_reasons() + super().config_disable_reasons(vllm_config)


class AklrGlm53MoEMxfp4(AklrGlm53MoE):
    """The MoE of MXFP4 weights with MXFP4 inputs at tensor parallel size 8 on gfx950, its forward served by
    AKLR: the kernel picked for a call, else vLLM's own.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._dispatch = dispatcher(
            operator.Glm53MoEMxfp4,
            fallback=lambda hidden_states, already_sequence_parallel, *held: DeepseekV2MoE.forward(
                self, hidden_states, already_sequence_parallel
            ),
        )

    def forward(self, hidden_states: torch.Tensor, already_sequence_parallel: bool = False) -> torch.Tensor:
        return self._dispatch(
            hidden_states,
            already_sequence_parallel,
            self.gate.weight,
            self.gate.e_score_correction_bias,
            self.experts.routed_experts.w13_weight,
            self.experts.routed_experts.w13_weight_scale,
            self.experts.routed_experts.w2_weight,
            self.experts.routed_experts.w2_weight_scale,
            self.experts.router.top_k,
            self.experts.router.routed_scaling_factor,
        )

    @classmethod
    def config_disable_reasons(cls, vllm_config: Any) -> list[str]:
        """Adds the parallel settings, the experts' format, the GPU and vLLM's settings for aiter."""
        quant = vllm_config.quant_config
        reasons = _parallel_disable_reasons(vllm_config)
        if quant is None:
            reasons.append("the weights are not quantized, a Quark MXFP4 checkpoint is required")
        elif quant.get_name() != "quark":
            reasons.append(f"the weights are {quant.get_name()}, a Quark MXFP4 checkpoint is required")
        else:
            # The format vLLM takes the first MoE layer's experts to be. A checkpoint has one for them all.
            first = vllm_config.model_config.hf_config.first_k_dense_replace
            weight, inputs, _ = quant.get_quant_method_target(
                f"model.layers.{first}.mlp.experts", RoutedExperts
            )
            if weight != kMxfp4Static:
                reasons.append("the experts' weights are not MXFP4")
            elif inputs != kMxfp4Dynamic:
                reasons.append("the experts' inputs are not quantized to MXFP4")
        if not on_gfx950():
            reasons.append("the GPU is not gfx950")
        return reasons + _aiter_disable_reasons() + super().config_disable_reasons(vllm_config)


def _parallel_disable_reasons(vllm_config: Any) -> list[str]:
    """Reasons from the parallel settings, the same for both formats."""
    reasons = tensor_parallel_disable_reasons(vllm_config, TP_SIZES)
    reasons += expert_parallel_disable_reasons(vllm_config)
    if vllm_config.parallel_config.use_sequence_parallel_moe:
        reasons.append("sequence parallel MoE is on")
    return reasons


def _aiter_disable_reasons() -> list[str]:
    """Reasons from vLLM's settings for aiter, the same for both formats."""
    if not rocm_aiter_ops.is_fused_moe_enabled():
        return ["aiter's fused MoE is off, VLLM_ROCM_USE_AITER=1 is required"]
    if not rocm_aiter_ops.is_fusion_moe_shared_experts_enabled():
        return [
            "the shared expert is not merged into the routed ones,"
            " VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS=1 is required"
        ]
    return []
