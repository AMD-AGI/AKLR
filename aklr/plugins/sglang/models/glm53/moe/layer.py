# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The MoE of a GLM-5.3 decoder layer, AKLR's in the place of sglang's DeepseekV2MoE in the servers it is
written for: a class for each format of the experts' weights.
"""

from typing import Any

import torch
from sglang.kernels.ops.quantization.fp8_kernel import is_fp8_fnuz
from sglang.srt.layers.moe.topk import routing_simulation_enabled
from sglang.srt.layers.quantization.fp8 import Fp8Config
from sglang.srt.layers.quantization.quark.quark import QuarkConfig
from sglang.srt.model_executor.forward_context import get_forward_context, has_forward_context
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
    is_in_breakable_cuda_graph,
)
from sglang.srt.models.deepseek_v2 import DeepseekV2MoE
from sglang.srt.runtime_context import get_exec, get_parallel
from sglang.srt.utils import is_gfx95_supported

from aklr.core.logger import logger
from aklr.core.operator import Operator
from aklr.core.runtime import dispatcher
from aklr.plugins.sglang.models.glm53.moe import operator

WEIGHT_BLOCK = [128, 128]  # the block of fp8 weights a scale is for
# How GLM-5.3 routes, and GLM-5.2, as their config.json have it.
ROUTING_CONFIG = {
    "scoring_func": "sigmoid",
    "n_group": 1,
    "topk_group": 1,
    "norm_topk_prob": True,
    "n_shared_experts": 1,
}


class _AklrGlm53MoE(DeepseekV2MoE):  # type: ignore[misc]  # sglang's class, not installed where lint runs
    """What the two formats' classes have alike: forward_normal served by AKLR where sglang's forward calls
    it for a decoder layer as the class's Operator has it, by the kernel picked for the call, else by
    sglang's own. Any other call, and every call of a layer built otherwise than the Operator has it, is
    sglang's. forward is sglang's, so its other ways (gluon, MegaMoE, DeepEP) stay its own.
    """

    OPERATOR: type[Operator]
    TP_SIZES: tuple[int, ...]

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._dispatch = dispatcher(
            self.OPERATOR,
            # a call that is dispatched is one sglang computes from hidden_states alone (forward_normal)
            fallback=lambda hidden_states, *held: DeepseekV2MoE.forward_normal(self, hidden_states),
        )
        reasons = self._layer_disable_reasons()
        self._served = not reasons
        if reasons:
            logger.info(
                "%s's forward_normal is sglang's: %s",
                type(self).__name__,
                "; ".join(reasons),
                once=True,
                rank=0,
            )

    def forward_normal(
        self,
        hidden_states: torch.Tensor,
        gemm_output_zero_allocator: Any = None,
        input_ids: torch.Tensor | None = None,
        input_ids_global: torch.Tensor | None = None,
        skip_shared_experts: bool = False,
        use_vision_topk: bool = False,
        return_moe_output: bool = False,
        leave_output_sum: bool = False,
    ) -> Any:
        reason = None
        if self._served:
            takes_more = (
                gemm_output_zero_allocator is not None
                or input_ids is not None
                or input_ids_global is not None
                or skip_shared_experts
                or use_vision_topk
                or return_moe_output
                or leave_output_sum
            )
            reason = _call_disable_reason(takes_more)
            if reason:
                logger.info("%s: a call is sglang's: %s", type(self).__name__, reason, once=True, rank=0)
        if not self._served or reason:
            return super().forward_normal(
                hidden_states,
                gemm_output_zero_allocator,
                input_ids,
                input_ids_global,
                skip_shared_experts,
                use_vision_topk,
                return_moe_output,
                leave_output_sum,
            )
        return self._dispatch(
            hidden_states,
            self.gate.weight,
            self.gate.e_score_correction_bias,
            *self._held_experts(),
            self.top_k,
            self.routed_scaling_factor,
        )

    def _held_experts(self) -> tuple[torch.Tensor, ...]:
        """The experts' weights and scales, in the Operator's order."""
        raise NotImplementedError

    def _format_disable_reasons(self) -> list[str]:
        """Reasons why the experts as sglang built them are not of the format the Operator has."""
        raise NotImplementedError

    def _layer_disable_reasons(self) -> list[str]:
        """Reasons why the layer as sglang built it in this server does not compute what the Operator has:
        the output on this GPU of a tensor-parallel server, the shared expert merged into the routed ones,
        by aiter's fused MoE. With any, every call is sglang's.
        """
        reasons = []
        size, backend = get_parallel().tp_size, self.experts.runner_backend
        if size not in self.TP_SIZES:
            reasons.append(f"tensor parallel size {size} is not {' or '.join(map(str, self.TP_SIZES))}")
        if get_parallel().moe_ep_size != 1:
            reasons.append("the experts are spread over the GPUs (expert parallel)")
        if self.num_fused_shared_experts != 1:
            reasons.append("the shared expert is not merged into the routed ones")
        if get_exec().deterministic.enable_deterministic_inference:
            reasons.append("deterministic inference is on, whose gate's logits are float32")
        if backend is None or not backend.is_aiter():
            reasons.append(f"the experts run on {backend}, not aiter")
        if _experts_moved():
            reasons.append("the experts are moved, tracked or simulated (EPLB, routed experts returned)")
        return reasons + self._format_disable_reasons()


class AklrGlm53MoEFp8(_AklrGlm53MoE):
    """The MoE of fp8 weights with a scale per 128 x 128 block at tensor parallel size 8."""

    OPERATOR = operator.Glm53MoEFp8
    TP_SIZES = (8,)

    @classmethod
    def config_disable_reasons(cls, config: Any, quant_config: Any) -> list[str]:
        """Reasons why this class does not support a model of this config with its MoEs' weights quantized
        so, such as "the weights are not fp8". With any, the model is built with sglang's MoE.
        """
        if not isinstance(quant_config, Fp8Config) or quant_config.use_mxfp8:
            return ["the weights are not fp8"]
        if quant_config.weight_block_size != WEIGHT_BLOCK:
            return [
                f"the weights' scales are for blocks of {quant_config.weight_block_size}, not {WEIGHT_BLOCK}"
            ]
        if not is_fp8_fnuz():
            return ["the GPU's fp8 is not e4m3fnuz"]
        return _routing_config_disable_reasons(config)

    def _held_experts(self) -> tuple[torch.Tensor, ...]:
        experts = self.experts
        return (
            experts.w13_weight,
            experts.w13_weight_scale_inv,
            experts.w2_weight,
            experts.w2_weight_scale_inv,
        )

    def _format_disable_reasons(self) -> list[str]:
        method = type(self.experts.quant_method).__name__
        return [] if method == "Fp8MoEMethod" else [f"the experts' weights are {method}'s, not fp8"]


class AklrGlm53MoEMxfp4(_AklrGlm53MoE):
    """The MoE of Quark MXFP4 weights and activations at tensor parallel size 4 or 8."""

    OPERATOR = operator.Glm53MoEMxfp4
    TP_SIZES = (4, 8)

    @classmethod
    def config_disable_reasons(cls, config: Any, quant_config: Any) -> list[str]:
        """As AklrGlm53MoEFp8's."""
        if not isinstance(quant_config, QuarkConfig):
            return ["the weights are not Quark's"]
        spec = quant_config.quant_config.get("global_quant_config") or {}
        dtypes = [(spec.get(part) or {}).get("dtype") for part in ("weight", "input_tensors")]
        if dtypes != ["fp4", "fp4"]:
            return [f"the weights and activations are {dtypes[0]} and {dtypes[1]}, not MXFP4"]
        if not is_gfx95_supported():
            return ["the GPU is not gfx950"]
        return _routing_config_disable_reasons(config)

    def _held_experts(self) -> tuple[torch.Tensor, ...]:
        experts = self.experts
        return experts.w13_weight, experts.w13_weight_scale, experts.w2_weight, experts.w2_weight_scale

    def _format_disable_reasons(self) -> list[str]:
        scheme = type(self.experts.scheme).__name__
        return [] if scheme == "QuarkW4A4MXFp4MoE" else [f"the experts' weights are {scheme}'s, not MXFP4"]


def _routing_config_disable_reasons(config: Any) -> list[str]:
    return [
        f"the model's {name} is {getattr(config, name, None)}, not {value}"
        for name, value in ROUTING_CONFIG.items()
        if getattr(config, name, None) != value
    ]


def _experts_moved() -> bool:
    """Whether the server moves or tracks the experts, or simulates their routing."""
    run = get_exec()
    return (
        run.moe.enable_eplb
        or run.moe.ep_num_redundant_experts > 0
        or run.moe.init_expert_location != "trivial"
        or run.moe.expert_distribution_recorder_mode is not None
        or run.moe.ep_join_mode is not None
        or run.features.enable_return_routed_experts
        or routing_simulation_enabled()
    )


def _call_disable_reason(takes_more: bool) -> str | None:
    """Why a call of forward_normal is not one the Operators have, None for one that is. takes_more: the
    call passes what sglang's forward_normal reads beyond hidden_states and the layer.
    """
    if takes_more:
        return "it passes more than hidden_states"
    if is_in_breakable_cuda_graph():
        return "it is inside a breakable CUDA graph, where AKLR's kernels are not tested"
    if has_forward_context():
        # the bound sglang's top-k reads, to mask the rows a batch is padded with
        bound = get_forward_context().moe_num_token_non_padded
        if bound is not None and bound() is not None:
            return "its step masks padded rows"
    return None
