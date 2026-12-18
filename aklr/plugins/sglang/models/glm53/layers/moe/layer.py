# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The MoE of a GLM-5.3 decoder layer, AKLR's in the place of sglang's DeepseekV2MoE in the servers it is
written for.
"""

from typing import Any

import torch
from sglang.kernels.ops.quantization.fp8_kernel import is_fp8_fnuz
from sglang.srt.layers.quantization.fp8 import Fp8Config
from sglang.srt.model_executor.forward_context import get_forward_context, has_forward_context
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
    is_in_breakable_cuda_graph,
)
from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import (
    is_in_tc_piecewise_cuda_graph,
)
from sglang.srt.models.deepseek_v2 import DeepseekV2MoE
from sglang.srt.runtime_context import get_exec, get_parallel

from aklr.core.logger import logger
from aklr.core.runtime import dispatcher
from aklr.plugins.sglang.models.glm53.layers.moe import operator

BLOCK = [128, 128]  # the block of weights a scale is for
TP_SIZES = (8,)
# How GLM-5.3 routes, as its config.json has it.
ROUTING = {
    "scoring_func": "sigmoid",
    "n_group": 1,
    "topk_group": 1,
    "norm_topk_prob": True,
    "n_shared_experts": 1,
}


class AklrGlm53MoEFp8(DeepseekV2MoE):  # type: ignore[misc]  # sglang's class, not installed where lint runs
    """The MoE of fp8 weights with a scale per 128 x 128 block at tensor parallel size 8, its forward served
    by AKLR where a decoder layer calls it as the Operator has it: the kernel picked for the call, else
    sglang's own. Any other call, and every call of a layer built otherwise than the Operator has it, is
    sglang's.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._dispatch = dispatcher(
            operator.Glm53MoEFp8,
            # a call that is dispatched is one sglang computes from hidden_states alone (forward)
            fallback=lambda hidden_states, *held: DeepseekV2MoE.forward(self, hidden_states),
        )
        reasons = self._layer_disable_reasons()
        self._served = not reasons
        if reasons:
            logger.info(
                "%s's forward is sglang's: %s", type(self).__name__, "; ".join(reasons), once=True, rank=0
            )

    def forward(
        self,
        hidden_states: torch.Tensor,
        forward_batch: Any = None,
        gemm_output_zero_allocator: Any = None,
        input_ids: torch.Tensor | None = None,
        input_ids_global: torch.Tensor | None = None,
        skip_shared_experts: bool = False,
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
                or return_moe_output
                or leave_output_sum
            )
            reason = _call_disable_reason(takes_more, hidden_states.shape[0])
            if reason:
                logger.info("%s: a call is sglang's: %s", type(self).__name__, reason, once=True, rank=0)
        if not self._served or reason:
            return super().forward(
                hidden_states,
                forward_batch,
                gemm_output_zero_allocator,
                input_ids,
                input_ids_global,
                skip_shared_experts,
                return_moe_output,
                leave_output_sum,
            )
        return self._dispatch(
            hidden_states,
            self.gate.weight,
            self.gate.e_score_correction_bias,
            self.experts.w13_weight,
            self.experts.w13_weight_scale_inv,
            self.experts.w2_weight,
            self.experts.w2_weight_scale_inv,
            self.top_k,
            self.routed_scaling_factor,
        )

    @classmethod
    def config_disable_reasons(cls, config: Any, quant_config: Any) -> list[str]:
        """Reasons why this class does not support a model of this config with its MoEs' weights quantized
        so, such as "the weights are not fp8". With any, the model is built with sglang's MoE.
        """
        if not isinstance(quant_config, Fp8Config) or quant_config.use_mxfp8:
            return ["the weights are not fp8"]
        if quant_config.weight_block_size != BLOCK:
            return [f"the weights' scales are for blocks of {quant_config.weight_block_size}, not {BLOCK}"]
        if not is_fp8_fnuz():
            return ["the GPU's fp8 is not e4m3fnuz"]
        return [
            f"the model's {name} is {getattr(config, name, None)}, not {value}"
            for name, value in ROUTING.items()
            if getattr(config, name, None) != value
        ]

    def _layer_disable_reasons(self) -> list[str]:
        """Reasons why the layer as sglang built it in this server does not compute what the Operator has:
        the output on this GPU of a tensor-parallel server, the shared expert merged into the routed ones,
        by aiter's fused MoE, routed as one group. With any, every call is sglang's.
        """
        reasons = []
        size = get_parallel().tp_size
        if size not in TP_SIZES:
            reasons.append(f"tensor parallel size {size} is not {' or '.join(map(str, TP_SIZES))}")
        if get_parallel().moe_ep_size != 1 or get_parallel().dwdp_size > 1 or self._enable_a2a_moe:
            reasons.append("the experts are spread over the GPUs (expert parallel)")
        if self.reduce_results or self.experts.reduce_results:
            reasons.append("the layer sums its output over the GPUs itself")
        if self.shared_experts is not None or self.num_fused_shared_experts != 1:
            reasons.append("the shared expert is not merged into the routed ones")
        if self._fuse_shared_experts_inside_sbo or self.is_hash or self.is_nextn:
            reasons.append("the layer is of another kind (single batch overlap, hash routing or a draft's)")
        if self.gate.e_score_correction_bias_vl is not None:
            reasons.append("the gate has a bias for image tokens")
        if get_exec().deterministic.enable_deterministic_inference:
            reasons.append("deterministic inference is on, whose gate's logits are float32")
        reasons += _experts_disable_reasons(self.experts) + _routing_disable_reasons(self)
        return reasons


def _experts_disable_reasons(experts: Any) -> list[str]:
    """Reasons why the experts are not fp8 ones with a scale per block run as gated silu by aiter's fused
    MoE at sglang's standard dispatch.
    """
    method, config = experts.quant_method, experts.moe_runner_config
    if type(experts).__name__ != "FusedMoE" or type(experts.dispatcher).__name__ != "StandardDispatcher":
        return [f"the experts are {type(experts).__name__} at {type(experts.dispatcher).__name__}"]
    if type(method).__name__ != "Fp8MoEMethod" or not method.block_quant:
        return [f"the experts' weights are {type(method).__name__}'s, not fp8 with a scale per block"]
    if method.use_mxfp8 or method.is_fp4_expert or list(method.weight_block_size) != BLOCK:
        return ["the experts' weights are not fp8 with a scale per 128 x 128 block"]
    if config.runner_backend.value != "aiter":
        return [f"the experts run on {config.runner_backend.value}, not aiter"]
    plain = (
        config.activation == "silu"
        and config.is_gated
        and not config.apply_router_weight_on_input
        and not config.no_combine
        and config.gemm1_alpha is None
        and config.gemm1_clamp_limit is None
        and config.swiglu_limit in (None, 0.0)
    )
    return [] if plain else ["the experts are not plain gated silu ones"]


def _routing_disable_reasons(layer: Any) -> list[str]:
    """Reasons why the layer does not route as the Operator has it: each token's top_k of one group by
    sigmoid score plus bias, renormalized, the factor applied with the weights, and no expert moved.
    """
    routing, moe = layer.topk.topk_config, get_exec().moe
    as_operator = (
        routing.use_grouped_topk
        and routing.num_expert_group == 1
        and routing.topk_group == 1
        and routing.renormalize
        and routing.custom_routing_function is None
        and routing.correction_bias is not None
        and routing.shared_experts.num_fused_shared_experts == 1
        and not routing.shared_experts.use_waterfill
        and not layer.topk.enable_waterfill
        and layer.routed_scaling_factor_fused_in_topk
    )
    moved = (
        moe.enable_eplb
        or moe.ep_num_redundant_experts > 0
        or moe.init_expert_location != "trivial"
        or moe.expert_distribution_recorder_mode is not None
        or moe.ep_join_mode is not None
        or get_exec().features.enable_return_routed_experts
    )
    reasons = [] if as_operator else ["the layer routes otherwise than by GLM-5.3's grouped top-k"]
    return reasons + (
        ["the experts' places or loads are tracked (EPLB or routed experts returned)"] if moved else []
    )


def _call_disable_reason(takes_more: bool, rows: int) -> str | None:
    """Why a call of forward is not one the Operator has, None for one that is. takes_more: the call
    passes what sglang's forward reads beyond hidden_states and the layer.
    """
    if takes_more:
        return "it passes more than hidden_states"
    if rows == 0:
        return "it has no rows"
    if is_in_tc_piecewise_cuda_graph() or is_in_breakable_cuda_graph():
        return "it is inside a piecewise or breakable CUDA graph, which splits the MoE"
    if has_forward_context():
        # the bound sglang's top-k reads, to mask the rows a batch is padded with
        bound = get_forward_context().moe_num_token_non_padded
        if bound is not None and bound() is not None:
            return "its step masks padded rows"
    return None
