# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The MoE of a MiniMax-M2 decoder layer, AKLR's in the place of sglang's MiniMaxM2MoE in the servers it is
written for: a class for each format of the experts' weights.
"""

from typing import Any

import torch
from sglang.kernels.ops.quantization.fp8_kernel import is_fp8_fnuz
from sglang.srt.layers.moe import get_moe_a2a_backend
from sglang.srt.layers.moe.topk import routing_simulation_enabled
from sglang.srt.layers.quantization.fp8 import Fp8Config
from sglang.srt.layers.quantization.quark.quark import QuarkConfig
from sglang.srt.model_executor.forward_context import get_forward_context, has_forward_context
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
    is_in_breakable_cuda_graph,
)
from sglang.srt.models.minimax_m2 import MiniMaxM2MoE
from sglang.srt.runtime_context import get_exec, get_parallel
from sglang.srt.utils import is_gfx95_supported

from aklr.core.logger import logger
from aklr.core.operator import Operator
from aklr.core.runtime import dispatcher
from aklr.plugins.sglang.models.minimax_m2.moe import operator

WEIGHT_BLOCK = [128, 128]  # the block of fp8 weights a scale is for
TP_SIZES = (4,)
# How MiniMax-M2 routes, as its config.json has it.
ROUTING_CONFIG = {"scoring_func": "sigmoid", "use_routing_bias": True}


class _AklrMiniMaxM2MoE(MiniMaxM2MoE):  # type: ignore[misc]  # sglang's class, not installed where lint runs
    """What the two formats' classes have alike: forward_normal served by AKLR where a decoder layer calls
    it as the class's Operator has it, by the kernel picked for the call, else by sglang's own. Every call
    of a layer built otherwise than the Operator has it is sglang's.
    """

    OPERATOR: type[Operator]

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._dispatch = dispatcher(
            self.OPERATOR,
            fallback=lambda hidden_states, *held: MiniMaxM2MoE.forward_normal(self, hidden_states),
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

    def forward_normal(self, hidden_states: torch.Tensor) -> torch.Tensor:
        reason = _call_disable_reason() if self._served else None
        if reason:
            logger.info("%s: a call is sglang's: %s", type(self).__name__, reason, once=True, rank=0)
        if not self._served or reason:
            return super().forward_normal(hidden_states)
        return self._dispatch(
            hidden_states,
            self.gate.weight,
            self.e_score_correction_bias,
            *self._held_experts(),
            self.topk.topk_config.top_k,
            self.experts.moe_ep_rank * self.experts.num_local_experts,
        )

    def _held_experts(self) -> tuple[Any, ...]:
        """The experts' weights and what else the Operator has of their format, in its order."""
        raise NotImplementedError

    def _format_disable_reasons(self) -> list[str]:
        """Reasons why the experts as sglang built them are not of the format the Operator has."""
        raise NotImplementedError

    def _layer_disable_reasons(self) -> list[str]:
        """Reasons why the layer as sglang built it in this server does not compute what the Operator has:
        the output on this GPU, of the experts it holds, by aiter's fused MoE. With any, every call is
        sglang's.
        """
        reasons = []
        size, backend = get_parallel().tp_size, self.experts.runner_backend
        if size not in TP_SIZES:
            reasons.append(f"tensor parallel size {size} is not {' or '.join(map(str, TP_SIZES))}")
        if not get_moe_a2a_backend().is_none() or get_parallel().dwdp_size > 1:
            reasons.append("the tokens or the weights are sent between the GPUs (MoE all-to-all, DWDP)")
        if get_exec().deterministic.enable_deterministic_inference:
            reasons.append("deterministic inference is on, whose gate is not aiter's")
        if backend is None or not backend.is_aiter():
            reasons.append(f"the experts run on {backend}, not aiter")
        if _experts_moved():
            reasons.append("the experts are moved, tracked or simulated (EPLB, routed experts returned)")
        return reasons + self._format_disable_reasons()


class AklrMiniMaxM2MoEFp8(_AklrMiniMaxM2MoE):
    """The MoE of fp8 weights with a scale per 128 x 128 block at tensor parallel size 4, with or
    without expert parallel.
    """

    OPERATOR = operator.MiniMaxM2MoEFp8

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
        if is_fp8_fnuz():
            return ["the GPU's fp8 is not e4m3fn"]
        return _routing_config_disable_reasons(config)

    def _held_experts(self) -> tuple[Any, ...]:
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


class AklrMiniMaxM2MoEMxfp4(_AklrMiniMaxM2MoE):
    """The MoE of Quark's MXFP4 weights and activations at tensor parallel size 4, with or without expert
    parallel, on a GPU with fp4.
    """

    OPERATOR = operator.MiniMaxM2MoEMxfp4

    @classmethod
    def config_disable_reasons(cls, config: Any, quant_config: Any) -> list[str]:
        """As AklrMiniMaxM2MoEFp8's. A Quark checkpoint names a scheme for each layer, which is seen only of
        the experts built (_format_disable_reasons).
        """
        if not isinstance(quant_config, QuarkConfig):
            return ["the weights are not Quark's"]
        if not is_gfx95_supported():
            return ["the GPU is not gfx950"]
        return _routing_config_disable_reasons(config)

    def _held_experts(self) -> tuple[Any, ...]:
        experts = self.experts
        return (
            experts.w13_weight,
            experts.w13_weight_scale,
            experts.w2_weight,
            experts.w2_weight_scale,
            experts.intermediate_pad,
        )

    def _format_disable_reasons(self) -> list[str]:
        scheme = self.experts.scheme
        if type(scheme).__name__ != "QuarkW4A4MXFp4MoE":
            return [f"the experts' weights are {type(scheme).__name__}'s, not MXFP4 with MXFP4 inputs"]
        if not scheme.is_checkpoint_mxfp4_serialized or scheme.dequantization_config is not None:
            return ["the experts' weights are quantized to MXFP4 while loading, not a checkpoint's"]
        if scheme.static_input_scales:
            return ["the experts' inputs have scales of the checkpoint, not their own"]
        return []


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


def _call_disable_reason() -> str | None:
    """Why a call of forward_normal is not one the Operators have, None for one that is."""
    if is_in_breakable_cuda_graph():
        return "it is inside a breakable CUDA graph, where AKLR's kernels are not tested"
    if has_forward_context():
        # the bound sglang's top-k reads, to mask the rows a batch is padded with
        bound = get_forward_context().moe_num_token_non_padded
        if bound is not None and bound() is not None:
            return "its step masks padded rows"
    return None
