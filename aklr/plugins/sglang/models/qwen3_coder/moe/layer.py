# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The MoE of a Qwen3-MoE decoder layer, AKLR's in the place of sglang's Qwen3MoeSparseMoeBlock in the
servers it is written for.
"""

from typing import Any

import torch
from sglang.kernels.ops.quantization.fp8_kernel import is_fp8_fnuz
from sglang.srt.layers.moe.topk import routing_simulation_enabled
from sglang.srt.layers.quantization.fp8 import Fp8Config
from sglang.srt.model_executor.forward_context import get_forward_context, has_forward_context
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
    is_in_breakable_cuda_graph,
)
from sglang.srt.models.qwen3_moe import Qwen3MoeSparseMoeBlock
from sglang.srt.runtime_context import get_exec, get_parallel

from aklr.core.logger import logger
from aklr.core.runtime import dispatcher
from aklr.plugins.sglang.models.qwen3_coder.moe import operator

WEIGHT_BLOCK = [128, 128]  # the block of weights a scale is for
TP_SIZES = (4,)


class AklrQwen3MoEFp8(Qwen3MoeSparseMoeBlock):  # type: ignore[misc]  # sglang's class, not installed where lint runs
    """The MoE of fp8 weights with a scale per 128 x 128 block at tensor parallel size 4, its forward_normal
    served by AKLR as the Operator has it: the kernel picked for the call, else sglang's own. Every call of
    a layer built otherwise than the Operator has it is sglang's.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._dispatch = dispatcher(
            operator.Qwen3MoEFp8,
            fallback=lambda hidden_states, *held: Qwen3MoeSparseMoeBlock.forward_normal(self, hidden_states),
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
            self.experts.w13_weight,
            self.experts.w13_weight_scale_inv,
            self.experts.w2_weight,
            self.experts.w2_weight_scale_inv,
            self.topk.topk_config.top_k,
        )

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
        if not getattr(config, "norm_topk_prob", True):  # sglang's default
            return ["the routed experts' weights are not normalized to sum 1"]
        return []

    def _layer_disable_reasons(self) -> list[str]:
        """Reasons why the layer as sglang built it in this server does not compute what the Operator has:
        the output on this GPU of a tensor-parallel server, by softmax top-k and aiter's fused MoE. With
        any, every call is sglang's.
        """
        reasons = []
        size, backend = get_parallel().tp_size, self.experts.runner_backend
        method = type(self.experts.quant_method).__name__
        if size not in TP_SIZES:
            reasons.append(f"tensor parallel size {size} is not {' or '.join(map(str, TP_SIZES))}")
        if get_parallel().moe_ep_size != 1:
            reasons.append("the experts are spread over the GPUs (expert parallel)")
        if get_exec().deterministic.enable_deterministic_inference:
            reasons.append("deterministic inference is on, whose gate runs on torch")
        if backend is None or not backend.is_aiter():
            reasons.append(f"the experts run on {backend}, not aiter")
        if _experts_moved():
            reasons.append("the experts are moved, tracked or simulated (EPLB, routed experts returned)")
        if method != "Fp8MoEMethod":
            reasons.append(f"the experts' weights are {method}'s, not fp8")
        return reasons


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
    """Why a call of forward_normal is not one the Operator has, None for one that is."""
    if is_in_breakable_cuda_graph():
        return "it is inside a breakable CUDA graph, where AKLR's kernels are not tested"
    if has_forward_context():
        # the bound sglang's top-k reads, to mask the rows a batch is padded with
        bound = get_forward_context().moe_num_token_non_padded
        if bound is not None and bound() is not None:
            return "its step masks padded rows"
    return None
