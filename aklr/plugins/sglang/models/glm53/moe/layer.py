# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The MoE of a GLM-5.3 decoder layer: AKLR's in the place of sglang's DeepseekV2MoE, in a server whose GPUs
each have a part of every expert (tensor parallel).
"""

from typing import Any

import torch
from sglang.srt.layers.moe.topk import routing_simulation_enabled
from sglang.srt.model_executor.forward_context import get_forward_context, has_forward_context
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
    is_in_breakable_cuda_graph,
)
from sglang.srt.models.deepseek_v2 import DeepseekV2MoE
from sglang.srt.runtime_context import get_exec, get_parallel

from aklr.core.logger import logger
from aklr.core.operator import Operator
from aklr.core.runtime import select
from aklr.plugins.sglang.models.glm53.moe.operator import Glm53MoEFp8, Glm53MoEMxfp4

# how GLM-5.3 routes, and GLM-5.2, by their config.json
ROUTING_CONFIG = {
    "scoring_func": "sigmoid",
    "n_group": 1,
    "topk_group": 1,
    "norm_topk_prob": True,
    "n_shared_experts": 1,
}


def take_over(moe: DeepseekV2MoE) -> None:
    """Makes a MoE that sglang has built AKLR's, unless the operators do not fit it. Its weights and settings
    stay as they are.
    """
    ours = _class_for(moe.experts)
    reasons = _disable_reasons(moe)
    if ours is None:
        reasons.append("the experts' weights are neither FP8 with a scale for each block nor Quark's MXFP4")
    if ours is None or reasons:
        logger.info("the MoE of GLM-5.3 is sglang's: %s", "; ".join(reasons), once=True, rank=0)
        return
    moe.__class__ = ours


class _AklrGlm53MoE(DeepseekV2MoE):  # type: ignore[misc]  # sglang's class, not installed where lint runs
    """sglang's MoE whose forward_normal is by AKLR's kernel for the call, or by sglang's code if there is
    none.
    """

    operator: type[Operator]
    held: tuple[str, ...]  # the experts' weights and scales, in the operator's order

    def forward_normal(self, hidden_states: torch.Tensor, *rest: Any, **more: Any) -> Any:
        reason = _call_disable_reason((*rest, *more.values()))
        if reason:
            logger.info("%s: a call is sglang's: %s", type(self).__name__, reason, once=True, rank=0)
            return super().forward_normal(hidden_states, *rest, **more)
        operands = (
            hidden_states,
            self.gate.weight,
            self.gate.e_score_correction_bias,
            *(getattr(self.experts, name) for name in self.held),
            self.top_k,
            self.routed_scaling_factor,
        )
        choice = select(self.operator, operands, {})
        return super().forward_normal(hidden_states) if choice is None else choice.run(*operands)


class AklrGlm53MoEFp8(_AklrGlm53MoE):
    """Of FP8 experts with a scale for each 128 x 128 block."""

    operator = Glm53MoEFp8
    held = ("w13_weight", "w13_weight_scale_inv", "w2_weight", "w2_weight_scale_inv")


class AklrGlm53MoEMxfp4(_AklrGlm53MoE):
    """Of Quark's MXFP4 experts."""

    operator = Glm53MoEMxfp4
    held = ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale")


def _class_for(experts: Any) -> type[_AklrGlm53MoE] | None:
    """The class for the format of the experts' weights, None if there is none."""
    if type(getattr(experts, "scheme", None)).__name__ == "QuarkW4A4MXFp4MoE":
        return AklrGlm53MoEMxfp4
    method: Any = experts.quant_method
    if (
        type(method).__name__ == "Fp8MoEMethod"
        and method.weight_block_size == [128, 128]
        and not method.use_mxfp8
    ):
        return AklrGlm53MoEFp8
    return None


def _disable_reasons(moe: DeepseekV2MoE) -> list[str]:
    """Why the operators do not fit a MoE as sglang built it in this server."""
    reasons = routing_disable_reasons(moe.config)
    backend = moe.experts.runner_backend
    if get_parallel().moe_ep_size != 1:
        reasons.append("the experts are spread over the GPUs (expert parallel)")
    if moe.num_fused_shared_experts != 1:
        reasons.append("the shared expert is not merged into the routed ones")
    if backend is None or not backend.is_aiter():
        reasons.append(f"the experts run on {backend}, not aiter")
    return reasons


def routing_disable_reasons(config: Any) -> list[str]:
    """Why the operators do not fit how this server routes, with expert parallelism or without."""
    reasons = [
        f"the model's {name} is {getattr(config, name, None)}, not {value}"
        for name, value in ROUTING_CONFIG.items()
        if getattr(config, name, None) != value
    ]
    run = get_exec()
    if run.deterministic.enable_deterministic_inference:
        reasons.append("deterministic inference is on, whose gate's logits are float32")
    if (
        run.moe.enable_eplb
        or run.moe.ep_num_redundant_experts > 0
        or run.moe.init_expert_location != "trivial"
        or run.moe.expert_distribution_recorder_mode is not None
        or run.moe.ep_join_mode is not None
        or run.features.enable_return_routed_experts
        or routing_simulation_enabled()
    ):
        reasons.append("the experts are moved, tracked or simulated (EPLB, routed experts returned)")
    return reasons


def _call_disable_reason(more: tuple[Any, ...]) -> str | None:
    """Why the operators do not fit a call that passes forward_normal more than hidden_states, None if they
    do.
    """
    if any(argument is not None and argument is not False for argument in more):
        return "it passes more than hidden_states"
    if is_in_breakable_cuda_graph():
        return "it is captured in a breakable CUDA graph"
    if has_forward_context():
        # the number of tokens, by which sglang's top-k masks the rows that pad a batch
        tokens = get_forward_context().moe_num_token_non_padded
        if tokens is not None and tokens() is not None:
            return "its step masks padded rows"
    return None
