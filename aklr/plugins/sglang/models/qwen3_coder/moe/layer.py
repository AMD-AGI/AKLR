# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The MoE of a Qwen3-Coder decoder layer: AKLR's in the place of sglang's Qwen3MoeSparseMoeBlock."""

from typing import Any

import torch
from sglang.srt.layers.moe.topk import routing_simulation_enabled
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
    is_in_breakable_cuda_graph,
)
from sglang.srt.models.qwen3_moe import Qwen3MoeSparseMoeBlock
from sglang.srt.runtime_context import get_exec, get_parallel

from aklr.core.logger import logger
from aklr.core.runtime import select
from aklr.plugins.sglang.models.qwen3_coder.moe.operator import Qwen3MoEFp8


def take_over(moe: Qwen3MoeSparseMoeBlock) -> None:
    """Makes a MoE that sglang has built AKLR's, unless the operator does not fit it. Its weights and settings
    stay as they are.
    """
    reasons = _disable_reasons(moe)
    if reasons:
        logger.info("the MoE of Qwen3-Coder is sglang's: %s", "; ".join(reasons), once=True, rank=0)
        return
    moe.__class__ = AklrQwen3MoEFp8
    logger.info("the MoE of Qwen3-Coder is AKLR's: %s", AklrQwen3MoEFp8.__name__, once=True, rank=0)


class AklrQwen3MoEFp8(Qwen3MoeSparseMoeBlock):  # type: ignore[misc]  # sglang's class, not installed where lint runs
    """sglang's MoE of FP8 experts with a scale for each 128 x 128 block, whose forward_normal is by AKLR's
    kernel for the call, or by sglang's code if there is none.
    """

    def forward_normal(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if is_in_breakable_cuda_graph():
            logger.info(
                "%s: a breakable CUDA graph's calls are sglang's", type(self).__name__, once=True, rank=0
            )
            return super().forward_normal(hidden_states)
        operands = (
            hidden_states,
            self.gate.weight,
            self.experts.w13_weight,
            self.experts.w13_weight_scale_inv,
            self.experts.w2_weight,
            self.experts.w2_weight_scale_inv,
            self.topk.topk_config.top_k,
        )
        choice = select(Qwen3MoEFp8, operands, {})
        return super().forward_normal(hidden_states) if choice is None else choice.run(*operands)


def _disable_reasons(moe: Qwen3MoeSparseMoeBlock) -> list[str]:
    """Why the operator does not fit a MoE as sglang built it in this server."""
    reasons = []
    method: Any = moe.experts.quant_method
    backend, run = moe.experts.runner_backend, get_exec()
    if type(method).__name__ != "Fp8MoEMethod" or method.weight_block_size != [128, 128] or method.use_mxfp8:
        reasons.append("the experts' weights are not FP8 with a scale for each block")
    if not moe.topk.topk_config.renormalize:
        reasons.append("the weights of a token's experts do not sum to 1")
    if backend is None or not backend.is_aiter():
        reasons.append(f"the experts run on {backend}, not aiter")
    if get_parallel().moe_ep_size != 1:
        reasons.append("the experts are spread over the GPUs (expert parallel)")
    if run.deterministic.enable_deterministic_inference:
        reasons.append("deterministic inference is on, whose gate is not aiter's")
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
