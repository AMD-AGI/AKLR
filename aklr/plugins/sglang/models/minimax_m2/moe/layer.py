# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The MoE of a MiniMax-M2 decoder layer: AKLR's in the place of sglang's MiniMaxM2MoE."""

from typing import Any

import torch
from sglang.srt.layers.moe import get_moe_a2a_backend
from sglang.srt.layers.moe.topk import routing_simulation_enabled
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
    is_in_breakable_cuda_graph,
)
from sglang.srt.models.minimax_m2 import MiniMaxM2MoE
from sglang.srt.runtime_context import get_exec, get_parallel

from aklr.core.logger import logger
from aklr.core.operator import Operator
from aklr.core.runtime import select
from aklr.plugins.sglang.models.minimax_m2.moe.operator import MiniMaxM2MoEFp8, MiniMaxM2MoEMxfp4


def take_over(moe: MiniMaxM2MoE) -> None:
    """Makes a MoE that sglang has built AKLR's, unless the operators do not fit it. Its weights and settings
    stay as they are.
    """
    ours = _class_for(moe.experts)
    reasons = _disable_reasons(moe)
    if ours is None:
        reasons.append("the experts' weights are neither FP8 with a scale for each block nor read in MXFP4")
    if ours is None or reasons:
        logger.info("the MoE of MiniMax-M2 is sglang's: %s", "; ".join(reasons), once=True, rank=0)
        return
    moe.__class__ = ours
    logger.info("the MoE of MiniMax-M2 is AKLR's: %s", ours.__name__, once=True, rank=0)


class _AklrMiniMaxM2MoE(MiniMaxM2MoE):  # type: ignore[misc]  # sglang's class, not installed where lint runs
    """sglang's MoE whose forward_normal is by AKLR's kernel for the call, or by sglang's code if there is
    none. The rows that pad a CUDA graph's batch are worked out as the others; sglang makes them 0 with
    expert parallel and not without. Nothing reads them.
    """

    operator: type[Operator]
    held: tuple[str, ...]  # what the operator takes of the experts, in its order

    def forward_normal(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if is_in_breakable_cuda_graph():
            logger.info(
                "%s: a breakable CUDA graph's calls are sglang's", type(self).__name__, once=True, rank=0
            )
            return super().forward_normal(hidden_states)
        operands = (
            hidden_states,
            self.gate.weight,
            self.e_score_correction_bias,
            *(getattr(self.experts, name) for name in self.held),
            self.topk.topk_config.top_k,
            self.experts.moe_ep_rank * self.experts.num_local_experts,
        )
        choice = select(self.operator, operands, {})
        return super().forward_normal(hidden_states) if choice is None else choice.run(*operands)


class AklrMiniMaxM2MoEFp8(_AklrMiniMaxM2MoE):
    """Of FP8 experts with a scale for each 128 x 128 block."""

    operator = MiniMaxM2MoEFp8
    held = ("w13_weight", "w13_weight_scale_inv", "w2_weight", "w2_weight_scale_inv")


class AklrMiniMaxM2MoEMxfp4(_AklrMiniMaxM2MoE):
    """Of Quark's MXFP4 experts."""

    operator = MiniMaxM2MoEMxfp4
    held = ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale", "intermediate_pad")


def _class_for(experts: Any) -> type[_AklrMiniMaxM2MoE] | None:
    """The class for the format of the experts' weights, None if there is none."""
    scheme: Any = getattr(experts, "scheme", None)
    # weights that sglang turns into MXFP4 as it reads them have no intermediate_pad
    if type(scheme).__name__ == "QuarkW4A4MXFp4MoE" and scheme.is_checkpoint_mxfp4_serialized:
        return AklrMiniMaxM2MoEMxfp4
    method: Any = experts.quant_method
    if (
        type(method).__name__ == "Fp8MoEMethod"
        and method.weight_block_size == [128, 128]
        and not method.use_mxfp8
    ):
        return AklrMiniMaxM2MoEFp8
    return None


def _disable_reasons(moe: MiniMaxM2MoE) -> list[str]:
    """Why the operators do not fit a MoE as sglang built it in this server."""
    reasons = []
    routing, backend, run = moe.topk.topk_config, moe.experts.runner_backend, get_exec()
    if torch.get_default_dtype() != torch.bfloat16:  # the model's, while sglang builds it
        reasons.append(
            "the model is not in bf16; sglang takes float16 for a config.json that names no dtype,"
            " as MiniMax-M2's: start it with --dtype bfloat16"
        )
    if routing.scoring_func != "sigmoid" or routing.correction_bias is None:
        reasons.append("the model does not pick its experts by their sigmoid scores plus a bias")
    if backend is None or not backend.is_aiter():
        reasons.append(f"the experts run on {backend}, not aiter")
    if not get_moe_a2a_backend().is_none() or get_parallel().dwdp_size > 1:
        reasons.append("the GPUs send each other tokens or weights (MoE all-to-all, DWDP)")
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
