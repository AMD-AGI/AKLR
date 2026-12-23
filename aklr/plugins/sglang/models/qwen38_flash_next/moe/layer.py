# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The MoE of a Qwen3.8-Flash-Next decoder layer, AKLR's in the place of sglang's Qwen2MoeSparseMoeBlock in
the servers it is written for.
"""

from typing import Any

import torch
from sglang.srt.layers.moe.topk import routing_simulation_enabled
from sglang.srt.layers.quantization.quark.quark import QuarkConfig
from sglang.srt.model_executor.forward_context import get_forward_context, has_forward_context
from sglang.srt.models.qwen2_moe import Qwen2MoeSparseMoeBlock
from sglang.srt.runtime_context import get_exec, get_parallel
from sglang.srt.utils import is_gfx95_supported

from aklr.core.logger import logger
from aklr.core.runtime import dispatcher
from aklr.plugins.sglang.models.qwen38_flash_next.moe.operator import Qwen38MoEMxfp4


class AklrQwen38MoEMxfp4(Qwen2MoeSparseMoeBlock):  # type: ignore[misc]  # sglang's class, not installed where lint runs
    """The MoE of Quark's MXFP4 weights and activations on one GPU, its forward served by AKLR as the
    Operator has it: the kernel picked for the call, else sglang's own. Every call of a layer built otherwise
    than the Operator has it is sglang's.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._dispatch = dispatcher(
            Qwen38MoEMxfp4,
            # a call that is dispatched is one sglang computes from hidden_states alone (forward)
            fallback=lambda hidden_states, *held: Qwen2MoeSparseMoeBlock.forward(self, hidden_states),
        )
        reasons = self._layer_disable_reasons()
        self._served = not reasons
        if reasons:
            logger.info(
                "%s's forward is sglang's: %s", type(self).__name__, "; ".join(reasons), once=True, rank=0
            )

    def forward(
        self, hidden_states: torch.Tensor, forward_batch: Any = None, defer_finalize: bool = False
    ) -> Any:
        reason = _call_disable_reason(defer_finalize) if self._served else None
        if reason:
            logger.info("%s: a call is sglang's: %s", type(self).__name__, reason, once=True, rank=0)
        if not self._served or reason:
            return super().forward(hidden_states, forward_batch, defer_finalize)
        experts = self.experts
        return self._dispatch(
            hidden_states,
            self.gate.weight,
            self.shared_expert_gate.weight,
            experts.w13_weight,
            experts.w13_weight_scale,
            experts.w2_weight,
            experts.w2_weight_scale,
            experts.intermediate_pad,
            self.topk.topk_config.top_k,
        )

    @classmethod
    def config_disable_reasons(cls, config: Any, quant_config: Any) -> list[str]:
        """Reasons why this class does not support a model of this config with its MoEs' weights quantized
        so, such as "the weights are not Quark's". With any, the model is built with sglang's MoE. A Quark
        checkpoint names a scheme for each layer, which is seen only of the experts built
        (_layer_disable_reasons).
        """
        if not isinstance(quant_config, QuarkConfig):
            return ["the weights are not Quark's"]
        if not is_gfx95_supported():
            return ["the GPU is not gfx950"]
        if not getattr(config, "norm_topk_prob", True):  # as the config class of the architecture has it
            return ["the routed experts' weights are not normalized to sum 1"]
        return []

    def _layer_disable_reasons(self) -> list[str]:
        """Reasons why the layer as sglang built it in this server does not compute what the Operator has:
        the whole output on one GPU, the shared expert merged into the routed ones, by aiter's fused MoE of
        MXFP4 weights and inputs. With any, every call is sglang's.
        """
        reasons = []
        backend, scheme = self.experts.runner_backend, self.experts.scheme
        if get_parallel().tp_size != 1:
            reasons.append(f"tensor parallel size {get_parallel().tp_size} is not 1")
        if self.num_fused_shared_experts != 1:
            reasons.append("the shared expert is not merged into the routed ones")
        if get_exec().deterministic.enable_deterministic_inference:
            reasons.append("deterministic inference is on, whose gate is not aiter's")
        if backend is None or not backend.is_aiter():
            reasons.append(f"the experts run on {backend}, not aiter")
        if _experts_moved():
            reasons.append("the experts are moved, tracked or simulated (EPLB, routed experts returned)")
        if type(scheme).__name__ != "QuarkW4A4MXFp4MoE":
            reasons.append(f"the experts are not MXFP4 with MXFP4 inputs (scheme {type(scheme).__name__})")
        elif not scheme.is_checkpoint_mxfp4_serialized or scheme.dequantization_config is not None:
            reasons.append("the experts' weights are quantized to MXFP4 while loading, not a checkpoint's")
        elif scheme.static_input_scales:
            reasons.append("the experts' inputs have scales of the checkpoint, not their own")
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


def _call_disable_reason(defer_finalize: bool) -> str | None:
    """Why a call of forward is not one the Operator has, None for one that is."""
    if defer_finalize:
        return "it leaves the experts' weighted sum to its caller"
    if has_forward_context():
        # the bound sglang's top-k reads, to mask the rows a batch is padded with
        bound = get_forward_context().moe_num_token_non_padded
        if bound is not None and bound() is not None:
            return "its step masks padded rows"
    return None
