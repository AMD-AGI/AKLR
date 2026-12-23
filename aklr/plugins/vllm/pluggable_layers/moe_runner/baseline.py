# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import functools
import types
from typing import Any

import torch

from aklr.core.operator import Baseline


class MoERunnerRoutedScaleBaseline(Baseline):
    """vLLM's MoERunner._maybe_apply_routed_scale_to_output, run on an object holding the runner's two
    attributes it reads: building a MoERunner takes a whole MoE layer, of which the method reads nothing else.
    """

    def run(
        self,
        fused_output: torch.Tensor,
        routed_scaling_factor: float,
        routed_scale_mode: str,
        shared_output: torch.Tensor | None = None,
    ) -> None:
        # on use: AKLR also loads without vLLM
        from vllm.model_executor.layers.fused_moe.config import RoutedScaleMode
        from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner

        runner = types.SimpleNamespace(
            routed_scaling_factor=routed_scaling_factor, routed_scale_mode=RoutedScaleMode(routed_scale_mode)
        )
        MoERunner._maybe_apply_routed_scale_to_output(runner, shared_output, fused_output)

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """GB/s read and written: the tensor scaled, read and written once."""
        shared_output = inputs["shared_output"]
        fused_output = inputs["fused_output"]
        if (
            inputs["routed_scale_mode"] == "output_fp16_guard"
            and shared_output is not None
            and fused_output.dtype == torch.float16
        ):
            scaled = shared_output
        else:
            scaled = fused_output
        return {"GB/s": 2 * scaled.nbytes / ms / 1e6}


class MoERunnerZeroExpertOutputBaseline(Baseline):
    """vLLM's MoERunner._maybe_add_zero_expert_output, run on an object holding a ZeroExpertRouter, the one
    attribute it reads, after zero_expert_output is set on the router as its _compute_routing sets it.
    """

    def run(self, result: torch.Tensor, zero_expert_output: torch.Tensor) -> torch.Tensor:
        from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner  # on use, as above

        router = _vllm_zero_expert_router()
        router._zero_expert_output = zero_expert_output
        return MoERunner._maybe_add_zero_expert_output(types.SimpleNamespace(router=router), result)

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """GB/s read and written: result, zero_expert_output and the output."""
        return {"GB/s": 3 * inputs["result"].nbytes / ms / 1e6}


@functools.cache
def _vllm_zero_expert_router() -> Any:
    """A router of vLLM's ZeroExpertRouter, whose routing settings _maybe_add_zero_expert_output does not
    read: one expert, a token routed to it, an identity zero expert type and a placeholder bias.
    """
    # on use: AKLR also loads without vLLM
    from vllm.model_executor.layers.fused_moe.router.zero_expert_router import ZeroExpertRouter

    return ZeroExpertRouter(
        top_k=1,
        global_num_experts=1,
        e_score_correction_bias=torch.zeros(1),
        num_logical_experts=1,
        zero_expert_type="identity",
    )
