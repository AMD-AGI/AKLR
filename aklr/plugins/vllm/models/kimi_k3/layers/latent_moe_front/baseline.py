# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Baseline
from aklr.plugins.vllm.models.kimi_k3.tp_baseline import aiter_on


class KimiK3LatentMoEFrontBaseline(Baseline):
    """What vLLM launches for the front of a step it does not merge the front's weights for: its router's
    GEMM, its GEMM of an unquantized linear layer, and its router's choice.
    """

    def run(
        self,
        x: torch.Tensor,
        gate_weight: torch.Tensor,
        expert_bias: torch.Tensor,
        down_weight: torch.Tensor,
        top_k: int,
        route_scale: float,
    ) -> tuple[torch.Tensor, ...]:
        with aiter_on():
            # on use: AKLR also loads without vLLM
            from vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router import fused_topk_bias
            from vllm.model_executor.layers.fused_moe.router.gate_linear import fp32_router_gemm_dispatch_impl
            from vllm.model_executor.layers.utils import dispatch_unquantized_gemm

            logits = fp32_router_gemm_dispatch_impl(x, gate_weight, False)
            latent_rows = dispatch_unquantized_gemm()(None, x, down_weight, None)
            weights, ids = fused_topk_bias(
                hidden_states=latent_rows,
                gating_output=logits,
                scoring_func="sigmoid",
                e_score_correction_bias=expert_bias,
                topk=top_k,
                renormalize=True,
                indices_type=torch.int32,
                routed_scaling_factor=route_scale,
            )
            return logits, weights, ids, latent_rows

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """TFLOPS of the router and the projection."""
        columns = inputs["gate_weight"].numel() + inputs["down_weight"].numel()
        return {"TFLOPS": 2 * len(inputs["x"]) * columns / ms / 1e9}
