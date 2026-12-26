# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import functools
from contextlib import ExitStack
from typing import Any

import torch

from aklr.core.operator import Baseline

# the setting of the servers the operator is defined for, which vLLM reads from the environment
SETTINGS = {"VLLM_ROCM_USE_AITER": "1"}


class MiniMaxM3FusedMoEBaseline(Baseline):
    """The calls of vLLM's MiniMaxM3MoE.forward before its all-reduce: the router's GEMM as GateLinear runs
    it, aiter's grouped top-k of one group, and aiter's fused MoE.
    """

    def run(
        self,
        hidden_states: torch.Tensor,
        router_weight: torch.Tensor,
        expert_bias: torch.Tensor,
        w1: torch.Tensor,
        w1_scale: torch.Tensor,
        w2: torch.Tensor,
        w2_scale: torch.Tensor,
        top_k: int,
        route_scale: float,
        swiglu_limit: float,
    ) -> torch.Tensor:
        # on use: AKLR also loads without vLLM
        from aiter import ActivationType, QuantType, biased_grouped_topk
        from aiter.fused_moe import fused_moe
        from vllm._aiter_ops import rocm_aiter_ops
        from vllm.model_executor.layers.fused_moe.router.gate_linear import (
            rocm_bf16x3_router_gemm_dispatch_impl,
        )
        from vllm.utils.system_utils import set_env_var

        # vLLM caches what it reads: restore the environment, then refresh the cache
        with ExitStack() as stack:
            stack.callback(rocm_aiter_ops.refresh_env_variables)
            for name, value in SETTINGS.items():
                stack.enter_context(set_env_var(name, value))
            rocm_aiter_ops.refresh_env_variables()

            logits = rocm_bf16x3_router_gemm_dispatch_impl(
                hidden_states, router_weight, _split(router_weight)
            )
            weights, ids = _routes(len(hidden_states), top_k, len(router_weight), hidden_states.device)
            biased_grouped_topk(
                logits, expert_bias, weights[:, :top_k], ids[:, :top_k], 1, 1, True, route_scale
            )
            return fused_moe(  # type: ignore[no-any-return]  # aiter's
                hidden_states,
                w1,
                w2,
                weights,
                ids,
                activation=ActivationType.Swiglu,
                quant_type=QuantType.per_1x32,
                w1_scale=w1_scale,
                w2_scale=w2_scale,
                dtype=hidden_states.dtype,
                moe_sorting_dispatch_policy=rocm_aiter_ops.get_moe_dispatch_policy(),
                swiglu_limit=swiglu_limit,
                gate_mode="separated",
            )

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """TFLOPS of the experts' projections."""
        columns = 2 * (inputs["w1"][0].numel() + inputs["w2"][0].numel())
        return {"TFLOPS": 2 * len(inputs["hidden_states"]) * (inputs["top_k"] + 1) * columns / ms / 1e9}


@functools.lru_cache(maxsize=8)
def _split(router_weight: torch.Tensor) -> torch.Tensor:
    """The router's weight as three of bf16, which vLLM makes once the weights are loaded."""
    from vllm.model_executor.layers.fused_moe.router.bf16x3_router_gemm_rocm import split_bf16x3

    return split_bf16x3(router_weight)  # type: ignore[no-any-return]  # vLLM's


@functools.cache
def _routes(rows: int, top_k: int, shared: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """vLLM's buffers of the routes' weights and experts, the last column the shared expert's."""
    weights = torch.ones((rows, top_k + 1), dtype=torch.float32, device=device)
    return weights, torch.full((rows, top_k + 1), shared, dtype=torch.int32, device=device)
