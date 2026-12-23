# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import copy
import functools
import statistics
from collections.abc import Callable
from contextlib import ExitStack
from types import SimpleNamespace
from typing import Any

import torch

from aklr.core.operator import Baseline, Performance
from aklr.core.operator.baseline import REPLAYS, WARMUP_CALLS


class SubstitutedRoutedExpertsBaseline(Baseline):
    """vLLM's SubstitutedRoutedExperts.forward_modular on supplied layer state. Its quant method calls the
    unquantized TRITON kernel made by make_unquantized_moe_kernel, with the arguments forward_native passes.
    """

    def run(
        self,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        w13_weight: torch.Tensor,
        w2_weight: torch.Tensor,
        values: torch.Tensor,
        routes: torch.Tensor,
        tp_rank: int,
        activation: str,
    ) -> torch.Tensor:
        # on use: AKLR also loads without vLLM
        from vllm._aiter_ops import rocm_aiter_ops
        from vllm.utils.system_utils import set_env_var

        # vLLM caches what it reads: restore the environment, then refresh the cache
        with ExitStack() as stack:
            stack.callback(rocm_aiter_ops.refresh_env_variables)
            stack.enter_context(set_env_var("VLLM_ROCM_USE_AITER", "1"))
            rocm_aiter_ops.refresh_env_variables()
            layer, forward_modular = _vllm_layer(
                w13_weight.shape[0],
                topk_ids.shape[1],
                x.shape[1],
                w2_weight.shape[2],
                x.dtype,
                x.device,
            )
            layer.w13_weight = w13_weight
            layer.w2_weight = w2_weight
            layer.expert_substitution.values = values
            layer.expert_substitution.expert_substitution_routes = routes
            layer.expert_substitution._routes = range(
                routes.shape[0]
            )  # transform_routes reads only its length
            layer.moe_config.tp_rank = tp_rank
            return forward_modular(layer, x, topk_weights, topk_ids)  # type: ignore[no-any-return]  # vLLM's

    def profile(self, fn: Callable[..., Any], inputs: dict[str, Any]) -> Performance:
        """Restore the router's logical topk_weights and topk_ids before each warmup and graph replay, outside
        the measured interval, so every replay rewrites the same routes.
        """
        group = copy.deepcopy(inputs)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())

        def restore() -> None:
            group["topk_weights"].copy_(inputs["topk_weights"])
            group["topk_ids"].copy_(inputs["topk_ids"])

        events = []
        with torch.cuda.stream(stream):
            for _ in range(WARMUP_CALLS):
                restore()
                fn(**group)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                fn(**group)
            for _ in range(REPLAYS):
                restore()
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                graph.replay()
                end.record()
                events.append((start, end))
        stream.synchronize()
        ms = statistics.median(start.elapsed_time(end) for start, end in events)
        return Performance(ms=ms, metrics=self.metrics(inputs, ms))

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """Each routed row reads x and writes output once, plus the weights read once."""
        tokens, top_k = inputs["topk_ids"].shape
        hidden = inputs["x"].shape[1]
        intermediate = inputs["w2_weight"].shape[2]
        flops = 6 * tokens * top_k * hidden * intermediate
        moved = 2 * inputs["x"].nbytes + inputs["w13_weight"].nbytes + inputs["w2_weight"].nbytes
        return {"TFLOPS": flops / ms / 1e9, "GB/s": moved / ms / 1e6}


@functools.cache
def _vllm_layer(
    compute_experts: int,
    top_k: int,
    hidden_size: int,
    intermediate_size: int,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[Any, Any]:
    """A SubstitutedRoutedExperts without AKLR's subclass, holding its upstream TRITON MoE kernel."""
    # on use: AKLR also loads without vLLM
    from torch import nn
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEConfig,
        FusedMoEParallelConfig,
        FusedMoEQuantConfig,
        RoutingMethodType,
    )
    from vllm.model_executor.layers.fused_moe.expert_substitution import (
        ConstantExpertSubstitution,
        SubstitutedRoutedExperts,
    )
    from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
    from vllm.model_executor.layers.fused_moe.oracle.unquantized import (
        UnquantizedMoeBackend,
        make_unquantized_moe_kernel,
    )
    from vllm.v1.worker.workspace import init_workspace_manager

    if device.type == "cuda":
        init_workspace_manager(
            device.index if device.index is not None else torch.accelerator.current_device_index()
        )
    moe_config = FusedMoEConfig(
        num_experts=compute_experts,
        experts_per_token=top_k,
        hidden_dim=hidden_size,
        intermediate_size=intermediate_size,
        num_local_experts=compute_experts,
        num_logical_experts=compute_experts,
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        activation=MoEActivation.SILU,
        in_dtype=dtype,
        device=device,
        routing_method=RoutingMethodType.TopK,
        max_num_tokens=8192,
    )
    kernel = make_unquantized_moe_kernel(
        FusedMoEQuantConfig.make(), moe_config, UnquantizedMoeBackend.TRITON, TritonExperts
    )

    layer = object.__new__(SubstitutedRoutedExperts)
    nn.Module.__init__(layer)
    substitution = object.__new__(ConstantExpertSubstitution)
    nn.Module.__init__(substitution)
    layer.expert_substitution = substitution
    layer.moe_config = SimpleNamespace(tp_rank=0)

    def apply(
        *,
        layer: Any,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: Any,
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor:
        return kernel.apply(  # type: ignore[no-any-return]  # vLLM's
            hidden_states=x,
            w1=layer.w13_weight,
            w2=layer.w2_weight,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=MoEActivation.SILU,
            apply_router_weight_on_input=False,
            global_num_experts=compute_experts,
            expert_map=None,
            shared_experts=shared_experts,
            shared_experts_input=shared_experts_input,
        )

    layer.quant_method = SimpleNamespace(is_monolithic=False, apply=apply)
    return layer, SubstitutedRoutedExperts.forward_modular
