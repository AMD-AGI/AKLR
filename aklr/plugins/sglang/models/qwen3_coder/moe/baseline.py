# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import math
import statistics
from collections.abc import Callable
from typing import Any

import torch

from aklr.core.operator import Baseline, Performance
from aklr.core.operator.baseline import REPLAYS, WARMUP_CALLS


class Qwen3MoEFp8Baseline(Baseline):
    """What forward_normal of sglang's Qwen3MoeSparseMoeBlock runs in a Qwen3-MoE server of fp8 weights on
    gfx950: the gate's GEMM on aiter as UnquantizedLinearMethod.apply picks it for a gate of this shape,
    TopK's softmax top-k (fused_topk), and aiter's fused MoE as AiterRunnerCore.run calls it for experts
    with a scale per block, aiter changed as that runner's constructor changes it. The functions are called
    as forward_normal calls them, not a layer built: sglang builds one from a server's settings.
    SGLANG_USE_AITER is to be set, as sglang's ROCm image sets it.
    """

    def run(
        self,
        hidden_states: torch.Tensor,
        gate_weight: torch.Tensor,
        w13_weight: torch.Tensor,
        w13_weight_scale_inv: torch.Tensor,
        w2_weight: torch.Tensor,
        w2_weight_scale_inv: torch.Tensor,
        top_k: int,
    ) -> torch.Tensor:
        # on use: AKLR also loads without sglang and aiter
        from sglang.kernels.ops.moe.moe_sorting_small import apply_aiter_small_moe_sort_patch

        apply_aiter_small_moe_sort_patch()  # as AiterRunnerCore's constructor; replaces aiter's fused_moe
        from aiter import ActivationType, QuantType
        from aiter.fused_moe import fused_moe
        from aiter.tuned_gemm import tgemm
        from sglang.srt.environ import envs
        from sglang.srt.layers.moe.topk import fused_topk

        weights, ids = fused_topk(
            hidden_states=hidden_states,
            gating_output=tgemm.mm(hidden_states, gate_weight, None, otype=hidden_states.dtype),
            topk=top_k,
            renormalize=True,
            correction_bias=None,
            scoring_func="softmax",
            num_fused_shared_experts=0,
            routed_scaling_factor=None,
            apply_routed_scaling_factor_on_output=False,
        )
        return fused_moe(
            hidden_states=hidden_states,
            w1=w13_weight,
            w2=w2_weight,
            topk_weight=weights.to(torch.float32),
            topk_ids=ids.to(torch.int32),
            quant_type=QuantType.per_128x128,
            activation=ActivationType.Silu,
            w1_scale=w13_weight_scale_inv,
            w2_scale=w2_weight_scale_inv,
            moe_sorting_dispatch_policy=envs.SGLANG_AITER_MOE_SORTING_DISPATCH_POLICY.get(),
        )

    def profile(self, fn: Callable[..., Any], inputs: dict[str, Any]) -> Performance:
        """As Baseline's, with two differences. The copies share the experts' weights, which are too large
        to copy. Each copy has the gate's rows rolled by top_k more than the one before, so a call routes
        to other experts than the calls before it, as a model's layers each read weights of their own.
        """
        top_k, experts = inputs["top_k"], inputs["gate_weight"].shape[0]
        copies = [
            inputs
            | {
                "hidden_states": inputs["hidden_states"].clone(),
                "gate_weight": inputs["gate_weight"].roll(turn * top_k, 0),
            }
            for turn in range(math.ceil(experts / top_k))
        ]
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for index in range(max(WARMUP_CALLS, len(copies))):
                fn(**copies[index % len(copies)])
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            results = [fn(**copy) for copy in copies]  # kept: each call writes an output of its own
        del results
        graph.replay()
        events = [
            (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            for _ in range(REPLAYS)
        ]
        for start, end in events:
            start.record()
            graph.replay()
            end.record()
        torch.cuda.synchronize()
        ms = statistics.median(start.elapsed_time(end) for start, end in events) / len(copies)
        return Performance(ms=ms, metrics=self.metrics(inputs, ms))
