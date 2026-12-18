# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import math
import statistics
from collections.abc import Callable
from typing import Any

import torch

from aklr.core.operator import Baseline, Performance
from aklr.core.operator.baseline import REPLAYS, WARMUP_CALLS

ROTATED_EXPERTS = 256  # a timing's calls route to this many experts in all, so none finds its weights cached


class Glm53MoEFp8Baseline(Baseline):
    """What sglang's DeepseekV2MoE.forward runs in a GLM-5.3 server of fp8 weights on AMD GPUs, a decoder
    layer's call of it (forward_normal): MoEGate.forward's router GEMM on aiter, TopK's grouped top-k of one
    group on aiter, the shared expert's slot appended, and aiter's fused MoE as AiterRunnerCore.run calls it
    for experts with a scale per block. The functions are called as that forward calls them, not a layer
    built: sglang builds one from a server's settings.
    """

    def run(
        self,
        hidden_states: torch.Tensor,
        gate_weight: torch.Tensor,
        e_score_correction_bias: torch.Tensor,
        w13_weight: torch.Tensor,
        w13_weight_scale_inv: torch.Tensor,
        w2_weight: torch.Tensor,
        w2_weight_scale_inv: torch.Tensor,
        top_k: int,
        routed_scaling_factor: float,
    ) -> torch.Tensor:
        # on use: AKLR also loads without sglang and aiter
        from aiter import ActivationType, QuantType
        from aiter.fused_moe import fused_moe
        from sglang.kernels.ops.moe.fused_moe_triton_kernels import fused_append_shared_experts
        from sglang.srt.layers.moe.moe_runner.aiter import _MOE_SORTING_DISPATCH_POLICY
        from sglang.srt.layers.moe.topk import biased_grouped_topk_gpu
        from sglang.srt.layers.rocm_linear_utils import aiter_dsv3_router_gemm

        routed = gate_weight.shape[0]
        weights, ids = biased_grouped_topk_gpu(
            hidden_states=hidden_states,
            gating_output=aiter_dsv3_router_gemm(hidden_states, gate_weight),
            correction_bias=e_score_correction_bias,
            topk=top_k,
            renormalize=True,
            num_expert_group=1,
            topk_group=1,
            num_fused_shared_experts=0,
            routed_scaling_factor=routed_scaling_factor,
            apply_routed_scaling_factor_on_output=False,
        )
        ids, weights = fused_append_shared_experts(ids, weights, w13_weight.shape[0] - routed, 1.0, routed)
        return fused_moe(
            hidden_states=hidden_states,
            w1=w13_weight,
            w2=w2_weight,
            topk_weight=weights,
            topk_ids=ids,
            quant_type=QuantType.per_128x128,
            activation=ActivationType.Silu,
            w1_scale=w13_weight_scale_inv,
            w2_scale=w2_weight_scale_inv,
            moe_sorting_dispatch_policy=_MOE_SORTING_DISPATCH_POLICY,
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
                "e_score_correction_bias": inputs["e_score_correction_bias"].roll(turn * top_k, 0),
            }
            for turn in range(math.ceil(min(ROTATED_EXPERTS, experts) / top_k))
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
