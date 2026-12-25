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
WEIGHT_SETS = 8  # and take this many copies of the weights in turn: many tokens route to nearly every expert
EXPERT_WEIGHTS = ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale")


class Qwen38MoEMxfp4Baseline(Baseline):
    """What sglang's Qwen2MoeSparseMoeBlock.forward runs in a Qwen3.8-Flash-Next server on one AMD GPU: the
    gate's bf16 GEMM on aiter, as UnquantizedLinearMethod.apply runs it, TopK's fused_topk, the shared
    expert's slot appended with its gate, and aiter's fused MoE as QuarkW4A4MXFp4MoE.apply_weights and
    AiterRunnerCore.run call it. The functions are called as forward calls them, not a layer built: sglang
    builds one from a server's settings. SGLANG_USE_AITER is to be set, as sglang's ROCm image sets it.
    """

    def run(
        self,
        hidden_states: torch.Tensor,
        gate_weight: torch.Tensor,
        shared_expert_gate_weight: torch.Tensor,
        w13_weight: torch.Tensor,
        w13_weight_scale: torch.Tensor,
        w2_weight: torch.Tensor,
        w2_weight_scale: torch.Tensor,
        intermediate_pad: int,
        top_k: int,
    ) -> torch.Tensor:
        # on use: AKLR also loads without sglang and aiter
        from sglang.kernels.ops.moe.moe_sorting_small import apply_aiter_small_moe_sort_patch

        apply_aiter_small_moe_sort_patch()  # as AiterRunnerCore's constructor; replaces aiter's fused_moe
        from aiter import ActivationType, QuantType
        from aiter.fused_moe import fused_moe
        from aiter.ops.flydsl.moe_common import GateMode
        from aiter.tuned_gemm import tgemm
        from sglang.kernels.ops.moe.fused_moe_triton_kernels import fused_append_shared_experts_with_weights
        from sglang.srt.environ import envs
        from sglang.srt.layers.moe.topk import fused_topk

        weights, ids = fused_topk(
            hidden_states,
            tgemm.mm(hidden_states, gate_weight, None, otype=hidden_states.dtype),
            top_k,
            renormalize=True,
        )
        ids, weights = fused_append_shared_experts_with_weights(
            ids,
            weights,
            None,
            shared_expert_gate_weight.shape[0],
            N=gate_weight.shape[0],
            fuse_gate=True,
            hidden_states=hidden_states,
            gate_weight=shared_expert_gate_weight,
            scale=1.0,
        )
        w1, w2 = w13_weight.view(torch.float4_e2m1fn_x2), w2_weight.view(torch.float4_e2m1fn_x2)
        w1.is_shuffled = w2.is_shuffled = True  # type: ignore[attr-defined]  # aiter's mark
        return fused_moe(
            hidden_states=hidden_states,
            w1=w1,
            w2=w2,
            topk_weight=weights,
            topk_ids=ids,
            quant_type=QuantType.per_1x32,
            activation=ActivationType.Silu,
            w1_scale=w13_weight_scale,
            w2_scale=w2_weight_scale,
            intermediate_pad=intermediate_pad,
            gate_mode=GateMode.SEPARATED.value,
            moe_sorting_dispatch_policy=envs.SGLANG_AITER_MOE_SORTING_DISPATCH_POLICY.get(),
        )

    def profile(self, fn: Callable[..., Any], inputs: dict[str, Any]) -> Performance:
        """As Baseline's, with two differences. The copies share WEIGHT_SETS copies of the experts' weights,
        which are large. Each copy has the gate's rows rolled by top_k more than the one before, so a call
        routes to other experts than the calls before it, as a model's layers each read weights of their own.
        """
        top_k = inputs["top_k"]
        sets = [{name: inputs[name].clone() for name in EXPERT_WEIGHTS} for _ in range(WEIGHT_SETS)]
        copies = [
            inputs
            | sets[turn % WEIGHT_SETS]
            | {
                "hidden_states": inputs["hidden_states"].clone(),
                "gate_weight": inputs["gate_weight"].roll(turn * top_k, 0),
            }
            for turn in range(math.ceil(ROTATED_EXPERTS / top_k))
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
