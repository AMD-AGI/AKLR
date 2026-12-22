# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import functools
import math
import statistics
from collections.abc import Callable
from typing import Any

import torch

from aklr.core.operator import Baseline, Performance
from aklr.core.operator.baseline import REPLAYS, WARMUP_CALLS

ROTATED_EXPERTS = 256  # a timing's calls route to this many experts in all, so none finds its weights cached


class _MiniMaxM2MoEBaseline(Baseline):
    """What sglang's MiniMaxM2MoE.forward_normal runs in a MiniMax-M2 server on AMD GPUs: the gate's float32
    GEMM on aiter, as UnquantizedLinearMethod.apply runs it, TopK's fused sigmoid gate, and aiter's fused MoE
    as AiterRunnerCore.run calls it for the format of the experts' weights. The functions are called as
    forward_normal calls them, not a layer built: sglang builds one from a server's settings.
    SGLANG_USE_AITER is to be set, as sglang's ROCm image sets it.
    """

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


class MiniMaxM2MoEFp8Baseline(_MiniMaxM2MoEBaseline):
    """forward_normal of fp8 experts with a scale per 128 x 128 block."""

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
        expert_offset: int,
    ) -> torch.Tensor:
        # on use: AKLR also loads without sglang and aiter
        from aiter import ActivationType, QuantType

        return _fused_moe(
            hidden_states,
            gate_weight,
            e_score_correction_bias,
            top_k,
            expert_offset,
            w1=w13_weight,
            w2=w2_weight,
            quant_type=QuantType.per_128x128,
            activation=ActivationType.Silu,
            w1_scale=w13_weight_scale_inv,
            w2_scale=w2_weight_scale_inv,
        )


class MiniMaxM2MoEMxfp4Baseline(_MiniMaxM2MoEBaseline):
    """forward_normal of Quark MXFP4 experts, whose aiter call is QuarkW4A4MXFp4MoE.apply_weights's: its
    intermediate_pad is the experts', by which aiter leaves the padding out.
    """

    def run(
        self,
        hidden_states: torch.Tensor,
        gate_weight: torch.Tensor,
        e_score_correction_bias: torch.Tensor,
        w13_weight: torch.Tensor,
        w13_weight_scale: torch.Tensor,
        w2_weight: torch.Tensor,
        w2_weight_scale: torch.Tensor,
        intermediate_pad: int,
        top_k: int,
        expert_offset: int,
    ) -> torch.Tensor:
        # on use: AKLR also loads without sglang and aiter
        from aiter import ActivationType, QuantType
        from aiter.ops.flydsl.moe_common import GateMode

        w1, w2 = w13_weight.view(torch.float4_e2m1fn_x2), w2_weight.view(torch.float4_e2m1fn_x2)
        w1.is_shuffled = w2.is_shuffled = True  # type: ignore[attr-defined]  # aiter's mark
        return _fused_moe(
            hidden_states,
            gate_weight,
            e_score_correction_bias,
            top_k,
            expert_offset,
            w1=w1,
            w2=w2,
            quant_type=QuantType.per_1x32,
            activation=ActivationType.Silu,
            w1_scale=w13_weight_scale,
            w2_scale=w2_weight_scale,
            intermediate_pad=intermediate_pad,
            gate_mode=GateMode.SEPARATED.value,
        )


def _fused_moe(
    hidden_states: torch.Tensor,
    gate_weight: torch.Tensor,
    e_score_correction_bias: torch.Tensor,
    top_k: int,
    expert_offset: int,
    **experts: Any,
) -> torch.Tensor:
    """forward_normal's calls, its aiter call given what the format of the experts' weights has it take."""
    from sglang.kernels.ops.moe.moe_sorting_small import apply_aiter_small_moe_sort_patch

    apply_aiter_small_moe_sort_patch()  # as AiterRunnerCore's constructor; replaces aiter's fused_moe
    from aiter.fused_moe import fused_moe
    from aiter.tuned_gemm import tgemm
    from sglang.kernels.ops.moe.moe_fused_gate import moe_fused_gate
    from sglang.srt.environ import envs

    weights, ids = moe_fused_gate(
        tgemm.mm(hidden_states.to(torch.float32), gate_weight, None, otype=torch.float32),
        e_score_correction_bias,
        topk=top_k,
        scoring_func="sigmoid",
        num_fused_shared_experts=0,
        renormalize=True,
        routed_scaling_factor=1.0,
        apply_routed_scaling_factor_on_output=False,
    )
    n, e = gate_weight.shape[0], experts["w1"].shape[0]
    return fused_moe(
        hidden_states=hidden_states,
        topk_weight=weights.to(torch.float32),
        topk_ids=ids.to(torch.int32),
        expert_mask=None if e == n else _expert_mask(n, expert_offset, e),
        moe_sorting_dispatch_policy=envs.SGLANG_AITER_MOE_SORTING_DISPATCH_POLICY.get(),
        **experts,
    )


@functools.cache
def _expert_mask(n: int, expert_offset: int, e: int) -> torch.Tensor:
    """What sglang's StandardDispatcher gives aiter with expert parallel, made once: 1 for each of the n
    experts this GPU holds, e from expert_offset on, else 0.
    """
    mask = torch.zeros(n, dtype=torch.int32, device="cuda")
    mask[expert_offset : expert_offset + e] = 1
    return mask
