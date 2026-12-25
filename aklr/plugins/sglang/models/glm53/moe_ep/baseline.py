# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import functools
from collections.abc import Callable
from typing import Any

import torch
import torch.distributed as dist

from aklr.core.operator import DistBaseline, Performance
from aklr.plugins.sglang.models.glm53.moe.reference import unshuffled

MAX_ROWS = 4096  # the most rows a GPU may have in a call: --chunked-prefill-size 32768 over 8 GPUs
TURNS = 4  # calls in a timing on one copy of the weights, each to other experts


class Glm53MoEEpBaseline(DistBaseline):
    """sglang's DeepseekV2MoE.forward_deepep on MI355X: the gate and top-k on aiter, the shared expert as
    Quark's MXFP4 linear, the rows to their experts' GPUs in MXFP4 and the results back in FP8 by MoRI, and
    aiter's fused MoE between. The functions are called as forward_deepep calls them, without a server's
    layer. SGLANG_USE_AITER must be set, as in sglang's ROCm image.

    It is below the criterion, at 24 to 30 dB: aiter rounds to bf16 between an expert's two products.
    """

    cpu_group: dist.ProcessGroup

    @classmethod
    def setup(cls) -> None:
        """Sets what sglang's init_mori_op reads: the rank, the number of GPUs and cpu_group."""
        from sglang.srt.runtime_context import get_parallel

        cls.cpu_group = dist.new_group(backend="gloo")
        get_parallel().override_permanently(moe_ep_rank=dist.get_rank(), moe_ep_size=dist.get_world_size())

    def run(
        self,
        hidden_states: torch.Tensor,
        gate_weight: torch.Tensor,
        e_score_correction_bias: torch.Tensor,
        w13_weight: torch.Tensor,
        w13_weight_scale: torch.Tensor,
        w2_weight: torch.Tensor,
        w2_weight_scale: torch.Tensor,
        shared_w13_weight: torch.Tensor,
        shared_w13_weight_scale: torch.Tensor,
        shared_w2_weight: torch.Tensor,
        shared_w2_weight_scale: torch.Tensor,
        top_k: int,
        routed_scaling_factor: float,
        windows: torch.Tensor,
        rank: int,
        num_tokens: torch.Tensor | None = None,
        num_tokens_by_rank: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # on use: AKLR also loads without sglang, aiter and MoRI
        from sglang.kernels.ops.moe.moe_sorting_small import apply_aiter_small_moe_sort_patch

        apply_aiter_small_moe_sort_patch()  # as AiterRunnerCore's constructor; replaces aiter's fused_moe
        from aiter import ActivationType, QuantType, get_hip_quant
        from aiter.fused_moe import fused_moe
        from aiter.ops.flydsl.moe_common import GateMode
        from sglang.srt.environ import envs
        from sglang.srt.layers.activation import silu_and_mul
        from sglang.srt.layers.moe.token_dispatcher.moriep import CombineDtype, DispatchDtype, init_mori_op
        from sglang.srt.layers.moe.topk import biased_grouped_topk_gpu
        from sglang.srt.layers.moe.utils import DeepEPMode
        from sglang.srt.layers.rocm_linear_utils import aiter_dsv3_router_gemm

        m, k = hidden_states.shape
        experts, rank_experts = len(gate_weight), len(w13_weight)
        if m:
            logits = aiter_dsv3_router_gemm(hidden_states, gate_weight)
            inner = _linear(hidden_states, shared_w13_weight, shared_w13_weight_scale)
            activated = inner.new_empty(m, inner.shape[1] // 2)
            silu_and_mul(inner, activated)
            shared = _linear(activated, shared_w2_weight, shared_w2_weight_scale)
            weights, ids = biased_grouped_topk_gpu(
                hidden_states=hidden_states,
                gating_output=logits,
                correction_bias=e_score_correction_bias,
                topk=top_k,
                renormalize=True,
                num_expert_group=1,
                topk_group=1,
                num_fused_shared_experts=0,
                routed_scaling_factor=routed_scaling_factor,
                apply_routed_scaling_factor_on_output=False,
            )
            rows, scales = get_hip_quant(QuantType.per_1x32)(hidden_states, shuffle=False)
        else:
            weights = hidden_states.new_empty(0, top_k, dtype=torch.float32)
            ids = hidden_states.new_empty(0, top_k, dtype=torch.int32)
            rows = hidden_states.new_empty(0, k // 2, dtype=torch.float4_e2m1fn_x2)
            scales = hidden_states.new_empty(0, k // 32, dtype=torch.float8_e8m0fnu)

        mori = init_mori_op(
            type(self),  # in the place of sglang's group, of which only cpu_group is read
            top_k,
            experts,
            rank_experts,
            k,
            hidden_states.dtype,
            MAX_ROWS,
            DeepEPMode.NORMAL,
            dispatch_dtype=DispatchDtype.fp4,
            combine_dtype=CombineDtype.fp8,
        )
        w1, w2 = w13_weight.view(torch.float4_e2m1fn_x2), w2_weight.view(torch.float4_e2m1fn_x2)
        w1.is_shuffled = w2.is_shuffled = True  # type: ignore[attr-defined]  # aiter's mark
        rows, their_weights, scales, their_ids, received = mori.dispatch(rows, weights, scales, ids)
        results = fused_moe(
            hidden_states=rows,
            w1=w1,
            w2=w2,
            topk_weight=their_weights.float(),
            topk_ids=their_ids.int(),
            quant_type=QuantType.per_1x32,
            activation=ActivationType.Silu,
            w1_scale=w13_weight_scale,
            w2_scale=w2_weight_scale,
            a1_scale=scales,
            expert_mask=_mask(experts, rank_experts, rank),
            num_local_tokens=received,
            dtype=hidden_states.dtype,
            gate_mode=GateMode.SEPARATED.value,
            moe_sorting_dispatch_policy=envs.SGLANG_AITER_MOE_SORTING_DISPATCH_POLICY.get(),
        )
        routed = mori.combine(results, None, ids)[0][:m]
        return shared.add_(routed) if m else routed

    def profile(self, fn: Callable[..., Any], inputs: dict[str, Any]) -> Performance:
        """As DistBaseline's, with TURNS calls in the place of one. Each has the gate's rows rolled, so that
        it goes to other experts than the one before, as a model's layers read weights of their own.
        """
        routing = ("gate_weight", "e_score_correction_bias")
        turns = [
            {name: inputs[name].roll(turn * len(inputs[name]) // TURNS, 0) for name in routing}
            for turn in range(TURNS)
        ]
        ms = super().profile(lambda **copy: [fn(**copy | turn) for turn in turns], inputs).ms / TURNS
        return Performance(ms=ms, metrics=self.metrics(inputs, ms))


def _linear(x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """x @ weight.T of the shared expert, as Quark's MXFP4 linear in sglang runs it on aiter."""
    from sglang.srt.layers.quantization.quark.schemes.quark_w4a4_mxfp4 import (
        dynamic_mxfp4_quant,
        gemm_afp4wfp4,
    )

    y = x.new_empty(len(x), len(weight))
    codes, scales = dynamic_mxfp4_quant(x)
    plain, plain_scale = _plain(weight, scale)
    gemm_afp4wfp4(codes, plain, scales, plain_scale, x.dtype, y)
    return y


@functools.lru_cache(maxsize=16)  # sglang does this once for a layer, so no timing has it
def _plain(weight: torch.Tensor, scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """A shuffled weight and its scales, row by row, as sglang holds the shared expert's."""
    n, groups = scale.shape
    tiles = scale.reshape(n // 32, groups // 8, 4, 16, 2, 2).permute(0, 5, 3, 1, 4, 2)
    return unshuffled(weight), tiles.reshape(n, groups).contiguous()


@functools.cache
def _mask(experts: int, rank_experts: int, rank: int) -> torch.Tensor:
    """1 for the experts this GPU has, 0 for the others."""
    return (torch.arange(experts, device="cuda") // rank_experts == rank).int()
