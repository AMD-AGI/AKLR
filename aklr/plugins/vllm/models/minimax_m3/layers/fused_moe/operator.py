# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.vllm.models.minimax_m3.layers.fused_moe.baseline import MiniMaxM3FusedMoEBaseline
from aklr.plugins.vllm.models.minimax_m3.layers.fused_moe.initializer import MiniMaxM3FusedMoEInitializer
from aklr.plugins.vllm.models.minimax_m3.layers.fused_moe.reference import MiniMaxM3FusedMoEReference
from aklr.plugins.vllm.models.minimax_m3.layout import is_dense

BF16 = (torch.bfloat16,)
FP32 = (torch.float32,)
FP4X2 = (torch.float4_e2m1fn_x2,)  # a byte of two fp4 codes
U8 = (torch.uint8,)

m = Axis(name="m", description="tokens")
h = Axis(name="h", description="hidden size")
n = Axis(name="n", description="routed experts")
e = Axis(name="e", description="experts held: the routed, then the shared")
g = Axis(name="g", description="rows of an expert's gate-up weight: its gate rows, then its up rows")
h_bytes = Axis(name="h_bytes", description="bytes of h fp4 codes, two a byte")
i_bytes = Axis(name="i_bytes", description="bytes of an expert's intermediate size in fp4 codes, two a byte")
h_groups = Axis(name="h_groups", description="32-groups of h")
i_groups = Axis(name="i_groups", description="32-groups of an expert's intermediate size")


class MiniMaxM3FusedMoE(Operator):
    """MiniMax-M3's MoE with the shared expert held as the last of the routed ones, before the sum over the
    ranks.
    """

    name = "vllm.minimax_m3_fused_moe@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "score = sigmoid(hidden_states @ router_weight.T), in float32; a token's routes are the top_k"
            " experts of the largest score + expert_bias, a tie to the lower expert, weighted by their scores"
            " / their sum * route_scale, and the shared expert, the last, at weight 1. An expert is"
            " down(min(gate, limit) * sigmoid(1.702 * min(gate, limit)) * (clamp(up, -limit, limit) + 1)),"
            " gate and up the halves of its gate-up projection, what down takes rounded to bf16; from 256"
            " tokens both projections take their inputs in MXFP4, per 32 columns of a row at a scale of the"
            " least power of two not under their largest magnitude / 6. out is the weighted sum over the"
            " routes, this rank's part of the sum over the ranks. This is vLLM's MiniMaxM3MoE.forward"
            " (vllm/models/minimax_m3/amd/model.py) on gfx950 with VLLM_ROCM_USE_AITER_FUSION_SHARED_EXPERTS"
            " on, its all-reduce left out"
        ),
        inputs={
            "hidden_states": Tensor(shape=(m, h), dtypes=BF16, description="the normed rows"),
            "router_weight": Tensor(shape=(n, h), dtypes=FP32, description="gate.weight"),
            "expert_bias": Tensor(
                shape=(n,),
                dtypes=FP32,
                description="e_score_correction_bias: added to the scores to pick the experts by",
            ),
            "w1": Tensor(
                shape=(e, g, h_bytes),
                dtypes=FP4X2,
                description=(
                    "routed_experts.w13_weight: a byte two columns, the low nibble the first, shuffled in"
                    " tiles of 16 rows x 16 bytes and marked so"
                ),
            ),
            "w1_scale": Tensor(
                shape=(e, g, h_groups),
                dtypes=U8,
                description=(
                    "routed_experts.w13_weight_scale: e8m0, 2 ** (byte - 127) for 32 columns of a row, in"
                    " the order of aiter's e8m0_shuffle"
                ),
            ),
            "w2": Tensor(
                shape=(e, h, i_bytes), dtypes=FP4X2, description="routed_experts.w2_weight, held as w1 is"
            ),
            "w2_scale": Tensor(
                shape=(e, h, i_groups),
                dtypes=U8,
                description="routed_experts.w2_weight_scale, held as w1_scale is",
            ),
            "top_k": Scalar(type=int, description="the routes of a token to routed experts"),
            "route_scale": Scalar(type=float, description="routed_scaling_factor"),
            "swiglu_limit": Scalar(type=float, description="the bound of gate and up"),
        },
        outputs={
            "out": Tensor(
                shape=(m, h),
                dtypes=BF16,
                description="the experts' output, before the sum over the ranks",
                mutable=True,
            )
        },
    )

    reference = MiniMaxM3FusedMoEReference
    baseline = MiniMaxM3FusedMoEBaseline
    initializer = MiniMaxM3FusedMoEInitializer

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        rows = call["hidden_states"]
        return {"out": torch.empty(rows.shape, dtype=rows.dtype, device="meta")}

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """Whether the tensors are contiguous and the weights marked shuffled, the shared expert's after the
        routed experts'.
        """
        return (
            super().supports(call)
            and is_dense(call)
            and all(getattr(call[name], "is_shuffled", False) for name in ("w1", "w2"))
            and call["w1"].shape[0] == call["router_weight"].shape[0] + 1
        )
