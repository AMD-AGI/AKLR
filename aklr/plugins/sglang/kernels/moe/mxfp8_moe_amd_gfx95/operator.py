# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.sglang.kernels import sgl_kernel
from aklr.plugins.sglang.kernels.moe.mxfp8_moe_amd_gfx95.baseline import FusedMoeMxfp8NativeBaseline
from aklr.plugins.sglang.kernels.moe.mxfp8_moe_amd_gfx95.initializer import FusedMoeMxfp8NativeInitializer
from aklr.plugins.sglang.kernels.moe.mxfp8_moe_amd_gfx95.reference import FusedMoeMxfp8NativeReference

FP8 = (torch.float8_e4m3fn,)
E8M0 = (torch.uint8,)  # a scale 2**(byte - 127)

tokens = Axis(name="tokens", description="rows of the call, a token each")
top_k = Axis(name="top_k", description="routes of a token")
experts = Axis(name="experts", description="experts the weights hold")
hidden = Axis(name="hidden", description="values of a row: the hidden size")
inter = Axis(name="inter", description="values between an expert's two GEMMs: its intermediate size")
gate_up = Axis(name="gate_up", description="rows of an expert's w13: 2 * inter, gate then up")
hidden_blocks = Axis(name="hidden_blocks", description="scales of a row of w13: hidden // 32")
inter_blocks = Axis(name="inter_blocks", description="scales of a row of w2: inter // 32")
all_experts = Axis(name="all_experts", description="experts of the model, every rank's")


@sgl_kernel(
    target="sglang.kernels.ops.moe.mxfp8_moe_amd_gfx95.fused_moe_mxfp8_native",
    version="==1.0.0",
)
class FusedMoeMxfp8Native(Operator):
    """sglang's MXFP8 MoE on gfx950, fused_moe_mxfp8_native."""

    name = "sglang.fused_moe_mxfp8_native@1"
    requires = {"sglang": "==1.0.0"}
    definition = Definition(
        description=(
            "The experts of an MXFP8 MoE with gpt-oss's SwiGLU (MiniMax-M3), sglang's fused_moe_mxfp8_native"
            " on gfx950: the routed ones and, where sglang fuses it into them, the shared one, every token's"
            " last route. MXFP8 is fp8 e4m3 values at a scale"
            " 2**ceil(log2(amax / 448)) per 32 of a row. x is hidden_states in MXFP8. For route j of token"
            " t, to expert e = topk_ids[t, j]: gate and up are the halves of x[t] @ w13[e].T, rounded to"
            " bf16; y = g * sigmoid(alpha * g) * (clamp(up, -limit, limit) + beta), g = min(gate, limit), in"
            " fp32, rounded to bf16, then in MXFP8; the route gives y @ w2[e].T * topk_weights[t, j]."
            " out[t] is the sum of the token's routes in fp32, rounded to bf16. Of the function's other"
            " ways (no limit; the routes not summed; expert ids mapped or cleared of those the weights do"
            " not hold, as with expert parallelism; SGLANG_MINIMAX_M3_FUSED_SWIGLU_MXFP8, which rounds y"
            " otherwise) none is taken"
        ),
        inputs={
            "hidden_states": Tensor(
                shape=(tokens, hidden), dtypes=(torch.bfloat16,), description="the rows the experts take"
            ),
            "w13": Tensor(
                shape=(experts, gate_up, hidden),
                dtypes=FP8,
                description="each expert's first weight: its gate rows, then its up rows",
            ),
            "w13_scale": Tensor(
                shape=(experts, gate_up, hidden_blocks), dtypes=E8M0, description="w13's scales"
            ),
            "w2": Tensor(shape=(experts, hidden, inter), dtypes=FP8, description="each expert's second one"),
            "w2_scale": Tensor(shape=(experts, hidden, inter_blocks), dtypes=E8M0, description="w2's scales"),
            "topk_weights": Tensor(
                shape=(tokens, top_k),
                dtypes=(torch.float32,),
                description="each route's weight, any scaling already in it",
            ),
            "topk_ids": Tensor(
                shape=(tokens, top_k),
                dtypes=(torch.int32,),
                description="each route's expert, one the weights hold",
            ),
            "alpha": Scalar(type=float, description="the SwiGLU's sigmoid slope"),
            "beta": Scalar(type=float, description="added to up in the SwiGLU"),
            "limit": Scalar(type=float, description="the SwiGLU's clamp: gate at most it, up within it"),
            "no_combine": Scalar(
                type=bool,
                values=(False,),
                description="the routes not summed: not asked for",
                optional=True,
                default=False,
            ),
            "expert_map": Tensor(
                shape=(all_experts,),
                dtypes=(torch.int32, torch.int64),
                description="where the weights hold each expert, with expert parallelism: not taken",
                optional=True,
            ),
            "sanitize_topk_ids": Scalar(
                type=bool,
                values=(False,),
                description="ids to clear of those the weights do not hold: taken only where there are none",
                optional=True,
                default=True,
            ),
        },
        outputs={
            "out": Tensor(
                shape=(tokens, hidden), dtypes=(torch.bfloat16,), description="the output", mutable=True
            ),
        },
    )

    reference = FusedMoeMxfp8NativeReference
    baseline = FusedMoeMxfp8NativeBaseline
    initializer = FusedMoeMxfp8NativeInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """Also what the Definition cannot say: gate and up an expert's w13, a scale per 32 values,
        expert_map left out, and sglang's SGLANG_MINIMAX_M3_FUSED_SWIGLU_MXFP8 off: not an input, but set
        for the whole process. SGLANG_MINIMAX_M3_FUSED_MOE_COMBINE may be on: it only adds a token's routes in
        another order.
        """
        if not super().supports(call) or call["expert_map"] is not None:
            return False
        sizes = cls.axis_sizes(call)
        if (
            sizes["gate_up"] != 2 * sizes["inter"]
            or sizes["hidden"] != 32 * sizes["hidden_blocks"]
            or sizes["inter"] != 32 * sizes["inter_blocks"]
        ):
            return False
        from sglang.srt.environ import envs  # on use: AKLR also loads without sglang

        return not envs.SGLANG_MINIMAX_M3_FUSED_SWIGLU_MXFP8.get()
