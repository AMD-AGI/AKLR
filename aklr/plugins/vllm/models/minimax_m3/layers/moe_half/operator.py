# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.vllm.models.minimax_m3.layers.moe_half.baseline import MiniMaxM3MoEHalfBaseline
from aklr.plugins.vllm.models.minimax_m3.layers.moe_half.initializer import MiniMaxM3MoEHalfInitializer
from aklr.plugins.vllm.models.minimax_m3.layers.moe_half.reference import MiniMaxM3MoEHalfReference
from aklr.plugins.vllm.models.minimax_m3.layout import is_dense

m = Axis(name="m", description="tokens")
h = Axis(name="h", description="hidden size")
n = Axis(name="n", description="routed experts")
r = Axis(name="r", description="routes of a token: top_k")
g = Axis(name="g", description="rows of a gate-up weight: its gate rows, then its up rows")
i = Axis(name="i", description="an expert's intermediate size on this rank")
h_bytes = Axis(name="h_bytes", description="bytes of h fp4 codes, two a byte")
i_bytes = Axis(name="i_bytes", description="bytes of i fp4 codes, two a byte")
h_groups = Axis(name="h_groups", description="32-groups of h")
i_groups = Axis(name="i_groups", description="32-groups of i")
entries = Axis(name="entries", description="places for the sorted routes with their padding")
blocks = Axis(name="blocks", description="blocks of 16 entries")
two = Axis(name="two", description="2")


class MiniMaxM3MoEHalf(Operator):
    """The experts of a MiniMax-M3 layer in a decode step, the routed and the shared."""

    name = "vllm.minimax_m3_moe_half@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "out = bf16(routed + shared), this rank's part of the sum over the ranks. An expert is"
            " down(min(gate, limit) * sigmoid(1.702 * min(gate, limit)) * (clamp(up, -limit, limit) + 1)),"
            " gate and up the halves of its gate-up projection; routed is the sum of a token's experts by"
            " topk_weights. The routed experts take hidden_states in bf16; the shared expert takes them or"
            " their MXFP8 copy x_q, x_scale, and may quantize its intermediate to MXFP8. The sorted are"
            " topk_ids and topk_weights as aiter's moe_sorting lays them out at a block of 16. This is what"
            " vLLM's DecodeGlue.run (vllm/models/minimax_m3/amd/glue/decode.py) computes between its launch"
            " and its all-reduce. moe_buf is zeros the call may add into; what it holds after is not"
            " specified"
        ),
        inputs={
            "hidden_states": Tensor(shape=(m, h), dtypes=(torch.bfloat16,), description="the normed rows"),
            "x_q": Tensor(
                shape=(m, h), dtypes=(torch.float8_e4m3fn,), description="hidden_states in MXFP8: the codes"
            ),
            "x_scale": Tensor(
                shape=(m, h_groups),
                dtypes=(torch.uint8,),
                description="x_q's e8m0 scales: 2 ** (byte - 127) for 32 columns",
            ),
            "topk_ids": Tensor(shape=(m, r), dtypes=(torch.int32,), description="each route's expert"),
            "topk_weights": Tensor(
                shape=(m, r),
                dtypes=(torch.float32,),
                description="each route's weight, routed_scaling_factor in it",
            ),
            "sorted_ids": Tensor(
                shape=(entries,),
                dtypes=(torch.int32,),
                description="the routes sorted by expert: route << 24 | token, padding r << 24 | m",
            ),
            "sorted_weights": Tensor(
                shape=(entries,),
                dtypes=(torch.float32,),
                description="the weight of each entry, 0 on padding",
            ),
            "sorted_expert_ids": Tensor(
                shape=(blocks,), dtypes=(torch.int32,), description="the expert of each block"
            ),
            "num_valid_ids": Tensor(
                shape=(two,), dtypes=(torch.int32,), description="the entries with their padding, then m"
            ),
            "moe_buf": Tensor(shape=(m, h), dtypes=(torch.bfloat16,), description="zeros"),
            "w1": Tensor(
                shape=(n, g, h_bytes),
                dtypes=(torch.float4_e2m1fn_x2,),
                description=(
                    "routed_experts.w13_weight: a byte two columns, the low nibble the first, shuffled in"
                    " tiles of 16 rows x 16 bytes and marked so"
                ),
            ),
            "w1_scale": Tensor(
                shape=(n, g, h_groups),
                dtypes=(torch.uint8,),
                description=(
                    "routed_experts.w13_weight_scale: e8m0, 2 ** (byte - 127) for 32 columns of a row, in"
                    " the order of aiter's e8m0_shuffle"
                ),
            ),
            "w2": Tensor(
                shape=(n, h, i_bytes),
                dtypes=(torch.float4_e2m1fn_x2,),
                description="routed_experts.w2_weight, held as w1 is",
            ),
            "w2_scale": Tensor(
                shape=(n, h, i_groups),
                dtypes=(torch.uint8,),
                description="routed_experts.w2_weight_scale, held as w1_scale is",
            ),
            "shared_w1": Tensor(
                shape=(g, h),
                dtypes=(torch.float8_e4m3fn,),
                description=(
                    "the shared expert's gate_up_proj.weight, shuffled in tiles of 16 rows x 16 columns"
                ),
            ),
            "shared_w1_scale": Tensor(
                shape=(g, h_groups), dtypes=(torch.uint8,), description="its e8m0 scales, row by row"
            ),
            "shared_w2": Tensor(
                shape=(h, i),
                dtypes=(torch.float8_e4m3fn,),
                description="its down_proj.weight, shuffled as shared_w1 is",
            ),
            "shared_w2_scale": Tensor(
                shape=(h, i_groups), dtypes=(torch.uint8,), description="its e8m0 scales, row by row"
            ),
            "swiglu_limit": Scalar(type=float, description="the bound of gate and up"),
        },
        outputs={
            "out": Tensor(
                shape=(m, h),
                dtypes=(torch.bfloat16,),
                description="the experts' output, before the sum over the ranks",
                mutable=True,
            ),
        },
    )

    reference = MiniMaxM3MoEHalfReference
    baseline = MiniMaxM3MoEHalfBaseline
    initializer = MiniMaxM3MoEHalfInitializer

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        rows = call["hidden_states"]
        return {"out": torch.empty(rows.shape, dtype=rows.dtype, device="meta")}

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """Whether the routed experts' weights are marked shuffled and every tensor is contiguous."""
        return (
            super().supports(call)
            and all(getattr(call[name], "is_shuffled", False) for name in ("w1", "w2"))
            and is_dense(call)
        )
