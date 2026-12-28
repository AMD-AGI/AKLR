# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, DistOperator, Scalar, Tensor
from aklr.plugins.vllm.models.minimax_m3.layers.moe_tail.baseline import MiniMaxM3MoETailBaseline
from aklr.plugins.vllm.models.minimax_m3.layers.moe_tail.initializer import MiniMaxM3MoETailInitializer
from aklr.plugins.vllm.models.minimax_m3.layers.moe_tail.reference import MiniMaxM3MoETailReference

BF16 = (torch.bfloat16,)

m = Axis(name="m", description="tokens, the same on every rank")
h = Axis(name="h", description="hidden size")
groups = Axis(name="groups", description="32-groups of h, an MXFP8 scale each")


class MiniMaxM3MoETail(DistOperator):
    """The sum over the ranks after a MiniMax-M3 layer's MoE, with the residual add and the input norm of
    the layer after it, whose output is given in MXFP8.
    """

    name = "vllm.minimax_m3_moe_tail@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "total = bf16(the sum of the ranks' moe_out) + residual, in float32;"
            " residual_out = bf16(total);"
            " normed = bf16(total * rsqrt(mean(total ** 2 over h) + eps) * (1 + norm_weight)). x_q, x_scale ="
            " normed in MXFP8: the scale of 32 columns is 2 ** (e - 8), e the exponent of their largest"
            " magnitude, one more from 1.75 * 2 ** e up, and the codes are the columns over it, to the"
            " nearest e4m3. This is vLLM's all-reduce at the end of the MoE and the"
            " gemma_fused_add_rmsnorm_mxfp8 at the start of the next MiniMaxM3DecoderLayer.forward"
            " (vllm/models/minimax_m3/amd/model.py)."
            " Every rank returns the same bits"
        ),
        inputs={
            "moe_out": Tensor(
                shape=(m, h),
                dtypes=BF16,
                description="this rank's output of the MoE, before the sum over the ranks",
            ),
            "residual": Tensor(
                shape=(m, h),
                dtypes=BF16,
                description="the residual after the layer's attention, the same on every rank",
            ),
            "norm_weight": Tensor(
                shape=(h,),
                dtypes=BF16,
                description="the next layer's input_layernorm.weight, zero-centred about 1",
            ),
            "eps": Scalar(type=float, description="the norm's variance_epsilon"),
        },
        outputs={
            "x_q": Tensor(
                shape=(m, h),
                dtypes=(torch.float8_e4m3fn,),
                description="the next attention's input in MXFP8: its codes",
                mutable=True,
            ),
            "x_scale": Tensor(
                shape=(m, groups),
                dtypes=(torch.uint8,),
                description="x_q's e8m0 scales: 2 ** (byte - 127) for 32 columns",
                mutable=True,
            ),
            "residual_out": Tensor(
                shape=(m, h), dtypes=BF16, description="the residual after the MoE", mutable=True
            ),
        },
    )

    reference = MiniMaxM3MoETailReference
    baseline = MiniMaxM3MoETailBaseline
    initializer = MiniMaxM3MoETailInitializer

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        rows = call["moe_out"]
        m, h = rows.shape
        return {
            "x_q": torch.empty((m, h), dtype=torch.float8_e4m3fn, device="meta"),
            "x_scale": torch.empty((m, h // 32), dtype=torch.uint8, device="meta"),
            "residual_out": torch.empty((m, h), dtype=rows.dtype, device="meta"),
        }

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """Whether every tensor is contiguous."""
        tensors = (value for value in call.values() if isinstance(value, torch.Tensor))
        return super().supports(call) and all(tensor.is_contiguous() for tensor in tensors)
