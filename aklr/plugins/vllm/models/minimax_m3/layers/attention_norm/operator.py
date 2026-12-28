# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, DistOperator, Scalar, Tensor
from aklr.plugins.vllm.models.minimax_m3.layers.attention_norm.baseline import MiniMaxM3AttentionNormBaseline
from aklr.plugins.vllm.models.minimax_m3.layers.attention_norm.initializer import (
    MiniMaxM3AttentionNormInitializer,
)
from aklr.plugins.vllm.models.minimax_m3.layers.attention_norm.reference import (
    MiniMaxM3AttentionNormReference,
)

BF16 = (torch.bfloat16,)

m = Axis(name="m", description="tokens, the same on every rank")
h = Axis(name="h", description="hidden size")
groups = Axis(name="groups", description="32-groups of h, an MXFP8 scale each")


class MiniMaxM3AttentionNorm(DistOperator):
    """The sum over the ranks after a MiniMax-M3 layer's attention, with the residual add and the
    post-attention norm, whose output is given in MXFP8 and in bf16.
    """

    name = "vllm.minimax_m3_attention_norm@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "total = bf16(the sum of the ranks' hidden_states) + residual, in float32;"
            " residual_out = bf16(total);"
            " normed = bf16(total * rsqrt(mean(total ** 2 over h) + eps) * (1 + norm_weight)). x_q, x_scale ="
            " normed in MXFP8: the scale of 32 columns is 2 ** (e - 8), e the exponent of their largest"
            " magnitude, one more from 1.75 * 2 ** e up, and the codes are the columns over it, to the"
            " nearest e4m3. This is vLLM's allreduce_gemma_rms_norm_mxfp8 with return_normed"
            " (vllm/model_executor/layers/fused_allreduce_gemma_rms_norm.py), as"
            " MiniMaxM3DecoderLayer.forward calls it for a MoE layer."
            " Every rank returns the same bits"
        ),
        inputs={
            "hidden_states": Tensor(
                shape=(m, h),
                dtypes=BF16,
                description="this rank's output of the attention's projection, before the sum over the ranks",
            ),
            "residual": Tensor(
                shape=(m, h),
                dtypes=BF16,
                description="the residual before the attention, the same on every rank",
            ),
            "norm_weight": Tensor(
                shape=(h,), dtypes=BF16, description="post_attention_layernorm.weight, zero-centred about 1"
            ),
            "eps": Scalar(type=float, description="the norm's variance_epsilon"),
        },
        outputs={
            "x_q": Tensor(
                shape=(m, h),
                dtypes=(torch.float8_e4m3fn,),
                description="the shared expert's input in MXFP8: its codes",
                mutable=True,
            ),
            "x_scale": Tensor(
                shape=(m, groups),
                dtypes=(torch.uint8,),
                description="x_q's e8m0 scales: 2 ** (byte - 127) for 32 columns",
                mutable=True,
            ),
            "normed": Tensor(
                shape=(m, h),
                dtypes=BF16,
                description="the router's and the routed experts' input: the rows x_q stands for",
                mutable=True,
            ),
            "residual_out": Tensor(
                shape=(m, h), dtypes=BF16, description="the residual after the attention", mutable=True
            ),
        },
    )

    reference = MiniMaxM3AttentionNormReference
    baseline = MiniMaxM3AttentionNormBaseline
    initializer = MiniMaxM3AttentionNormInitializer

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        rows = call["hidden_states"]
        m, h = rows.shape
        return {
            "x_q": torch.empty((m, h), dtype=torch.float8_e4m3fn, device="meta"),
            "x_scale": torch.empty((m, h // 32), dtype=torch.uint8, device="meta"),
            "normed": torch.empty((m, h), dtype=rows.dtype, device="meta"),
            "residual_out": torch.empty((m, h), dtype=rows.dtype, device="meta"),
        }

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """Whether every tensor is contiguous."""
        tensors = (value for value in call.values() if isinstance(value, torch.Tensor))
        return super().supports(call) and all(tensor.is_contiguous() for tensor in tensors)
