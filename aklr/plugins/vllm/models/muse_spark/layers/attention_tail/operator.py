# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, DistOperator, Scalar, Tensor
from aklr.plugins.vllm.models.muse_spark.layers.attention_tail.baseline import MuseSparkAttentionTailBaseline
from aklr.plugins.vllm.models.muse_spark.layers.attention_tail.initializer import (
    MuseSparkAttentionTailInitializer,
)
from aklr.plugins.vllm.models.muse_spark.layers.attention_tail.reference import (
    MuseSparkAttentionTailReference,
)

m = Axis(name="m", description="tokens, the same on every rank")
heads = Axis(name="heads", description="attention heads of a rank")
head_dim = Axis(name="head_dim", description="width of a head")
width = Axis(name="width", description="a rank's columns of the output projection: heads * head_dim")
h = Axis(name="h", description="hidden size")


class MuseSparkAttentionTail(DistOperator):
    """The end of a Muse Spark decoder layer's attention and the boundary after it."""

    name = "vllm.muse_spark_attention_tail@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "With rms(x, eps) = x * rsqrt(mean(x ** 2 over its last axis) + eps), in float32, of each rank:"
            " attn = bf16(rms(attn, o_eps) * sigmoid(gate)), written in place; partial = bf16(attn @"
            " o_weight.T), the heads side by side. branch = bf16(the sum of the ranks' partials);"
            " new_stream = alpha * stream + beta * rms(branch, post_eps); out = bf16(rms(new_stream, pre_eps)"
            " * (pre_weight + pre_gain_center)). This is vLLM's MuseSparkAttention.back"
            " (vllm/models/muse_spark/amd/model.py) with its norm and gate as one kernel, the all-reduce of"
            " the tensor parallel group included, then the norm_residual_then_norm at the start of"
            " MuseSparkDecoderLayer.after_attention, which vllm.muse_spark_attention_boundary@1 states alone."
            " Every rank returns the same bits"
        ),
        inputs={
            "attn": Tensor(
                shape=(m, heads, head_dim),
                dtypes=(torch.bfloat16,),
                description="the attention's output of this rank's heads, written",
                mutable=True,
            ),
            "gate": Tensor(
                shape=(m, heads, head_dim),
                dtypes=(torch.bfloat16,),
                description=(
                    "the output gate of this rank's heads before its sigmoid: columns of the QKV projection's"
                    " output, so its rows may lie apart"
                ),
            ),
            "stream": Tensor(
                shape=(m, h), dtypes=(torch.float32,), description="the residual stream before the add"
            ),
            "o_weight": Tensor(
                shape=(h, width),
                dtypes=(torch.bfloat16,),
                description="o_proj.weight: this rank's columns of it",
            ),
            "alpha": Tensor(
                shape=(h,), dtypes=(torch.float32,), description="add_attn.alpha: the stream's coefficient"
            ),
            "beta": Tensor(
                shape=(h,), dtypes=(torch.float32,), description="add_attn.beta: the post-norm's coefficient"
            ),
            "pre_weight": Tensor(
                shape=(h,),
                dtypes=(torch.bfloat16,),
                description="pre_ffn_norm.weight, zero-centred about pre_gain_center",
            ),
            "o_eps": Scalar(type=float, description="the attention's rms_norm_eps"),
            "post_eps": Scalar(type=float, description="post_attn_norm.variance_epsilon"),
            "pre_eps": Scalar(type=float, description="pre_ffn_norm.variance_epsilon"),
            "pre_gain_center": Scalar(
                type=float, description="pre_ffn_norm.fused_gain_center: added to pre_weight"
            ),
        },
        outputs={
            "out": Tensor(
                shape=(m, h), dtypes=(torch.bfloat16,), description="the feed-forward's input", mutable=True
            ),
            "new_stream": Tensor(
                shape=(m, h),
                dtypes=(torch.float32,),
                description="the residual stream after the add",
                mutable=True,
            ),
        },
    )

    reference = MuseSparkAttentionTailReference
    baseline = MuseSparkAttentionTailBaseline
    initializer = MuseSparkAttentionTailInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As DistOperator's, for heads that fill the projection's columns and contiguous tensors."""
        if not super().supports(call):
            return False
        sizes, gate = cls.axis_sizes(call), call["gate"]
        return (
            sizes["width"] == sizes["heads"] * sizes["head_dim"]
            and gate.stride()[1:] == (sizes["head_dim"], 1)
            and all(call[name].is_contiguous() for name in ("attn", "stream", "o_weight"))
        )
