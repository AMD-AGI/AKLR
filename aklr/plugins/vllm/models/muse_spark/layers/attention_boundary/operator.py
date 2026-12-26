# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.operator import Axis, Definition, Initializer, Operator, Scalar, Tensor
from aklr.plugins.vllm.models.muse_spark.layers.attention_boundary.baseline import (
    MuseSparkAttentionBoundaryBaseline,
)
from aklr.plugins.vllm.models.muse_spark.layers.attention_boundary.reference import (
    MuseSparkAttentionBoundaryReference,
)

BF16 = (torch.bfloat16,)
FP32 = (torch.float32,)

t = Axis(name="t", description="tokens: the rows of the residual stream on this GPU")
h = Axis(name="h", description="hidden size")


class MuseSparkAttentionBoundary(Operator):
    """The boundary after a Muse Spark decoder layer's attention: the attention output's post-norm, the
    norm-preserving gated add into the float32 residual stream, and the feed-forward's input norm of the new
    stream, as vLLM's norm_residual_then_norm computes it in one kernel in
    MuseSparkDecoderLayer.after_attention.
    """

    name = "vllm.muse_spark_attention_boundary@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "With rms(x, eps) = x * rsqrt(mean(x ** 2 over h) + eps), all in float32: new_stream = alpha *"
            " stream + beta * rms(branch, post_eps), rounded to float32; out = rms(new_stream, pre_eps) *"
            " (pre_weight + pre_gain_center), rounded to bf16. This is vLLM's fused_norm_residual_norm_fwd"
            " (vllm/models/muse_spark/common/ops/fused_rmsnorm.py) as norm_residual_then_norm (amd/model.py)"
            " runs it in MuseSparkDecoderLayer.after_attention, with the layer's post_attn_norm (a"
            " MuseSparkRMSNorm without a weight), add_attn (a MuseSparkNormPreservingResidualConnection:"
            " sigmoid, a gate a channel, the stream gated) and pre_ffn_norm (a MuseSparkRMSNorm whose weight"
            " scales its output). The post-norm is not rounded before the add; vLLM's unfused path, taken for"
            " a hidden size over 8192 or before the gate's coefficients are materialized, rounds it to bf16"
            " and is not this operator's. branch is the attention's output and stream the residual stream;"
            " the rest is what the layer holds: post_attn_norm.variance_epsilon, add_attn.alpha and"
            " add_attn.beta (sqrt(max(eps, sigmoid(-w) * (1 + beta))) and sigmoid(w) of w = gate /"
            " temperature, as add_attn.materialize_coefficients leaves them after loading),"
            " pre_ffn_norm.weight, pre_ffn_norm.variance_epsilon and pre_ffn_norm.fused_gain_center"
        ),
        inputs={
            "branch": Tensor(shape=(t, h), dtypes=BF16, description="the attention's output, a row a token"),
            "stream": Tensor(shape=(t, h), dtypes=FP32, description="the residual stream before the add"),
            "alpha": Tensor(shape=(h,), dtypes=FP32, description="add_attn.alpha: the stream's coefficient"),
            "beta": Tensor(shape=(h,), dtypes=FP32, description="add_attn.beta: the post-norm's coefficient"),
            "pre_weight": Tensor(
                shape=(h,), dtypes=BF16, description="pre_ffn_norm.weight, zero-centred about pre_gain_center"
            ),
            "post_eps": Scalar(type=float, description="post_attn_norm.variance_epsilon"),
            "pre_eps": Scalar(type=float, description="pre_ffn_norm.variance_epsilon"),
            "pre_gain_center": Scalar(
                type=float, description="pre_ffn_norm.fused_gain_center: added to pre_weight"
            ),
        },
        outputs={
            "out": Tensor(shape=(t, h), dtypes=BF16, description="the feed-forward's input", mutable=True),
            "new_stream": Tensor(
                shape=(t, h), dtypes=FP32, description="the residual stream after the add", mutable=True
            ),
        },
    )

    reference = MuseSparkAttentionBoundaryReference
    baseline = MuseSparkAttentionBoundaryBaseline
    initializer = Initializer
