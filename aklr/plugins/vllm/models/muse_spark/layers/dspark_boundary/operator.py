# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.operator import Axis, Definition, Initializer, Operator, Scalar, Tensor
from aklr.plugins.vllm.models.muse_spark.layers.dspark_boundary.baseline import (
    MuseSparkDSparkBoundaryBaseline,
)
from aklr.plugins.vllm.models.muse_spark.layers.dspark_boundary.reference import (
    MuseSparkDSparkBoundaryReference,
)

t = Axis(name="t", description="the draft's rows of a step")
h = Axis(name="h", description="the draft's hidden size")


class MuseSparkDSparkBoundary(Operator):
    """The boundary between two sublayers of Muse Spark's DSpark draft."""

    name = "vllm.muse_spark_dspark_boundary@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "With rms(x, eps) = x * rsqrt(mean(x ** 2 over h) + eps), in float32: y = rms(branch *"
            " (post_weight + post_gain_center), post_eps), without the factor where no post_weight is passed,"
            " rounded to bf16; new_stream = alpha * stream + beta * float32(y), rounded to float32; out ="
            " rms(float32(bf16(new_stream)), pre_eps) * (pre_weight + pre_gain_center), rounded to bf16."
            " These are the calls between two sublayers in vLLM's MuseSparkDSparkDecoderLayer.forward"
            " (vllm/models/muse_spark/amd/dspark.py): post_attn_norm, add_attn and pre_ffn_norm after the"
            " attention; post_ffn_norm and add_ffn after the feed-forward, then the next layer's"
            " pre_qkv_proj_norm or, after the last layer, MuseSparkDSparkModel.norm. The post-norm is a"
            " MuseSparkRMSNorm without a weight or a MuseSparkRMSNormWithInputScale (common/layers.py), the"
            " add a MuseSparkNormPreservingResidualConnection with its coefficients materialized, the input"
            " norm a MuseSparkRMSNorm with a weight. branch is the sublayer's output and stream the residual"
            " stream; the rest is what these modules hold"
        ),
        inputs={
            "branch": Tensor(
                shape=(t, h), dtypes=(torch.bfloat16,), description="the attention's or feed-forward's output"
            ),
            "stream": Tensor(
                shape=(t, h), dtypes=(torch.float32,), description="the residual stream before the add"
            ),
            "alpha": Tensor(
                shape=(h,), dtypes=(torch.float32,), description="add.alpha: the stream's coefficient"
            ),
            "beta": Tensor(
                shape=(h,), dtypes=(torch.float32,), description="add.beta: the post-norm's coefficient"
            ),
            "pre_weight": Tensor(shape=(h,), dtypes=(torch.bfloat16,), description="the input norm's weight"),
            "post_eps": Scalar(type=float, description="the post-norm's variance_epsilon"),
            "post_gain_center": Scalar(
                type=float,
                description="the post-norm's fused_gain_center: added to post_weight, 0.0 without it",
            ),
            "pre_eps": Scalar(type=float, description="the input norm's variance_epsilon"),
            "pre_gain_center": Scalar(
                type=float, description="the input norm's fused_gain_center: added to pre_weight"
            ),
            "post_weight": Tensor(
                shape=(h,),
                dtypes=(torch.bfloat16,),
                optional=True,
                description="the post-norm's weight, applied before the norm; None for one without",
            ),
        },
        outputs={
            "out": Tensor(
                shape=(t, h),
                dtypes=(torch.bfloat16,),
                description="the input of what follows the boundary",
                mutable=True,
            ),
            "new_stream": Tensor(
                shape=(t, h),
                dtypes=(torch.float32,),
                description="the residual stream after the add",
                mutable=True,
            ),
        },
    )

    reference = MuseSparkDSparkBoundaryReference
    baseline = MuseSparkDSparkBoundaryBaseline
    initializer = Initializer
