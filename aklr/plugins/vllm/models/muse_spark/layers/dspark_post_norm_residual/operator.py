# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.operator import Axis, Definition, Initializer, Operator, Scalar, Tensor
from aklr.plugins.vllm.models.muse_spark.layers.dspark_post_norm_residual.baseline import (
    MuseSparkDSparkPostNormResidualBaseline,
)
from aklr.plugins.vllm.models.muse_spark.layers.dspark_post_norm_residual.reference import (
    MuseSparkDSparkPostNormResidualReference,
)

BF16 = (torch.bfloat16,)
FP32 = (torch.float32,)

t = Axis(name="t", description="the draft's rows of a step")
h = Axis(name="h", description="the draft's hidden size")


class MuseSparkDSparkPostNormResidual(Operator):
    """A sublayer's output into the residual stream of a layer of Muse Spark's DSpark draft: its post-norm,
    then the norm-preserving gated add, as vLLM's MuseSparkDSparkDecoderLayer.forward runs them after the
    attention (post_attn_norm, add_attn) and after the feed-forward (post_ffn_norm, a
    MuseSparkRMSNormWithInputScale where the draft has learnable scales, and add_ffn).
    """

    name = "vllm.muse_spark_dspark_post_norm_residual@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "With rms(x, eps) = x * rsqrt(mean(x ** 2 over h) + eps) and g = post_weight + post_gain_center,"
            " in float32: y = rms(branch * g, post_eps) where post_input_scale (the weight before the norm,"
            " as MuseSparkRMSNormWithInputScale does), rms(branch, post_eps) * g where a post_weight is"
            " passed without it, rms(branch, post_eps) without a post_weight; y is rounded to bf16, as the"
            " post-norm's forward stores it in the branch's dtype; new_stream = alpha * stream + beta *"
            " float32(y), rounded to float32. This is post_norm(branch) and then"
            " add(stream=stream, branch=...) of vLLM's MuseSparkDSparkDecoderLayer.forward"
            " (vllm/models/muse_spark/amd/dspark.py) for a draft with use_residual_gate and a float32"
            " residual stream: the post-norm a MuseSparkRMSNorm or MuseSparkRMSNormWithInputScale"
            " (common/layers.py) on the whole width, add a MuseSparkNormPreservingResidualConnection with its"
            " coefficients materialized. branch is the sublayer's output and stream the residual stream; the"
            " rest is what the layer holds: the post-norm's weight (None without one), variance_epsilon,"
            " fused_gain_center and applies_weight_before_norm, and add's alpha and beta"
            " (sqrt(max(eps, sigmoid(-w) * (1 + beta))) and sigmoid(w) of w = gate / temperature, as"
            " materialize_coefficients leaves them after loading)"
        ),
        inputs={
            "branch": Tensor(
                shape=(t, h), dtypes=BF16, description="the attention's or feed-forward's output"
            ),
            "stream": Tensor(shape=(t, h), dtypes=FP32, description="the residual stream before the add"),
            "alpha": Tensor(shape=(h,), dtypes=FP32, description="add.alpha: the stream's coefficient"),
            "beta": Tensor(shape=(h,), dtypes=FP32, description="add.beta: the post-norm's coefficient"),
            "post_eps": Scalar(type=float, description="the post-norm's variance_epsilon"),
            "post_gain_center": Scalar(
                type=float,
                description="the post-norm's fused_gain_center: added to post_weight, 0.0 without it",
            ),
            "post_input_scale": Scalar(
                type=bool,
                description="whether post_weight scales the branch before the norm:"
                " applies_weight_before_norm and a weight",
            ),
            "post_weight": Tensor(
                shape=(h,),
                dtypes=BF16,
                optional=True,
                description="the post-norm's weight; None for a post-norm without one",
            ),
        },
        outputs={
            "new_stream": Tensor(
                shape=(t, h), dtypes=FP32, description="the residual stream after the add", mutable=True
            ),
        },
    )

    reference = MuseSparkDSparkPostNormResidualReference
    baseline = MuseSparkDSparkPostNormResidualBaseline
    initializer = Initializer
