# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.operator import Axis, Definition, DistOperator, Scalar, Tensor
from aklr.plugins.vllm.models.muse_spark.layers.moe_tail.baseline import MuseSparkMoETailBaseline
from aklr.plugins.vllm.models.muse_spark.layers.moe_tail.initializer import MuseSparkMoETailInitializer
from aklr.plugins.vllm.models.muse_spark.layers.moe_tail.reference import MuseSparkMoETailReference

BF16 = (torch.bfloat16,)

m = Axis(name="m", description="tokens, the same on every rank")
r = Axis(name="r", description="routes of a token: the router's top_k")
d = Axis(name="d", description="pooled width: the experts' hidden size")
h = Axis(name="h", description="the model's hidden size")


class MuseSparkMoETail(DistOperator):
    """The end of a Muse Spark layer's MoE in an expert-parallel server, from the experts' outputs on: each
    rank's finalize of its routes, the sum over the ranks and the unpooler.
    """

    name = "vllm.muse_spark_moe_tail@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "With y = routed * (norm_weight + gain_center) of the rank: partial = bf16(the sum over a token's"
            " routes of topk_weights * y * rsqrt(mean(y ** 2 over d) + eps)); pooled = bf16(the sum of the"
            " ranks' partials); out = bf16(pooled @ unpooler_weight.T). The sums over the routes and over the"
            " ranks are in float32. This is what vLLM's MuseSparkMoE.forward"
            " (vllm/models/muse_spark/amd/model.py) runs after its experts:"
            " MuseSparkTopKWeightAndReduce.apply with the layer's post_expert_norm (whose weight scales the"
            " norm's input), the all-reduce of the tensor parallel group and the unpooler. Every rank returns"
            " the same bits"
        ),
        inputs={
            "routed": Tensor(
                shape=(m, r, d),
                dtypes=BF16,
                description="each route's output of this rank's experts, unweighted: zeros for the routes to"
                " other ranks' experts",
            ),
            "topk_weights": Tensor(
                shape=(m, r),
                dtypes=(torch.float32,),
                description="each route's router weight, the same on every rank",
            ),
            "norm_weight": Tensor(
                shape=(d,), dtypes=BF16, description="post_expert_norm.weight, zero-centred about gain_center"
            ),
            "unpooler_weight": Tensor(
                shape=(h, d), dtypes=BF16, description="unpooler.weight, whole on every rank"
            ),
            "eps": Scalar(type=float, description="post_expert_norm.variance_epsilon"),
            "gain_center": Scalar(
                type=float, description="post_expert_norm.fused_gain_center: added to norm_weight"
            ),
        },
        outputs={
            "out": Tensor(shape=(m, h), dtypes=BF16, description="the MoE's output", mutable=True),
        },
    )

    reference = MuseSparkMoETailReference
    baseline = MuseSparkMoETailBaseline
    initializer = MuseSparkMoETailInitializer
