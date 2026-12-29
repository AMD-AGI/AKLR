# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.vllm.models.muse_spark.layers.moe_finalize.baseline import MuseSparkMoEFinalizeBaseline
from aklr.plugins.vllm.models.muse_spark.layers.moe_finalize.initializer import (
    MuseSparkMoEFinalizeInitializer,
)
from aklr.plugins.vllm.models.muse_spark.layers.moe_finalize.reference import MuseSparkMoEFinalizeReference

m = Axis(name="m", description="tokens")
r = Axis(name="r", description="routes of a token: the router's top_k")
d = Axis(name="d", description="pooled width: the experts' hidden size")
n = Axis(name="n", description="the server's routed experts, then one slot no GPU holds")


class MuseSparkMoEFinalize(Operator):
    """The end of a Muse Spark layer's routed experts on one GPU of an expert-parallel server."""

    name = "vllm.muse_spark_moe_finalize@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "With y = routed * (norm_weight + gain_center), in float32: output = the sum over a token's"
            " routes to experts expert_mask marks of topk_weights * y * rsqrt(mean(y ** 2 over d) + eps),"
            " rounded once to bf16 and written in place; a token without such a route gets zeros. This is the"
            " apply of vLLM's MuseSparkTopKWeightAndReduce (vllm/models/muse_spark/amd/muse_moe_runner.py) in"
            " a server whose experts are expert-parallel and not split over GPUs, with the layer's"
            " post_expert_norm (a MuseSparkRMSNormWithInputScale: its weight scales the norm's input). The"
            " routes to experts of other GPUs count for nothing whatever routed holds there: the experts"
            " leave zeros, or write nothing"
        ),
        inputs={
            "output": Tensor(
                shape=(m, d),
                dtypes=(torch.bfloat16,),
                description="the buffer vLLM hands over, written",
                mutable=True,
            ),
            "routed": Tensor(
                shape=(m, r, d),
                dtypes=(torch.bfloat16,),
                description="each route's expert output, unweighted",
            ),
            "topk_weights": Tensor(
                shape=(m, r), dtypes=(torch.float32,), description="each route's router weight"
            ),
            "topk_ids": Tensor(
                shape=(m, r),
                dtypes=(torch.int32,),
                description="a token's experts, distinct, numbered over the server",
            ),
            "expert_mask": Tensor(
                shape=(n,),
                dtypes=(torch.int32,),
                description="1 for the experts this GPU holds, else 0, as in the last slot",
            ),
            "norm_weight": Tensor(
                shape=(d,),
                dtypes=(torch.bfloat16,),
                description="post_expert_norm.weight, zero-centred about gain_center",
            ),
            "eps": Scalar(type=float, description="post_expert_norm.variance_epsilon"),
            "gain_center": Scalar(
                type=float, description="post_expert_norm.fused_gain_center: added to norm_weight"
            ),
        },
        outputs={},
    )

    reference = MuseSparkMoEFinalizeReference
    baseline = MuseSparkMoEFinalizeBaseline
    initializer = MuseSparkMoEFinalizeInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, for tensors whose rows are each in one piece."""
        rows = ("output", "routed", "topk_weights", "topk_ids", "expert_mask", "norm_weight")
        return super().supports(call) and all(call[name].stride(-1) == 1 for name in rows)
