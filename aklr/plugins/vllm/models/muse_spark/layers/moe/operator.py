# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, DistOperator, Scalar, Tensor
from aklr.plugins.vllm.models.muse_spark.layers.moe.baseline import MuseSparkMoEBlockBaseline
from aklr.plugins.vllm.models.muse_spark.layers.moe.initializer import MuseSparkMoEBlockInitializer
from aklr.plugins.vllm.models.muse_spark.layers.moe.reference import MuseSparkMoEBlockReference
from aklr.plugins.vllm.models.muse_spark.layers.moe_experts.operator import EXPERT, WEIGHTS, held_as_vllm_does
from aklr.plugins.vllm.models.muse_spark.layers.moe_front.operator import ROUTED

BF16 = (torch.bfloat16,)
FP32 = (torch.float32,)

m = Axis(name="m", description="tokens, the same on every rank")
h = Axis(name="h", description="the model's hidden size")
# as WEIGHTS has it
d = Axis(name="d", description="pooled width: the experts' hidden size")
experts = Axis(name="experts", description="the server's routed experts")
n = Axis(name="n", description="the server's routed experts, then one slot no GPU holds")


class MuseSparkMoEBlock(DistOperator):
    """The whole MoE of a Muse Spark layer whose experts are in MXFP4, in an expert-parallel server."""

    name = "vllm.muse_spark_moe@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            ROUTED + ". x = bf16(pooled * rsqrt(mean(pooled ** 2 over d) + pre_eps) * (pre_norm_weight +"
            " pre_gain_center)), in float32. " + EXPERT + ". With y = that output, in bf16, *"
            " (post_norm_weight + post_gain_center) for the routes to this rank's experts: partial ="
            " bf16(the sum over them of topk_weights * y * rsqrt(mean(y ** 2 over d) + post_eps)); out ="
            " bf16(bf16(the sum of the ranks' partials) @ unpooler_weight.T). This is vLLM's"
            " MuseSparkMoE.forward (vllm/models/muse_spark/amd/model.py), the all-reduce of the tensor"
            " parallel group included. Every rank returns the same bits"
        ),
        inputs={
            "hidden_states": Tensor(
                shape=(m, h), dtypes=BF16, description="the pre_ffn_norm's output, the same on every rank"
            ),
            "router_weight": Tensor(
                shape=(experts, h),
                dtypes=FP32,
                description="router.weight, whole on every rank, its output multiplier folded in",
            ),
            "expert_bias": Tensor(
                shape=(experts,),
                dtypes=FP32,
                description="expert_bias: added to the scores to pick the experts by",
            ),
            "pooler_weight": Tensor(
                shape=(d, h), dtypes=BF16, description="pooler.weight, whole on every rank"
            ),
            "pre_norm_weight": Tensor(
                shape=(d,),
                dtypes=BF16,
                description="pre_expert_norm.weight, zero-centred about pre_gain_center",
            ),
            "expert_mask": Tensor(
                shape=(n,),
                dtypes=(torch.int32,),
                description=(
                    "1 for the experts this rank holds, in the order it holds them, else 0, as in the last"
                    " slot"
                ),
            ),
        }
        | WEIGHTS
        | {
            "post_norm_weight": Tensor(
                shape=(d,),
                dtypes=BF16,
                description="post_expert_norm.weight, zero-centred about post_gain_center",
            ),
            "unpooler_weight": Tensor(
                shape=(h, d), dtypes=BF16, description="unpooler.weight, whole on every rank"
            ),
            "top_k": Scalar(type=int, description="moe_router.top_k: the routes of a token"),
            "division_eps": Scalar(
                type=float,
                description="moe_router.router_score_division_eps: added to the sum of a token's scores",
            ),
            "route_scale": Scalar(
                type=float, description="moe_router.route_scale: what the weights are times"
            ),
            "pre_eps": Scalar(type=float, description="pre_expert_norm.variance_epsilon"),
            "pre_gain_center": Scalar(
                type=float, description="pre_expert_norm.fused_gain_center: added to pre_norm_weight"
            ),
            "post_eps": Scalar(type=float, description="post_expert_norm.variance_epsilon"),
            "post_gain_center": Scalar(
                type=float, description="post_expert_norm.fused_gain_center: added to post_norm_weight"
            ),
        },
        outputs={
            "out": Tensor(shape=(m, h), dtypes=BF16, description="the MoE's output", mutable=True),
        },
    )

    reference = MuseSparkMoEBlockReference
    baseline = MuseSparkMoEBlockBaseline
    initializer = MuseSparkMoEBlockInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As DistOperator's, for weights held as vLLM holds them for aiter and experts split evenly over the
        ranks.
        """
        if not (super().supports(call) and held_as_vllm_does(cls, call)):
            return False
        sizes = cls.axis_sizes(call)
        return (
            sizes["experts"] == sizes["n"] - 1 == sizes["e"] * sizes["ranks"]
            and 0 < call["top_k"] <= sizes["experts"]
        )
