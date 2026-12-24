# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, DistOperator, Scalar, Tensor
from aklr.plugins.vllm.models.muse_spark.layers.moe_front.baseline import MuseSparkMoEFrontBaseline
from aklr.plugins.vllm.models.muse_spark.layers.moe_front.initializer import MuseSparkMoEFrontInitializer
from aklr.plugins.vllm.models.muse_spark.layers.moe_front.reference import MuseSparkMoEFrontReference

BF16 = (torch.bfloat16,)
FP32 = (torch.float32,)

m = Axis(name="m", description="tokens, the same on every rank")
h = Axis(name="h", description="the model's hidden size")
d = Axis(name="d", description="pooled width: the experts' hidden size")
e = Axis(name="e", description="the server's routed experts")
r = Axis(name="r", description="routes of a token: top_k")

# what a router and a pooler hold and are given
ROUTER: dict[str, Tensor | Scalar] = {
    "hidden_states": Tensor(
        shape=(m, h), dtypes=BF16, description="the pre_ffn_norm's output, the same on every rank"
    ),
    "router_weight": Tensor(
        shape=(e, h),
        dtypes=FP32,
        description="router.weight, whole on every rank, its output multiplier folded in",
    ),
    "expert_bias": Tensor(
        shape=(e,), dtypes=FP32, description="expert_bias: added to the scores to pick the experts by"
    ),
    "pooler_weight": Tensor(shape=(d, h), dtypes=BF16, description="pooler.weight, whole on every rank"),
}
ROUTING: dict[str, Tensor | Scalar] = {
    "top_k": Scalar(type=int, description="moe_router.top_k: the routes of a token"),
    "division_eps": Scalar(
        type=float, description="moe_router.router_score_division_eps: added to the sum of a token's scores"
    ),
    "route_scale": Scalar(type=float, description="moe_router.route_scale: what the weights are times"),
}
ROUTED = (
    "pooled = bf16(hidden_states @ pooler_weight.T). score = sigmoid(hidden_states @ router_weight.T), in"
    " float32; a token's topk_ids are the top_k experts of the largest score + expert_bias, the largest first"
    " and the lower expert of two alike; its topk_weights are those experts' scores, without the bias, /"
    " (their sum + division_eps) * route_scale"
)


class MuseSparkMoEFront(DistOperator):
    """The start of a Muse Spark layer's MoE, up to its experts: the pooler, the router and the pick of each
    token's experts. Every rank has the same inputs, so a kernel may split the work over them.
    """

    name = "vllm.muse_spark_moe_front@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            ROUTED + ". This is what vLLM's MuseSparkMoE.forward (vllm/models/muse_spark/amd/model.py) runs"
            " before its experts, but for the pre-expert norm: _router_logits, the pooler and MuseSparkRouter"
            " with sigmoid scores. Every rank returns the same bits"
        ),
        inputs=ROUTER | ROUTING,
        outputs={
            "pooled": Tensor(
                shape=(m, d), dtypes=BF16, description="the pooled rows, not normalized", mutable=True
            ),
            "topk_weights": Tensor(
                shape=(m, r), dtypes=FP32, description="each route's router weight", mutable=True
            ),
            "topk_ids": Tensor(
                shape=(m, r),
                dtypes=(torch.int32,),
                description="each route's expert, numbered over the server",
                mutable=True,
            ),
        },
    )

    reference = MuseSparkMoEFrontReference
    baseline = MuseSparkMoEFrontBaseline
    initializer = MuseSparkMoEFrontInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As DistOperator's, for a top_k the experts have."""
        return super().supports(call) and 0 < call["top_k"] <= call["router_weight"].shape[0]

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        tokens, routes = call["hidden_states"].shape[0], call["top_k"]
        return {
            "pooled": torch.empty(
                (tokens, call["pooler_weight"].shape[0]), dtype=torch.bfloat16, device="meta"
            ),
            "topk_weights": torch.empty((tokens, routes), dtype=torch.float32, device="meta"),
            "topk_ids": torch.empty((tokens, routes), dtype=torch.int32, device="meta"),
        }
