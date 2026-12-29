# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.vllm.pluggable_layers.expert_substitution.baseline import SubstitutedRoutedExpertsBaseline
from aklr.plugins.vllm.pluggable_layers.expert_substitution.initializer import (
    SubstitutedRoutedExpertsInitializer,
)
from aklr.plugins.vllm.pluggable_layers.expert_substitution.reference import SubstitutedRoutedExpertsReference

m = Axis(name="m", description="tokens")
k = Axis(name="k", description="routes per token: top_k")
h = Axis(name="h", description="hidden size")
i = Axis(name="i", description="this rank's expert intermediate size")
n = Axis(name="n", description="gate and up rows of w13: 2 * i")
c = Axis(name="c", description="retained experts held in compact physical rows")
s = Axis(name="s", description="substituted experts, each with a constant output row")
e = Axis(name="e", description="logical experts named by the router")


class SubstitutedRoutedExperts(Operator):
    """The forward_modular of vLLM's SubstitutedRoutedExperts for its unquantized Triton experts."""

    name = "vllm.substituted_routed_experts@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "SubstitutedRoutedExperts.forward_modular in vllm/model_executor/layers/fused_moe/"
            "expert_substitution.py for an unquantized TRITON backend with SiLU-and-mul, no bias, no expert"
            " map and no shared experts. First ConstantExpertSubstitution.transform_routes reads logical"
            " routes: ids outside [0, e) get weight 0 and id 0; retained experts become compact physical"
            " rows; substituted experts get weight 0 and id 0, while their original float32 weights form"
            " scales @ values in float32, rounded to x's dtype. Then vLLM's Triton MoE runs w13, SiLU-and-mul"
            " and w2 on the rewritten routes and sums routes in float32 before rounding to x's dtype. Only"
            " tp_rank 0 adds the constant output in place. topk_weights and topk_ids are written in place;"
            " output is a new tensor"
        ),
        inputs={
            "x": Tensor(
                shape=(m, h),
                dtypes=(torch.bfloat16,),
                description="hidden states after the routed input transform",
            ),
            "topk_weights": Tensor(
                shape=(m, k),
                dtypes=(torch.float32,),
                description="the router's logical-route weights, rewritten for the compact experts",
                mutable=True,
            ),
            "topk_ids": Tensor(
                shape=(m, k),
                dtypes=(torch.int32, torch.int64),
                description="the router's logical expert ids, rewritten to compact physical ids",
                mutable=True,
            ),
            "w13_weight": Tensor(
                shape=(c, n, h),
                dtypes=(torch.bfloat16,),
                description="the layer's compact gate and up weights",
            ),
            "w2_weight": Tensor(
                shape=(c, h, i), dtypes=(torch.bfloat16,), description="the layer's compact down weights"
            ),
            "values": Tensor(
                shape=(s, h),
                dtypes=(torch.bfloat16,),
                description="the substitution's constant output for each substituted expert",
            ),
            "routes": Tensor(
                shape=(e,),
                dtypes=(torch.int32,),
                description="expert_substitution_routes: physical row r >= 0, or -1 - row in values",
            ),
            "tp_rank": Scalar(
                type=int, description="moe_config.tp_rank, which adds the constant only on rank 0"
            ),
            "activation": Scalar(type=str, values=("silu",), description="the routed experts' activation"),
        },
        outputs={
            "output": Tensor(
                shape=(m, h),
                dtypes=(torch.bfloat16,),
                description="routed and constant expert output",
                mutable=True,
            ),
        },
    )

    reference = SubstitutedRoutedExpertsReference
    baseline = SubstitutedRoutedExpertsBaseline
    initializer = SubstitutedRoutedExpertsInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, for a nonnegative rank and at least one retained and one substituted expert."""
        if not super().supports(call):
            return False
        return (
            call["tp_rank"] >= 0
            and call["w13_weight"].shape[1] == 2 * call["w2_weight"].shape[2]
            and call["w13_weight"].shape[0] > 0
            and call["values"].shape[0] > 0
            and call["routes"].shape[0] == call["w13_weight"].shape[0] + call["values"].shape[0]
        )
