# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.vllm.custom_ops.grouped_topk_router.baseline import GroupedTopkBaseline
from aklr.plugins.vllm.custom_ops.grouped_topk_router.initializer import GroupedTopkInitializer
from aklr.plugins.vllm.custom_ops.grouped_topk_router.reference import GroupedTopkReference

m = Axis(name="m", description="tokens")
h = Axis(name="h", description="hidden size; only the number of rows of hidden_states is read")
e = Axis(name="e", description="routed experts")
k = Axis(name="k", description="experts chosen per token: topk")


class GroupedTopk(Operator):
    """vLLM's GroupedTopk, the grouped expert routing of DeepSeek-V2 and DeepSeek-V3."""

    name = "vllm.grouped_topk@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "The forward of vLLM's GroupedTopk with e_score_correction_bias and without fused shared"
            " experts. scores = sigmoid of gating_output; scores plus bias choose groups by the"
            " sum of each group's two best experts and choose experts, while unbiased scores give the"
            " weights."
            " Weights are renormalized when renormalize is set, then multiplied by routed_scaling_factor."
            " The order of a token's routes is free: vLLM's torch.topk is unsorted. softmax is left to"
            " vLLM: with AITER on, its forward_hip calls AITER's biased grouped top-k, which receives no"
            " scoring_func and scores by sigmoid. A call without a bias is left to vLLM: an"
            " optional tensor before the object's settings has no torch custom op schema. hidden_states,"
            " gating_output and e_score_correction_bias are forward's arguments, the rest the object's"
        ),
        inputs={
            "hidden_states": Tensor(
                shape=(m, h),
                dtypes=(torch.bfloat16, torch.float16, torch.float32),
                description="hidden states, a row a token",
            ),
            "gating_output": Tensor(
                shape=(m, e), dtypes=(torch.float32,), description="router logits, a row a token"
            ),
            "e_score_correction_bias": Tensor(
                shape=(e,), dtypes=(torch.float32,), description="the expert-selection bias"
            ),
            "topk": Scalar(type=int, description="the object's experts per token"),
            "renormalize": Scalar(type=bool, description="the object's renormalize"),
            "num_expert_group": Scalar(type=int, description="the object's number of expert groups"),
            "topk_group": Scalar(type=int, description="the object's groups chosen per token"),
            "scoring_func": Scalar(
                type=str,
                values=("sigmoid",),
                description="the object's score function; only sigmoid is taken",
            ),
            "routed_scaling_factor": Scalar(type=float, description="the object's routed weight scale"),
            "num_fused_shared_experts": Scalar(
                type=int, values=(0,), description="the object's fused shared experts; only 0 is taken"
            ),
        },
        outputs={
            "topk_weights": Tensor(
                shape=(m, k), dtypes=(torch.float32,), description="routing weights", mutable=True
            ),
            "topk_ids": Tensor(
                shape=(m, k), dtypes=(torch.int32,), description="routed expert ids", mutable=True
            ),
        },
    )

    reference = GroupedTopkReference
    baseline = GroupedTopkBaseline
    initializer = GroupedTopkInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, for groups of equal size and enough chosen experts."""
        if not super().supports(call):
            return False
        tokens, experts = call["gating_output"].shape
        groups = call["num_expert_group"]
        if call["hidden_states"].shape[0] != tokens or groups <= 0 or experts % groups != 0:
            return False
        group_size = experts // groups
        return (
            0 < call["topk_group"] <= groups
            and 0 < call["topk"] <= call["topk_group"] * group_size
            and group_size >= 2
        )

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        tokens = call["gating_output"].shape[0]
        topk = call["topk"]
        return {
            "topk_weights": torch.empty(tokens, topk, dtype=torch.float32, device="meta"),
            "topk_ids": torch.empty(tokens, topk, dtype=torch.int32, device="meta"),
        }
