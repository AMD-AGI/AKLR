# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.vllm.pluggable_layers.grouped_topk_router.baseline import GroupedTopKRouterBaseline
from aklr.plugins.vllm.pluggable_layers.grouped_topk_router.initializer import GroupedTopKRouterInitializer
from aklr.plugins.vllm.pluggable_layers.grouped_topk_router.reference import GroupedTopKRouterReference

m = Axis(name="m", description="tokens")
h = Axis(name="h", description="hidden size; only the number of rows of hidden_states is read")
e = Axis(name="e", description="routed experts")
k = Axis(name="k", description="experts chosen per token: top_k")


class GroupedTopKRouter(Operator):
    """vLLM's GroupedTopKRouter._compute_routing, the grouped expert routing of DeepSeek-V3 and GLM-5.3."""

    name = "vllm.grouped_topk_router@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "The _compute_routing of vLLM's GroupedTopKRouter for a router that masks no padding rows, with "
            "e_score_correction_bias and sigmoid scores, without fused shared experts, and of groups that "
            "divide the experts. scores = sigmoid of router_logits; scores plus bias choose topk_group groups"
            " by the sum of each group's two best experts, then top_k experts of those groups, while unbiased"
            " scores give the weights. Weights are renormalized when renormalize is set, then multiplied by "
            "routed_scaling_factor; ids are int32, which indices_type None or int32 asks. The order of a "
            "token's routes is free: vLLM's torch.topk is unsorted. A router whose masks_padding is set (ROCm"
            " without AITER's fused MoE, or skip_padding) reads the padding rows of the forward context, "
            "which the call does not carry, and is left to vLLM; so are routers without a bias, softmax "
            "scores with a bias (AITER's biased grouped top-k, which vLLM calls for them, scores by sigmoid),"
            " fused shared experts (AITER's shared top-k buffer), and groupings vLLM routes without groups. "
            "hidden_states, router_logits, indices_type and input_ids are the method's arguments, the rest "
            "the router's attributes; the optional two come last, as a torch custom op's schema has them"
        ),
        inputs={
            "hidden_states": Tensor(
                shape=(m, h),
                dtypes=(torch.bfloat16, torch.float16, torch.float32),
                description="hidden states, a row a token",
            ),
            "router_logits": Tensor(
                shape=(m, e), dtypes=(torch.float32,), description="router logits, a row a token"
            ),
            "top_k": Scalar(type=int, description="the router's experts per token"),
            "renormalize": Scalar(type=bool, description="the router's renormalize"),
            "num_expert_group": Scalar(type=int, description="the router's number of expert groups"),
            "topk_group": Scalar(type=int, description="the router's groups chosen per token"),
            "scoring_func": Scalar(
                type=str,
                values=("sigmoid",),
                description="the router's score function; only sigmoid is taken",
            ),
            "routed_scaling_factor": Scalar(type=float, description="the router's routed weight scale"),
            "e_score_correction_bias": Tensor(
                shape=(e,),
                dtypes=(torch.float32,),
                description="the router's expert-selection bias; a router without one is not taken",
            ),
            "num_fused_shared_experts": Scalar(
                type=int, values=(0,), description="the router's fused shared experts; only 0 is taken"
            ),
            "masks_padding": Scalar(
                type=bool,
                values=(False,),
                description="the router's masks_padding: whether vLLM masks the forward context's padding",
            ),
            "indices_type": Scalar(
                type=torch.dtype,
                values=(torch.int32,),
                optional=True,
                description="the dtype the caller asks of ids: None or int32, both of which give int32",
            ),
            "input_ids": Tensor(
                shape=(m,),
                dtypes=(torch.int32, torch.int64),
                optional=True,
                description="the method's token ids, which the grouped routing does not read",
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

    reference = GroupedTopKRouterReference
    baseline = GroupedTopKRouterBaseline
    initializer = GroupedTopKRouterInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, for groups of equal size, of two experts at the least, and enough chosen experts."""
        if not super().supports(call):
            return False
        tokens, experts = call["router_logits"].shape
        groups = call["num_expert_group"]
        if call["hidden_states"].shape[0] != tokens or groups <= 0 or experts % groups != 0:
            return False
        group_size = experts // groups
        return (
            group_size >= 2
            and 0 < call["topk_group"] <= groups
            and 0 < call["top_k"] <= call["topk_group"] * group_size
        )

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        tokens = call["router_logits"].shape[0]
        top_k = call["top_k"]
        return {
            "topk_weights": torch.empty(tokens, top_k, dtype=torch.float32, device="meta"),
            "topk_ids": torch.empty(tokens, top_k, dtype=torch.int32, device="meta"),
        }
