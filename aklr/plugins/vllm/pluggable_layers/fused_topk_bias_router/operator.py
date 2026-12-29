# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.vllm.pluggable_layers.fused_topk_bias_router.baseline import FusedTopKBiasRouterBaseline
from aklr.plugins.vllm.pluggable_layers.fused_topk_bias_router.initializer import (
    FusedTopKBiasRouterInitializer,
)
from aklr.plugins.vllm.pluggable_layers.fused_topk_bias_router.reference import FusedTopKBiasRouterReference

m = Axis(name="m", description="tokens")
h = Axis(name="h", description="hidden size; only the number of rows of hidden_states is read")
e = Axis(name="e", description="routed experts")
v = Axis(name="v", description="vocabulary rows of a hash routing table")
t = Axis(name="t", description="experts a hash routing table gives a token")
s = Axis(name="s", description="routes per token: top_k routed experts and the fused shared experts")


class FusedTopKBiasRouter(Operator):
    """vLLM's FusedTopKBiasRouter._compute_routing, the bias-corrected top-k routing of MiniMax-M3."""

    name = "vllm.fused_topk_bias_router@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "The _compute_routing of vLLM's FusedTopKBiasRouter for a router that masks no padding rows, with"
            " softmax or sigmoid scores and a float32 e_score_correction_bias, without hash routing or a "
            "vision bias. scores = softmax or sigmoid of router_logits; the top_k experts of scores plus bias"
            " are chosen and their unbiased scores are the weights, renormalized when renormalize is set, "
            "then multiplied by routed_scaling_factor. The num_fused_shared_experts shared experts follow, "
            "ids global_num_experts onwards, each at shared_expert_weight. Weights are float32, ids int32, "
            "which indices_type None or int32 asks. The order of a token's routed experts is free: vLLM's "
            "torch.topk is unsorted. A router whose masks_padding is set (ROCm without AITER's fused MoE) "
            "reads the padding rows of the forward context, which the call does not carry, and is left to "
            "vLLM; so are sqrtsoftplus scores (DeepSeek-V4's dsv4_topk reads the padding rows whatever AITER "
            "does), hash routing (AITER's sigmoid path ignores the table), a vision bias, routers without a "
            "bias, and bfloat16 router logits (AITER's sigmoid path rounds the bias to them). hidden_states, "
            "router_logits, indices_type and input_ids are the method's arguments, the rest the router's "
            "attributes; the optional ones come last, as a torch custom op's schema has them"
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
            "top_k": Scalar(type=int, description="the router's routed experts per token"),
            "global_num_experts": Scalar(
                type=int, description="the router's routed experts, the first fused shared expert's id"
            ),
            "scoring_func": Scalar(
                type=str, values=("softmax", "sigmoid"), description="the router's score function"
            ),
            "e_score_correction_bias": Tensor(
                shape=(e,),
                dtypes=(torch.float32,),
                description="the router's expert-selection bias; a router without one is not taken",
            ),
            "renormalize": Scalar(type=bool, description="the router's renormalize"),
            "routed_scaling_factor": Scalar(type=float, description="the router's routed weight scale"),
            "image_sentinel_lo": Scalar(
                type=int, description="the router's first image sentinel token id, read with bias_vl only"
            ),
            "num_fused_shared_experts": Scalar(type=int, description="the router's fused shared experts"),
            "shared_expert_weight": Scalar(type=float, description="the router's fused shared expert weight"),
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
                description="the method's token ids, read by hash routing and a vision bias only",
            ),
            "hash_indices_table": Tensor(
                shape=(v, t),
                dtypes=(torch.int32, torch.int64),
                optional=True,
                description="the router's hash routing table; only a router without one is taken",
            ),
            "bias_vl": Tensor(
                shape=(e,),
                dtypes=(torch.float32,),
                optional=True,
                description="the router's vision bias; only a router without one is taken",
            ),
        },
        outputs={
            "topk_weights": Tensor(
                shape=(m, s), dtypes=(torch.float32,), description="routing weights", mutable=True
            ),
            "topk_ids": Tensor(shape=(m, s), dtypes=(torch.int32,), description="expert ids", mutable=True),
        },
    )

    reference = FusedTopKBiasRouterReference
    baseline = FusedTopKBiasRouterBaseline
    initializer = FusedTopKBiasRouterInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, without a hash table or a vision bias, and for enough experts."""
        if not super().supports(call):
            return False
        tokens, experts = call["router_logits"].shape
        return (
            call["hidden_states"].shape[0] == tokens
            and call["hash_indices_table"] is None
            and call["bias_vl"] is None
            and 0 < call["top_k"] <= experts
            and call["num_fused_shared_experts"] >= 0
            and call["global_num_experts"] >= experts
        )

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        tokens = call["router_logits"].shape[0]
        routes = call["top_k"] + call["num_fused_shared_experts"]
        return {
            "topk_weights": torch.empty(tokens, routes, dtype=torch.float32, device="meta"),
            "topk_ids": torch.empty(tokens, routes, dtype=torch.int32, device="meta"),
        }
