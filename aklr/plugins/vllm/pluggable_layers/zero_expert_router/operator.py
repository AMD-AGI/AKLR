# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.vllm.pluggable_layers.zero_expert_router.baseline import ZeroExpertRouterBaseline
from aklr.plugins.vllm.pluggable_layers.zero_expert_router.initializer import ZeroExpertRouterInitializer
from aklr.plugins.vllm.pluggable_layers.zero_expert_router.reference import ZeroExpertRouterReference

m = Axis(name="m", description="tokens")
h = Axis(name="h", description="hidden size")
e = Axis(name="e", description="experts routed among: the real ones, then the zero experts")
k = Axis(name="k", description="experts chosen per token: top_k")


class ZeroExpertRouter(Operator):
    """vLLM's ZeroExpertRouter._compute_routing, the routing of LongCat-Flash over real and zero experts."""

    name = "vllm.zero_expert_router@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "The _compute_routing of vLLM's ZeroExpertRouter, with AITER's fused MoE enabled, identity zero"
            " experts and softmax or sigmoid scores. scores = softmax or sigmoid of router_logits over all e"
            " experts; the top_k experts of scores plus e_score_correction_bias are chosen and their unbiased"
            " scores are the weights, renormalized when renormalize is set, then multiplied by"
            " routed_scaling_factor. Experts num_logical_experts onwards are zero experts:"
            " zero_expert_output, of hidden_states' shape and dtype, is each token's hidden_states times the"
            " sum of its zero experts' weights, which vLLM assigns to the router's _zero_expert_output; in"
            " topk_ids and topk_weights the zero experts' routes become expert 0 at weight 0. Weights are"
            " float32, ids int32, which indices_type None or int32 asks. The order of a token's routes is"
            " free. Nothing passed in is written. vLLM's identity kernel writes whole blocks of 256 columns"
            " of rows hidden_size apart, so only contiguous hidden_states of a multiple of 256 columns are"
            " taken. Without AITER's fused MoE (aiter_fused_moe, vLLM's rocm_aiter_ops.is_fused_moe_enabled,"
            " not an attribute of the router) vLLM's top-k kernels read the forward context's padding rows,"
            " which the call does not carry, and the call is left to vLLM; so are sqrtsoftplus scores,"
            " whose dsv4_topk reads them always. hidden_states, router_logits and indices_type are the"
            " method's arguments, which also takes input_ids and does not read them; the rest are the"
            " router's attributes"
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
            "e_score_correction_bias": Tensor(
                shape=(e,),
                dtypes=(torch.float32,),
                description="the router's expert-selection bias over all e experts",
            ),
            "num_logical_experts": Scalar(
                type=int, description="the router's real experts; the ids from it on are zero experts"
            ),
            "zero_expert_type": Scalar(
                type=str, values=("identity",), description="the router's zero expert type, vLLM's only one"
            ),
            "scoring_func": Scalar(
                type=str, values=("softmax", "sigmoid"), description="the router's score function"
            ),
            "renormalize": Scalar(type=bool, description="the router's renormalize"),
            "routed_scaling_factor": Scalar(type=float, description="the router's routed weight scale"),
            "aiter_fused_moe": Scalar(
                type=bool,
                values=(True,),
                description="vLLM's rocm_aiter_ops.is_fused_moe_enabled(): only True, which reads no padding",
            ),
            "indices_type": Scalar(
                type=torch.dtype,
                values=(torch.int32,),
                optional=True,
                description="the dtype the caller asks of ids: None or int32, both of which give int32",
            ),
        },
        outputs={
            "topk_weights": Tensor(
                shape=(m, k),
                dtypes=(torch.float32,),
                description="routing weights, 0 for zero experts",
                mutable=True,
            ),
            "topk_ids": Tensor(
                shape=(m, k),
                dtypes=(torch.int32,),
                description="routed expert ids, 0 for zero experts",
                mutable=True,
            ),
            "zero_expert_output": Tensor(
                shape=(m, h),
                dtypes=(torch.bfloat16, torch.float16, torch.float32),
                description="zero experts' output in hidden_states' dtype: the router's _zero_expert_output",
                mutable=True,
            ),
        },
    )

    reference = ZeroExpertRouterReference
    baseline = ZeroExpertRouterBaseline
    initializer = ZeroExpertRouterInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, for hidden_states of whole blocks of vLLM's identity kernel, and enough experts."""
        if not super().supports(call):
            return False
        tokens, experts = call["router_logits"].shape
        hidden_states = call["hidden_states"]
        hidden_size = hidden_states.shape[1]
        return (
            hidden_states.shape[0] == tokens
            and hidden_states.is_contiguous()
            and hidden_size > 0
            and hidden_size % 256 == 0
            and 0 < call["num_logical_experts"] <= experts
            and 0 < call["top_k"] <= experts
        )

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        hidden_states = call["hidden_states"]
        tokens = hidden_states.shape[0]
        top_k = call["top_k"]
        return {
            "topk_weights": torch.empty(tokens, top_k, dtype=torch.float32, device="meta"),
            "topk_ids": torch.empty(tokens, top_k, dtype=torch.int32, device="meta"),
            "zero_expert_output": torch.empty(hidden_states.shape, dtype=hidden_states.dtype, device="meta"),
        }
