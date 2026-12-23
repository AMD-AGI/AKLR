# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.vllm.pluggable_layers.aiter_shared_routed_fused_moe_router.baseline import (
    AiterSharedRoutedFusedMoERouterBaseline,
)
from aklr.plugins.vllm.pluggable_layers.aiter_shared_routed_fused_moe_router.initializer import (
    AiterSharedRoutedFusedMoERouterInitializer,
)
from aklr.plugins.vllm.pluggable_layers.aiter_shared_routed_fused_moe_router.reference import (
    AiterSharedRoutedFusedMoERouterReference,
)

FLOATS = (torch.bfloat16, torch.float16, torch.float32)
LOGITS = (torch.bfloat16, torch.float32)
F32 = (torch.float32,)
I32 = (torch.int32,)

m = Axis(name="m", description="tokens")
h = Axis(name="h", description="hidden size; only the number of rows of hidden_states is read")
e = Axis(name="e", description="routed experts")
b = Axis(name="b", description="rows of AITER's shared top-k buffer: max_num_batched_tokens times dp_size")
w = Axis(name="w", description="columns of AITER's shared top-k buffer: top_k, shared experts, EP sentinel")


class AiterSharedRoutedFusedMoERouter(Operator):
    """vLLM's AiterSharedRoutedFusedMoERouter._compute_routing without a shared-expert gate: the softmax top-k
    written into the routed slots of AITER's top-k buffer that every MoE layer shares.
    """

    name = "vllm.aiter_shared_routed_fused_moe_router@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "The _compute_routing of vLLM's AiterSharedRoutedFusedMoERouter for a router without a "
            "shared-expert gate, which vLLM builds with AITER's shared-expert fusion enabled, "
            "num_fused_shared_experts > 0 and softmax scoring. The top_k experts of softmax(router_logits) "
            "and their probabilities, renormalized to sum to 1 when renormalize is set, are written in place "
            "to columns [0, top_k) of the first m rows of topk_weights_buffer and topk_ids_buffer: "
            "rocm_aiter_moe.aiter_topK_meta_data, which init_aiter_topK_meta_data allocates once for all "
            "layers and whose shared-expert columns it pre-fills with their ids and weight 1.0. Nothing else "
            "is written. vLLM's method returns the views topk_weights_buffer[:m] and topk_ids_buffer[:m], "
            "which AKLR's router returns after a kernel ran. The order of a token's routed slots is free. "
            "Ids are int32 whatever indices_type asks, as vLLM's branch writes them. Routers with a "
            "shared-expert gate, whose logits end router_logits and whose sigmoid vLLM may write into the "
            "shared slots or into new tensors, are left to vLLM. hidden_states and router_logits are the "
            "method's arguments, the buffers vLLM's module global, the rest the router's attributes"
        ),
        inputs={
            "hidden_states": Tensor(shape=(m, h), dtypes=FLOATS, description="hidden states, a row a token"),
            "router_logits": Tensor(
                shape=(m, e), dtypes=LOGITS, description="routed experts' logits, a row a token"
            ),
            "topk_weights_buffer": Tensor(
                shape=(b, w),
                dtypes=F32,
                mutable=True,
                description="aiter_topK_meta_data[0], whole; routed slots of the first m rows written",
            ),
            "topk_ids_buffer": Tensor(
                shape=(b, w),
                dtypes=I32,
                mutable=True,
                description="aiter_topK_meta_data[1], whole; routed slots of the first m rows written",
            ),
            "top_k": Scalar(type=int, description="the router's routed experts per token"),
            "renormalize": Scalar(type=bool, description="the router's renormalize"),
            "num_fused_shared_experts": Scalar(type=int, description="the router's fused shared experts"),
            "has_shared_expert_gate": Scalar(
                type=bool, values=(False,), description="the router's has_shared_expert_gate; only False"
            ),
        },
        outputs={},
    )

    reference = AiterSharedRoutedFusedMoERouterReference
    baseline = AiterSharedRoutedFusedMoERouterBaseline
    initializer = AiterSharedRoutedFusedMoERouterInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, for as many rows of hidden_states as of router_logits, contiguous logits and
        buffers, a buffer with a row for each token and room for the routed and shared slots, and enough
        experts.
        """
        if not super().supports(call):
            return False
        tokens, experts = call["router_logits"].shape
        weights_buffer = call["topk_weights_buffer"]
        ids_buffer = call["topk_ids_buffer"]
        rows, columns = weights_buffer.shape
        top_k = call["top_k"]
        return (
            call["hidden_states"].shape[0] == tokens
            and call["router_logits"].is_contiguous()
            and weights_buffer.is_contiguous()
            and ids_buffer.is_contiguous()
            and tokens <= rows
            and 0 < top_k <= experts
            and call["num_fused_shared_experts"] > 0
            and top_k + call["num_fused_shared_experts"] <= columns
        )
