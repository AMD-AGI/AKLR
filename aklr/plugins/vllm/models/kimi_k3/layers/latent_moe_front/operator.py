# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.vllm.models.kimi_k3.layers.latent_moe_front.baseline import KimiK3LatentMoEFrontBaseline
from aklr.plugins.vllm.models.kimi_k3.layers.latent_moe_front.initializer import (
    KimiK3LatentMoEFrontInitializer,
)
from aklr.plugins.vllm.models.kimi_k3.layers.latent_moe_front.reference import KimiK3LatentMoEFrontReference
from aklr.plugins.vllm.models.kimi_k3.layout import is_dense

m = Axis(name="m", description="tokens")
h = Axis(name="h", description="hidden size")
n = Axis(name="n", description="routed experts")
latent = Axis(name="latent", description="the routed experts' width")
r = Axis(name="r", description="routes of a token: top_k")


class KimiK3LatentMoEFront(Operator):
    """The front of a latent MoE layer of Kimi-K3."""

    name = "vllm.kimi_k3_latent_moe_front@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "logits = x @ gate_weight.T and score = sigmoid(logits), in float32; a token's topk_ids are the"
            " top_k experts of the largest score + expert_bias, in any order; its topk_weights are their"
            " scores, without the bias, / their sum * route_scale. latent_rows = x @ down_weight.T in"
            " float32, rounded to bf16. This is what vLLM's KimiMoE.gate, ROCmLatentMoERunner"
            ".apply_routed_input_transform and FusedTopKBiasRouter.select_experts compute one by one"
            " (vllm/models/kimi_k3/amd/linear.py and latent_moe_runner.py)"
        ),
        inputs={
            "x": Tensor(shape=(m, h), dtypes=(torch.bfloat16,), description="the MoE's input"),
            "gate_weight": Tensor(shape=(n, h), dtypes=(torch.bfloat16,), description="gate.weight"),
            "expert_bias": Tensor(
                shape=(n,),
                dtypes=(torch.float32,),
                description="gate.e_score_correction_bias: added to the scores to pick the experts by",
            ),
            "down_weight": Tensor(
                shape=(latent, h), dtypes=(torch.bfloat16,), description="routed_expert_down_proj.weight"
            ),
            "top_k": Scalar(type=int, description="the routes of a token"),
            "route_scale": Scalar(type=float, description="routed_scaling_factor"),
        },
        outputs={
            "logits": Tensor(
                shape=(m, n), dtypes=(torch.float32,), description="the router's logits", mutable=True
            ),
            "topk_weights": Tensor(
                shape=(m, r), dtypes=(torch.float32,), description="each route's weight", mutable=True
            ),
            "topk_ids": Tensor(
                shape=(m, r), dtypes=(torch.int32,), description="each route's expert", mutable=True
            ),
            "latent_rows": Tensor(
                shape=(m, latent),
                dtypes=(torch.bfloat16,),
                description="the routed experts' input",
                mutable=True,
            ),
        },
    )

    reference = KimiK3LatentMoEFrontReference
    baseline = KimiK3LatentMoEFrontBaseline
    initializer = KimiK3LatentMoEFrontInitializer

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        rows, top_k = len(call["x"]), call["top_k"]
        shapes = {
            "logits": ((rows, len(call["gate_weight"])), torch.float32),
            "topk_weights": ((rows, top_k), torch.float32),
            "topk_ids": ((rows, top_k), torch.int32),
            "latent_rows": ((rows, len(call["down_weight"])), torch.bfloat16),
        }
        return {
            name: torch.empty(shape, dtype=dtype, device="meta") for name, (shape, dtype) in shapes.items()
        }

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """Whether every tensor is contiguous."""
        return super().supports(call) and is_dense(call)
