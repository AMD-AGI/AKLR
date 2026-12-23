# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Tensor
from aklr.plugins.vllm.models.deepseek_v41.vision.initializer import VisionInitializer
from aklr.plugins.vllm.models.deepseek_v41.vision.mlp.baseline import DeepseekV41VisionMLPBaseline
from aklr.plugins.vllm.models.deepseek_v41.vision.mlp.reference import DeepseekV41VisionMLPReference

tokens = Axis(name="tokens", description="rows of x: an image's patches, or the patches of the images packed")
dim = Axis(name="dim", description="the vision tower's width: vision_dim")
gate_up = Axis(
    name="gate_up", description="w1's output features: the gate's, then the up's, 2 * intermediate"
)
intermediate = Axis(name="intermediate", description="w2's input features: vision_inter_dim")


class DeepseekV41VisionMLP(Operator):
    """vLLM's DeepseekV4VisionMLP, the MLP of a block of the DeepSeek-V4.1 vision tower, on one GPU holding
    all its weights.
    """

    name = "vllm.deepseek_v41_vision_mlp@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "gate, up = (x @ w1_weight.T).chunk(2, -1); out = (silu(gate) * up) @ w2_weight.T:"
            " DeepseekV4VisionMLP.forward, its MergedColumnParallelLinear w1, SiluAndMul and"
            " RowParallelLinear w2 unsplit and without biases. x is its argument, the weights what w1 and w2"
            " hold. vLLM rounds gate, up and the product to bfloat16"
        ),
        inputs={
            "x": Tensor(shape=(tokens, dim), dtypes=(torch.bfloat16,), description="the normalized input"),
            "w1_weight": Tensor(
                shape=(gate_up, dim),
                dtypes=(torch.bfloat16,),
                description="w1's weight: the gate's rows, then the up's",
            ),
            "w2_weight": Tensor(
                shape=(dim, intermediate), dtypes=(torch.bfloat16,), description="w2's weight"
            ),
        },
        outputs={
            "out": Tensor(
                shape=(tokens, dim), dtypes=(torch.bfloat16,), description="the MLP's output", mutable=True
            )
        },
    )

    reference = DeepseekV41VisionMLPReference
    baseline = DeepseekV41VisionMLPBaseline
    initializer = VisionInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, and w1 has a gate's and an up's row for each of w2's columns."""
        return super().supports(call) and call["w1_weight"].shape[0] == 2 * call["w2_weight"].shape[1]
