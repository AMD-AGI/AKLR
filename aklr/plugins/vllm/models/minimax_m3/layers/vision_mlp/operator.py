# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Tensor
from aklr.plugins.vllm.models.minimax_m3.layers.vision_mlp.baseline import VisionGeluMLPBaseline
from aklr.plugins.vllm.models.minimax_m3.layers.vision_mlp.initializer import VisionGeluMLPInitializer
from aklr.plugins.vllm.models.minimax_m3.layers.vision_mlp.reference import VisionGeluMLPReference

m = Axis(name="m", description="rows: the projector's patches, or the patch merger's merged patches")
k = Axis(name="k", description="a row's features: 1280 into the projector, 4 x 6144 into the merger")
mid = Axis(name="mid", description="linear_1's outputs: projector_hidden_size, else the text hidden size")
n = Axis(name="n", description="linear_2's outputs: the text hidden size")


class VisionGeluMLP(Operator):
    """The two-layer GELU MLP of MiniMax-M3's vision tower, whole on one GPU."""

    name = "vllm.minimax_m3_vl_gelu_mlp@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "output = linear_2(gelu(linear_1(x))): the forward of vLLM's MiniMaxVLMultiModalProjector and"
            " MiniMaxVLPatchMerger (models/minimax_m3/common/vision_tower.py) with unquantized bf16 weights"
            " whole on the GPU, as at tensor parallel size 1 or with the vision encoder data parallel"
            " (mm_encoder_tp_mode data). linear_1 is x @ linear_1_weight.T + linear_1_bias, rounded to"
            " bf16; gelu is the exact one, of erf, rounded to bf16; linear_2 likewise, its output rounded"
            " to bf16. A bias left out is none. The merger's x is its argument with each spatial_merge_size"
            " ** 2 rows laid side by side, a view. x is forward's argument, the rest what the layer holds"
        ),
        inputs={
            "x": Tensor(
                shape=(m, k), dtypes=(torch.bfloat16,), description="forward's argument, a row a patch"
            ),
            "linear_1_weight": Tensor(
                shape=(mid, k), dtypes=(torch.bfloat16,), description="linear_1.weight"
            ),
            "linear_2_weight": Tensor(
                shape=(n, mid), dtypes=(torch.bfloat16,), description="linear_2.weight"
            ),
            "linear_1_bias": Tensor(
                shape=(mid,), dtypes=(torch.bfloat16,), description="linear_1.bias", optional=True
            ),
            "linear_2_bias": Tensor(
                shape=(n,), dtypes=(torch.bfloat16,), description="linear_2.bias", optional=True
            ),
        },
        outputs={
            "output": Tensor(
                shape=(m, n), dtypes=(torch.bfloat16,), description="a row a row of x", mutable=True
            ),
        },
    )

    reference = VisionGeluMLPReference
    baseline = VisionGeluMLPBaseline
    initializer = VisionGeluMLPInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """Both biases or neither, as the layers hold them: one flag gives both linears a bias."""
        both_or_neither = (call["linear_1_bias"] is None) == (call["linear_2_bias"] is None)
        return super().supports(call) and both_or_neither
