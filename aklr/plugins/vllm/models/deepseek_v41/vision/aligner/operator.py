# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.vllm.models.deepseek_v41.vision.aligner.baseline import (
    DeepseekV41AlignerBaseline,
    merged_rows,
)
from aklr.plugins.vllm.models.deepseek_v41.vision.aligner.reference import DeepseekV41AlignerReference
from aklr.plugins.vllm.models.deepseek_v41.vision.initializer import VisionInitializer

patches = Axis(name="patches", description="rows of x: an image's patches, n_vit_h * n_vit_w")
dim = Axis(name="dim", description="the vision tower's width: vision_dim")
merged = Axis(name="merged", description="w1's input features: dim * downsample_ratio^2")
hidden = Axis(name="hidden", description="the language model's hidden_size")
rows = Axis(name="rows", description="the image's tokens: ceil(n_vit_h / ratio) * ceil(n_vit_w / ratio)")


class DeepseekV41Aligner(Operator):
    """vLLM's DeepseekV4Aligner.forward, on one GPU holding all its weights: one image's patches merged
    downsample_ratio x downsample_ratio, then projected to the language model's tokens.
    """

    name = "vllm.deepseek_v41_aligner@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "out = gelu(merge(x) @ w1_weight.T + w1_bias) @ w2_weight.T + w2_bias, gelu by erf:"
            " DeepseekV4Aligner.forward, its ColumnParallelLinear w1 and RowParallelLinear w2 unsplit. merge"
            " zero-pads the n_vit_h x n_vit_w grid of x's rows to multiples of downsample_ratio r, and makes"
            " a row of each r x r cell, row-major over the cells, its features channel-major: channel c of"
            " the cell's patch (i, j) at c * r^2 + i * r + j, as F.unfold orders them. x, n_vit_h and n_vit_w"
            " are its arguments, the rest what it holds. vLLM rounds w1's output and the gelu to bfloat16"
        ),
        inputs={
            "x": Tensor(shape=(patches, dim), dtypes=(torch.bfloat16,), description="the tower's output"),
            "n_vit_h": Scalar(type=int, description="the image's rows of patches"),
            "n_vit_w": Scalar(type=int, description="the image's columns of patches"),
            "w1_weight": Tensor(shape=(hidden, merged), dtypes=(torch.bfloat16,), description="w1's weight"),
            "w1_bias": Tensor(shape=(hidden,), dtypes=(torch.bfloat16,), description="w1's bias"),
            "w2_weight": Tensor(shape=(hidden, hidden), dtypes=(torch.bfloat16,), description="w2's weight"),
            "w2_bias": Tensor(shape=(hidden,), dtypes=(torch.bfloat16,), description="w2's bias"),
            "downsample_ratio": Scalar(type=int, description="the aligner's downsample_ratio r"),
        },
        outputs={
            "out": Tensor(
                shape=(rows, hidden), dtypes=(torch.bfloat16,), description="the image's tokens", mutable=True
            )
        },
    )

    reference = DeepseekV41AlignerReference
    baseline = DeepseekV41AlignerBaseline
    initializer = VisionInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, and x is the grid's patches and w1 takes a cell's."""
        if not super().supports(call):
            return False
        height, width, ratio = call["n_vit_h"], call["n_vit_w"], call["downsample_ratio"]
        return (
            min(height, width, ratio) >= 1
            and call["x"].shape[0] == height * width
            and call["w1_weight"].shape[1] == call["x"].shape[1] * ratio**2
        )

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        shape = (
            merged_rows(call["n_vit_h"], call["n_vit_w"], call["downsample_ratio"]),
            call["w2_bias"].shape[0],
        )
        return {"out": torch.empty(shape, dtype=call["x"].dtype, device="meta")}
