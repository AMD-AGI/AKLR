# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.vllm.models.deepseek_v41.vision.initializer import VisionInitializer
from aklr.plugins.vllm.models.deepseek_v41.vision.rms_norm.baseline import DeepseekV41VisionRMSNormBaseline
from aklr.plugins.vllm.models.deepseek_v41.vision.rms_norm.reference import DeepseekV41VisionRMSNormReference

tokens = Axis(name="tokens", description="rows of x: an image's patches, or the patches of the images packed")
dim = Axis(name="dim", description="the vision tower's width: vision_dim")


class DeepseekV41VisionRMSNorm(Operator):
    """vLLM's DeepseekV4RMSNorm, a norm of the DeepSeek-V4.1 vision tower: each block's two, and the last."""

    name = "vllm.deepseek_v41_vision_rms_norm@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "out = (weight * (x * rsqrt(mean(x^2, -1) + eps))).to(x.dtype), x upcast to float32 first:"
            " DeepseekV4RMSNorm.forward, which runs vision_rms_norm's torch code on ROCm. x is its argument,"
            " weight and eps what the norm holds"
        ),
        inputs={
            "x": Tensor(shape=(tokens, dim), dtypes=(torch.bfloat16,), description="the input"),
            "weight": Tensor(
                shape=(dim,),
                dtypes=(torch.bfloat16,),
                description="the norm's weight, cast to the model's dtype with the tower",
            ),
            "eps": Scalar(type=float, description="the norm's eps, 1e-6 in each of the tower's norms"),
        },
        outputs={
            "out": Tensor(
                shape=(tokens, dim), dtypes=(torch.bfloat16,), description="the normalized x", mutable=True
            )
        },
    )

    reference = DeepseekV41VisionRMSNormReference
    baseline = DeepseekV41VisionRMSNormBaseline
    initializer = VisionInitializer
