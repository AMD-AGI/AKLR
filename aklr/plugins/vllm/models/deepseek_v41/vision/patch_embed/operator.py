# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Tensor
from aklr.plugins.vllm.models.deepseek_v41.vision.initializer import VisionInitializer
from aklr.plugins.vllm.models.deepseek_v41.vision.patch_embed.baseline import (
    DeepseekV41VisionPatchEmbedBaseline,
)
from aklr.plugins.vllm.models.deepseek_v41.vision.patch_embed.reference import (
    DeepseekV41VisionPatchEmbedReference,
)

tokens = Axis(name="tokens", description="patches: an image's, or the images' packed")
channels = Axis(name="channels", description="a patch's color channels, 3")
patch = Axis(name="patch", description="a patch's rows and its columns: vision_patch_size")
patch_features = Axis(name="patch_features", description="the proj's input features: channels * patch^2")
dim = Axis(name="dim", description="the vision tower's width: vision_dim")


class DeepseekV41VisionPatchEmbed(Operator):
    """vLLM's DeepseekV4PatchEmbed with its IdentityInputNorm: the patches of normalized pixels the
    processor makes, embedded by one linear layer.
    """

    name = "vllm.deepseek_v41_vision_patch_embed@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "out = patches.flatten(1) @ proj_weight.T + proj_bias: DeepseekV4PatchEmbed.forward where"
            " input_norm is the IdentityInputNorm, whose cast to the proj's dtype leaves bfloat16 patches"
            " as they are. patches is its argument, the rest what its ReplicatedLinear holds. A patch is"
            " flattened channel by channel, then row by row"
        ),
        inputs={
            "patches": Tensor(
                shape=(tokens, channels, patch, patch),
                dtypes=(torch.bfloat16,),
                description="the patches of normalized pixels, as the processor makes them",
            ),
            "proj_weight": Tensor(
                shape=(dim, patch_features), dtypes=(torch.bfloat16,), description="the proj's weight"
            ),
            "proj_bias": Tensor(shape=(dim,), dtypes=(torch.bfloat16,), description="the proj's bias"),
        },
        outputs={
            "out": Tensor(
                shape=(tokens, dim),
                dtypes=(torch.bfloat16,),
                description="the patches' embeddings",
                mutable=True,
            )
        },
    )

    reference = DeepseekV41VisionPatchEmbedReference
    baseline = DeepseekV41VisionPatchEmbedBaseline
    initializer = VisionInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, and the proj takes a whole patch."""
        if not super().supports(call):
            return False
        patches = call["patches"]
        return call["proj_weight"].shape[1] == patches.shape[1] * patches.shape[2] * patches.shape[3]
