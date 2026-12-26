# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The DeepSeek-V4.1 vision tower as AKLR builds it: vLLM's DeepseekV4ViT and DeepseekV4VisionBlock, built as
vLLM 0.35.0 builds them (vllm/models/deepseek_v4/common/vision.py) but for the patch embedding, the norms
and the MLPs, AKLR's in a server they support. Their forwards are vLLM's.
"""

from typing import Any

import torch
from torch import nn
from vllm.config import VllmConfig
from vllm.models.deepseek_v4.common.vision import (
    DeepseekV4PatchEmbed,
    DeepseekV4RMSNorm,
    DeepseekV4VisionAttention,
    DeepseekV4VisionBlock,
    DeepseekV4VisionMLP,
    DeepseekV4ViT,
)

from aklr.plugins.vllm.models.deepseek_v41.vision.mlp.layer import AklrDeepseekV41VisionMLP
from aklr.plugins.vllm.models.deepseek_v41.vision.patch_embed.layer import AklrDeepseekV41PatchEmbed
from aklr.plugins.vllm.models.deepseek_v41.vision.rms_norm.layer import AklrDeepseekV41RMSNorm


def chosen_class(aklr_class: Any, vllm_class: type, vllm_config: VllmConfig) -> type:
    """aklr_class where it has no reason against the server's config, else vllm_class."""
    return vllm_class if aklr_class.config_disable_reasons(vllm_config) else aklr_class


class AklrDeepseekV41VisionBlock(DeepseekV4VisionBlock):  # type: ignore[misc]  # vLLM's class
    """A block of the tower: its attention, its MLP and its two norms. Its forward is vLLM's."""

    def __init__(self, config: Any, prefix: str = "", *, vllm_config: VllmConfig) -> None:
        # vLLM's DeepseekV4VisionBlock.__init__, but for the classes of the norms and the MLP
        torch.nn.Module.__init__(self)
        norm = chosen_class(AklrDeepseekV41RMSNorm, DeepseekV4RMSNorm, vllm_config)
        self.norm1 = norm(config.vision_dim)
        self.attn = DeepseekV4VisionAttention(config, prefix=f"{prefix}.attn")
        self.norm2 = norm(config.vision_dim)
        mlp = chosen_class(AklrDeepseekV41VisionMLP, DeepseekV4VisionMLP, vllm_config)
        self.mlp = mlp(config, prefix=f"{prefix}.mlp")


class AklrDeepseekV41ViT(DeepseekV4ViT):  # type: ignore[misc]  # vLLM's class
    """The tower: its patch embedding, its blocks and its last norm. Its forwards are vLLM's."""

    def __init__(self, config: Any, *, vllm_config: VllmConfig) -> None:
        # vLLM's DeepseekV4ViT.__init__, but for the classes of the patch embedding, the blocks and the norm
        torch.nn.Module.__init__(self)
        self.rope_dim = config.vision_dim // config.vision_n_heads // 2
        self.rope_theta = config.vision_rope_theta
        self.patch_embed = chosen_class(AklrDeepseekV41PatchEmbed, DeepseekV4PatchEmbed, vllm_config)(config)
        self.blocks = nn.ModuleList(
            [
                AklrDeepseekV41VisionBlock(config, prefix=f"blocks.{i}", vllm_config=vllm_config)
                for i in range(config.vision_n_layers)
            ]
        )
        self.norm = chosen_class(AklrDeepseekV41RMSNorm, DeepseekV4RMSNorm, vllm_config)(config.vision_dim)
