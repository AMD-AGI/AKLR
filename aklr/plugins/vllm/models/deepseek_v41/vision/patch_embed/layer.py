# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The patch embedding of the DeepSeek-V4.1 vision tower."""

from typing import Any

import torch
from vllm.models.deepseek_v4.common.vision import DeepseekV4PatchEmbed

from aklr.core.runtime import dispatcher
from aklr.plugins.vllm.models.deepseek_v41.server_config import dtype_disable_reasons, lora_disable_reasons
from aklr.plugins.vllm.models.deepseek_v41.vision.patch_embed import operator


class AklrDeepseekV41PatchEmbed(DeepseekV4PatchEmbed):  # type: ignore[misc]  # vLLM's class
    """The patch embedding of a bfloat16 tower fed normalized pixels, its forward served by AKLR."""

    def __init__(self, config: Any) -> None:
        super().__init__(config)
        self._dispatch = dispatcher(
            operator.DeepseekV41VisionPatchEmbed,
            fallback=lambda patches, *held: DeepseekV4PatchEmbed.forward(self, patches),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._dispatch(x, self.proj.weight, self.proj.bias)

    @classmethod
    def config_disable_reasons(cls, vllm_config: Any) -> list[str]:
        """Reasons why this class does not support a server of this config."""
        reasons = dtype_disable_reasons(vllm_config) + lora_disable_reasons(vllm_config)
        if vllm_config.model_config.multimodal_config.mm_device_do_normalize:
            reasons.append("the pixels are normalized on the GPU (--mm-device-do-normalize)")
        return reasons
