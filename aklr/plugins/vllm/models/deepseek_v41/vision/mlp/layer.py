# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The MLP of a block of the DeepSeek-V4.1 vision tower, AKLR's in the place of vLLM's DeepseekV4VisionMLP in
the servers it is written for.
"""

from typing import Any

import torch
from vllm.models.deepseek_v4.common.vision import DeepseekV4VisionMLP

from aklr.core.runtime import dispatcher
from aklr.plugins.vllm.models.deepseek_v41.server_config import (
    dtype_disable_reasons,
    lora_disable_reasons,
    tensor_parallel_disable_reasons,
)
from aklr.plugins.vllm.models.deepseek_v41.vision.mlp import operator


class AklrDeepseekV41VisionMLP(DeepseekV4VisionMLP):  # type: ignore[misc]  # vLLM's class
    """The MLP of a bfloat16 tower whose weights each GPU holds whole, its forward served by AKLR: the
    kernel picked for a call, else vLLM's own.
    """

    def __init__(self, config: Any, prefix: str = "") -> None:
        super().__init__(config, prefix)
        self._dispatch = dispatcher(
            operator.DeepseekV41VisionMLP,
            fallback=lambda x, *held: DeepseekV4VisionMLP.forward(self, x),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._dispatch(x, self.w1.weight, self.w2.weight)

    @classmethod
    def config_disable_reasons(cls, vllm_config: Any) -> list[str]:
        """Reasons why this class does not support a server of this config. With any, the tower is built
        with vLLM's MLP.
        """
        return (
            dtype_disable_reasons(vllm_config)
            + lora_disable_reasons(vllm_config)
            + tensor_parallel_disable_reasons(vllm_config)
        )
