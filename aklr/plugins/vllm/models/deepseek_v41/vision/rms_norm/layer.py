# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""A norm of the DeepSeek-V4.1 vision tower, AKLR's in the place of vLLM's DeepseekV4RMSNorm in the servers
it is written for.
"""

from typing import Any

import torch
from vllm.models.deepseek_v4.common.vision import DeepseekV4RMSNorm

from aklr.core.runtime import dispatcher
from aklr.plugins.vllm.models.deepseek_v41.server_config import dtype_disable_reasons
from aklr.plugins.vllm.models.deepseek_v41.vision.rms_norm import operator


class AklrDeepseekV41RMSNorm(DeepseekV4RMSNorm):  # type: ignore[misc]  # vLLM's class
    """The norm of a bfloat16 tower, its forward served by AKLR: the kernel picked for a call, else vLLM's
    own.
    """

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__(dim, eps)
        self._dispatch = dispatcher(
            operator.DeepseekV41VisionRMSNorm,
            fallback=lambda x, *held: DeepseekV4RMSNorm.forward(self, x),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._dispatch(x, self.weight, self.eps)

    @classmethod
    def config_disable_reasons(cls, vllm_config: Any) -> list[str]:
        """Reasons why this class does not support a server of this config. With any, the tower is built
        with vLLM's norm.
        """
        return dtype_disable_reasons(vllm_config)
