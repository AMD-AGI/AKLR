# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The aligner of the DeepSeek-V4.1 vision tower, AKLR's in the place of vLLM's DeepseekV4Aligner in the
servers it is written for. Its forward_packed, which vLLM's encoder CUDA graphs call, is vLLM's.
"""

from typing import Any

import torch
from vllm.models.deepseek_v4.common.vision import DeepseekV4Aligner

from aklr.core.runtime import dispatcher
from aklr.plugins.vllm.models.deepseek_v41.server_config import (
    dtype_disable_reasons,
    lora_disable_reasons,
    tensor_parallel_disable_reasons,
)
from aklr.plugins.vllm.models.deepseek_v41.vision.aligner import operator


class AklrDeepseekV41Aligner(DeepseekV4Aligner):  # type: ignore[misc]  # vLLM's class
    """The aligner of a bfloat16 model whose weights each GPU holds whole, its forward served by AKLR: the
    kernel picked for a call, else vLLM's own.
    """

    def __init__(self, config: Any) -> None:
        super().__init__(config)
        self._dispatch = dispatcher(
            operator.DeepseekV41Aligner,
            fallback=lambda x, n_vit_h, n_vit_w, *held: DeepseekV4Aligner.forward(self, x, n_vit_h, n_vit_w),
        )

    def forward(self, x: torch.Tensor, n_vit_h: int, n_vit_w: int) -> torch.Tensor:
        return self._dispatch(
            x,
            n_vit_h,
            n_vit_w,
            self.w1.weight,
            self.w1.bias,
            self.w2.weight,
            self.w2.bias,
            self.downsample_ratio,
        )

    @classmethod
    def config_disable_reasons(cls, vllm_config: Any) -> list[str]:
        """Reasons why this class does not support a server of this config. With any, the model is built
        with vLLM's aligner.
        """
        return (
            dtype_disable_reasons(vllm_config)
            + lora_disable_reasons(vllm_config)
            + tensor_parallel_disable_reasons(vllm_config)
        )
