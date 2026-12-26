# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch
from vllm.model_executor.layers.fusion.mm_input_norm import FusedMMInputNorm

from aklr.core.runtime import dispatcher
from aklr.plugins.vllm.custom_ops import vllm_custom_op
from aklr.plugins.vllm.custom_ops.mm_input_norm import operator


@vllm_custom_op(target="vllm.model_executor.layers.fusion.mm_input_norm.FusedMMInputNorm", version="==0.35.0")
class AklrFusedMMInputNorm(FusedMMInputNorm):  # type: ignore[misc]  # vLLM is absent at lint time
    """Normalize packed patches or a batch of images on the ROCm forward_cuda path."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        op = operator.ImageNorm if self.layout == "bchw" else operator.PatchNorm
        self._dispatch = dispatcher(
            op, fallback=lambda x, dtype, weight, bias: FusedMMInputNorm.forward_cuda(self, x, dtype)
        )

    def forward_cuda(self, pixel_values: torch.Tensor, visual_dtype: torch.dtype) -> torch.Tensor:
        return self._dispatch(pixel_values, visual_dtype, self.weight, self.bias)
