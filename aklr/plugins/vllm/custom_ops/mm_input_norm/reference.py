# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.operator import Reference
from aklr.core.operator.criteria import BF16_TOLERANCE, FP16_TOLERANCE, FP32_TOLERANCE


class PixelReference(Reference):
    """Apply one FP32 scale and offset per channel, preserving the original layout."""

    criteria = {
        "out": {torch.bfloat16: BF16_TOLERANCE, torch.float16: FP16_TOLERANCE, torch.float32: FP32_TOLERANCE}
    }

    def run(
        self, pixel_values: torch.Tensor, visual_dtype: torch.dtype, weight: torch.Tensor, bias: torch.Tensor
    ) -> torch.Tensor:
        planes = pixel_values.reshape(pixel_values.shape[0], weight.numel(), -1).float()
        normalized = torch.addcmul(bias[:, None], planes, weight[:, None])
        return normalized.reshape(pixel_values.shape).to(visual_dtype)
