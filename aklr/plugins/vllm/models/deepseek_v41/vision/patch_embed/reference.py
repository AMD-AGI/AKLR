# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.operator import Criterion, Reference
from aklr.core.operator.criteria import BF16_TOLERANCE


class DeepseekV41VisionPatchEmbedReference(Reference):
    """The embedding in float32, rounded to bfloat16 once, as aiter's GEMM operators are judged."""

    criteria: dict[str, dict[torch.dtype, Criterion]] = {"out": {torch.bfloat16: BF16_TOLERANCE}}

    def run(self, patches: torch.Tensor, proj_weight: torch.Tensor, proj_bias: torch.Tensor) -> torch.Tensor:
        flat = patches.float().reshape(patches.shape[0], -1)
        return (flat @ proj_weight.float().T + proj_bias.float()).to(patches.dtype)
