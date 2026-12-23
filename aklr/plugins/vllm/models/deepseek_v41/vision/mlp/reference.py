# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.operator import Criterion, Reference
from aklr.core.operator.criteria import BF16_SNR


class DeepseekV41VisionMLPReference(Reference):
    """The MLP in float32, rounded to bfloat16 once.

    vLLM rounds gate, up and their product to bfloat16 before the second projection.
    In the original double-precision comparison, individual errors reached 1.27 times BF16_TOLERANCE.
    Use SNR to measure the resulting accumulation error.
    """

    criteria: dict[str, dict[torch.dtype, Criterion]] = {"out": {torch.bfloat16: BF16_SNR}}

    def run(self, x: torch.Tensor, w1_weight: torch.Tensor, w2_weight: torch.Tensor) -> torch.Tensor:
        gate, up = (x.float() @ w1_weight.float().T).chunk(2, -1)
        activated = gate * torch.sigmoid(gate) * up
        return (activated @ w2_weight.float().T).to(x.dtype)
