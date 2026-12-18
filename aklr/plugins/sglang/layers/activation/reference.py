# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.operator import Reference
from aklr.core.operator.criteria import BF16_TOLERANCE


class SiluAndMulReference(Reference):
    """out = silu(x[:, :d]) * x[:, d:], computed in float32 and rounded to bf16 once."""

    criteria = {"out": {torch.bfloat16: BF16_TOLERANCE}}

    def run(self, x: torch.Tensor) -> torch.Tensor:
        d = x.shape[1] // 2
        gate, up = x[:, :d].float(), x[:, d:].float()
        return (torch.nn.functional.silu(gate) * up).to(torch.bfloat16)
