# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.operator import Reference
from aklr.core.operator.criteria import BF16_SNR


class KimiK3DSAIndexerKVReference(Reference):
    """The two products in float32, rounded to bf16."""

    criteria = {"k": {torch.bfloat16: BF16_SNR}, "v": {torch.bfloat16: BF16_SNR}}

    def run(
        self, x: torch.Tensor, k_weight: torch.Tensor, v_weight: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        k, v = ((x.float() @ weight.float().T).to(torch.bfloat16) for weight in (k_weight, v_weight))
        return k, v
