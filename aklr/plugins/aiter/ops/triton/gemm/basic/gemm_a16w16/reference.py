# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.operator import Reference
from aklr.core.operator.criteria import BF16_TOLERANCE, FP16_TOLERANCE, FP32_TOLERANCE, Criterion

CRITERIA: dict[str, dict[torch.dtype, Criterion]] = {
    "y": {torch.bfloat16: BF16_TOLERANCE, torch.float16: FP16_TOLERANCE, torch.float32: FP32_TOLERANCE}
}


class GemmA16W16ActivationReference(Reference):
    """x @ w.T + bias in float32, then in y's dtype (or dtype, or x's dtype); written into y where given.
    activation is None and skip_reduce is False, by the operator's supports.
    """

    criteria = CRITERIA

    def run(
        self,
        x: torch.Tensor,
        w: torch.Tensor,
        bias: torch.Tensor | None = None,
        dtype: torch.dtype | None = torch.bfloat16,
        y: torch.Tensor | None = None,
        config: str | None = None,
        activation: str | None = None,
        skip_reduce: bool | None = False,
        kernel_type: str = "bandwidth_bound",
        persistent: bool = False,
    ) -> torch.Tensor:
        result = x.float() @ w.float().T
        if bias is not None:
            result += bias.float()
        out_dtype = y.dtype if y is not None else (x.dtype if dtype is None else dtype)
        result = result.to(out_dtype)
        return result if y is None else y.copy_(result)
