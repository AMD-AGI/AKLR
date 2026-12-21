# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.operator import Reference
from aklr.core.operator.criteria import BF16_TOLERANCE, FP16_TOLERANCE, FP32_TOLERANCE, Criterion

# a float32 out is the float32 sum itself, as vLLM's gate_linear's
CRITERIA: dict[str, dict[torch.dtype, Criterion]] = {
    "out": {torch.bfloat16: BF16_TOLERANCE, torch.float16: FP16_TOLERANCE, torch.float32: FP32_TOLERANCE}
}


class GemmA16W16Reference(Reference):
    """A @ B.T + bias in float32, then in out's dtype; written into out where one is given, which is
    then what it returns. The scales are None, by the operator's supports.
    """

    criteria = CRITERIA

    def run(
        self,
        A: torch.Tensor,
        B: torch.Tensor,
        bias: torch.Tensor | None = None,
        otype: torch.dtype | None = None,
        scale_a: torch.Tensor | None = None,
        scale_b: torch.Tensor | None = None,
        scale_c: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        result = A.float() @ B.float().T
        if bias is not None:
            result += bias.float()
        result = result.to(A.dtype if otype is None else otype)
        return result if out is None else out.copy_(result)
