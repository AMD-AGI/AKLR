# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.operator import EqualCriterion, Reference
from aklr.core.operator.criteria import FP32_TOLERANCE


class GateLinearReference(Reference):
    """output = x @ weight.T, both read as float32 and multiplied in float32; no bias is returned. bias is
    None, out_dtype float32 and return_bias True, by the definition.
    """

    criteria = {"output": {torch.float32: FP32_TOLERANCE}, "output_bias": {torch.bfloat16: EqualCriterion()}}

    def run(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        out_dtype: torch.dtype,
        return_bias: bool,
    ) -> tuple[torch.Tensor, None]:
        return x.float() @ weight.float().T, None
