# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.operator import EqualCriterion, Reference, ToleranceCriterion

# vLLM v0.35.0 tests/kernels/test_rocm_fp32_router_gemm.py:
# test_gate_linear_bf16_weight_uses_rocm_router_gemm checks bf16 GateLinear outputs, on the kernel and
# torch.mm paths, against linear(x.float(), weight.float()) at atol 5e-4 and rtol 0.
ROUTER_GEMM_TOLERANCE = ToleranceCriterion(atol=5e-4, rtol=0.0)


class GateLinearReference(Reference):
    """output = x @ weight.T, both read as float32 and multiplied in float32; no bias is returned. bias is
    None, out_dtype float32 and return_bias True, by the definition.
    """

    criteria = {
        "output": {torch.float32: ROUTER_GEMM_TOLERANCE},
        "output_bias": {torch.bfloat16: EqualCriterion()},
    }

    def run(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        out_dtype: torch.dtype,
        return_bias: bool,
    ) -> tuple[torch.Tensor, None]:
        return x.float() @ weight.float().T, None
