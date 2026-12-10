# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""What bf16x3_router_gemm's contract says, in torch, in float64: the terms summed into the weight, the GEMM,
rounded to float32."""

import torch

from aklr.core.contract.reference import OpReference

__all__ = ["Bf16x3RouterGemmReference"]


class Bf16x3RouterGemmReference(OpReference):
    def reference(self, *, x, weight_split, **_):
        """``x @ weight_split.sum(0).T``."""
        weight = weight_split.double().sum(dim=0)
        return {"out": (x.double() @ weight.T).to(torch.float32)}
