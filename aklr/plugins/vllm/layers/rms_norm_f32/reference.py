# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""An fp32 RMSNorm, from its math."""

import torch

from aklr.core.contract.reference import OpReference

__all__ = ["RmsNormF32Reference"]


class RmsNormF32Reference(OpReference):
    def reference(self, *, x, weight, eps, **_):
        """In fp64, rounded once to fp32."""
        xd = x.double()
        return {"out": (xd * torch.rsqrt(xd.pow(2).mean(-1, keepdim=True) + eps) * weight.double()).float()}
