# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""kimi_k3_fp8_linear from its arithmetic."""

from aklr.core.contract.reference import OpReference

__all__ = ["KimiK3Fp8LinearReference"]


class KimiK3Fp8LinearReference(OpReference):
    def reference(self, *, x, weight, weight_scale, out_dtype, **_):
        """The dequantized weight and the products in float32, rounded once to out_dtype."""
        w = weight.float() * weight_scale.float()[:, None]
        return {"out": (x.float() @ w.T).to(out_dtype)}
