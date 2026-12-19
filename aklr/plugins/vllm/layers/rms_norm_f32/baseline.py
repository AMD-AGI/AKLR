# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What vLLM's RMSNorm runs for fp32 rows without a residual: ``ir.ops.rms_norm`` (``RMSNorm.forward_native``)."""

from aklr.core.contract.baseline import OpBaseline

__all__ = ["RmsNormF32Baseline"]


class RmsNormF32Baseline(OpBaseline):
    def baseline(self, *, x, weight, eps, out=None):
        """vLLM's IR op on the call, as RMSNorm.forward_native passes it."""
        from vllm import ir

        return {"out": ir.ops.rms_norm(x, weight, eps, None)}
