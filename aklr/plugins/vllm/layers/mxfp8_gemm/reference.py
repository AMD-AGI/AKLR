# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""What mxfp8_gemm's contract says, in torch, in float32: both operands dequantized by their e8m0 scale per 32
values along k, multiplied, rounded to the output's dtype."""

from aklr.core.contract.reference import OpReference
from aklr.core.contract.semantics import to_float32

__all__ = ["Mxfp8GemmReference"]


def _mxfp8(x, scale):
    """An MXFP8 operand in float32, dequantized by its e8m0 scale per 32 values along k."""
    return x.float() * to_float32(scale, "float8_e8m0").repeat_interleave(32, dim=-1)


class Mxfp8GemmReference(OpReference):
    def reference(self, *, a, a_scale, b, b_scale, out_dtype, **_):
        """``(a * a_scale) @ (b * b_scale).T``."""
        return {"out": (_mxfp8(a, a_scale) @ _mxfp8(b, b_scale).mT).to(out_dtype)}
