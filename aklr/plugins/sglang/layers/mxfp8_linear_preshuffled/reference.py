# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""mxfp8_linear_preshuffled from its arithmetic."""

import torch

from aklr.core.contract.reference import OpReference
from aklr.core.contract.semantics import to_float32

__all__ = ["Mxfp8LinearPreshuffledReference"]


class Mxfp8LinearPreshuffledReference(OpReference):
    def reference(self, *, x, x_scale, w, w_scale, out=None, **_):
        """The weight row-major, as the reference takes every tensor. Both operands dequantized exactly in
        float32 (an fp8 e4m3 value times a power of two): x by its scale per 1 x 32, w by its scale per
        32 x 32 block (the last block of rows may be partial); their product in float32, rounded once to
        bf16."""
        a = to_float32(x, "float8_e4m3fn")
        b = to_float32(w, "float8_e4m3fn")
        rows, columns = b.shape
        a_scale = to_float32(x_scale, "float8_e8m0").unsqueeze(-1)
        a = (a.reshape(a.shape[0], -1, 32) * a_scale).reshape(a.shape)
        b_scale = to_float32(w_scale, "float8_e8m0").repeat_interleave(32, dim=0)[:rows].unsqueeze(-1)
        b = (b.reshape(rows, -1, 32) * b_scale).reshape(rows, columns)
        return {"out": (a @ b.T).to(torch.bfloat16)}
