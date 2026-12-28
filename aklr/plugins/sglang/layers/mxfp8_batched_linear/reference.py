# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""mxfp8_batched_linear from its arithmetic."""

import torch

from aklr.core.contract.reference import OpReference
from aklr.core.contract.semantics import to_float32

__all__ = ["Mxfp8BatchedLinearReference"]


class Mxfp8BatchedLinearReference(OpReference):
    def reference(self, *, x, x_scale, w, w_scale, out=None, **_):
        """The weights row-major, as the reference takes every tensor. Both operands dequantized exactly in
        float32 (an fp8 e4m3 value times a power of two): x by its scale per 1 x 32 of each group, each group's
        w by its scale per 32 x 32 block; each group's product in float32, rounded once to bf16."""
        a = to_float32(x, "float8_e4m3fn")
        b = to_float32(w, "float8_e4m3fn")
        rows, groups, k = a.shape
        n = b.shape[1]
        a = (a.reshape(rows, groups, -1, 32) * to_float32(x_scale, "float8_e8m0").unsqueeze(-1)).reshape(
            a.shape
        )
        b_scale = to_float32(w_scale, "float8_e8m0").repeat_interleave(32, dim=1).unsqueeze(-1)
        b = (b.reshape(groups, n, -1, 32) * b_scale).reshape(groups, n, k)
        return {"out": torch.einsum("mgk,gnk->mgn", a, b).to(torch.bfloat16)}
