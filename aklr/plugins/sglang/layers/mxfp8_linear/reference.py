# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.contract.reference import OpReference
from aklr.core.contract.semantics import to_float32

__all__ = ["Mxfp8LinearReference"]


class Mxfp8LinearReference(OpReference):
    def reference(self, *, x, x_scale, w, w_scale, out=None, **_):
        """Both operands dequantized exactly in float32 (an fp8 e4m3 value times a power of two), x by its
        scale per 1 x 32, w by its scale per 32 x 32 block; their product in float32, rounded once to bf16."""
        a = to_float32(x, "float8_e4m3fn")
        b = to_float32(w, "float8_e4m3fn")
        sa = to_float32(x_scale, "float8_e8m0")
        sb = to_float32(w_scale, "float8_e8m0")
        a = (a.view(a.shape[0], -1, 32) * sa.unsqueeze(-1)).view(a.shape)
        sb = sb.repeat_interleave(32, dim=0)[: b.shape[0]]
        b = (b.view(b.shape[0], -1, 32) * sb.unsqueeze(-1)).view(b.shape)
        return {"out": (a @ b.T).to(torch.bfloat16)}
