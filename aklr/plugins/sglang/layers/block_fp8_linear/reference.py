# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.contract.reference import OpReference
from aklr.core.contract.semantics import to_float32

__all__ = ["BlockFp8LinearReference"]


class BlockFp8LinearReference(OpReference):
    def reference(self, *, x, w, w_scale, out=None, **_):
        """x quantized per 1 x 128 to fp8 e4m3 (scale = max(amax, 1e-10) / 448, codes rounded to nearest even),
        both operands dequantized exactly in float32, w by its scale per 128 x 128 block (fp32, or e8m0
        bytes); their product in float32, rounded once to bf16."""
        m, k = x.shape
        n = w.shape[0]
        a = x.float().view(m, k // 128, 128)
        scale = a.abs().amax(dim=-1, keepdim=True).clamp_min(1e-10) / 448.0
        a = ((a / scale).to(torch.float8_e4m3fn).float() * scale).view(m, k)
        e8m0 = w_scale.dtype in (torch.float8_e8m0fnu, torch.uint8)
        sb = to_float32(w_scale, "float8_e8m0" if e8m0 else "float32")
        sb = sb.repeat_interleave(128, dim=0)[:n].repeat_interleave(128, dim=1)[:, :k]
        return {"out": (a @ (w.float() * sb).T).to(torch.bfloat16)}
