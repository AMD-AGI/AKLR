# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""mxfp8_bf16_linear from its arithmetic."""

import torch

from aklr.core.contract.reference import OpReference
from aklr.core.contract.semantics import to_float32

__all__ = ["Mxfp8Bf16LinearReference"]


class Mxfp8Bf16LinearReference(OpReference):
    def reference(self, *, x, weight, weight_scale, **_):
        """x quantized per 32 columns: the scale is the smallest power of two >= amax / 448 (amax floored
        at 1e-30, its e8m0 exponent clamped to [0, 254]), the codes x / scale clamped to +-448 and rounded
        to e4m3. Both operands dequantized to float32, their product in float32, rounded to bf16."""
        rows, width = x.shape
        groups = x.float().reshape(rows, width // 32, 32)
        amax = groups.abs().amax(-1).clamp_min(1e-30)
        # ceil(log2(amax / 448)) + 127, exactly: the float32 quotient's biased exponent, one up past a
        # power of two
        bits = (amax / 448.0).contiguous().view(torch.int32)
        exponent = (((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(torch.int32)).clamp(0, 254)
        scale = torch.exp2(exponent.float() - 127.0).unsqueeze(-1)
        codes = (groups / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
        x_q = (codes * scale).reshape(rows, width)
        columns = weight.shape[0]
        w_scale = to_float32(weight_scale, "float8_e8m0").unsqueeze(-1)
        w = (weight.float().reshape(columns, width // 32, 32) * w_scale).reshape(columns, width)
        return {"out": (x_q @ w.T).to(torch.bfloat16)}
