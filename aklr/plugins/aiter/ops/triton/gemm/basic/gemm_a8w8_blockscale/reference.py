# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.operator import Reference
from aklr.core.operator.criteria import BF16_TOLERANCE, FP16_TOLERANCE, Criterion

CRITERIA: dict[str, dict[torch.dtype, Criterion]] = {
    "y": {torch.bfloat16: BF16_TOLERANCE, torch.float16: FP16_TOLERANCE}
}


def scaled_gemm(
    x: torch.Tensor, w: torch.Tensor, x_scale: torch.Tensor, w_scale: torch.Tensor, dtype: torch.dtype
) -> torch.Tensor:
    """(x * x_scale) @ (w * w_scale).T in float32, then in dtype: x_scale per 1 x 128 block of x,
    w_scale per 128 x 128 block of w (row-major w).
    """
    k = x.shape[1]
    n = w.shape[0]
    x_scale = x_scale.float().repeat_interleave(128, 1)[:, :k]
    w_scale = w_scale.float().repeat_interleave(128, 0).repeat_interleave(128, 1)[:n, :k]
    return ((x.float() * x_scale) @ (w.float() * w_scale).T).to(dtype)


class GemmA8W8BlockscaleOutReference(Reference):
    """scaled_gemm, written into y where given. skip_reduce is False, by the operator's supports."""

    criteria = CRITERIA

    def run(
        self,
        x: torch.Tensor,
        w: torch.Tensor,
        x_scale: torch.Tensor,
        w_scale: torch.Tensor,
        dtype: torch.dtype | None = torch.bfloat16,
        y: torch.Tensor | None = None,
        config: dict | None = None,
        skip_reduce: bool | None = False,
        kernel_type: str = "bandwidth_bound",
    ) -> torch.Tensor:
        out_dtype = y.dtype if y is not None else (torch.bfloat16 if dtype is None else dtype)
        result = scaled_gemm(x, w, x_scale, w_scale, out_dtype)
        return result if y is None else y.copy_(result)
