# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.operator import Reference
from aklr.core.operator.criteria import BF16_TOLERANCE, FP16_TOLERANCE, Criterion

CRITERIA: dict[str, dict[torch.dtype, Criterion]] = {
    "out": {torch.bfloat16: BF16_TOLERANCE, torch.float16: FP16_TOLERANCE}
}


def unshuffle(w: torch.Tensor) -> torch.Tensor:
    """The inverse of shuffle_weight(w, layout=(16, 16)) for a one-byte dtype."""
    n, k = w.shape
    return w.view(n // 16, k // 32, 2, 16, 16).permute(0, 3, 1, 2, 4).reshape(n, k)


def scaled_gemm(
    XQ: torch.Tensor, WQ: torch.Tensor, x_scale: torch.Tensor, w_scale: torch.Tensor, dtype: torch.dtype
) -> torch.Tensor:
    """(XQ * x_scale) @ (WQ * w_scale).T, both operands scaled and multiplied in float32, as aiter's test
    does: x_scale per 1 x 128 block of XQ, w_scale per 128 x 128 block of WQ (row-major WQ).
    """
    k = XQ.shape[1]
    n = WQ.shape[0]
    x_scale = x_scale.float().repeat_interleave(128, 1)[:, :k]
    w_scale = w_scale.float().repeat_interleave(128, 0).repeat_interleave(128, 1)[:n, :k]
    return ((XQ.float() * x_scale) @ (WQ.float() * w_scale).T).to(dtype)


class GemmA8W8BlockscaleBpreshuffleReference(Reference):
    """WQ unshuffled and x_scale read column-major, then scaled_gemm."""

    criteria = CRITERIA

    def run(
        self,
        XQ: torch.Tensor,
        WQ: torch.Tensor,
        x_scale: torch.Tensor,
        w_scale: torch.Tensor,
        dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        # x_scale's bytes are column-major, whatever its strides
        x_scale = x_scale.as_strided(x_scale.shape, (1, XQ.shape[0]))
        return scaled_gemm(XQ, unshuffle(WQ), x_scale, w_scale, dtype)


class GemmA8W8BlockscaleReference(Reference):
    """scaled_gemm, x_scale read through its strides. isBpreshuffled is False, by the definition; split_k
    changes how aiter computes out, not what out is.
    """

    criteria = CRITERIA

    def run(
        self,
        XQ: torch.Tensor,
        WQ: torch.Tensor,
        x_scale: torch.Tensor,
        w_scale: torch.Tensor,
        dtype: torch.dtype = torch.bfloat16,
        isBpreshuffled: bool = False,
        split_k: int | None = None,
    ) -> torch.Tensor:
        return scaled_gemm(XQ, WQ, x_scale, w_scale, dtype)


class GemmA8W8BpreshuffleReference(Reference):
    """(XQ @ unshuffle(WQ).T) * x_scale * w_scale.T in float32, then in dtype; bias is None by supports."""

    criteria = CRITERIA

    def run(
        self,
        XQ: torch.Tensor,
        WQ: torch.Tensor,
        x_scale: torch.Tensor,
        w_scale: torch.Tensor,
        bias: torch.Tensor | None = None,
        dtype: torch.dtype = torch.bfloat16,
        check: bool = False,
    ) -> torch.Tensor:
        result = (XQ.float() @ unshuffle(WQ).float().T) * x_scale.float() * w_scale.float().T
        return result.to(dtype)
