# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Baseline


class _ScaledGemmBaseline(Baseline):
    """The rates either gemm is measured in besides its time: TFLOPS, and GB/s read and written."""

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        m, k = inputs["XQ"].shape
        n = inputs["WQ"].shape[0]
        read = sum(inputs[name].nbytes for name in ("XQ", "WQ", "x_scale", "w_scale"))
        written = m * n * inputs["dtype"].itemsize
        return {"TFLOPS": 2 * m * n * k / ms / 1e9, "GB/s": (read + written) / ms / 1e6}


class GemmA8W8BlockscaleBpreshuffleBaseline(_ScaledGemmBaseline):
    """aiter's gemm_a8w8_blockscale_bpreshuffle, as sglang and vLLM call it."""

    def run(
        self,
        XQ: torch.Tensor,
        WQ: torch.Tensor,
        x_scale: torch.Tensor,
        w_scale: torch.Tensor,
        dtype: torch.dtype = torch.bfloat16,
    ) -> torch.Tensor:
        from aiter import gemm_a8w8_blockscale_bpreshuffle  # on use: AKLR also loads without aiter

        return gemm_a8w8_blockscale_bpreshuffle(XQ, WQ, x_scale, w_scale, dtype)


class GemmA8W8BlockscaleBaseline(_ScaledGemmBaseline):
    """aiter's gemm_a8w8_blockscale, as vLLM calls it."""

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
        from aiter import gemm_a8w8_blockscale  # on use: AKLR also loads without aiter

        return gemm_a8w8_blockscale(XQ, WQ, x_scale, w_scale, dtype, isBpreshuffled, split_k)


class GemmA8W8BpreshuffleBaseline(_ScaledGemmBaseline):
    """aiter's gemm_a8w8_bpreshuffle (per-token/per-channel fp8 GEMM on preshuffled weights)."""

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
        from aiter import gemm_a8w8_bpreshuffle  # on use: AKLR also loads without aiter

        return gemm_a8w8_bpreshuffle(XQ, WQ, x_scale, w_scale, bias, dtype, check)
