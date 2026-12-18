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


class GemmA16W16Baseline(Baseline):
    """aiter's 16-bit GEMM as the engines call it, tgemm.mm, which picks among aiter's kernels by the
    sizes. Measured in TFLOPS and in GB/s read and written besides its time.
    """

    def run(
        self,
        A: torch.Tensor,
        B: torch.Tensor,
        bias: torch.Tensor | None = None,
        otype: torch.dtype | None = None,
        scale_a: torch.Tensor | None = None,
        scale_b: torch.Tensor | None = None,
        scale_c: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        from aiter.tuned_gemm import tgemm  # on use: AKLR also loads without aiter

        return tgemm.mm(A, B, bias, otype, scale_a, scale_b, scale_c, out)

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        m, k = inputs["A"].shape
        n = inputs["B"].shape[0]
        read = sum(inputs[name].nbytes for name in ("A", "B", "bias") if inputs[name] is not None)
        otype = inputs["otype"]
        written = m * n * (inputs["A"].element_size() if otype is None else otype.itemsize)
        return {"TFLOPS": 2 * m * n * k / ms / 1e9, "GB/s": (read + written) / ms / 1e6}
