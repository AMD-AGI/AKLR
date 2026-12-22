# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Baseline


class GemmA8W8BlockscaleOutBaseline(Baseline):
    """aiter's triton gemm_a8w8_blockscale (op gemm_a8w8_blockscale_out)."""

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
        # on use: AKLR also loads without aiter
        from aiter.ops.triton.gemm.basic.gemm_a8w8_blockscale import gemm_a8w8_blockscale

        return gemm_a8w8_blockscale(x, w, x_scale, w_scale, dtype, y, config, skip_reduce, kernel_type, None)

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        m, k = inputs["x"].shape
        n = inputs["w"].shape[0]
        read = sum(inputs[name].nbytes for name in ("x", "w", "x_scale", "w_scale"))
        y, dtype = inputs["y"], inputs["dtype"]
        out_dtype = y.dtype if y is not None else (torch.bfloat16 if dtype is None else dtype)
        written = m * n * out_dtype.itemsize
        return {"TFLOPS": 2 * m * n * k / ms / 1e9, "GB/s": (read + written) / ms / 1e6}
