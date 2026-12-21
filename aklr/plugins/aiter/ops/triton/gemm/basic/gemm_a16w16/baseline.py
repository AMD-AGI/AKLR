# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Baseline


class GemmA16W16ActivationBaseline(Baseline):
    """aiter's triton gemm_a16w16_ (op gemm_a16w16_activation)."""

    def run(
        self,
        x: torch.Tensor,
        w: torch.Tensor,
        bias: torch.Tensor | None = None,
        dtype: torch.dtype | None = torch.bfloat16,
        y: torch.Tensor | None = None,
        config: str | None = None,
        activation: str | None = None,
        skip_reduce: bool | None = False,
        kernel_type: str = "bandwidth_bound",
        persistent: bool = False,
    ) -> torch.Tensor:
        # on use: AKLR also loads without aiter
        from aiter.ops.triton.gemm.basic.gemm_a16w16 import gemm_a16w16_

        return gemm_a16w16_(
            x, w, bias, dtype, y, config, activation, skip_reduce, kernel_type, None, persistent
        )

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        m, k = inputs["x"].shape
        n = inputs["w"].shape[0]
        read = sum(inputs[name].nbytes for name in ("x", "w", "bias") if inputs[name] is not None)
        y, dtype = inputs["y"], inputs["dtype"]
        out_dtype = y.dtype if y is not None else (inputs["x"].dtype if dtype is None else dtype)
        written = m * n * out_dtype.itemsize
        return {"TFLOPS": 2 * m * n * k / ms / 1e9, "GB/s": (read + written) / ms / 1e6}
