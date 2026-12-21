# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Baseline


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
