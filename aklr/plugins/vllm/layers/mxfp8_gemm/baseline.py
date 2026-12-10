# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""What vLLM 0.34.0 runs on gfx950 (``_mxfp8_dot_scaled_gemm``, ``kernels/linear/mxfp8/rocm_native.py``): its
``tl.dot_scaled`` kernel, one launch, with the tile its selection picks for the call's m, n and k (copied in
``_triton``, so the baseline runs without vLLM)."""

from aklr.core.contract.baseline import OpBaseline

__all__ = ["Mxfp8GemmBaseline"]


class Mxfp8GemmBaseline(OpBaseline):
    def baseline(self, *, a, a_scale, b, b_scale, out_dtype=None, out=None):
        """vLLM allocates the output, then launches."""
        import torch

        from aklr.plugins.vllm.layers.mxfp8_gemm._triton import mxfp8_dot_scaled_gemm

        if out is None:
            out = torch.empty((a.shape[0], b.shape[0]), dtype=out_dtype or torch.bfloat16, device=a.device)
        return {"out": mxfp8_dot_scaled_gemm(a, a_scale, b, b_scale, out)}
