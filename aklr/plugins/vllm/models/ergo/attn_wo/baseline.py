# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What vLLM's Ergo path runs for the same rows (models/ergo/amd, route attn_wo_skinny, single weights):
amd_kernels' skinny GEMM on the weight packed at load, before the all-reduce. The image of Ergo ships amd_kernels;
AKLR's CI image has none."""

from aklr.core.contract.baseline import OpBaseline

__all__ = ["ErgoAttnWoBaseline"]


class ErgoAttnWoBaseline(OpBaseline):
    def baseline(self, *, x, weight, storage="row_major", out=None):
        """amd_kernels' launch on the packed weight vLLM holds."""
        from amd_kernels.gemm.bf16_skinny_common import bf16_linear

        if storage != "ergo_vllm":
            raise NotImplementedError("vLLM's Ergo path holds wo packed")
        return {"out": bf16_linear(x, weight)}
