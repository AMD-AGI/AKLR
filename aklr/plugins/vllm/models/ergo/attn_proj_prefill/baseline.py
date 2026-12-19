# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What vLLM's Ergo path runs for the same rows: its stock GEMM (``rocm_unquantized_gemm``; under the daily recipe
AITER's tuned GEMM), for the wo after unpacking the weight it packed at load into a scratch (``_unpacked``)."""

from aklr.core.contract.baseline import OpBaseline

__all__ = ["ErgoAttnProjPrefillBaseline"]


class ErgoAttnProjPrefillBaseline(OpBaseline):
    def baseline(self, *, x, weight, storage="row_major", out=None):
        """The stock GEMM on the row-major weight; the packed wo unpacked first, as vLLM does every call."""
        from aiter.tuned_gemm import tgemm

        if storage == "ergo_vllm":
            import torch
            from amd_kernels.gemm.bf16_skinny_common import unpack_weight

            weight = unpack_weight(weight, torch.empty_like(weight))
        return {"out": tgemm.mm(x, weight)}
