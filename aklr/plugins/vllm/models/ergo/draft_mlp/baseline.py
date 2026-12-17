# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What vLLM runs on ROCm for the same rows with its own kernels: ``post_attention_layernorm``
(AITER's fused add + RMSNorm), ``gate_up_proj`` and ``down_proj`` (``rocm_unquantized_gemm``:
hipBLASLt or its skinny kernels by the rows) and ``SiluAndMul`` (vLLM's ``silu_and_mul``; served,
Inductor fuses it into one kernel of the same work)."""

import torch

from aklr.core.contract.baseline import OpBaseline

__all__ = ["ErgoDraftMlpBaseline"]


class ErgoDraftMlpBaseline(OpBaseline):
    def baseline(self, *, branch, residual, norm_weight, gate_up_weight, down_weight, eps=1e-12, **_):
        """vLLM's launches for these rows."""
        from vllm._aiter_ops import rocm_aiter_ops

        x, _ = rocm_aiter_ops.rms_norm2d_with_add(branch, residual, norm_weight, eps)
        gate_up = torch.ops.vllm.rocm_unquantized_gemm(x, gate_up_weight, None)
        h = torch.empty((gate_up.shape[0], gate_up.shape[1] // 2), dtype=gate_up.dtype, device=gate_up.device)
        torch.ops._C.silu_and_mul(h, gate_up)
        torch.ops.vllm.rocm_unquantized_gemm(h, down_weight, None)
        return {}
