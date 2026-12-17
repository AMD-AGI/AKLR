# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What vLLM runs on ROCm for the same rows with its own kernels, eagerly: ``input_layernorm`` (AITER's
fused add + RMSNorm), ``qkv_proj`` (``rocm_unquantized_gemm``: hipBLASLt or its skinny kernels by the rows),
``q_norm`` / ``k_norm`` (AITER's RMSNorm on the heads) and ``rotary_emb`` (vLLM's ``rotary_embedding``),
then TRITON_ATTN's ``reshape_and_cache_flash``. Served, Inductor fuses the head norms and RoPE into two
kernels: the eager path here launches four for them."""

import torch

from aklr.core.contract.baseline import OpBaseline

__all__ = ["ErgoDraftFrontBaseline"]


class ErgoDraftFrontBaseline(OpBaseline):
    def baseline(
        self, *, branch, residual, norm_weight, qkv_weight, q_norm_weight, k_norm_weight, cos_sin_cache,
        positions, slot_mapping, kv_cache, eps=1e-12, **_,
    ):  # fmt: skip
        """vLLM's launches for these rows."""
        from vllm import _custom_ops as ops
        from vllm._aiter_ops import rocm_aiter_ops
        from vllm.v1.attention.ops.triton_reshape_and_cache_flash import triton_reshape_and_cache_flash

        d = q_norm_weight.shape[0]
        kv_heads = kv_cache.shape[1]
        x, _ = rocm_aiter_ops.rms_norm2d_with_add(branch, residual, norm_weight, eps)
        qkv = torch.ops.vllm.rocm_unquantized_gemm(x, qkv_weight, None)
        q, k, v = qkv.split([qkv.shape[1] - 2 * kv_heads * d, kv_heads * d, kv_heads * d], dim=-1)
        q = rocm_aiter_ops.rms_norm(q.reshape(-1, d), q_norm_weight, eps).view(q.shape[0], -1)
        k = rocm_aiter_ops.rms_norm(k.reshape(-1, d), k_norm_weight, eps).view(k.shape[0], -1)
        ops.rotary_embedding(positions, q, k, d, cos_sin_cache, True)
        key_cache, value_cache = kv_cache.transpose(1, 2).split(d, dim=-1)
        triton_reshape_and_cache_flash(
            k.view(-1, kv_heads, d), v.view(-1, kv_heads, d), key_cache, value_cache, slot_mapping, "auto",
            torch.ones((), device=k.device), torch.ones((), device=k.device),
        )  # fmt: skip
        return {}
