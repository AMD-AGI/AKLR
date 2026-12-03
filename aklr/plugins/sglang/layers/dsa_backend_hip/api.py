# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import torch

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.sglang.hook import sglang_route
from aklr.plugins.sglang.layers.dsa_backend_hip.contract import DSA_SPARSE_MLA_FP8_DS_PREFILL, KV_ROW_BYTES

__all__ = ["dsa_sparse_mla_fp8_ds_prefill"]


@api(DSA_SPARSE_MLA_FP8_DS_PREFILL)
def dsa_sparse_mla_fp8_ds_prefill(q, kv_cache, indices, sm_scale=192**-0.5, output=None, lse=None): ...


def _query(q_nope, q_rope):
    """The one dense [tokens, heads, 576] query q_nope and q_rope are views of, as sglang slices them; None for
    any other pair (the op would need a copy that sglang's kernel does not make)."""
    tokens, heads, _ = q_nope.shape
    whole = (heads * 576, 576, 1)
    if (
        q_nope.dtype != q_rope.dtype
        or q_rope.shape != (tokens, heads, 64)
        or q_nope.stride() != whole
        or q_rope.stride() != whole
        or q_rope.untyped_storage().data_ptr() != q_nope.untyped_storage().data_ptr()
        or q_rope.data_ptr() != q_nope.data_ptr() + 512 * q_nope.element_size()
    ):
        return None
    return q_nope.as_strided((tokens, heads, 576), whole)


# sglang's own gfx950 kernel (python/sglang/kernels/jit/csrc/attention/sparse_mla_prefill_gfx950.cuh);
# triton_sparse_mla_fwd imports it at each call, once supports_sparse_mla_prefill_gfx950 holds
@sglang_route(
    "sglang.kernels.ops.attention.dsa.sparse_mla_prefill_gfx950.sparse_mla_prefill_gfx950",
    versions=("0.5.24.dev809",),
)
def _sparse_mla_prefill_gfx950(q_nope, q_rope, kv, indices, sm_scale, d_v=512, return_lse=False, stages=2):
    """One op call, as the target's own wrapper hands its kernel the call: q_nope and q_rope as the views of one
    [tokens, heads, 576] query they are, the pool as [slots, 656] bytes, the indices as [tokens, topk] int32;
    ([1, tokens, heads, 512] bf16[, lse]) as the target returns them. sglang calls it only where
    supports_sparse_mla_prefill_gfx950 holds (656-byte rows, bf16 q, at most 16 heads). The pipeline depth
    (stages) is the target's own choice, not the op's."""
    q = _query(q_nope, q_rope)
    if d_v != 512 or q is None:
        return FallbackReason.OUT_OF_CONTRACT
    rows = indices.squeeze(1) if indices.dim() == 3 else indices
    if rows.dtype != torch.int32 or not rows.is_contiguous():
        return FallbackReason.OUT_OF_CONTRACT
    result = dsa_sparse_mla_fp8_ds_prefill(
        q=q,
        kv_cache=kv.view(torch.uint8).reshape(kv.shape[0], KV_ROW_BYTES),
        indices=rows,
        sm_scale=float(sm_scale),
    )
    if isinstance(result, FallbackReason):
        return result
    output, token_lse = result
    return (output.unsqueeze(0), token_lse) if return_lse else output.unsqueeze(0)
