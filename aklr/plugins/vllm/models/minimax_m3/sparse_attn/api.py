# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.vllm.hook import vllm_route
from aklr.plugins.vllm.models.minimax_m3.sparse_attn.contract import MINIMAX_M3_SPARSE_ATTN

__all__ = ["minimax_m3_sparse_attn"]


@api(MINIMAX_M3_SPARSE_ATTN)
def minimax_m3_sparse_attn(
    q,
    kv_cache,
    topk_indices,
    block_table,
    cu_seqlens,
    seq_lens,
    k_scale,
    v_scale,
    sm_scale=128**-0.5,
    max_query_len=1,
    output=None,
): ...


@vllm_route(
    "vllm.models.minimax_m3.common.sparse_attention.MiniMaxM3SparseTritonImpl.forward",
    "vllm.models.minimax_m3.common.sparse_attention.minimax_m3_sparse_attn",
    versions=("0.34.0", "0.35.0"),
)
def _sparse_attn(
    q,
    kv_cache,
    topk_idx,
    block_table,
    cu_seqlens_q,
    seq_lens,
    prefix_lens,
    max_query_len,
    num_kv_heads,
    sm_scale,
    output,
    k_scale=None,
    v_scale=None,
):
    """The prefill rows' block-sparse attention, written into ``output`` as vLLM's kernel writes it. vLLM's
    prefix_lens are seq_lens less the query rows (its context_lens), which the op reads from seq_lens."""
    # a bf16 cache, or per-token scales, no contract states
    if k_scale is None or v_scale is None or k_scale.numel() != 1 or v_scale.numel() != 1:
        return FallbackReason.OUT_OF_CONTRACT
    if kv_cache.shape[1] != num_kv_heads:
        return FallbackReason.OUT_OF_CONTRACT
    attended = minimax_m3_sparse_attn(
        q,
        kv_cache,
        topk_idx,
        block_table,
        cu_seqlens_q,
        seq_lens,
        k_scale.reshape(1),
        v_scale.reshape(1),
        sm_scale=sm_scale,
        max_query_len=max_query_len,
        output=output,
    )
    if isinstance(attended, FallbackReason):
        return attended
    return None
