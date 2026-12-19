# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.sglang.hook import sglang_route
from aklr.plugins.sglang.layers.minimax_sparse_indexer.contract import (
    MINIMAX_DECODE_INDEX_TOPK,
    MINIMAX_PREFILL_INDEX_TOPK,
)

__all__ = ["minimax_decode_index_topk", "minimax_prefill_index_topk"]

_OPS = "sglang.kernels.ops.attention.minimax_sparse"
_BLOCK, _TOPK = 128, 16


@api(MINIMAX_DECODE_INDEX_TOPK)
def minimax_decode_index_topk(q, k_cache, req_to_token, seq_lens, slot_ids, out): ...


@api(MINIMAX_PREFILL_INDEX_TOPK)
def minimax_prefill_index_topk(
    q, k_cache, req_to_token, slot_ids, cu_seqlens, seq_lens, prefix_lens, out
): ...


def _indexes_like_m3(
    q, sink, k_cache, topk, init_blocks, local_blocks, sm_scale, score_type, disable_index_value
):
    """M3's index head as the ops hold it: one bf16 query head over an unscaled fp8 index K of one head, max
    scores of the top 16 blocks with the local block alone forced, no index value (a positive sm_scale ranks
    nothing)."""
    import torch

    return (
        disable_index_value
        and sink is None
        and score_type == "max"
        and topk == _TOPK
        and init_blocks == 0
        and local_blocks == 1
        and (sm_scale is None or sm_scale > 0)
        and isinstance(k_cache, torch.Tensor)
        and k_cache.dtype == torch.float8_e4m3fn
        and q.dtype == torch.bfloat16
        and q.dim() == 3
        and q.shape[1:] == (1, 128)
        and k_cache.shape[1:] == (1, 128)
    )


def _unit(scale):
    return scale is None or scale == 1.0


@sglang_route(f"{_OPS}.decode.flash_with_topk_idx.flash_decode_with_topk_idx", versions=("1.0.0",))
def _flash_decode_with_topk_idx(
    q,
    sink,
    k_cache,
    v_cache,
    req_to_token,
    seq_lens,
    max_seqlen,
    slot_ids,
    block_size,
    topk,
    init_blocks,
    local_blocks,
    sm_scale=None,
    score_type="max",
    disable_index_value=False,
    use_dense_main_attn=False,
    page_size=1,
    q_scale=None,
    k_scale=None,
    v_scale=None,
):
    """The index head's scores and top 16 as one op call: (None, [1, rows, 16] blocks, None), as sglang returns
    them. sglang's own call where it selects with its two-stage Triton top-k instead of the JIT radix one."""
    import torch
    from sglang.kernels.ops.attention.minimax_sparse.decode.flash_with_topk_idx import decode_topk_uses_jit

    if (
        not _indexes_like_m3(
            q, sink, k_cache, topk, init_blocks, local_blocks, sm_scale, score_type, disable_index_value
        )
        or use_dense_main_attn
        or block_size != _BLOCK
        or not (_unit(q_scale) and _unit(k_scale))
        or not decode_topk_uses_jit(-(-min(max_seqlen, req_to_token.shape[1]) // _BLOCK), topk)
    ):
        return FallbackReason.OUT_OF_CONTRACT
    result = minimax_decode_index_topk(
        q=q,
        k_cache=k_cache,
        req_to_token=req_to_token,
        seq_lens=seq_lens,
        slot_ids=slot_ids,
        out=q.new_empty((1, q.shape[0], _TOPK), dtype=torch.int32),
    )
    if isinstance(result, FallbackReason):
        return result
    return None, result, None


@sglang_route(f"{_OPS}.prefill.flash_with_topk_idx.flash_prefill_with_topk_index", versions=("1.0.0",))
def _flash_prefill_with_topk_index(
    q,
    k_cache,
    v_cache,
    sink,
    req_to_token,
    slot_ids,
    cu_seqlens,
    seq_lens,
    prefix_lens,
    max_seqlen_q,
    max_seqlen_k,
    block_size_q,
    block_size_k,
    topk,
    init_blocks=1,
    local_blocks=2,
    sm_scale=None,
    score_type="max",
    disable_index_value=False,
    cu_seqblocks_q=None,
    max_seqblock_q=None,
    all_seqblock_q=None,
    q_scale=None,
    k_scale=None,
    v_scale=None,
    page_size=1,
):
    """The index head's scores and top 16 for a query block of one token as one op call: (None, [1, rows, 16]
    blocks), as sglang returns them. sglang's own call for a paged cache (page size 128 and up), which gfx950
    scores with its fused index top-k."""
    import torch

    if (
        not _indexes_like_m3(
            q, sink, k_cache, topk, init_blocks, local_blocks, sm_scale, score_type, disable_index_value
        )
        or block_size_q != 1
        or block_size_k != _BLOCK
        or page_size != 1
        or all_seqblock_q not in (None, q.shape[0])
        or not (_unit(q_scale) and _unit(k_scale))
    ):
        return FallbackReason.OUT_OF_CONTRACT
    result = minimax_prefill_index_topk(
        q=q,
        k_cache=k_cache,
        req_to_token=req_to_token,
        slot_ids=slot_ids,
        cu_seqlens=cu_seqlens,
        seq_lens=seq_lens,
        prefix_lens=prefix_lens,
        out=q.new_empty((1, q.shape[0], _TOPK), dtype=torch.int32),
    )
    if isinstance(result, FallbackReason):
        return result
    return None, result
