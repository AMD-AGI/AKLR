# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What sglang 1.0.0 runs for MiniMax-M3's index head on gfx950: flash_decode_with_topk_idx (its Triton score
kernel over the fp8 index K, then the JIT radix top-k) and flash_prefill_with_topk_index (with page size 1 its
score-only Triton kernel into a -inf filled [rows, blocks] buffer, then its bitonic top-k), each called as
minimax_sparse_decode and minimax_sparse_prefill call them."""

from aklr.core.contract.baseline import OpBaseline

__all__ = ["MinimaxDecodeIndexTopkBaseline", "MinimaxPrefillIndexTopkBaseline"]

# the last prefill call's offsets and its longest request's new tokens
_HOST = {}

_INDEX = dict(
    sink=None,
    v_cache=None,
    topk=16,
    init_blocks=0,
    local_blocks=1,
    sm_scale=None,
    score_type="max",
    disable_index_value=True,
    page_size=1,
)


def _longest_request(cu_seqlens):
    """The most new tokens of a request. The backend has it on the host before the step, so no timed call copies
    it: it is read when a call brings offsets the call before did not (another tensor, or the same one written
    since, where torch counts its writes), which a timed call, repeating the inputs of the call that warmed it,
    does not. A CUDA graph capture cannot read it."""
    import torch

    version = None if cu_seqlens.is_inference() else cu_seqlens._version
    if _HOST.get("offsets") is not cu_seqlens or _HOST["version"] != version:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("the batch's longest request is read before a CUDA graph capture, not in it")
        _HOST.update(offsets=cu_seqlens, version=version, longest=int(cu_seqlens.diff().max()))
    return _HOST["longest"]


class MinimaxDecodeIndexTopkBaseline(OpBaseline):
    def baseline(self, *, q, k_cache, req_to_token, seq_lens, slot_ids, out):
        """flash_decode_with_topk_idx with max_seqlen the table's width (sglang's graphs pass the context length,
        no less)."""
        from sglang.kernels.ops.attention.minimax_sparse.decode.flash_with_topk_idx import (
            flash_decode_with_topk_idx,
        )

        _, topk_idx, _ = flash_decode_with_topk_idx(
            q=q,
            k_cache=k_cache,
            req_to_token=req_to_token,
            seq_lens=seq_lens,
            max_seqlen=req_to_token.shape[1],
            slot_ids=slot_ids,
            block_size=128,
            use_dense_main_attn=False,
            **_INDEX,
        )
        return {"out": topk_idx}


class MinimaxPrefillIndexTopkBaseline(OpBaseline):
    def baseline(self, *, q, k_cache, req_to_token, slot_ids, cu_seqlens, seq_lens, prefix_lens, out):
        """flash_prefill_with_topk_index with sglang's sizes: max_seqlen_k the table's width, max_seqlen_q the
        longest request's new tokens."""
        from sglang.kernels.ops.attention.minimax_sparse.prefill.flash_with_topk_idx import (
            flash_prefill_with_topk_index,
        )

        tokens, max_q = q.shape[0], _longest_request(cu_seqlens)
        _, topk_idx = flash_prefill_with_topk_index(
            q=q,
            k_cache=k_cache,
            req_to_token=req_to_token,
            slot_ids=slot_ids,
            cu_seqlens=cu_seqlens,
            seq_lens=seq_lens,
            prefix_lens=prefix_lens,
            max_seqlen_q=max_q,
            max_seqlen_k=req_to_token.shape[1],
            block_size_q=1,
            block_size_k=128,
            cu_seqblocks_q=cu_seqlens,
            max_seqblock_q=max_q,
            all_seqblock_q=tokens,
            **_INDEX,
        )
        return {"out": topk_idx}
