# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What vLLM 0.34.0 runs for MiniMax-M3's MSA attention on ROCm with the AITER attend and the MSA indexer
(``models/minimax_m3/amd``): AITER's block scores (``pa_sparse_block_score_decode`` / ``_prefill``) into the
indexer's score buffer, AITER's top-k (``pa_sparse_block_topk``), which also writes the attend's page table through
the page-16 rebase of the main block table, then ``pa_decode_gluon`` through vLLM's
``minimax_m3_sparse_attn_decode_aiter`` / ``_prefill_aiter``, with the arguments ``MiniMaxM3IndexerMSAImpl`` and
``MiniMaxM3SparseAiterPAImpl`` pass. What vLLM's metadata builders make once a step for every layer (the rebased
table; a prefill's per-row requests, positions and lengths, its longest rows) is made once for a call's tensors,
outside the timed calls."""

from aklr.core.contract.baseline import OpBaseline

__all__ = ["MiniMaxM3MsaDecodeBaseline", "MiniMaxM3MsaPrefillBaseline"]

_BLOCK_TOKENS = 128
_TOPK_BLOCKS = 16
_PAGES_A_SIDE = 8  # pages a selected block expands into (vLLM's pages_per_block)
# a step's metadata by the tensors it is made from: made at a call's first (untimed) run
_STEPS: dict = {}
_MAX_STEPS = 64


def _step(kind, tensors, make):
    """``make()``, once for these tensors."""
    key = (kind, *((t.data_ptr(), tuple(t.shape), str(t.device)) for t in tensors))
    if key not in _STEPS:
        if len(_STEPS) >= _MAX_STEPS:
            _STEPS.clear()
        _STEPS[key] = make()
    return _STEPS[key]


def _outputs(q, out, topk_ids):
    import torch

    if out is None:
        out = torch.empty_like(q)
    if topk_ids is None:
        topk_ids = torch.empty((q.shape[0], _TOPK_BLOCKS), dtype=torch.int32, device=q.device)
    return out, topk_ids


def _table_rows(rows, device):
    """The attend's page table and context lengths the top-k writes (vLLM's sparse_bt / sparse_ctx rows)."""
    import torch

    return (
        torch.empty((rows, _TOPK_BLOCKS * _PAGES_A_SIDE), dtype=torch.int32, device=device),
        torch.empty((rows,), dtype=torch.int32, device=device),
    )


class MiniMaxM3MsaDecodeBaseline(OpBaseline):
    def baseline(self, *, q, index_q, index_k_cache, k_cache, v_cache, index_block_table, block_table, seq_lens,
                 k_scale, v_scale, query_len=1, sm_scale=128**-0.5, out=None, topk_ids=None):  # fmt: skip
        """The decode segment of ``MiniMaxM3IndexerMSAImpl.forward`` and ``MiniMaxM3SparseAiterPAImpl.forward``,
        at the max_seq_len vLLM captures its decode graphs with (its max_model_len: the tables' width in tokens)."""
        from aiter.ops.msa_attention import pa_sparse_block_score_decode, pa_sparse_block_topk
        from vllm.models.minimax_m3.amd.indexer_msa import _score_buffer
        from vllm.models.minimax_m3.amd.ops.sparse_pa import (
            minimax_m3_rebase_block_table_to_page16,
            minimax_m3_sparse_attn_decode_aiter,
        )

        rows = q.shape[0]
        out, topk_ids = _outputs(q, out, topk_ids)
        topk = topk_ids.unsqueeze(0)  # [index heads, rows, topk]
        max_seq_len = block_table.shape[1] * _BLOCK_TOKENS
        page16 = _step("rebase", (block_table,), lambda: minimax_m3_rebase_block_table_to_page16(block_table))
        score = _score_buffer(1, rows, max_seq_len, _BLOCK_TOKENS, q.device)
        sparse_bt, sparse_ctx = _table_rows(rows, q.device)
        pa_sparse_block_score_decode(
            index_q.unsqueeze(1),
            index_k_cache,
            score,
            index_block_table,
            seq_lens,
            init_blocks=0,
            local_blocks=1,
            query_len=query_len,
            max_seq_len=max_seq_len,
        )
        pa_sparse_block_topk(
            score,
            topk,
            page16,
            seq_lens,
            sparse_bt=sparse_bt,
            sparse_ctx=sparse_ctx,
            max_seq_len=max_seq_len,
            block_size=_BLOCK_TOKENS,
            query_len=query_len,
            num_kv_heads=1,
            pages_per_block=_PAGES_A_SIDE,
        )
        minimax_m3_sparse_attn_decode_aiter(
            q,
            k_cache,
            v_cache,
            topk,
            block_table,
            seq_lens,
            1,
            sm_scale,
            out,
            k_scale=k_scale,
            v_scale=v_scale,
            decode_query_len=query_len,
            sparse_block_table=sparse_bt,
            sparse_context_lens=sparse_ctx,
        )
        return {"out": out, "topk_ids": topk_ids}


def _prefill_step(query_start, seq_lens, block_table, rows):
    """What vLLM's metadata builders make for a prefill: each row's request, position, causal block count and
    length, the rebased table, and the longest request's rows and tokens (host ints)."""
    import torch
    from vllm.models.minimax_m3.amd.ops.sparse_pa import minimax_m3_rebase_block_table_to_page16

    row = torch.arange(rows, dtype=torch.int32, device=query_start.device)
    request = torch.searchsorted(query_start[1:].contiguous(), row, right=True)
    lengths = query_start[1:] - query_start[:-1]
    position = (seq_lens[request] - query_start[request + 1] + row).to(torch.int32)
    request = request.to(torch.int32)
    return (
        request,
        position,
        (position // _BLOCK_TOKENS + 1).to(torch.int32),
        (position + 1).to(torch.int32),
        minimax_m3_rebase_block_table_to_page16(block_table),
        int(lengths.max()),
        int(seq_lens.max()),
    )


class MiniMaxM3MsaPrefillBaseline(OpBaseline):
    def baseline(self, *, q, index_q, index_k_cache, k_cache, v_cache, index_block_table, block_table, query_start,
                 seq_lens, k_scale, v_scale, sm_scale=128**-0.5, out=None, topk_ids=None):  # fmt: skip
        """The prefill segment of ``MiniMaxM3IndexerMSAImpl.forward`` and ``MiniMaxM3SparseAiterPAImpl.forward``,
        eager as vLLM runs a prefill: its max_query_len and max_seq_len the step's."""
        from aiter.ops.msa_attention import pa_sparse_block_score_prefill, pa_sparse_block_topk
        from vllm.models.minimax_m3.amd.indexer_msa import _score_buffer
        from vllm.models.minimax_m3.amd.ops.sparse_pa import minimax_m3_sparse_attn_prefill_aiter

        rows = q.shape[0]
        out, topk_ids = _outputs(q, out, topk_ids)
        topk = topk_ids.unsqueeze(0)  # [index heads, rows, topk]
        request, position, valid_pages, kv_lens, page16, max_query_len, max_seq_len = _step(
            "prefill",
            (query_start, seq_lens, block_table),
            lambda: _prefill_step(query_start, seq_lens, block_table, rows),
        )
        score = _score_buffer(1, rows, max_seq_len, _BLOCK_TOKENS, q.device)
        sparse_bt, sparse_ctx = _table_rows(rows, q.device)
        pa_sparse_block_score_prefill(
            index_q.unsqueeze(1),
            index_k_cache,
            score,
            index_block_table,
            query_start,
            seq_lens,
            init_blocks=0,
            local_blocks=1,
            max_query_len=max_query_len,
            max_seq_len=max_seq_len,
        )
        pa_sparse_block_topk(
            score,
            topk,
            page16,
            seq_lens,
            sparse_bt=sparse_bt,
            sparse_ctx=sparse_ctx,
            max_seq_len=max_seq_len,
            block_size=_BLOCK_TOKENS,
            num_valid_pages=valid_pages,
            row_req_id=request,
            kv_lens=kv_lens,
            num_kv_heads=1,
            pages_per_block=_PAGES_A_SIDE,
        )
        minimax_m3_sparse_attn_prefill_aiter(
            q,
            k_cache,
            v_cache,
            topk,
            block_table,
            request,
            position,
            1,
            sm_scale,
            out,
            k_scale=k_scale,
            v_scale=v_scale,
            sparse_bt=sparse_bt,
            sparse_ctx=sparse_ctx,
        )
        return {"out": out, "topk_ids": topk_ids}
