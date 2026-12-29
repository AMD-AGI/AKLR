# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""m3_nvfp4_index_topk_decode: minimax_m3_nvfp4_index_score_decode and minimax_m3_index_topk_decode_indices of
vllm's MiniMaxM3IndexerRocmNvfp4Impl.forward as one op.

The routes are one group, so both or neither install. The score route defers its call: it hands vllm's forward
nothing to wait for, and the top-k route, given the score buffer that call named, runs the op into the top-k
buffer; where the op declines, vllm's scorer runs on the deferred call and then vllm's top-k. The top-k route is the
one route on vllm's top-k, so the context-parallel branch's push the CP op deferred
(``m3_nvfp4_index_topk_decode_cp``, whose push route is in this group) is handed to that op from here, and so is the
norm / RoPE / page insert ``m3_nvfp4_norm_rope_index_topk_decode`` deferred (its insert route is in this group too):
where that op takes the call, its one launch does the insert and this op's scores and top-k; wherever vllm's scorer,
push or top-k is to run, a kept insert runs first."""

from __future__ import annotations

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.vllm.hook import original, vllm_route
from aklr.plugins.vllm.layers.m3_nvfp4_index_topk_decode.contract import M3_NVFP4_INDEX_TOPK_DECODE
from aklr.plugins.vllm.layers.m3_nvfp4_index_topk_decode_cp import api as cp
from aklr.plugins.vllm.layers.m3_nvfp4_norm_rope_index_topk_decode import api as insert

__all__ = ["m3_nvfp4_index_topk_decode"]

_CALLER = "vllm.models.minimax_m3.amd.indexer_nvfp4.MiniMaxM3IndexerRocmNvfp4Impl.forward"
_SCORE = "vllm.models.minimax_m3.amd.ops.nvfp4_index_decode.host.minimax_m3_nvfp4_index_score_decode"
_TOPK = "vllm.models.minimax_m3.amd.ops.index_topk_decode.host.minimax_m3_index_topk_decode_indices"
_VERSIONS = ("0.35.0", "0.36.0")
_GROUP = "m3_nvfp4_index_topk_decode"
_QUERY_LEN = 8  # DSpark's 7 drafts and the verified token

# The scorer's call the score route deferred, until the top-k route takes it: the forward calls the two back to back
# on one stream, the scores' buffer between them its own.
_deferred: dict | None = None


@api(M3_NVFP4_INDEX_TOPK_DECODE)
def m3_nvfp4_index_topk_decode(
    q, index_cache, block_table, seq_lens, init_blocks=0, local_blocks=1, max_seq_len=0, topk_idx=None
): ...


@vllm_route(_CALLER, _SCORE, versions=_VERSIONS, group=_GROUP)
def _minimax_m3_nvfp4_index_score_decode(
    q_idx, index_cache, score, block_table, seq_lens, init_blocks, local_blocks, query_len, max_seq_len
):
    """The call deferred to the top-k route, nothing written; a call of another row count a request stays vllm's."""
    global _deferred
    if query_len != _QUERY_LEN or q_idx.shape[0] % _QUERY_LEN:
        insert.flush(q_idx, index_cache)  # vllm's scorer reads the pages next
        return FallbackReason.OUT_OF_CONTRACT
    _deferred = {
        "q_idx": q_idx,
        "index_cache": index_cache,
        "score": score,
        "block_table": block_table,
        "seq_lens": seq_lens,
        "init_blocks": init_blocks,
        "local_blocks": local_blocks,
        "query_len": query_len,
        "max_seq_len": max_seq_len,
    }
    return None


@vllm_route(_CALLER, _TOPK, versions=_VERSIONS, group=_GROUP)
def _minimax_m3_index_topk_decode_indices(score, topk_idx, seq_lens, *, max_seq_len, query_len):
    """m3_nvfp4_index_topk_decode into topk_idx, for the scores the score route deferred; where the op declines,
    vllm's scorer on the deferred call and then vllm's top-k. The CP op's receive buffer goes to that op; a call on
    scores neither route deferred stays vllm's."""
    global _deferred
    if cp.owns(score):
        insert.flush()
        return cp.top_k(
            score,
            topk_idx,
            seq_lens,
            max_seq_len=max_seq_len,
            query_len=query_len,
            vllm_top_k=original(_minimax_m3_index_topk_decode_indices),
        )
    cp.flush()
    call, _deferred = _deferred, None
    if call is None:
        insert.flush()
        return FallbackReason.OUT_OF_CONTRACT
    if call["score"] is not score:
        # scores the deferred call did not name: that call still owes its buffer the scores
        insert.flush(call["q_idx"], call["index_cache"])
        original(_minimax_m3_nvfp4_index_score_decode)(**call)
        return FallbackReason.OUT_OF_CONTRACT
    if insert.take(call, topk_idx) is None:
        return None
    served = m3_nvfp4_index_topk_decode(
        q=call["q_idx"],
        index_cache=call["index_cache"],
        block_table=call["block_table"],
        seq_lens=call["seq_lens"][: score.shape[1] // _QUERY_LEN],
        init_blocks=call["init_blocks"],
        local_blocks=call["local_blocks"],
        max_seq_len=call["max_seq_len"],
        topk_idx=topk_idx,
    )
    if not isinstance(served, FallbackReason):
        return None
    original(_minimax_m3_nvfp4_index_score_decode)(**call)
    return original(_minimax_m3_index_topk_decode_indices)(
        score, topk_idx, seq_lens, max_seq_len=max_seq_len, query_len=query_len
    )
