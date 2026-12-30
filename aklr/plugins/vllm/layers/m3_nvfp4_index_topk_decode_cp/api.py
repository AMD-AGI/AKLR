# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""m3_nvfp4_index_topk_decode_cp: ``IndexCP.score_push`` and ``minimax_m3_index_topk_decode_indices`` of vLLM's
``MiniMaxM3IndexerRocmNvfp4Impl.forward`` on its context-parallel branch as one op every TP rank calls.

The push route defers the push: it launches nothing and hands the forward the view of the receive buffer vLLM's push
returns, unwritten. vLLM's top-k on that view is the decode indexer's top-k route (``m3_nvfp4_index_topk_decode``,
the one route on that callee, in one group with this push route and the local scorer's route): it hands this op the
call (``owns``, ``top_k``), which runs the op into the top-k buffer; where the op does not serve, vLLM's push runs on
the deferred call and then vLLM's top-k, as they would have.

The kernel scores this rank's head over every block alone and waits on no other rank. Whether a call is served is
still the same on every rank, decided only from what every rank has alike and from the dispatchers' verdicts the
ranks agree on at a Point's first call (``aklr.plugins.vllm.ranks``): where the op does not serve, every rank runs
vLLM's push, which waits on every other rank."""

from __future__ import annotations

import logging

import torch

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.vllm import ranks
from aklr.plugins.vllm.hook import original, vllm_route
from aklr.plugins.vllm.layers.m3_nvfp4_index_topk_decode_cp.contract import M3_NVFP4_INDEX_TOPK_DECODE_CP
from aklr.plugins.vllm.layers.m3_nvfp4_norm_rope_index_topk_decode import api as insert

__all__ = ["flush", "forget", "m3_nvfp4_index_topk_decode_cp", "owns", "top_k"]

_LOGGER = logging.getLogger(__name__)
_CALLER = "vllm.models.minimax_m3.amd.indexer_nvfp4.MiniMaxM3IndexerRocmNvfp4Impl.forward"
_PUSH = "vllm.models.minimax_m3.amd.ops.index_cp.host.IndexCP.score_push"
_VERSIONS = ("0.35.0", "0.36.0")
_GROUP = "m3_nvfp4_index_topk_decode"  # the decode indexer's: its top-k route takes this op's calls
_WHAT = "MiniMax-M3 context-parallel decode indexer"
_ID = M3_NVFP4_INDEX_TOPK_DECODE_CP.contract_id
_QUERY_LEN = 8  # DSpark's 7 drafts and the verified token
# max_seq_len's bounds in the contract: the dispatcher declines a call past them by value, which the verdicts' key
# (shapes, strides, dtypes, the other scalars) does not hold; vLLM's graph capture passes max_model_len
_MAX_SEQ_LEN = M3_NVFP4_INDEX_TOPK_DECODE_CP.inputs["max_seq_len"].interval

# The push the push route deferred, until the top-k route takes it: the forward calls the two back to back on one
# stream, the receive buffer between them the push's own.
_deferred: dict | None = None
# the dispatcher's agreed verdict by (the call's Point and whether its max_seq_len is in the contract, capturing)
_VERDICTS: dict[tuple, tuple[FallbackReason | None, str | None]] = {}
_SEEN: set[str] = set()


@api(M3_NVFP4_INDEX_TOPK_DECODE_CP)
def m3_nvfp4_index_topk_decode_cp(
    q,
    index_cache,
    block_table,
    seq_lens,
    init_blocks=0,
    local_blocks=1,
    max_seq_len=0,
    tp_size=4,
    topk_idx=None,
): ...


def forget() -> None:
    """Forget what the routes agreed in this process (the verdicts, the logged reasons, a deferred push): the next
    call agrees anew. For a model reloaded in the process and for tests, never under a running step."""
    global _deferred
    _VERDICTS.clear()
    _SEEN.clear()
    _deferred = None


def _once(reason: str) -> None:
    """Log each distinct reason the routes hand a call back to vLLM, once per process."""
    if reason not in _SEEN:
        _SEEN.add(reason)
        _LOGGER.debug("aklr %s runs vLLM's push and top-k: %s", _WHAT, reason)


@vllm_route(_CALLER, _PUSH, versions=_VERSIONS, group=_GROUP)
def _score_push(
    self, iq, index_cache, block_table, seq_lens, init_blocks, local_blocks, width, grid=0, query_len=4
):
    """The push deferred to the top-k route: nothing launched, the receive buffer's view vLLM's push returns handed
    back unwritten. A push of another form (4-row requests, a grid the caller picked) stays vLLM's at once."""
    global _deferred
    _deferred = None
    rows = iq.shape[0]
    if query_len != _QUERY_LEN or grid or rows % _QUERY_LEN:
        insert.flush(iq, index_cache)  # vLLM's push reads the pages next
        return FallbackReason.OUT_OF_CONTRACT
    score = self.score_rcv[: rows * width].view(1, rows, width)
    _deferred = {
        "push": (self, iq, index_cache, block_table, seq_lens, init_blocks, local_blocks, width),
        "score": score,
    }
    return score


def _push(held) -> None:
    """vLLM's push on the deferred call: every rank runs it where the ranks agreed the op does not serve."""
    original(_score_push)(*held["push"], query_len=_QUERY_LEN)


def owns(score) -> bool:
    """Whether ``score`` is the receive buffer of the push this op's route deferred."""
    return _deferred is not None and _deferred["score"] is score


def flush() -> None:
    """A deferred push whose buffer vLLM's top-k did not take runs now: its buffer is still owed the scores."""
    global _deferred
    held, _deferred = _deferred, None
    if held is not None:
        _push(held)


def top_k(score, topk_idx, seq_lens, *, max_seq_len, query_len, vllm_top_k):
    """m3_nvfp4_index_topk_decode_cp into topk_idx, for the receive buffer the push route handed back (``owns``):
    None once launched; where the op does not serve, vLLM's push on the deferred call and then ``vllm_top_k``
    (vLLM's own), whose result it returns."""
    global _deferred
    held, _deferred = _deferred, None
    if _served(held, topk_idx, max_seq_len) is None:
        return None
    _push(held)
    return vllm_top_k(score, topk_idx, seq_lens, max_seq_len=max_seq_len, query_len=query_len)


def _served(held, topk_idx, max_seq_len) -> FallbackReason | None:
    """The op on the deferred push into ``topk_idx`` where every rank's dispatcher serves it: None once launched,
    else the reason, the same on every rank."""
    _, iq, index_cache, block_table, seq_lens, init_blocks, local_blocks, _ = held["push"]
    capturing = torch.cuda.is_current_stream_capturing()
    from vllm.distributed import get_tp_group

    tp = get_tp_group()
    args = ranks.aligned(iq, index_cache, block_table, seq_lens[: iq.shape[0] // _QUERY_LEN])
    kwargs = {
        "init_blocks": int(init_blocks),
        "local_blocks": int(local_blocks),
        "max_seq_len": int(max_seq_len),
        "tp_size": tp.world_size,
        "topk_idx": topk_idx,
    }
    point = (
        iq.device,
        ranks.layout(*args, topk_idx),
        kwargs["init_blocks"],
        kwargs["local_blocks"],
        tp.world_size,
        _MAX_SEQ_LEN[0] <= kwargs["max_seq_len"] <= _MAX_SEQ_LEN[1],
    )
    reason, _ = ranks.agreed(
        m3_nvfp4_index_topk_decode_cp, args, kwargs, (point, capturing), tp.cpu_group, _VERDICTS
    )
    if reason is not None:
        _once(f"the dispatcher's verdict at {iq.shape[0]} rows: {reason.value}")
        return reason
    ranks.served(m3_nvfp4_index_topk_decode_cp, args, kwargs, _WHAT, _ID)
    return None
