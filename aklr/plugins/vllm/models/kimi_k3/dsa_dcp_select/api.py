# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The DCP selection op's api and its vLLM route.

vLLM 0.35's ROCm sparse MLA backend, at a decode step under decode context parallelism, merges every rank's
candidates' scores of a row into this rank's physical KV slots (``merge_dcp_scores``): aiter's decode top-k of each row
for its topk-th value, vLLM's Triton selection, then vLLM's CSR packing (``_compact_dcp_indices``). The route runs the
first two as ``kimi_k3_dsa_dcp_select`` and hands its kept slots and counts to vLLM's packing.

It serves inside graph captures only. The first eager call at a step's shape (vLLM's warm-up pass in front of a
capture) runs the op on the call's own inputs beside vLLM's merge and holds the two to the same slots, which also warms
the op's Point for the captures; a capture of a shape no eager call checked, or one whose check failed, stays vLLM's.
The selection is exact and waits on no other rank, so each rank takes a call or not alone. Each distinct thing it does
is logged once (``aklr DSA DCP selection ...``). ``AKLR_DISABLE=kimi_k3_dsa_dcp_select@1.0`` keeps vLLM's merge."""

from __future__ import annotations

import logging

import torch

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.vllm.hook import original, vllm_route
from aklr.plugins.vllm.models.kimi_k3.dsa_dcp_select.contract import KIMI_K3_DSA_DCP_SELECT

__all__ = ["kimi_k3_dsa_dcp_select"]

_LOGGER = logging.getLogger(__name__)
_BACKEND = "vllm.v1.attention.backends.mla.rocm_aiter_mla_sparse"
_SEEN: set[str] = set()
# the first eager call's check at a step's shape, by (rows, topk, world, page_size): None where it passed, else why not
_VERDICTS: dict[tuple[int, int, int, int], FallbackReason | None] = {}


@api(KIMI_K3_DSA_DCP_SELECT)
def kimi_k3_dsa_dcp_select(
    scores, local_indices, page_table, rank=0, block_stride_rows=64, page_size=64, staging=None, counts=None
): ...


def _once(message: str) -> None:
    if message not in _SEEN:
        _SEEN.add(message)
        _LOGGER.warning("aklr DSA DCP selection %s", message)


def _packed(scores, local_indices, token_block_table, rank, world_size, page_size, block_stride_rows):
    """vLLM's CSR (slots, row pointer) of the op's selection, or the dispatcher's reason it declines."""
    from vllm.v1.attention.backends.mla.rocm_aiter_mla_sparse import _compact_dcp_indices

    rows, topk = local_indices.shape
    out = kimi_k3_dsa_dcp_select(
        scores.view(rows, world_size, topk),
        local_indices,
        token_block_table,
        rank=rank,
        block_stride_rows=block_stride_rows,
        page_size=page_size,
    )
    if isinstance(out, FallbackReason):
        return out
    staging, counts = out
    indptr, slots = _compact_dcp_indices(staging, counts)
    return slots, indptr


def _check(ours, theirs, shape) -> FallbackReason | None:
    """Whether the op's CSR is vLLM's: the same row pointer, the same slots up to its end."""
    if isinstance(ours, FallbackReason):
        _once(f"stays vLLM's at {shape}: the dispatcher's verdict {ours.value}")
        return ours
    (slots, indptr), (their_slots, their_indptr) = ours, theirs
    end = int(their_indptr[-1])
    if torch.equal(indptr, their_indptr) and torch.equal(slots[:end], their_slots[:end]):
        _once(f"checked at {shape}: the same slots as vLLM's")
        return None
    _once(f"stays vLLM's at {shape}: its slots are not vLLM's")
    return FallbackReason.INACCURATE


@vllm_route(
    f"{_BACKEND}.ROCMAiterMLASparseImpl.forward_mqa",
    f"{_BACKEND}.merge_dcp_scores",
    versions=("0.35.0", "0.36.0"),
)
def _merge_dcp_scores(
    scores, local_indices, token_block_table, rank, world_size, page_size, block_stride_rows
):
    """vLLM's merge of a decode step's DCP scores into this rank's CSR of KV slots (slots, row pointer): inside a
    capture at a shape an eager call checked, the op's selection packed by vLLM; every other call vLLM's. Its caller
    hands it the gathered fp32 scores [rows, world_size * topk], this rank's int32 candidates [rows, topk] and the
    rows' int32 block table, each made contiguous; the dispatcher holds them to the contract."""
    rows, topk = local_indices.shape
    args = (scores, local_indices, token_block_table, rank, world_size, page_size, block_stride_rows)
    shape = (rows, topk, world_size, page_size)
    if not torch.cuda.is_current_stream_capturing():
        theirs = original(_merge_dcp_scores)(*args)
        if shape not in _VERDICTS:
            _VERDICTS[shape] = _check(_packed(*args), theirs, shape)
        return theirs
    if shape not in _VERDICTS:
        _once(f"stays vLLM's at {shape} in a capture: no eager call checked it")
        return FallbackReason.NOT_WARMED
    if (reason := _VERDICTS[shape]) is not None:
        return reason
    out = _packed(*args)
    if isinstance(out, FallbackReason):
        _once(f"declines {shape} in a capture ({out.value})")
    else:
        _once(f"serves {shape} in a graph capture")
    return out
