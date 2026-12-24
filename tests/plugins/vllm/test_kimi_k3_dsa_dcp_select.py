# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""A decode step's DCP selection on vLLM 0.35 (``rocm_aiter_mla_sparse.merge_dcp_scores``) to
kimi_k3_dsa_dcp_select: which calls it takes, what it hands the op, and what stays vLLM's.

vLLM's merge, its CSR packing and the op are stand-ins sharing one selection (this rank's live candidates scoring
above 0). The route keeps, for the process, its check's verdict by a step's shape; every test uses rows of its own."""

import sys
import types
from types import SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook
from aklr.plugins.vllm.models.kimi_k3.dsa_dcp_select import api

BACKEND = "vllm.v1.attention.backends.mla.rocm_aiter_mla_sparse"
(MERGE,) = (declared.route for declared in hook.routes() if declared.callee == f"{BACKEND}.merge_dcp_scores")

WORLD, RANK, TOPK, PAGE, STRIDE, PAGES = 8, 3, 16, 4, 6, 5
INT32 = torch.int32


def selection(scores, local_indices, page_table):
    """The stand-in selection: each row's live candidates of this rank scoring above 0, as slots from the row's start,
    -1 after; how many."""
    staging = torch.full_like(local_indices, -1)
    counts = torch.zeros(local_indices.shape[0], dtype=INT32)
    for row, local in enumerate(local_indices.long()):
        kept = local[(local >= 0) & (scores[row, RANK] > 0)]
        slots = page_table[row].long()[kept // PAGE] * STRIDE + kept % PAGE
        staging[row, : len(slots)] = slots.to(INT32)
        counts[row] = len(slots)
    return staging, counts


def compact_dcp_indices(indices, counts=None):
    """vLLM's CSR packing as the route sees it: the row pointer, and each row's first ``counts`` slots packed into a
    buffer of every row's room, the rest of it left as it was (a fresh value a call)."""
    VLLMS.packs += 1
    indptr = torch.zeros(indices.shape[0] + 1, dtype=INT32)
    indptr[1:] = counts.cumsum(0)
    packed = torch.full((indices.numel(),), -1000 * VLLMS.packs, dtype=INT32)
    for row, count in enumerate(counts.tolist()):
        packed[indptr[row] : indptr[row] + count] = indices[row, :count]
    return indptr, packed


def vllms_merge(scores, local_indices, token_block_table, rank, world_size, page_size, block_stride_rows):
    VLLMS.merges += 1
    rows = local_indices.shape[0]
    indptr, packed = compact_dcp_indices(
        *selection(scores.view(rows, world_size, -1), local_indices, token_block_table)
    )
    VLLMS.last = (packed, indptr)
    return VLLMS.last


VLLMS = SimpleNamespace(merges=0, packs=0, last=None)


class Op:
    """kimi_k3_dsa_dcp_select as the route sees it: its calls, and the stand-in selection (its slots moved by
    ``off``), or ``reason``, the dispatcher's."""

    def __init__(self):
        self.calls, self.off, self.reason = [], 0, None

    def __call__(self, scores, local_indices, page_table, rank=0, block_stride_rows=64, page_size=64):
        self.calls.append(
            SimpleNamespace(scores=scores, local_indices=local_indices, page_table=page_table, rank=rank,
                            block_stride_rows=block_stride_rows, page_size=page_size)
        )  # fmt: skip
        if self.reason is not None:
            return self.reason
        staging, counts = selection(scores, local_indices, page_table)
        return torch.where(staging >= 0, staging + self.off, staging), counts


@pytest.fixture
def vllm(monkeypatch):
    """vLLM's merge (``original``) and CSR packing, no graph being captured (``capturing``); the op."""
    state = SimpleNamespace(capturing=False, op=Op())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: state.capturing)
    backend = types.ModuleType(BACKEND)
    vars(backend).update({"_compact_dcp_indices": compact_dcp_indices})
    for name in (
        "vllm",
        "vllm.v1",
        "vllm.v1.attention",
        "vllm.v1.attention.backends",
        "vllm.v1.attention.backends.mla",
    ):
        monkeypatch.setitem(sys.modules, name, sys.modules.get(name) or types.ModuleType(name))
    monkeypatch.setitem(sys.modules, BACKEND, backend)
    monkeypatch.setattr(api, "original", lambda route: vllms_merge)
    monkeypatch.setattr(api, "kimi_k3_dsa_dcp_select", state.op)
    VLLMS.merges = VLLMS.packs = 0
    return state


def step(rows, seed=0):
    """A decode step's every rank's scores [rows, world * topk], this rank's candidates, the rows' page tables."""
    generator = torch.Generator().manual_seed(100 * rows + seed)
    scores = torch.randn((rows, WORLD * TOPK), generator=generator)
    local = torch.randint(-1, PAGES * PAGE, (rows, TOPK), generator=generator, dtype=INT32)
    pages = torch.randint(0, 100, (rows, PAGES), generator=generator, dtype=INT32)
    return scores, local, pages


def merge(scores, local, pages, rank=RANK, world=WORLD):
    return MERGE(scores, local, pages, rank, world, PAGE, STRIDE)


def test_a_capture_at_a_shape_an_eager_call_checked_packs_the_ops_selection(vllm):
    """At a shape an eager call checked, a capture runs the op on every rank's scores as [rows, world, topk], this
    rank and the page geometry, not vLLM's merge, and hands back vLLM's packing of its slots: vLLM's CSR."""
    their_slots, their_indptr = merge(*step(5))
    vllm.capturing = True
    merges = VLLMS.merges
    scores, local, pages = step(5, seed=1)
    slots, indptr = merge(scores, local, pages)
    assert VLLMS.merges == merges
    call = vllm.op.calls[-1]
    assert call.scores.shape == (5, WORLD, TOPK) and torch.equal(call.scores.reshape(5, -1), scores)
    assert call.local_indices is local and call.page_table is pages
    assert (call.rank, call.page_size, call.block_stride_rows) == (RANK, PAGE, STRIDE)
    their_slots, their_indptr = vllms_merge(scores, local, pages, RANK, WORLD, PAGE, STRIDE)
    end = int(their_indptr[-1])
    assert torch.equal(indptr, their_indptr) and torch.equal(slots[:end], their_slots[:end])


def test_the_first_eager_call_at_a_shape_checks_the_op_on_its_inputs_and_is_vllms(vllm):
    """An eager call is vLLM's own; the first at a shape also runs the op on its inputs (its check, against vLLM's
    slots up to the row pointer's end, which warms its Point for the captures)."""
    scores, local, pages = step(6)
    assert merge(scores, local, pages) is VLLMS.last
    assert len(vllm.op.calls) == 1 and vllm.op.calls[0].local_indices is local
    assert merge(*step(6, seed=1)) is VLLMS.last
    assert len(vllm.op.calls) == 1
    vllm.capturing = True
    assert not isinstance(merge(*step(6, seed=2)), FallbackReason)


def test_a_shape_no_eager_call_checked_stays_vllms_in_a_capture(vllm):
    vllm.capturing = True
    assert merge(*step(9)) is FallbackReason.NOT_WARMED
    assert vllm.op.calls == []


@pytest.mark.parametrize(
    ("rows", "op", "reason"),
    [
        (10, {"off": 1}, FallbackReason.INACCURATE),
        (11, {"reason": FallbackReason.NO_WORKLOAD}, FallbackReason.NO_WORKLOAD),
    ],
    ids=["slots_not_vllms", "the_dispatcher_declines"],
)
def test_a_shape_whose_check_failed_stays_vllms_in_a_capture(vllm, rows, op, reason):
    vars(vllm.op).update(op)
    merge(*step(rows))
    vllm.capturing = True
    calls = len(vllm.op.calls)
    assert merge(*step(rows, seed=1)) is reason
    assert len(vllm.op.calls) == calls


def test_a_capture_the_dispatcher_declines_is_vllms(vllm):
    merge(*step(12))
    vllm.capturing = True
    vllm.op.reason = FallbackReason.NOT_WARMED
    assert merge(*step(12, seed=1)) is FallbackReason.NOT_WARMED
