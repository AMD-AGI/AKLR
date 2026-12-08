# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The QSA sparse attention route (QwenSparseAttnBackend._forward_paged_attention, sglang 0.5.23) on a stand-in
backend: compressed blocks and positions both go to the op unexpanded, with the backend's rows, lengths and pool;
a budget that cuts the blocks' expansion, and the op's own fallbacks, leave the call to sglang."""

import inspect
from types import SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.layers.qsa_sparse_decode import api

TARGET = "sglang.srt.layers.attention.qwen_sparse_attn_backend.QwenSparseAttnBackend._forward_paged_attention"
(ROUTE,) = (declared.route for declared in hook.routes() if declared.target == TARGET)

ROWS, HEADS, KV_HEADS, DIM, SLOTS, REQS, CONTEXT = 8, 4, 2, 16, 32, 3, 64
BLOCKS, RATIO = 8, 4


class Op:
    """The op's api: records each call, returns ``result``."""

    def __init__(self, result=None):
        self.result, self.calls = result, []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        if self.result is not None:
            return self.result
        return torch.ones_like(kwargs["q"])


class Backend:
    """QwenSparseAttnBackend as the route reads it: a profile of BLOCKS blocks of RATIO tokens over `budget`."""

    def __init__(self, budget=BLOCKS * RATIO, row_requests=None):
        self.compress_ratio = RATIO
        self.qsa_profile = SimpleNamespace(block_topk=BLOCKS, budget=budget)
        self.k_cache = torch.zeros(SLOTS, KV_HEADS, DIM, dtype=torch.bfloat16)
        self.v_cache = torch.zeros(SLOTS, KV_HEADS, DIM, dtype=torch.bfloat16)
        self.token_to_kv_pool = SimpleNamespace(
            get_key_buffer=lambda layer_id: self.k_cache, get_value_buffer=lambda layer_id: self.v_cache
        )
        self.req_to_token_pool = SimpleNamespace(req_to_token=torch.zeros(REQS, CONTEXT, dtype=torch.int32))
        self.metadata = SimpleNamespace(
            row_req_pool_indices=row_requests, sequence_lengths=torch.full((ROWS,), 40, dtype=torch.int32)
        )

    def _uses_block_indices(self, indices):
        return self.qsa_profile is not None and indices.shape[1] == self.qsa_profile.block_topk

    def _resolve_metadata(self, forward_batch):
        return self.metadata


LAYER = SimpleNamespace(layer_id=0, scaling=DIM**-0.5)
BATCH = SimpleNamespace(req_pool_indices=torch.arange(ROWS, dtype=torch.int64) % REQS)


def query():
    return torch.zeros(ROWS, HEADS, DIM, dtype=torch.bfloat16)


def test_the_route_takes_sglangs_parameters():
    assert list(inspect.signature(ROUTE).parameters) == [
        "self",
        "q",
        "layer",
        "forward_batch",
        "topk_indices",
    ]


@pytest.mark.parametrize(
    ("width", "ratio"), [(BLOCKS, RATIO), (BLOCKS * RATIO + RATIO - 1, 1)], ids=["blocks", "positions"]
)
def test_the_top_k_goes_to_the_op_unexpanded(monkeypatch, width, ratio):
    op = Op()
    monkeypatch.setattr(api, "qsa_sparse_decode", op)
    backend = Backend()
    indices = torch.zeros(ROWS, width, dtype=torch.int32)

    output = ROUTE(backend, query(), LAYER, BATCH, indices)

    (call,) = op.calls
    assert call["compress_ratio"] == ratio
    assert call["topk_indices"].shape == (ROWS, width)
    assert call["k_cache"] is backend.k_cache and call["v_cache"] is backend.v_cache
    assert call["req_to_token"] is backend.req_to_token_pool.req_to_token
    assert call["seq_lens"] is backend.metadata.sequence_lengths
    assert call["sm_scale"] == LAYER.scaling
    assert output.shape == (ROWS, HEADS * DIM)


def test_the_batchs_requests_go_as_int32_without_row_requests(monkeypatch):
    op = Op()
    monkeypatch.setattr(api, "qsa_sparse_decode", op)

    ROUTE(Backend(), query(), LAYER, BATCH, torch.zeros(ROWS, BLOCKS, dtype=torch.int32))

    (call,) = op.calls
    assert call["req_pool_indices"].dtype == torch.int32
    assert call["req_pool_indices"].tolist() == BATCH.req_pool_indices.tolist()


def test_the_backends_row_requests_go_as_they_are(monkeypatch):
    op = Op()
    monkeypatch.setattr(api, "qsa_sparse_decode", op)
    rows = torch.zeros(ROWS, dtype=torch.int32)

    ROUTE(Backend(row_requests=rows), query(), LAYER, BATCH, torch.zeros(ROWS, BLOCKS, dtype=torch.int32))

    assert op.calls[0]["req_pool_indices"] is rows


def test_a_budget_that_cuts_the_blocks_stays_on_sglang(monkeypatch):
    op = Op()
    monkeypatch.setattr(api, "qsa_sparse_decode", op)
    indices = torch.zeros(ROWS, BLOCKS, dtype=torch.int32)

    assert (
        ROUTE(Backend(budget=BLOCKS * RATIO - 2), query(), LAYER, BATCH, indices)
        is FallbackReason.OUT_OF_CONTRACT
    )
    assert op.calls == []


def test_the_ops_fallback_goes_back_to_sglang(monkeypatch):
    monkeypatch.setattr(api, "qsa_sparse_decode", Op(FallbackReason.NO_WORKLOAD))
    indices = torch.zeros(ROWS, BLOCKS, dtype=torch.int32)

    assert ROUTE(Backend(), query(), LAYER, BATCH, indices) is FallbackReason.NO_WORKLOAD


def test_without_a_qsa_profile_the_top_k_is_positions(monkeypatch):
    op = Op()
    monkeypatch.setattr(api, "qsa_sparse_decode", op)
    backend = Backend()
    backend.qsa_profile = None

    ROUTE(backend, query(), LAYER, BATCH, torch.zeros(ROWS, BLOCKS, dtype=torch.int32))

    assert op.calls[0]["compress_ratio"] == 1


def test_on_sglang_1_0_the_pool_is_read_through_its_layer_router(monkeypatch):
    """sglang 1.0.0 reads a layer's K and V through the pool's layer router, not the pool's own buffers."""
    op = Op()
    monkeypatch.setattr(api, "qsa_sparse_decode", op)
    backend = Backend()
    k_cache, v_cache = torch.ones_like(backend.k_cache), torch.ones_like(backend.v_cache)
    layer_kv = SimpleNamespace(key=lambda: k_cache, value=lambda: v_cache)
    router = SimpleNamespace(read={LAYER.layer_id: layer_kv}.__getitem__)
    backend.token_to_kv_pool = SimpleNamespace(layer_router=router)
    ROUTE(backend, query(), LAYER, BATCH, torch.zeros(ROWS, BLOCKS, dtype=torch.int32))
    (call,) = op.calls
    assert call["k_cache"] is k_cache and call["v_cache"] is v_cache
