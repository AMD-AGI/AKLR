# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The QSA sparse prefill route (around QwenSparseAttnBackend.forward_extend, sglang 1.0.0) on a stand-in backend: a
plain prefill chunk is written to the pool through its layer router, then goes to the op with the layer's K and V as
the router reads them and the batch's requests, offsets and lengths; the speculative branches, a chunk not written, a
pool that keeps only this rank's pages (KV sharding) and a chunk without a cached prefix and with few rows go to
sglang's own call (a chunk without a cached prefix on an fp8 pool goes to the op with its own bf16 K/V), and when the op declines after the write, sglang's call runs without writing the chunk
again."""

import inspect
from types import SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.layers.qsa_sparse_prefill import api

TARGET = "sglang.srt.layers.attention.qwen_sparse_attn_backend.QwenSparseAttnBackend.forward_extend"
(ROUTE,) = (declared.route for declared in hook.routes() if declared.target == TARGET)

HEADS, KV_HEADS, DIM, SLOTS, REQS, CONTEXT, TOPK = 4, 2, 16, 64, 3, 64, 7
EXTEND = [3, 5]
ROWS = sum(EXTEND)


class Op:
    """The op's api: records each call, returns ``result``."""

    def __init__(self, result=None):
        self.result, self.calls = result, []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        if self.result is not None:
            return self.result
        return torch.ones_like(kwargs["q"])


class Orig:
    """sglang's own forward_extend: records each call's save_kv_cache."""

    def __init__(self):
        self.calls = []

    def __call__(
        self, backend, q, k, v, layer, forward_batch, save_kv_cache=True, topk_indices=None, **kwargs
    ):
        self.calls.append(save_kv_cache)
        return "sglang"


class Pool:
    """The KV pool as sglang 1.0.0's backend reaches a layer's K and V: through its layer router, ``layer`` for a
    write and ``read`` (which waits for a layer-wise load-back) for what the attention reads."""

    def __init__(self, dtype):
        self.k_cache = torch.zeros(SLOTS, KV_HEADS, DIM, dtype=dtype)
        self.v_cache = torch.zeros(SLOTS, KV_HEADS, DIM, dtype=dtype)
        self.writes, self.reads = [], []
        kv = SimpleNamespace(
            key=lambda: self.k_cache,
            value=lambda: self.v_cache,
            store=lambda layer, loc, k, v: self.writes.append(loc),
        )
        self.layer_router = SimpleNamespace(
            layer=lambda layer_id: kv, read=lambda layer_id: self.reads.append(len(self.writes)) or kv
        )


class Backend:
    """QwenSparseAttnBackend as the route reads it."""

    def __init__(self, dtype=torch.bfloat16, kv_shard_pool=None):
        self.token_to_kv_pool = Pool(dtype)
        self.req_to_token_pool = SimpleNamespace(req_to_token=torch.zeros(REQS, CONTEXT, dtype=torch.int32))
        self._kv_shard_pool = kv_shard_pool

    @property
    def kv_layers(self):
        return self.token_to_kv_pool.layer_router

    @staticmethod
    def _is_speculative_paged_mode(forward_mode):
        return forward_mode == "verify"

    @staticmethod
    def _pad_extend_output(output, num_rows):
        output = output.reshape(output.shape[0], -1)
        padded = output.new_zeros((num_rows, output.shape[1]))
        padded[: output.shape[0]] = output
        return padded


LAYER = SimpleNamespace(layer_id=0, scaling=DIM**-0.5, tp_q_head_num=HEADS, head_dim=DIM)


def batch(prefix=(10, 20), mode="extend"):
    lengths = [p + e for p, e in zip(prefix, EXTEND)]
    return SimpleNamespace(
        forward_mode=mode,
        extend_seq_lens_cpu=list(EXTEND),
        seq_lens_cpu=lengths,
        extend_seq_lens=torch.tensor(EXTEND, dtype=torch.int64),
        seq_lens=torch.tensor(lengths, dtype=torch.int64),
        req_pool_indices=torch.tensor([2, 0], dtype=torch.int64),
        out_cache_loc=torch.arange(ROWS, dtype=torch.int64),
        attn_cp_metadata=None,
    )


def call(backend, forward_batch, rows=ROWS, save_kv_cache=True, orig=None):
    q = torch.zeros(rows, HEADS * DIM, dtype=torch.bfloat16)
    k = torch.zeros(rows, KV_HEADS, DIM, dtype=torch.bfloat16)
    indices = torch.zeros(ROWS, TOPK, dtype=torch.int64)
    return ROUTE(
        orig or Orig(),
        backend,
        q,
        k,
        k,
        LAYER,
        forward_batch,
        save_kv_cache=save_kv_cache,
        topk_indices=indices,
    )


def test_the_route_takes_sglangs_parameters():
    assert list(inspect.signature(ROUTE).parameters) == [
        "orig",
        "self",
        "q",
        "k",
        "v",
        "layer",
        "forward_batch",
        "save_kv_cache",
        "topk_indices",
        "kwargs",
    ]


def test_the_route_is_declared_for_1_0_0():
    (declared,) = (d for d in hook.routes() if d.route is ROUTE)
    assert declared.versions == ("1.0.0",)


def test_a_prefill_chunk_is_written_then_goes_to_the_op(monkeypatch):
    op = Op()
    monkeypatch.setattr(api, "qsa_sparse_prefill", op)
    backend = Backend()

    output = call(backend, batch())

    assert len(backend.token_to_kv_pool.writes) == 1
    # the op's K and V are the router's read of the layer, made after the chunk's write
    assert backend.token_to_kv_pool.reads == [1]
    (c,) = op.calls
    assert (
        c["k_cache"] is backend.token_to_kv_pool.k_cache and c["v_cache"] is backend.token_to_kv_pool.v_cache
    )
    assert c["req_to_token"] is backend.req_to_token_pool.req_to_token
    assert c["q"].shape == (ROWS, HEADS, DIM)
    assert c["cu_seqlens_q"].tolist() == [0, 3, 8] and c["cu_seqlens_q"].dtype == torch.int32
    assert c["seq_lens"].tolist() == [13, 25] and c["seq_lens"].dtype == torch.int32
    assert c["req_pool_indices"].tolist() == [2, 0] and c["req_pool_indices"].dtype == torch.int32
    assert c["topk_indices"].dtype == torch.int32 and c["topk_indices"].is_contiguous()
    assert c["sm_scale"] == LAYER.scaling
    assert output.shape == (ROWS, HEADS * DIM)


def test_dp_padding_rows_come_back_zero(monkeypatch):
    monkeypatch.setattr(api, "qsa_sparse_prefill", Op())

    output = call(Backend(), batch(), rows=ROWS + 4)

    assert output.shape == (ROWS + 4, HEADS * DIM)
    assert bool((output[:ROWS] == 1).all()) and bool((output[ROWS:] == 0).all())


def test_no_cached_prefix_on_a_bf16_pool_goes_to_the_op_from_the_pool(monkeypatch):
    op = Op()
    monkeypatch.setattr(api, "qsa_sparse_prefill", op)
    monkeypatch.setattr(api, "NO_PREFIX_MIN_ROWS", ROWS)
    backend, orig = Backend(), Orig()

    call(backend, batch(prefix=(0, 0)), orig=orig)

    (c,) = op.calls
    assert orig.calls == [] and len(backend.token_to_kv_pool.writes) == 1
    assert c["k_cache"] is backend.token_to_kv_pool.k_cache
    assert c["req_to_token"] is backend.req_to_token_pool.req_to_token


def test_no_cached_prefix_on_an_fp8_pool_goes_to_the_op_from_the_chunks_own_kv(monkeypatch):
    """sglang attends such a chunk with its own bf16 K/V, not the pool's fp8 copy: the op gets them as a pool of the
    chunk's rows, request b's position p at row cu_seqlens_q[b] + p, after the chunk's write to the pool."""
    op = Op()
    monkeypatch.setattr(api, "qsa_sparse_prefill", op)
    monkeypatch.setattr(api, "NO_PREFIX_MIN_ROWS", ROWS)
    backend, orig = Backend(torch.float8_e4m3fn), Orig()
    k = torch.randn(ROWS, KV_HEADS, DIM).to(torch.bfloat16)
    v = torch.randn(ROWS, KV_HEADS, DIM).to(torch.bfloat16)

    output = ROUTE(
        orig, backend, torch.zeros(ROWS, HEADS * DIM, dtype=torch.bfloat16), k, v, LAYER, batch(prefix=(0, 0)),
        save_kv_cache=True, topk_indices=torch.zeros(ROWS, TOPK, dtype=torch.int64),
    )  # fmt: skip

    (c,) = op.calls
    assert orig.calls == [] and len(backend.token_to_kv_pool.writes) == 1
    assert torch.equal(c["k_cache"], k) and torch.equal(c["v_cache"], v)
    assert c["k_cache"].dtype == torch.bfloat16 and c["k_cache"].is_contiguous()
    table, requests = c["req_to_token"], c["req_pool_indices"]
    assert table.dtype == torch.int32 and requests.dtype == torch.int32
    # request b's positions 0 .. extend[b] - 1 sit at the chunk's rows cu_seqlens_q[b] ..
    assert table[requests[0], :3].tolist() == [0, 1, 2]
    assert table[requests[1], :5].tolist() == [3, 4, 5, 6, 7]
    assert int(table.min()) >= 0 and int(table.max()) < ROWS
    # as wide as the contract's Points need: max_context at least twice the chunk's rows
    assert table.shape == (len(EXTEND), 2 * ROWS)
    assert c["seq_lens"].tolist() == EXTEND and c["cu_seqlens_q"].tolist() == [0, 3, 8]
    assert output.shape == (ROWS, HEADS * DIM)


def test_a_cold_chunk_whose_row_table_would_be_too_large_goes_to_sglang(monkeypatch):
    """The table holds 2 * rows entries per request: a chunk of many requests past CHUNK_TABLE_MAX_ENTRIES goes to
    sglang's own call before anything is written or allocated."""
    op = Op()
    monkeypatch.setattr(api, "qsa_sparse_prefill", op)
    monkeypatch.setattr(api, "NO_PREFIX_MIN_ROWS", ROWS)
    monkeypatch.setattr(api, "CHUNK_TABLE_MAX_ENTRIES", len(EXTEND) * 2 * ROWS - 1)
    backend, orig = Backend(torch.float8_e4m3fn), Orig()

    assert call(backend, batch(prefix=(0, 0)), orig=orig) == "sglang"
    assert orig.calls == [True]
    assert op.calls == [] and backend.token_to_kv_pool.writes == []


def test_a_short_chunk_without_a_cached_prefix_goes_to_sglang(monkeypatch):
    op = Op()
    monkeypatch.setattr(api, "qsa_sparse_prefill", op)
    monkeypatch.setattr(api, "NO_PREFIX_MIN_ROWS", ROWS + 1)
    backend, orig = Backend(), Orig()

    result = call(backend, batch(prefix=(0, 0)), orig=orig)

    assert result == "sglang" and orig.calls == [True]
    assert op.calls == [] and backend.token_to_kv_pool.writes == []


@pytest.mark.parametrize(
    ("mode", "save"), [("verify", True), ("extend", False)], ids=["speculative", "chunk-not-written"]
)
def test_other_branches_go_to_sglang_as_they_came(monkeypatch, mode, save):
    op = Op()
    monkeypatch.setattr(api, "qsa_sparse_prefill", op)
    backend, orig = Backend(), Orig()

    assert call(backend, batch(mode=mode), save_kv_cache=save, orig=orig) == "sglang"
    assert orig.calls == [save]
    assert op.calls == [] and backend.token_to_kv_pool.writes == []


def test_a_pool_of_this_ranks_pages_goes_to_sglang(monkeypatch):
    """sglang 1.0.0's logical-page KV sharding keeps only this rank's pages in the pool: its own extend reads the
    prefix from the shard scratch by another slot table, which the op does not take."""
    op = Op()
    monkeypatch.setattr(api, "qsa_sparse_prefill", op)
    backend, orig = Backend(kv_shard_pool=object()), Orig()

    assert call(backend, batch(), orig=orig) == "sglang"
    assert orig.calls == [True]
    assert op.calls == [] and backend.token_to_kv_pool.writes == []


def test_top_k_rows_that_are_not_the_chunks_go_to_sglang(monkeypatch):
    op = Op()
    monkeypatch.setattr(api, "qsa_sparse_prefill", op)
    forward_batch = batch()
    forward_batch.extend_seq_lens_cpu = [3, 6]
    orig = Orig()

    assert call(Backend(), forward_batch, orig=orig) == "sglang"
    assert op.calls == [] and orig.calls == [True]


def test_the_ops_fallback_runs_sglang_without_writing_the_chunk_again(monkeypatch):
    monkeypatch.setattr(api, "qsa_sparse_prefill", Op(FallbackReason.NO_WORKLOAD))
    backend, orig = Backend(), Orig()

    assert call(backend, batch(), orig=orig) == "sglang"
    assert len(backend.token_to_kv_pool.writes) == 1 and orig.calls == [False]
