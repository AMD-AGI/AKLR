# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""MiniMax-M3's norm / RoPE / page insert route (``MiniMaxM3SparseAttention._norm_rope_nvfp4_insert``) with the
decode indexer's routes, on stand-ins of vLLM's calls: the insert deferred, the op taking it with the indexer's call,
and vLLM's insert run on the kept call before anything of vLLM's reads the pages."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook
from aklr.plugins.vllm.layers.m3_nvfp4_index_topk_decode import api as indexer
from aklr.plugins.vllm.layers.m3_nvfp4_index_topk_decode_cp import api as cp
from aklr.plugins.vllm.layers.m3_nvfp4_norm_rope_index_topk_decode import api

OPS = "vllm.models.minimax_m3.amd.ops"
DECLARED = {declared.callee: declared for declared in hook.routes()}
INSERT = DECLARED["vllm.models.minimax_m3.amd.model.MiniMaxM3SparseAttention._norm_rope_nvfp4_insert"]
PUSH = DECLARED[f"{OPS}.index_cp.host.IndexCP.score_push"]
SCORE = DECLARED[f"{OPS}.nvfp4_index_decode.host.minimax_m3_nvfp4_index_score_decode"]
TOPK = DECLARED[f"{OPS}.index_topk_decode.host.minimax_m3_index_topk_decode_indices"]


class Layer(SimpleNamespace):
    """A stand-in of vLLM's sparse attention layer: what the routes read, any other attribute its own name."""

    def __getattr__(self, name):
        return name


def _module(monkeypatch, name, **attrs):
    for k in range(1, name.count(".") + 1):
        parent = name.rsplit(".", k)[0]
        if parent not in sys.modules:
            monkeypatch.setitem(sys.modules, parent, ModuleType(parent))
    module = ModuleType(name)
    vars(module).update(attrs)
    monkeypatch.setitem(sys.modules, name, module)


@pytest.fixture
def step(monkeypatch):
    """vLLM's insert, scorer, push and top-k as loggers, a pure decode step's metadata, the ranks agreeing, and the
    two ops as recorders that serve unless told to decline."""
    log = []
    state = {
        "insert_op": None,
        "decline_insert_op": False,
        "index_op": None,
        "cp_op": None,
        "piecewise": False,
    }

    def vllm_insert(qkv, *args, **kwargs):
        log.append(("insert", args[12]))  # the q it writes

    def score(**kwargs):
        log.append(("score", kwargs["score"]))

    def push(
        cp_, iq, index_cache, block_table, seq_lens, init_blocks, local_blocks, width, grid=0, query_len=4
    ):
        log.append(("push", iq))

    def topk(score, topk_idx, seq_lens, *, max_seq_len, query_len):
        log.append(("topk", score))

    _module(monkeypatch, f"{OPS}.norm_rope_nvfp4_insert.host", minimax_m3_norm_rope_nvfp4_insert=vllm_insert)
    metadata = {"layer.0": SimpleNamespace(num_prefills=0)}
    context = SimpleNamespace(attn_metadata=metadata)
    _module(
        monkeypatch,
        "vllm.forward_context",
        get_forward_context=lambda: context,
        in_piecewise_cudagraph=lambda: state["piecewise"],
    )
    _module(
        monkeypatch, "vllm.distributed", get_tp_group=lambda: SimpleNamespace(world_size=4, cpu_group=None)
    )
    originals = {SCORE.route: score, TOPK.route: topk, PUSH.route: push}
    monkeypatch.setattr(indexer, "original", lambda route, callee=None: originals[route])
    monkeypatch.setattr(cp, "original", lambda route, callee=None: originals[route])
    monkeypatch.setattr(cp.ranks, "agreed", lambda *args: (None, "kernel_package"))
    monkeypatch.setattr(cp.ranks, "group", lambda *args: object())

    def cp_op(op, args, kwargs, what, contract_id):
        state["cp_op"] = kwargs
        return kwargs["topk_idx"]

    monkeypatch.setattr(cp.ranks, "served", cp_op)

    def insert_op(**kwargs):
        state["insert_op"] = kwargs
        return FallbackReason.OUT_OF_CONTRACT if state["decline_insert_op"] else kwargs["topk_idx"]

    def index_op(**kwargs):
        state["index_op"] = kwargs
        return kwargs["topk_idx"]

    monkeypatch.setattr(api, "m3_nvfp4_norm_rope_index_topk_decode", insert_op)
    monkeypatch.setattr(indexer, "m3_nvfp4_index_topk_decode", index_op)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    yield log, state, metadata
    api.forget()
    cp.flush()


def _layer(skip_index_topk=False):
    return Layer(
        layer_name="layer.0",
        skip_index_topk=skip_index_topk,
        q_size=16 * 128,
        index_q_size=128,
        indexer=SimpleNamespace(
            index_cache=SimpleNamespace(
                kv_cache=torch.zeros(6, 128, 72, dtype=torch.uint8), query_dtype=torch.float8_e4m3fn
            )
        ),
        q_norm=SimpleNamespace(weight="q_norm", variance_epsilon=1e-6),
        k_norm=SimpleNamespace(weight="k_norm"),
        index_q_norm=SimpleNamespace(weight="index_q_norm"),
        index_k_norm=SimpleNamespace(weight="index_k_norm"),
        rotary_emb=SimpleNamespace(cos_sin_cache="cos_sin_cache"),
        _k_scale=torch.tensor(0.37),  # 0-dim, as vLLM's attention layers register them
        _v_scale=torch.tensor(0.21),
        num_heads=16,
        num_kv_heads=1,
        num_idx_heads=1,
    )


def _insert(layer, rows=8):
    return INSERT.route(
        layer, torch.zeros(rows, 20 * 128), torch.zeros(rows), torch.zeros(rows), torch.zeros(rows)
    )


def _seq_lens():
    return torch.full((4,), 9000, dtype=torch.int32)


def _score(layer, index_q, score, query_len=8):
    return SCORE.route(
        q_idx=index_q.view(index_q.shape[0], 1, 128),
        index_cache=layer.indexer.index_cache.kv_cache,
        score=score,
        block_table="block_table",
        seq_lens=_seq_lens(),
        init_blocks=0,
        local_blocks=1,
        query_len=query_len,
        max_seq_len=9000,
    )


def _topk(score, topk_idx="topk_idx"):
    return TOPK.route(score, topk_idx, _seq_lens(), max_seq_len=9000, query_len=8)


def test_the_insert_route_is_in_the_indexers_group_on_the_attentions_forward_for_vllm_0_35():
    assert INSERT.caller == "vllm.models.minimax_m3.amd.model.MiniMaxM3SparseAttention.forward"
    assert INSERT.versions == ("0.35.0", "0.36.0") and INSERT.group == SCORE.group == TOPK.group == PUSH.group


def test_the_insert_waits_for_the_indexers_top_k_and_the_op_takes_both(step):
    log, state, _ = step
    layer = _layer()
    q, index_q = _insert(layer)
    assert q.shape == (8, 16 * 128) and index_q.shape == (8, 128) and index_q.dtype == torch.float8_e4m3fn
    score = torch.empty(1, 8, 128)
    assert _score(layer, index_q, score) is None
    assert _topk(score) is None
    assert log == [] and state["index_op"] is None  # neither vLLM's insert nor the indexer op alone ran
    kwargs = state["insert_op"]
    assert kwargs["q_out"].shape == (8, 16, 128) and kwargs["q_out"].data_ptr() == q.data_ptr()
    assert kwargs["index_q_out"].data_ptr() == index_q.data_ptr() and kwargs["seq_lens"].shape == (1,)
    assert kwargs["topk_idx"] == "topk_idx" and kwargs["max_seq_len"] == 9000
    # the contract's shape, from vLLM's 0-dim buffers
    assert kwargs["k_scale"].shape == (1,) and kwargs["v_scale"].shape == (1,)
    api.flush()
    assert log == []  # the op took the insert: none is kept


def test_where_the_op_declines_vllms_insert_runs_and_then_the_indexers_own_path(step):
    log, state, _ = step
    state["decline_insert_op"] = True
    layer = _layer()
    q, index_q = _insert(layer)
    score = torch.empty(1, 8, 128)
    _score(layer, index_q, score)
    assert _topk(score) is None
    assert log == [("insert", q)]
    assert state["index_op"]["q"].data_ptr() == index_q.data_ptr()


@pytest.mark.parametrize(
    "path", ["other rows a request", "scores the scorer did not name", "no scorer's call"]
)
def test_every_way_back_to_vllms_indexer_runs_the_kept_insert_first(step, path):
    log, _, _ = step
    layer = _layer()
    q, index_q = _insert(layer)
    score = torch.empty(1, 8, 128)
    if path == "other rows a request":
        assert _score(layer, index_q, score, query_len=4) is FallbackReason.OUT_OF_CONTRACT
        assert log == [("insert", q)]
        return
    if path == "scores the scorer did not name":
        _score(layer, index_q, score)
        assert _topk(torch.empty(1, 8, 128)) is FallbackReason.OUT_OF_CONTRACT
        assert log == [("insert", q), ("score", score)]
        return
    assert _topk(score) is FallbackReason.OUT_OF_CONTRACT
    assert log == [("insert", q)]


def test_the_context_parallel_paths_run_the_kept_insert_first(step):
    log, state, _ = step
    layer = _layer()
    q, index_q = _insert(layer)
    cp_buffers = SimpleNamespace(score_rcv=torch.zeros(1024 * 128))
    cache = layer.indexer.index_cache.kv_cache
    args = (cp_buffers, index_q, cache, torch.zeros(1, 8192, dtype=torch.int32), _seq_lens(), 0, 1, 128)
    assert PUSH.route(*args, query_len=4) is FallbackReason.OUT_OF_CONTRACT  # vLLM's push next
    assert log == [("insert", q)]
    log.clear()
    q, index_q = _insert(layer)
    score = PUSH.route(cp_buffers, index_q, cache, *args[3:], query_len=8)
    assert _topk(score, torch.empty(1, 8, 16, dtype=torch.int32)) is None
    assert log == [("insert", q)] and state["cp_op"] is not None


def test_a_full_graphs_capture_takes_the_insert_within_its_forward(step, monkeypatch):
    """A FULL graph is captured whole: the indexer's top-k runs in the same capture and takes the kept insert, so
    nothing stays kept for a later step."""
    log, state, _ = step
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    layer = _layer()
    q, index_q = _insert(layer)
    score = torch.empty(1, 8, 128)
    _score(layer, index_q, score)
    assert _topk(score) is None and state["insert_op"]["q_out"].data_ptr() == q.data_ptr()
    api.flush()
    assert log == []  # nothing kept: no vLLM insert left to run


def test_a_piecewise_graphs_step_stays_vllms_insert(step):
    """A PIECEWISE graph's 8- and 16-token captures run on a dummy batch of one token a request, decode rows to
    vLLM's metadata, and their replays are mixed and prefill steps: the insert is recorded with the capture."""
    log, state, _ = step
    state["piecewise"] = True
    assert _insert(_layer()) is FallbackReason.OUT_OF_CONTRACT
    api.flush()
    assert log == []  # nothing kept: vLLM's insert runs in the graph itself


@pytest.mark.parametrize(
    "rows, skip_index_topk, prefills",
    [(24, False, 0), (8, True, 0), (8, False, 1)],
    ids=["another row count", "a layer reusing another's top-k", "a mixed step"],
)
def test_another_call_stays_vllms_insert(step, rows, skip_index_topk, prefills):
    log, _, metadata = step
    metadata["layer.0"].num_prefills = prefills
    assert _insert(_layer(skip_index_topk), rows) is FallbackReason.OUT_OF_CONTRACT
    api.flush()
    assert log == []
