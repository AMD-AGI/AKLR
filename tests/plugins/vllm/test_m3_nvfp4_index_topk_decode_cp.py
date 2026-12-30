# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""MiniMax-M3's context-parallel decode indexer routes (``IndexCP.score_push``, then the decode indexer's route on
``minimax_m3_index_topk_decode_indices``, the one route on vLLM's top-k) on stand-ins of vLLM's two calls: the push
deferred, the top-k's the op on it where every rank agreed, and vLLM's two in their order wherever the op does not
serve."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook, ranks
from aklr.plugins.vllm.layers.m3_nvfp4_index_topk_decode import api as indexer
from aklr.plugins.vllm.layers.m3_nvfp4_index_topk_decode_cp import api
from aklr.plugins.vllm.layers.m3_nvfp4_index_topk_decode_cp.contract import M3_NVFP4_INDEX_TOPK_DECODE_CP

OPS = "vllm.models.minimax_m3.amd.ops"
DECLARED = {declared.callee: declared for declared in hook.routes()}
PUSH = DECLARED[f"{OPS}.index_cp.host.IndexCP.score_push"]
SCORE = DECLARED[f"{OPS}.nvfp4_index_decode.host.minimax_m3_nvfp4_index_score_decode"]
TOPK = DECLARED[f"{OPS}.index_topk_decode.host.minimax_m3_index_topk_decode_indices"]


@pytest.fixture(autouse=True)
def not_capturing(monkeypatch):
    """No CUDA graph is being captured unless a test says so (``torch.cuda.is_current_stream_capturing`` raises where
    the machine has no GPU)."""
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)


@pytest.fixture
def routes(monkeypatch):
    """vLLM's push and top-k as loggers, its TP group a stand-in, the ranks' agreement and the op as recorders that
    serve unless told to decline (the agreement as it is kept in the state, for a test that wants it)."""
    log, state = [], {"verdict": None, "served": None, "keys": [], "ranks_agreed": ranks.agreed}

    def push(
        cp, iq, index_cache, block_table, seq_lens, init_blocks, local_blocks, width, grid=0, query_len=4
    ):
        log.append(("push", width, query_len))

    def topk(score, topk_idx, seq_lens, *, max_seq_len, query_len):
        log.append(("topk", score))

    originals = {PUSH.route: push, TOPK.route: topk}
    monkeypatch.setattr(api, "original", lambda route, callee=None: originals[route])
    monkeypatch.setattr(indexer, "original", lambda route, callee=None: originals[route])
    distributed = ModuleType("vllm.distributed")
    distributed.get_tp_group = lambda: SimpleNamespace(world_size=4, cpu_group=None, rank_in_group=0)
    monkeypatch.setitem(sys.modules, "vllm", ModuleType("vllm"))
    monkeypatch.setitem(sys.modules, "vllm.distributed", distributed)

    def agreed(op, args, kwargs, key, cpu_group, verdicts):
        state["keys"].append(key)
        return (state["verdict"], None) if state["verdict"] is not None else (None, "kernel_package")

    def served(op, args, kwargs, what, contract_id):
        state["served"] = (args, kwargs)
        return kwargs["topk_idx"]

    monkeypatch.setattr(api.ranks, "agreed", agreed)
    monkeypatch.setattr(api.ranks, "served", served)
    yield log, state
    api.flush()  # a push a test left waiting runs: none is left for the next test
    api.forget()  # and no verdict the ranks agreed on


def _cp(rows=64, width=128):
    return SimpleNamespace(score_rcv=torch.zeros(1024 * width))


def _push_call(cp, rows=64, width=128, query_len=8, grid=0):
    return PUSH.route(
        cp,
        torch.zeros(rows, 128),
        torch.zeros(6, 128, 72, dtype=torch.uint8),
        torch.zeros(rows // query_len, 8192, dtype=torch.int32),
        torch.full((rows // query_len + 4,), 9000, dtype=torch.int32),
        0,
        1,
        width,
        grid=grid,
        query_len=query_len,
    )


_TOPK_IDX = torch.empty(1, 64, 16, dtype=torch.int32)


def _topk_call(score):
    return TOPK.route(
        score, _TOPK_IDX, torch.full((12,), 9000, dtype=torch.int32), max_seq_len=9000, query_len=8
    )


def test_the_routes_are_one_group_with_the_decode_indexers_on_its_forward_for_vllm_0_35():
    for route in (PUSH, SCORE, TOPK):
        assert (
            route.caller == "vllm.models.minimax_m3.amd.indexer_nvfp4.MiniMaxM3IndexerRocmNvfp4Impl.forward"
        )
        assert route.versions == ("0.35.0", "0.36.0") and route.group == "m3_nvfp4_index_topk_decode"


def test_the_push_waits_for_the_top_k_and_the_op_takes_both(routes):
    log, state = routes
    score = _push_call(_cp())
    assert score.shape == (1, 64, 128)  # the receive buffer's view vLLM's push returns, unwritten
    assert log == []
    assert _topk_call(score) is None
    assert log == []
    args, kwargs = state["served"]
    assert args[0].shape == (64, 128) and args[3].shape == (
        8,
    )  # the call's requests, not the batch's lengths
    assert kwargs["max_seq_len"] == 9000 and kwargs["tp_size"] == 4 and kwargs["topk_idx"] is _TOPK_IDX
    assert not api.owns(score)  # the op took the push: none waits


def test_where_the_ranks_agree_the_op_declines_vllms_push_and_then_its_top_k_run(routes):
    log, state = routes
    state["verdict"] = FallbackReason.NO_WORKLOAD
    score = _push_call(_cp())
    assert _topk_call(score) is None
    assert log == [("push", 128, 8), ("topk", score)]
    assert state["served"] is None


def test_inside_a_capture_the_ranks_agree_apart_and_a_point_not_warmed_is_vllms(routes, monkeypatch):
    log, state = routes
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    state["verdict"] = FallbackReason.NOT_WARMED  # the dispatcher's at a Point's first call inside a capture
    score = _push_call(_cp())
    assert _topk_call(score) is None
    assert log == [("push", 128, 8), ("topk", score)] and state["served"] is None
    assert state["keys"][-1][1] is True  # a capture's verdicts are kept apart from the eager calls'


def test_a_top_k_on_scores_the_push_did_not_return_is_vllms_after_the_waiting_push_ran(routes):
    log, _ = routes
    _push_call(_cp())
    assert _topk_call(torch.empty(1, 64, 128)) is FallbackReason.OUT_OF_CONTRACT
    assert log == [("push", 128, 8)]
    api.flush()
    assert log == [("push", 128, 8)]  # it ran once: none waits


def test_another_form_of_push_stays_vllms(routes):
    log, _ = routes
    assert _push_call(_cp(), query_len=4) is FallbackReason.OUT_OF_CONTRACT
    assert _push_call(_cp(), grid=256) is FallbackReason.OUT_OF_CONTRACT
    assert _topk_call(torch.empty(1, 64, 128)) is FallbackReason.OUT_OF_CONTRACT
    assert log == []


def test_a_max_seq_len_past_the_contract_is_vllms_after_a_served_call_of_the_same_shape(routes, monkeypatch):
    log, state = routes
    hi = M3_NVFP4_INDEX_TOPK_DECODE_CP.inputs["max_seq_len"].interval[1]

    # the ranks' agreement as it is, on an op whose dispatcher declines a max_seq_len past the contract's interval
    # (as vLLM's graph capture passes the model's max_model_len) and raises when made to serve one
    def serving(*args, **kwargs):
        if kwargs["max_seq_len"] > hi:
            return FallbackReason.OUT_OF_CONTRACT
        return SimpleNamespace(misc={"module_name": "kernel_package.kernel"})

    def served(op, args, kwargs, what, contract_id):
        if kwargs["max_seq_len"] > hi:
            raise RuntimeError("the dispatcher declines a call the ranks agreed to serve")
        state["served"] = (args, kwargs)
        return kwargs["topk_idx"]

    monkeypatch.setattr(api, "m3_nvfp4_index_topk_decode_cp", SimpleNamespace(serving=serving))
    monkeypatch.setattr(api.ranks, "agreed", state["ranks_agreed"])
    monkeypatch.setattr(api.ranks, "served", served)
    lens = torch.full((12,), 9000, dtype=torch.int32)
    score = _push_call(_cp())
    assert TOPK.route(score, _TOPK_IDX, lens, max_seq_len=9000, query_len=8) is None
    assert log == [] and state["served"] is not None
    score = _push_call(_cp())
    TOPK.route(score, _TOPK_IDX, lens, max_seq_len=hi + 1, query_len=8)
    assert log == [("push", 128, 8), ("topk", score)]  # vLLM's push and top-k, nothing raised
