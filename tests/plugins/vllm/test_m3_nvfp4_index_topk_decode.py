# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""MiniMax-M3's decode indexer routes (``minimax_m3_nvfp4_index_score_decode``, then
``minimax_m3_index_topk_decode_indices``) on stand-ins of vLLM's two calls: the scorer's call deferred, the top-k's
the op on it, and vLLM's two in their order wherever the op does not serve."""

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook
from aklr.plugins.vllm.layers.m3_nvfp4_index_topk_decode import api

HOST = "vllm.models.minimax_m3.amd.ops"
DECLARED = {declared.callee: declared for declared in hook.routes()}
SCORE = DECLARED[f"{HOST}.nvfp4_index_decode.host.minimax_m3_nvfp4_index_score_decode"]
TOPK = DECLARED[f"{HOST}.index_topk_decode.host.minimax_m3_index_topk_decode_indices"]


@pytest.fixture
def calls(monkeypatch):
    """The originals as loggers, and the op as a recorder that serves unless told to decline."""
    log, served = [], {"decline": False, "kwargs": None}

    def score(**kwargs):
        log.append(("score", kwargs["score"]))

    def topk(score, topk_idx, seq_lens, *, max_seq_len, query_len):
        log.append(("topk", score))

    originals = {SCORE.route: score, TOPK.route: topk}
    monkeypatch.setattr(api, "original", lambda route, callee=None: originals[route])

    def op(**kwargs):
        served["kwargs"] = kwargs
        return FallbackReason.OUT_OF_CONTRACT if served["decline"] else kwargs["topk_idx"]

    monkeypatch.setattr(api, "m3_nvfp4_index_topk_decode", op)
    yield log, served
    # a scorer's call a test left waiting runs on a top-k call of other scores: none is left for the next test
    _topk_call(torch.empty(0))


def _score_call(score, query_len=8, rows=16):
    return SCORE.route(
        q_idx=torch.zeros(rows, 1, 128),
        index_cache="index_cache",
        score=score,
        block_table="block_table",
        seq_lens=torch.full((4,), 9000, dtype=torch.int32),
        init_blocks=0,
        local_blocks=1,
        query_len=query_len,
        max_seq_len=9000,
    )


def _topk_call(score):
    return TOPK.route(
        score, "topk_idx", torch.full((4,), 9000, dtype=torch.int32), max_seq_len=9000, query_len=8
    )


def test_the_routes_are_one_group_on_the_indexers_forward_for_vllm_0_35():
    for route in (SCORE, TOPK):
        assert (
            route.caller == "vllm.models.minimax_m3.amd.indexer_nvfp4.MiniMaxM3IndexerRocmNvfp4Impl.forward"
        )
        assert route.versions == ("0.35.0", "0.36.0")


def test_the_scorers_call_waits_for_the_top_k_and_the_op_takes_both(calls):
    log, served = calls
    score = torch.empty(1, 16, 128)
    assert _score_call(score) is None
    assert log == []  # nothing ran: the call waits for the top-k route
    assert _topk_call(score) is None
    assert log == []
    kwargs = served["kwargs"]
    assert kwargs["max_seq_len"] == 9000 and kwargs["topk_idx"] == "topk_idx"
    assert kwargs["seq_lens"].shape == (2,)  # the requests of the call's 16 rows, not the batch's buffer
    # the op took the call: no scorer's call waits for a next top-k
    assert _topk_call(score) is FallbackReason.OUT_OF_CONTRACT and log == []


def test_where_the_op_declines_vllms_scorer_and_then_its_top_k_run(calls):
    log, served = calls
    served["decline"] = True
    score = torch.empty(1, 16, 128)
    _score_call(score)
    assert _topk_call(score) is None
    assert log == [("score", score), ("topk", score)]


def test_a_top_k_on_scores_the_scorer_did_not_name_is_vllms_after_the_waiting_scorer_ran(calls):
    log, _ = calls
    named, other = torch.empty(1, 16, 128), torch.empty(1, 16, 128)
    _score_call(named)
    assert _topk_call(other) is FallbackReason.OUT_OF_CONTRACT
    assert log == [("score", named)]
    # the waiting call ran once: a next top-k on its scores finds none
    assert _topk_call(named) is FallbackReason.OUT_OF_CONTRACT and log == [("score", named)]


def test_another_count_of_rows_a_request_stays_vllms(calls):
    log, _ = calls
    score = torch.empty(1, 16, 128)
    assert _score_call(score, query_len=4) is FallbackReason.OUT_OF_CONTRACT
    assert _topk_call(score) is FallbackReason.OUT_OF_CONTRACT
    assert log == []
