# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The route of Kimi-K3.1's DSA top-k merge (``kimi_k3_vllm_dsa_topk_merge``) around vLLM 0.35.0's
``_merge_dcp_topk_global``: the op's collectives wait on every rank of the DCP group, so every rank's call reaches the
same verdict, whatever its own logits' width and row stride and whether vLLM passes it row_starts; what every rank has
alike declines a call before the group is asked."""

import sys
from types import SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook, ranks
from aklr.plugins.vllm.models.kimi_k3.dsa_topk_merge import api

WORLD, TOPK = 8, 2048
MERGE_CALLEE = "vllm.model_executor.layers.sparse_attn_indexer._merge_dcp_topk_global"
(MERGE,) = (declared.route for declared in hook.routes() if declared.callee == MERGE_CALLEE)


@pytest.fixture
def route(monkeypatch):
    """The route with a DCP group of 8 that is torch.distributed's default group, the agreement and the launch
    recorded."""
    seen = SimpleNamespace(keys=[], calls=[], served=0)
    dcp = SimpleNamespace(ranks=list(range(WORLD)), cpu_group=object(), device_group=object())
    parallel_state = SimpleNamespace(get_dcp_group=lambda: dcp)
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(distributed=SimpleNamespace()))
    monkeypatch.setitem(sys.modules, "vllm.distributed", SimpleNamespace(parallel_state=parallel_state))
    monkeypatch.setitem(sys.modules, "vllm.distributed.parallel_state", parallel_state)
    monkeypatch.setitem(sys.modules, "tests_dsa_topk_merge_kernel.kernel", SimpleNamespace(GROUPS={}))
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group=None: WORLD)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda group=None: 0)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    def agreed(op, args, kwargs, key, cpu_group, verdicts):
        assert cpu_group is dcp.cpu_group
        seen.keys.append(key)
        seen.calls.append(kwargs)
        return None, "tests_dsa_topk_merge_kernel"

    def served(op, args, kwargs, what, contract_id):
        seen.served += 1
        # the op's ids and counts: a row's ids 0, 8, 16, ...
        ids = torch.arange(TOPK, dtype=torch.int32).mul(WORLD).expand_as(kwargs["topk_indices"]).contiguous()
        return ids, torch.full((ids.shape[0],), TOPK, dtype=torch.int32)

    monkeypatch.setattr(ranks, "agreed", agreed)
    monkeypatch.setattr(ranks, "served", served)
    api.forget()
    yield seen
    api.forget()


def merge(logits, topk_indices, row_starts=None, **kwargs):
    return MERGE(logits, topk_indices, TOPK, 0, WORLD, 1, row_starts, **kwargs)


def test_every_rank_reaches_the_same_key(route):
    """A rank with an empty shard (0-wide logits, no row_starts) and one with a padded shard key the call alike."""
    rows = api.MIN_ROWS
    empty = merge(torch.empty((rows, 0)), torch.full((rows, TOPK), -1, dtype=torch.int32))
    padded = torch.zeros((rows, 4352))[:, :4100]
    full = merge(padded, torch.zeros((rows, TOPK), dtype=torch.int32), torch.zeros(rows, dtype=torch.int32))
    assert empty is None and full is None and route.served == 2
    assert route.keys[0] == route.keys[1]
    for call in route.calls:
        assert call["storage"] == "strided_rows" and "counts" not in call
        assert call["row_starts"].dtype == torch.int32 and call["row_starts"].shape == (rows,)
        # the op's ids are its own: the dispatcher declines an output sharing a byte with an input
        assert "ids" not in call


def test_the_ids_are_written_over_the_candidates(route):
    """As vLLM's merge writes them: the op's ids in topk_indices, in place."""
    rows = api.MIN_ROWS
    indices = torch.zeros((rows, TOPK), dtype=torch.int32)
    assert merge(torch.zeros((rows, 4096)), indices, torch.zeros(rows, dtype=torch.int32)) is None
    assert indices.equal(torch.arange(TOPK, dtype=torch.int32).mul(WORLD).expand(rows, TOPK))


@pytest.mark.parametrize("case", ["few_rows", "topk", "interleave"])
def test_what_every_rank_has_alike_declines_before_the_group(route, case):
    rows = api.MIN_ROWS - 1 if case == "few_rows" else api.MIN_ROWS
    logits = torch.zeros((rows, 4096))
    indices = torch.zeros((rows, TOPK), dtype=torch.int32)
    topk = 1024 if case == "topk" else TOPK
    interleave = 2 if case == "interleave" else 1
    verdict = MERGE(logits, indices, topk, 0, WORLD, interleave)
    assert verdict is FallbackReason.OUT_OF_CONTRACT
    assert route.keys == [] and route.served == 0


def test_a_graph_capture_is_vllms(route, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    rows = api.MIN_ROWS
    verdict = merge(torch.zeros((rows, 4096)), torch.zeros((rows, TOPK), dtype=torch.int32))
    assert verdict is FallbackReason.OUT_OF_CONTRACT and route.keys == []
