# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The QSA indexer routes (QSAIndexer.select_decode_tokens and select_prefill_tokens, sglang 0.5.23) on stand-ins
of the indexer and of sglang's batch-invariant switch: what each hands its op, the output width it asks for, the
bound on a row's keys it passes, and the indexers it leaves to sglang."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.layers.qsa_indexer import api

DECODE = "sglang.srt.layers.attention.qsa.qsa_indexer.QSAIndexer.select_decode_tokens"
PREFILL = "sglang.srt.layers.attention.qsa.qsa_indexer.QSAIndexer.select_prefill_tokens"
ROUTES = {declared.target: declared.route for declared in hook.routes()}
ROWS, PAGES, PAGE = 8, 64, 16


class Op:
    """An op's api: takes every call, records what it was handed."""

    def __init__(self, result="the op's selection"):
        self.result, self.calls = result, []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return self.result


def indexer(**changed):
    """Qwen3.8's indexer as the routes read it: indexer_budget 2048 at four tokens a block, 4 index heads."""
    sizes = dict(block_topk=512, compress_ratio=4, token_topk=2048, index_n_heads=4)
    return SimpleNamespace(**sizes | changed)


@pytest.fixture
def sglang(monkeypatch):
    """sglang's batch-invariant switch, off; returns its state."""
    state = SimpleNamespace(batch_invariant=False)
    module = ModuleType("sglang.srt.batch_invariant_ops")
    module.is_batch_invariant_mode_enabled = lambda: state.batch_invariant
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return state


@pytest.fixture
def ops(monkeypatch):
    decode, prefill = Op(), Op()
    monkeypatch.setattr(api, "qsa_indexer_decode_topk", decode)
    monkeypatch.setattr(api, "qsa_indexer_prefill_topk", prefill)
    return SimpleNamespace(decode=decode, prefill=prefill)


def decode_call(self, max_model_len=PAGES * PAGE, **kwargs):
    """select_decode_tokens as QSAIndexer._forward_impl calls it: positional, defer_expansion by name."""
    args = SimpleNamespace(
        q=torch.zeros(ROWS, 8, 128, dtype=torch.bfloat16),
        cache=torch.zeros(2 * PAGES, PAGE, 1, 128, dtype=torch.bfloat16),
        page_table=torch.zeros(ROWS, PAGES, dtype=torch.int32),
        lengths=torch.zeros(ROWS, dtype=torch.int32),
        positions=torch.zeros(ROWS, dtype=torch.int32),
        seq_lens=torch.ones(ROWS, dtype=torch.int32),
    )
    result = ROUTES[DECODE](
        self,
        args.q,
        args.cache,
        args.page_table,
        args.lengths,
        max_model_len,
        args.positions,
        args.seq_lens,
        **kwargs,
    )
    return result, args


def prefill_call(self, keys=1024, **kwargs):
    """select_prefill_tokens as QSAIndexer._forward_impl calls it: positional, max_row_keys by name."""
    args = SimpleNamespace(
        q=torch.zeros(ROWS, 4, 128, dtype=torch.bfloat16),
        keys=torch.zeros(keys, 1, 128, dtype=torch.bfloat16),
        row_starts=torch.zeros(ROWS, dtype=torch.int32),
        row_ends=torch.zeros(ROWS, dtype=torch.int32),
        positions=torch.zeros(ROWS, dtype=torch.int64),
        seq_lens=torch.ones(ROWS, dtype=torch.int32),
    )
    result = ROUTES[PREFILL](
        self, args.q, args.keys, args.row_starts, args.row_ends, args.positions, args.seq_lens, **kwargs
    )
    return result, args


@pytest.mark.parametrize(
    ("kwargs", "width"),
    [({}, 2051), ({"defer_expansion": False}, 2051), ({"defer_expansion": True}, 512)],
    ids=["tokens_by_default", "tokens", "deferred_blocks"],
)
def test_a_decode_call_asks_its_op_for_tokens_or_deferred_blocks(sglang, ops, kwargs, width):
    result, args = decode_call(indexer(), **kwargs)
    assert result == "the op's selection"
    ((call,),) = [ops.decode.calls]
    handed = dict(
        q=args.q,
        k_cache=args.cache,
        page_table=args.page_table,
        lengths=args.lengths,
        positions=args.positions,
        seq_lens=args.seq_lens,
    )
    assert all(call[name] is tensor for name, tensor in handed.items())
    assert call["n_index_heads"] == 4
    assert call["out"].shape == (ROWS, width) and call["out"].dtype == torch.int32
    assert set(call) == {*handed, "n_index_heads", "out"}


@pytest.mark.parametrize(
    ("kwargs", "bound"),
    [({"max_row_keys": 300}, 300), ({"max_row_keys": None}, 1024), ({}, 1024), ({"max_row_keys": 0}, 1024)],
    ids=["sglang_bound", "no_bound", "bound_left_out", "zero_bound"],
)
def test_a_prefill_call_passes_sglangs_bound_on_a_rows_keys_else_every_key(sglang, ops, kwargs, bound):
    result, args = prefill_call(indexer(), **kwargs)
    assert result == "the op's selection"
    ((call,),) = [ops.prefill.calls]
    handed = dict(
        q=args.q,
        keys=args.keys,
        row_starts=args.row_starts,
        row_ends=args.row_ends,
        positions=args.positions,
        seq_lens=args.seq_lens,
    )
    assert all(call[name] is tensor for name, tensor in handed.items())
    assert call["max_row_keys"] == bound and type(call["max_row_keys"]) is int
    assert call["n_index_heads"] == 4
    assert call["out"].shape == (ROWS, 2051) and call["out"].dtype == torch.int32
    assert set(call) == {*handed, "max_row_keys", "n_index_heads", "out"}


@pytest.mark.parametrize(
    "changed",
    [{"block_topk": 256}, {"compress_ratio": 8}, {"token_topk": 1024}],
    ids=["another_block_budget", "another_compress_ratio", "another_token_budget"],
)
def test_another_selection_size_is_left_to_sglang(sglang, ops, changed):
    assert decode_call(indexer(**changed))[0] is FallbackReason.OUT_OF_CONTRACT
    assert prefill_call(indexer(**changed))[0] is FallbackReason.OUT_OF_CONTRACT
    assert not ops.decode.calls and not ops.prefill.calls


def test_batch_invariant_mode_is_left_to_sglang(sglang, ops):
    sglang.batch_invariant = True
    assert decode_call(indexer())[0] is FallbackReason.OUT_OF_CONTRACT
    assert prefill_call(indexer(), max_row_keys=300)[0] is FallbackReason.OUT_OF_CONTRACT
    assert not ops.decode.calls and not ops.prefill.calls


def test_a_decode_whose_logits_span_is_not_the_page_tables_is_left_to_sglang(sglang, ops):
    """sglang scores max_model_len candidates a row; the op takes the page table's span."""
    assert decode_call(indexer(), max_model_len=PAGES * PAGE * 2)[0] is FallbackReason.OUT_OF_CONTRACT
    assert not ops.decode.calls


def test_an_op_that_declines_falls_back(sglang, monkeypatch):
    monkeypatch.setattr(api, "qsa_indexer_decode_topk", Op(FallbackReason.NO_WORKLOAD))
    monkeypatch.setattr(api, "qsa_indexer_prefill_topk", Op(FallbackReason.NO_WORKLOAD))
    assert decode_call(indexer(), defer_expansion=True)[0] is FallbackReason.NO_WORKLOAD
    assert prefill_call(indexer(), max_row_keys=300)[0] is FallbackReason.NO_WORKLOAD
