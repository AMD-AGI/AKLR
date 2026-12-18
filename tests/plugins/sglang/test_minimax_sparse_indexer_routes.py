# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The MiniMax-M3 block index routes (flash_decode_with_topk_idx and flash_prefill_with_topk_index, sglang 1.0.0)
on stand-in tensors: what each hands its op, what it returns in sglang's place, and the calls it leaves to sglang."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.layers.minimax_sparse_indexer import api

_OPS = "sglang.kernels.ops.attention.minimax_sparse"
DECODE = f"{_OPS}.decode.flash_with_topk_idx.flash_decode_with_topk_idx"
PREFILL = f"{_OPS}.prefill.flash_with_topk_idx.flash_prefill_with_topk_index"
ROUTES = {declared.target: declared.route for declared in hook.routes()}
ROWS, TOKENS, BATCH, SLOTS, WIDTH = 4, 40, 3, 4096, 2048
FP8 = torch.float8_e4m3fn


class Op:
    """An op's api: takes every call, records what it was handed."""

    def __init__(self, result="the op's selection"):
        self.result, self.calls = result, []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return self.result


@pytest.fixture
def ops(monkeypatch):
    decode, prefill = Op(), Op()
    monkeypatch.setattr(api, "minimax_decode_index_topk", decode)
    monkeypatch.setattr(api, "minimax_prefill_index_topk", prefill)
    return SimpleNamespace(decode=decode, prefill=prefill)


@pytest.fixture
def radix(monkeypatch):
    """sglang's choice of its JIT radix top-k (on, up to 16384 score blocks); returns its switch."""
    state = SimpleNamespace(on=True)
    module = ModuleType(DECODE.rpartition(".")[0])
    module.decode_topk_uses_jit = lambda blocks, topk: state.on and blocks <= 16384 and topk <= 32
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return state


def decode_args(**changed):
    """flash_decode_with_topk_idx's arguments as minimax_sparse_decode passes them for M3's index head."""
    args = dict(
        q=torch.zeros(ROWS, 1, 128, dtype=torch.bfloat16),
        sink=None,
        k_cache=torch.zeros(SLOTS, 1, 128, dtype=FP8),
        v_cache=None,
        req_to_token=torch.zeros(ROWS + 2, WIDTH, dtype=torch.int32),
        seq_lens=torch.ones(ROWS, dtype=torch.int64),
        max_seqlen=WIDTH,
        slot_ids=torch.arange(ROWS, dtype=torch.int64),
        block_size=128,
        topk=16,
        init_blocks=0,
        local_blocks=1,
        sm_scale=None,
        score_type="max",
        disable_index_value=True,
        use_dense_main_attn=False,
        page_size=1,
        q_scale=None,
        k_scale=None,
        v_scale=None,
    )
    return args | changed


def prefill_args(**changed):
    """flash_prefill_with_topk_index's arguments as minimax_sparse_prefill passes them for M3's index head."""
    cu = torch.tensor([0, 30, 35, TOKENS], dtype=torch.int32)
    args = dict(
        q=torch.zeros(TOKENS, 1, 128, dtype=torch.bfloat16),
        k_cache=torch.zeros(SLOTS, 1, 128, dtype=FP8),
        v_cache=None,
        sink=None,
        req_to_token=torch.zeros(BATCH + 2, WIDTH, dtype=torch.int32),
        slot_ids=torch.arange(BATCH, dtype=torch.int64),
        cu_seqlens=cu,
        seq_lens=torch.tensor([1000, 5, 5], dtype=torch.int32),
        prefix_lens=torch.tensor([970, 0, 0], dtype=torch.int32),
        max_seqlen_q=30,
        max_seqlen_k=1000,
        block_size_q=1,
        block_size_k=128,
        topk=16,
        init_blocks=0,
        local_blocks=1,
        sm_scale=None,
        score_type="max",
        disable_index_value=True,
        cu_seqblocks_q=cu,
        max_seqblock_q=30,
        all_seqblock_q=TOKENS,
        q_scale=None,
        k_scale=None,
        v_scale=None,
        page_size=1,
    )
    return args | changed


def test_a_decode_call_asks_its_op_for_the_index_and_returns_it_as_sglang_does(ops, radix):
    args = decode_args(sm_scale=0.088, k_scale=1.0)
    assert ROUTES[DECODE](**args) == (None, "the op's selection", None)
    ((call,),) = [ops.decode.calls]
    handed = ("q", "k_cache", "req_to_token", "seq_lens", "slot_ids")
    assert all(call[name] is args[name] for name in handed)
    assert call["out"].shape == (1, ROWS, 16) and call["out"].dtype == torch.int32
    assert set(call) == {*handed, "out"}


@pytest.mark.parametrize(
    "changed",
    [
        {"disable_index_value": False},
        {"use_dense_main_attn": True},
        {"score_type": "lse"},
        {"sink": torch.zeros(1, 128)},
        {"topk": 32},
        {"block_size": 64},
        {"init_blocks": 1},
        {"local_blocks": 2},
        {"sm_scale": -1.0},
        {"q_scale": 0.5},
        {"k_scale": 0.5},
        {"k_cache": torch.zeros(SLOTS, 1, 128, dtype=torch.bfloat16)},
        {"q": torch.zeros(ROWS, 2, 128, dtype=torch.bfloat16)},
        {"q": torch.zeros(ROWS, 1, 64, dtype=torch.bfloat16)},
        # past 16384 score blocks sglang selects with its two-stage Triton top-k
        {"req_to_token": torch.zeros(1, 16385 * 128, dtype=torch.int32), "max_seqlen": 16385 * 128},
    ],
    ids=lambda changed: "-".join(changed),
)
def test_a_decode_call_outside_the_op_runs_sglangs(ops, radix, changed):
    assert ROUTES[DECODE](**decode_args(**changed)) == FallbackReason.OUT_OF_CONTRACT
    assert not ops.decode.calls


def test_a_decode_call_runs_sglangs_when_it_selects_without_its_radix_top_k(ops, radix):
    radix.on = False
    assert ROUTES[DECODE](**decode_args()) == FallbackReason.OUT_OF_CONTRACT
    assert not ops.decode.calls


def test_a_prefill_call_asks_its_op_for_the_index_and_returns_it_as_sglang_does(ops):
    args = prefill_args()
    assert ROUTES[PREFILL](**args) == (None, "the op's selection")
    ((call,),) = [ops.prefill.calls]
    handed = ("q", "k_cache", "req_to_token", "slot_ids", "cu_seqlens", "seq_lens", "prefix_lens")
    assert all(call[name] is args[name] for name in handed)
    assert call["out"].shape == (1, TOKENS, 16) and call["out"].dtype == torch.int32
    assert set(call) == {*handed, "out"}


@pytest.mark.parametrize(
    "changed",
    [
        {"disable_index_value": False},
        {"score_type": "lse"},
        {"sink": torch.zeros(1, 128)},
        {"topk": 32},
        {"block_size_q": 64},
        {"block_size_k": 64},
        {"init_blocks": 1},
        {"local_blocks": 2},
        {"sm_scale": -1.0},
        {"k_scale": 0.5},
        # a paged cache gfx950 scores with its fused index top-k
        {"page_size": 128},
        {"k_cache": torch.zeros(SLOTS, 1, 128, dtype=torch.bfloat16)},
        {"q": torch.zeros(TOKENS, 2, 128, dtype=torch.bfloat16)},
    ],
    ids=lambda changed: "-".join(changed),
)
def test_a_prefill_call_outside_the_op_runs_sglangs(ops, changed):
    assert ROUTES[PREFILL](**prefill_args(**changed)) == FallbackReason.OUT_OF_CONTRACT
    assert not ops.prefill.calls


@pytest.mark.parametrize("op", ["decode", "prefill"])
def test_an_op_without_the_workload_runs_sglangs(monkeypatch, radix, op):
    monkeypatch.setattr(api, f"minimax_{op}_index_topk", Op(FallbackReason.NO_WORKLOAD))
    args = decode_args() if op == "decode" else prefill_args()
    assert ROUTES[DECODE if op == "decode" else PREFILL](**args) == FallbackReason.NO_WORKLOAD
