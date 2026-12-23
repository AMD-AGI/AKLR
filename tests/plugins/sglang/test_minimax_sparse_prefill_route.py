# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The MiniMax-M3 sparse prefill routes (sglang 1.0.0): the Gluon prefill that minimax_sparse_prefill runs on gfx950
and the Triton kernel it falls back to both go to minimax_sparse_prefill's op with the batch's tensors as they are;
what the op does not take (a sink, other block sizes, HiSparse's slot remap, the 16-head pair kernel's quantized
output, an NVFP4 pool) stays on sglang."""

import inspect
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.layers.minimax_sparse_prefill import api

_PREFILL = "sglang.kernels.ops.attention.minimax_sparse.prefill"
GLUON = f"{_PREFILL}.gluon_prefill.gluon_sparse_prefill"
TRITON = f"{_PREFILL}.topk_sparse.flash_prefill_with_gqa_share_sparse"
ROUTES = {declared.target: declared.route for declared in hook.routes()}

ROWS, BATCH, HEADS, DIM, SLOTS, REQS, CONTEXT, TOPK = 6, 2, 8, 128, 64, 3, 32, 16


class Op:
    """The op's api: records each call, returns ``result``."""

    def __init__(self, result=None):
        self.result, self.calls = result, []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        if self.result is not None:
            return self.result
        return torch.ones_like(kwargs["q"])


def batch():
    return {
        "q": torch.zeros(ROWS, HEADS, DIM, dtype=torch.bfloat16),
        "k_cache": torch.zeros(SLOTS, 1, DIM, dtype=torch.float8_e4m3fn),
        "v_cache": torch.zeros(SLOTS, 1, DIM, dtype=torch.float8_e4m3fn),
        "req_to_token": torch.zeros(REQS, CONTEXT, dtype=torch.int32),
        "topk_idx": torch.zeros(1, ROWS, TOPK, dtype=torch.int32),
        "cu_seqlens": torch.tensor([0, 3, 6], dtype=torch.int32),
        "seq_lens": torch.tensor([3, 5], dtype=torch.int32),
        "prefix_lens": torch.tensor([0, 2], dtype=torch.int32),
    }


def gluon(op, **overrides):
    b = batch()
    args = dict(
        q=b["q"], k_cache=b["k_cache"], v_cache=b["v_cache"], topk_idx=b["topk_idx"],
        req_to_token=b["req_to_token"], req_pool_indices=torch.tensor([2, 0]), cu_seqlens=b["cu_seqlens"],
        seq_lens=b["seq_lens"], prefix_lens=b["prefix_lens"], seq_lens_cpu=b["seq_lens"], block_size_k=128,
        sm_scale=0.25, k_scale=0.5, v_scale=None, out_quant="", q_lens_cpu=[3, 3],
    )  # fmt: skip
    args.update(overrides)
    return ROUTES[GLUON](**args), args


def triton(op, **overrides):
    b = batch()
    args = dict(
        q=b["q"], k_cache=b["k_cache"], v_cache=b["v_cache"], sink=None, req_to_token=b["req_to_token"],
        slot_ids=torch.tensor([2, 0]), topk_idx=b["topk_idx"], block_size_q=1, block_size_k=128,
        cu_seqlens=b["cu_seqlens"], seq_lens=b["seq_lens"], prefix_lens=b["prefix_lens"], max_seqlen_q=3,
        sm_scale=None, cu_seqblocks_q=b["cu_seqlens"], max_seqblock_q=3, q_scale=None, k_scale=None,
        v_scale=2.0, loc_mapping=None,
    )  # fmt: skip
    args.update(overrides)
    return ROUTES[TRITON](**args), args


def test_the_routes_take_sglangs_parameters():
    assert list(inspect.signature(ROUTES[GLUON]).parameters) == [
        "q", "k_cache", "v_cache", "topk_idx", "req_to_token", "req_pool_indices", "cu_seqlens", "seq_lens",
        "prefix_lens", "seq_lens_cpu", "block_size_k", "sm_scale", "k_scale", "v_scale", "out_quant", "q_lens_cpu",
    ]  # fmt: skip
    assert list(inspect.signature(ROUTES[TRITON]).parameters) == [
        "q", "k_cache", "v_cache", "sink", "req_to_token", "slot_ids", "topk_idx", "block_size_q", "block_size_k",
        "cu_seqlens", "seq_lens", "prefix_lens", "max_seqlen_q", "sm_scale", "cu_seqblocks_q", "max_seqblock_q",
        "q_scale", "k_scale", "v_scale", "loc_mapping",
    ]  # fmt: skip


def test_the_gluon_prefill_goes_to_the_op(monkeypatch):
    op = Op()
    monkeypatch.setattr(api, "minimax_sparse_prefill", op)

    output, args = gluon(op)

    (call,) = op.calls
    for name in ("k_cache", "v_cache", "req_to_token", "cu_seqlens", "seq_lens", "prefix_lens"):
        assert call[name] is args[name]
    assert call["slot_ids"] is args["req_pool_indices"]
    assert torch.equal(call["topk_idx"], args["topk_idx"]) and torch.equal(call["q"], args["q"])
    assert (call["sm_scale"], call["k_scale"], call["v_scale"]) == (0.25, 0.5, 1.0)
    assert output.shape == (ROWS, HEADS, DIM)


@pytest.mark.parametrize(
    ("seq_lens_cpu", "q_lens_cpu", "fresh"),
    [([3, 5], [3, 3], False), ([3, 3], [3, 3], True), ([3, 3], None, False)],
    ids=["prefix", "fresh", "no_rows"],
)
def test_the_gluon_prefill_says_whether_the_batch_is_fresh(monkeypatch, seq_lens_cpu, q_lens_cpu, fresh):
    op = Op()
    monkeypatch.setattr(api, "minimax_sparse_prefill", op)

    gluon(op, seq_lens_cpu=torch.tensor(seq_lens_cpu, dtype=torch.int32), q_lens_cpu=q_lens_cpu)

    assert [call["fresh"] for call in op.calls] == [fresh]


def test_a_fresh_batch_no_kernel_serves_fresh_goes_to_the_op_as_any_batch(monkeypatch):
    class FreshNotServed(Op):
        def __call__(self, **kwargs):
            super().__call__(**kwargs)
            return FallbackReason.NO_WORKLOAD if kwargs["fresh"] else torch.ones_like(kwargs["q"])

    op = FreshNotServed()
    monkeypatch.setattr(api, "minimax_sparse_prefill", op)

    output, _ = gluon(op, seq_lens_cpu=torch.tensor([3, 3], dtype=torch.int32))

    assert [call["fresh"] for call in op.calls] == [True, False]
    assert output.shape == (ROWS, HEADS, DIM)


def test_the_gluon_prefill_hands_over_the_tokens_of_its_contexts_in_whole_blocks(monkeypatch):
    op = Op()
    monkeypatch.setattr(api, "minimax_sparse_prefill", op)

    gluon(op, seq_lens_cpu=torch.tensor([129, 5], dtype=torch.int32))

    assert op.calls[0]["context_tokens"] == 256 + 128


def test_contexts_past_sglangs_scratch_stay_on_sglang(monkeypatch):
    op = Op()
    monkeypatch.setattr(api, "minimax_sparse_prefill", op)

    assert gluon(op, seq_lens_cpu=torch.tensor([2**21, 1]))[0] is FallbackReason.OUT_OF_CONTRACT
    assert op.calls == []


def test_the_triton_prefill_bounds_its_contexts_by_a_narrow_table_alone(monkeypatch):
    op = Op()
    monkeypatch.setattr(api, "minimax_sparse_prefill", op)

    triton(op)
    wide = torch.zeros(1, dtype=torch.int32).expand(REQS, 1048580)

    assert op.calls[0]["context_tokens"] == BATCH * 128
    assert triton(op, req_to_token=wide)[0] is FallbackReason.OUT_OF_CONTRACT
    assert len(op.calls) == 1


@pytest.mark.parametrize("prefill", [gluon, triton])
def test_a_call_whose_scratch_does_not_fit_goes_back_to_sglang(monkeypatch, prefill):
    def out_of_memory(**_):
        raise torch.OutOfMemoryError

    monkeypatch.setattr(api, "minimax_sparse_prefill", out_of_memory)

    assert isinstance(prefill(None)[0], FallbackReason)


def test_the_triton_prefill_has_no_host_lengths_to_say_a_batch_is_fresh(monkeypatch):
    op = Op()
    monkeypatch.setattr(api, "minimax_sparse_prefill", op)

    triton(op)

    assert op.calls[0]["fresh"] is False


def test_the_gluon_prefill_without_a_scale_uses_the_heads(monkeypatch):
    op = Op()
    monkeypatch.setattr(api, "minimax_sparse_prefill", op)

    gluon(op, sm_scale=None)

    assert op.calls[0]["sm_scale"] == DIM**-0.5


def test_the_triton_prefill_goes_to_the_op_its_query_scale_in_sm_scale(monkeypatch):
    op = Op()
    monkeypatch.setattr(api, "minimax_sparse_prefill", op)

    output, args = triton(op, q_scale=0.5)

    (call,) = op.calls
    assert call["slot_ids"] is args["slot_ids"] and call["topk_idx"] is args["topk_idx"]
    assert (call["sm_scale"], call["k_scale"], call["v_scale"]) == (DIM**-0.5 * 0.5, 1.0, 2.0)
    assert output.shape == (ROWS, HEADS, DIM)


@pytest.mark.parametrize(
    "overrides",
    [
        {"sink": torch.zeros(HEADS)},
        {"block_size_q": 2},
        {"block_size_k": 64},
        {"loc_mapping": torch.zeros(SLOTS, dtype=torch.int64)},
        {"k_cache": SimpleNamespace(shape=(SLOTS, 1, DIM))},
    ],
    ids=["sink", "block_size_q", "block_size_k", "loc_mapping", "nvfp4"],
)
def test_what_the_op_does_not_take_stays_on_the_triton_prefill(monkeypatch, overrides):
    op = Op()
    monkeypatch.setattr(api, "minimax_sparse_prefill", op)

    output, _ = triton(op, **overrides)

    assert output is FallbackReason.OUT_OF_CONTRACT and op.calls == []


@pytest.mark.parametrize(
    "overrides",
    [{"block_size_k": 64}, {"k_cache": SimpleNamespace(shape=(SLOTS, 1, DIM))}],
    ids=["block_size_k", "nvfp4"],
)
def test_what_the_op_does_not_take_stays_on_the_gluon_prefill(monkeypatch, overrides):
    op = Op()
    monkeypatch.setattr(api, "minimax_sparse_prefill", op)

    output, _ = gluon(op, **overrides)

    assert output is FallbackReason.OUT_OF_CONTRACT and op.calls == []


@pytest.mark.parametrize(
    ("pair", "served"),
    [(SimpleNamespace(can_use_pair_prefill=lambda q, fp8_pool: fp8_pool), False),
     (SimpleNamespace(can_use_pair_prefill=lambda q, fp8_pool: False), True), (None, True)],
    ids=["pair", "pair_declines", "no_pair_kernel"],
)  # fmt: skip
def test_a_quantized_output_stays_on_sglang_where_the_pair_kernel_runs(monkeypatch, pair, served):
    op = Op()
    monkeypatch.setattr(api, "minimax_sparse_prefill", op)
    module = ModuleType(f"{_PREFILL}.gluon_prefill")
    module.gluon_prefill_pair_gfx950 = pair
    monkeypatch.setitem(sys.modules, module.__name__, module)

    output, _ = gluon(op, out_quant="fp8")

    assert (output is FallbackReason.OUT_OF_CONTRACT) is not served
    assert len(op.calls) == served


def test_the_ops_fallback_goes_back_to_sglang(monkeypatch):
    monkeypatch.setattr(api, "minimax_sparse_prefill", Op(FallbackReason.NO_WORKLOAD))

    assert gluon(None)[0] is FallbackReason.NO_WORKLOAD
    assert triton(None)[0] is FallbackReason.NO_WORKLOAD
