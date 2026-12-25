# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The DCP top-k and merge routes: the merge on the calls SGLang 1.0.0's forward_mla_rocm makes for Kimi-K3.1's DSA
layer under DCP 8 (V-projected partials of 96 heads by 128 values, the daily's path), and the top-k asking the
dispatcher before it communicates."""

import sys
from types import SimpleNamespace

import pytest
import torch

from aklr.core.contract.fastkey import FastKeyCodec, FastKeyFnGenerator
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.layers.dsa_dcp_select_compact import api  # noqa: F401  (declares the routes)
from aklr.plugins.sglang.layers.dsa_dcp_select_compact.contract import DSA_DCP_SELECT_COMPACT
from aklr.plugins.sglang.models.kimi_k3 import api as kimi_k3_api
from aklr.plugins.sglang.models.kimi_k3.contract import KIMI_K3_DCP_VERIFY_EXCHANGE

_TARGET = "sglang.srt.models.deepseek_common.attention_forward_methods.forward_mla_rocm.dcp_a2a_lse_reduce"
REDUCE = {declared.target: declared.route for declared in hook.routes()}[_TARGET]
_LOAD_TARGET = "sglang.srt.model_executor.model_runner.ModelRunner.load_model"
LOAD = {declared.target: declared.route for declared in hook.routes()}[_LOAD_TARGET]


def key_of(contract):
    """The contract's own test of a call, as the dispatcher runs it: None for a call outside the contract."""
    return FastKeyFnGenerator(FastKeyCodec.from_contract(contract), None).generate()


class OnCuda(torch.Tensor):
    """A CPU tensor that says it is on the GPU, as the route asks."""

    @property
    def is_cuda(self):
        return True


@pytest.fixture
def exchange(monkeypatch):
    calls = []
    monkeypatch.setattr(kimi_k3_api, "kimi_k3_dcp_verify_exchange", lambda **kwargs: calls.append(kwargs))
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda *args: 8)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda *args: 3)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)  # the calls' tensors are on the CPU
    assert LOAD(lambda runner: "loaded", None) == "loaded"  # the model's load builds the empty rows
    return calls


def reduce_call(rows, head_dim, **kwargs):
    part = torch.zeros(rows, 96, head_dim, dtype=torch.bfloat16).as_subclass(OnCuda)
    lse = torch.zeros(rows, 96, dtype=torch.float32)
    group = SimpleNamespace(ranks=list(range(8)), world_size=8, rank_in_group=3)
    return REDUCE(part, lse, group, is_lse_base_on_e=True, comm_backend="a2a", **kwargs)


@pytest.mark.parametrize(("rows", "head_dim"), [(10, 128), (40, 128), (70, 128), (80, 128)])
def test_the_daily_merge_goes_to_the_exchange(exchange, rows, head_dim):
    out = reduce_call(rows, head_dim)
    assert out.shape == (rows, 12, head_dim)
    (call,) = exchange
    assert key_of(KIMI_K3_DCP_VERIFY_EXCHANGE)({"gate": None} | call) is not None  # the api's default
    assert call["part"].shape == (rows, 96, head_dim) and call["lse"].shape == (rows, 96)
    assert call["tp_size"] == 8 and call["base_e"] is True and call["out"] is out
    assert call["empty"].shape == (rows,) and not call["empty"].any()


@pytest.mark.parametrize(("rows", "head_dim"), [(10, 512), (10, 256), (129, 128)])
def test_other_merges_stay_with_sglang(exchange, rows, head_dim):
    assert reduce_call(rows, head_dim) is FallbackReason.OUT_OF_CONTRACT
    assert exchange == []


def test_the_exchange_reads_empty_rows_filled_at_the_models_load(exchange, monkeypatch):
    """A first call made inside a graph capture, or on another stream, fills nothing: it reads the load's zeros."""
    part = torch.zeros(10, 96, 128, dtype=torch.bfloat16).as_subclass(OnCuda)
    lse = torch.zeros(10, 96, dtype=torch.float32)
    group = SimpleNamespace(ranks=list(range(8)), world_size=8, rank_in_group=3)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(torch, "zeros", lambda *args, **kwargs: pytest.fail("zeros filled during a call"))
    for _ in range(2):
        REDUCE(part, lse, group, is_lse_base_on_e=True, comm_backend="a2a")
    first, second = (call["empty"] for call in exchange)
    assert first.data_ptr() == second.data_ptr() and first.shape == (10,) and not first.any()


class OnEighthGpu(OnCuda):
    """One that also says it is on cuda:7, a device no other test fills rows for."""

    @property
    def device(self):
        return torch.device("cuda", 7)


def test_the_models_load_publishes_the_empty_rows_only_after_their_fill_has_run(exchange, monkeypatch):
    def merge():
        part = torch.zeros(10, 96, 128, dtype=torch.bfloat16).as_subclass(OnEighthGpu)
        lse = torch.zeros(10, 96, dtype=torch.float32).as_subclass(OnEighthGpu)
        group = SimpleNamespace(ranks=list(range(8)), world_size=8, rank_in_group=3)
        return REDUCE(part, lse, group, is_lse_base_on_e=True, comm_backend="a2a")

    during_the_wait = []
    zeros = torch.zeros
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 7)
    monkeypatch.setattr(torch, "zeros", lambda *args, device=None, **kwargs: zeros(*args, **kwargs))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: during_the_wait.append(merge()))
    assert LOAD(lambda runner: "loaded", None) == "loaded"
    assert during_the_wait == [FallbackReason.OUT_OF_CONTRACT] and exchange == []
    assert merge().shape == (10, 12, 128) and len(exchange) == 1


def test_a_merge_before_the_models_load_stays_with_sglang(exchange):
    part = torch.zeros(10, 96, 128, dtype=torch.bfloat16, device="meta").as_subclass(OnCuda)
    lse = torch.zeros(10, 96, dtype=torch.float32, device="meta")
    group = SimpleNamespace(ranks=list(range(8)), world_size=8, rank_in_group=3)
    out = REDUCE(part, lse, group, is_lse_base_on_e=True, comm_backend="a2a")
    assert out is FallbackReason.OUT_OF_CONTRACT and exchange == []


_TOPK_TARGET = "sglang.srt.layers.attention.dsa.dsa_dcp_sharded_hip.DcpTopKHip.__call__"
TOPK = {declared.target: declared.route for declared in hook.routes()}[_TOPK_TARGET]


def _fake_sglang(monkeypatch, calls):
    """The sglang names the top-k route reads, on a DCP group of 8 this rank is the fourth of."""

    def all_gather(tensor, dim=0):
        calls.append("all_gather")
        return torch.cat([tensor] * 8, dim)

    def local_candidates(logits, local_lens, *, world, rank):
        calls.append("candidates")
        rows = local_lens.shape[0]
        return logits.new_zeros((rows, 2048)), torch.zeros((rows, 2048), dtype=torch.int32)

    parallel = SimpleNamespace(
        attn_dcp_size=8, attn_dcp_rank=3, dcp_group=SimpleNamespace(all_gather=all_gather)
    )
    modules = {
        "sglang.srt.runtime_context": SimpleNamespace(get_parallel=lambda: parallel),
        "sglang.srt.layers.attention.dsa.dsa_dcp_sharded_hip": SimpleNamespace(
            dcp_local_candidates_hip=local_candidates
        ),
        "sglang.kernels.ops.attention.dsa.dcp_topk_hip": SimpleNamespace(
            supports_dcp_topk_hip=lambda topk, world: True
        ),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)


def topk_call(rows):
    def on_cuda(shape, dtype):
        return torch.zeros(shape, dtype=dtype).as_subclass(OnCuda)

    logits = on_cuda((rows, 4096), torch.float32)
    local_lens, global_lens, out_len = (on_cuda((rows,), torch.int32) for _ in range(3))
    page_table, slots = on_cuda((rows, 4), torch.int32), on_cuda((rows, 2048), torch.int32)
    route_self = SimpleNamespace(page_size=64)
    return TOPK(route_self, logits, local_lens, global_lens, page_table, slots, out_len)


class FakeOp:
    """The op's api function: the contract's test of the arguments, then the rows that have a kernel."""

    def __init__(self, rows):
        self.rows, self.launched, self.key = rows, [], key_of(DSA_DCP_SELECT_COMPACT)

    def fallback_reason(self, **kwargs):
        if self.key(kwargs) is None:
            return FallbackReason.OUT_OF_CONTRACT
        return None if kwargs["counts"].shape[0] in self.rows else FallbackReason.NO_WORKLOAD

    def __call__(self, **kwargs):
        reason = self.fallback_reason(**kwargs)
        if reason is not None:
            return reason
        self.launched.append(kwargs)
        return kwargs["local_slots"]


def test_a_row_count_the_op_does_not_serve_leaves_the_call_before_any_work(monkeypatch):
    calls = []
    _fake_sglang(monkeypatch, calls)
    op = FakeOp({10, 40})
    monkeypatch.setattr(api, "dsa_dcp_select_compact", op)
    # sglang's own call then runs from the start: its all-gather is the only one the group makes
    assert topk_call(90) is FallbackReason.NO_WORKLOAD
    assert calls == [] and op.launched == []


@pytest.mark.parametrize("rows", [10, 40])
def test_a_served_row_count_gathers_once_and_launches(monkeypatch, rows):
    calls = []
    _fake_sglang(monkeypatch, calls)
    op = FakeOp({10, 40})
    monkeypatch.setattr(api, "dsa_dcp_select_compact", op)
    out = topk_call(rows)
    assert calls == ["candidates", "all_gather"]
    (launch,) = op.launched
    assert launch["scores"].shape == (8, rows, 2048) and launch["rank"] == 3
    assert out is launch["local_slots"]
