# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Unit tests for rank-0 once-only WARNING logging on capture NOT_WARMED fallbacks."""

from __future__ import annotations

import logging
import sys
import types
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook
from aklr.plugins.vllm.models.ergo import draft_layers
from aklr.plugins.vllm.models.ergo.boundary_router import api as boundary_router
from aklr.plugins.vllm.models.ergo.verify_fp8kv import api as verify_fp8kv

(LAYER_ROUTE,) = (
    declared.route
    for declared in hook.routes()
    if declared.callee == "vllm.models.ergo.amd.model.ErgoDecoderLayer.forward"
)
(DRAFT_ROUTE,) = (
    declared.route
    for declared in hook.routes()
    if declared.callee == "vllm.v1.worker.gpu.spec_decode.dflash.speculator.DFlashSpeculator._run_model"
)
(VERIFY_FP8KV_ROUTE,) = (
    declared.route for declared in hook.routes() if declared.callee == "amd_kernels.attention.verify_fp8kv"
)


class FakeErgoMoE:
    def __init__(self):
        self.akr_experts = object()
        self.tp_experts = False
        self.is_sequence_parallel = False
        self.gate = SimpleNamespace(weight=torch.zeros(1, dtype=torch.bfloat16), bias=None)


def _make_layer():
    return SimpleNamespace(
        mono=None,
        feed_forward=FakeErgoMoE(),
        attention=SimpleNamespace(wo=SimpleNamespace(reduce_results=True)),
        attn_boundary=None,
    )


def _make_speculator(kv_numel: int, max_rows: int = 288):
    kv_cache = torch.zeros(kv_numel) if kv_numel else torch.empty(0)
    backbone = SimpleNamespace(
        layers=[SimpleNamespace(self_attn=SimpleNamespace(attn=SimpleNamespace(kv_cache=kv_cache)))]
    )
    return SimpleNamespace(
        model=SimpleNamespace(model=backbone),
        input_buffers=SimpleNamespace(positions=torch.zeros(max_rows, dtype=torch.int64)),
    )


def _warnings(caplog):
    return [r.message for r in caplog.records if r.levelno == logging.WARNING]


@pytest.fixture
def capture_env(monkeypatch):
    state = SimpleNamespace(rank_in_group=0)
    tp_mod = types.ModuleType("vllm.distributed")
    tp_mod.get_tp_group = lambda: state
    moe_mod = types.ModuleType("vllm.models.ergo.amd.moe")
    moe_mod.ErgoMoE = FakeErgoMoE
    monkeypatch.setitem(sys.modules, "vllm.distributed", tp_mod)
    monkeypatch.setitem(sys.modules, "vllm.models.ergo.amd.moe", moe_mod)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)

    def forbid_item(self):
        raise AssertionError("torch.Tensor.item() is forbidden during CUDA graph capture")

    monkeypatch.setattr(torch.Tensor, "item", forbid_item)
    return state, tp_mod


def test_boundary_router_capture_not_warmed_warnings(capture_env, monkeypatch, caplog):
    state, tp_mod = capture_env
    layer = _make_layer()

    # Committed row counts: [294, 304, 308, 320, 322, 336] — use distinct counts to avoid private state resets.
    def call(n_rows: int):
        res = torch.zeros(n_rows, 16)
        return LAYER_ROUTE(layer, torch.zeros(n_rows, dtype=torch.int64), res, res, SimpleNamespace())

    with caplog.at_level(logging.WARNING, logger=boundary_router.__name__):
        assert call(294) is FallbackReason.NOT_WARMED
        assert call(294) is FallbackReason.NOT_WARMED
    msgs = _warnings(caplog)
    assert len(msgs) == 1 and "not_warmed" in msgs[0] and "294 rows" in msgs[0]

    # Rank != 0 stays silent.
    state.rank_in_group = 1
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=boundary_router.__name__):
        assert call(304) is FallbackReason.NOT_WARMED
    assert not _warnings(caplog)

    # Uninitialized TP (AssertionError) with uninitialized torch.distributed falls back and warns once.
    def raise_assert():
        raise AssertionError("tensor model parallel group is not initialized")

    monkeypatch.setattr(tp_mod, "get_tp_group", raise_assert)
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=boundary_router.__name__):
        assert call(308) is FallbackReason.NOT_WARMED
        assert call(308) is FallbackReason.NOT_WARMED
    msgs = _warnings(caplog)
    assert len(msgs) == 1 and "308 rows" in msgs[0]

    # Uninitialized TP (RuntimeError) with initialized torch.distributed rank != 0 stays silent.
    def raise_runtime():
        raise RuntimeError("tp group not ready")

    monkeypatch.setattr(tp_mod, "get_tp_group", raise_runtime)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_rank", lambda: 1)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=boundary_router.__name__):
        assert call(320) is FallbackReason.NOT_WARMED
    assert not _warnings(caplog)

    # Missing vllm.distributed (ImportError) with uninitialized torch.distributed warns once.
    monkeypatch.setitem(sys.modules, "vllm.distributed", None)
    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=boundary_router.__name__):
        assert call(322) is FallbackReason.NOT_WARMED
    msgs = _warnings(caplog)
    assert len(msgs) == 1 and "322 rows" in msgs[0]


def test_draft_layers_capture_not_warmed_warnings(capture_env, monkeypatch, caplog):
    state, tp_mod = capture_env
    spec_ok = _make_speculator(kv_numel=1)
    spec_empty = _make_speculator(kv_numel=0)

    # Committed row counts: [6, 12, 24, 48, 96, 144, 192, 288].
    with caplog.at_level(logging.WARNING, logger=draft_layers.__name__):
        assert DRAFT_ROUTE(spec_ok, 6, None, None, None) is FallbackReason.NOT_WARMED
        assert DRAFT_ROUTE(spec_ok, 6, None, None, None) is FallbackReason.NOT_WARMED
    msgs = _warnings(caplog)
    assert len(msgs) == 1 and "6 rows during capture: not_warmed" in msgs[0]

    # Profile run (not capturing, kv_cache empty) logs DEBUG and emits no WARNING.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger=draft_layers.__name__):
        assert DRAFT_ROUTE(spec_empty, 12, None, None, None) is FallbackReason.NOT_WARMED
    assert not _warnings(caplog)
    assert any(
        r.levelno == logging.DEBUG and "before KV cache allocation" in r.message for r in caplog.records
    )

    # Rank != 0 stays silent during capture.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    state.rank_in_group = 3
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=draft_layers.__name__):
        assert DRAFT_ROUTE(spec_ok, 24, None, None, None) is FallbackReason.NOT_WARMED
    assert not _warnings(caplog)

    # Uninitialized TP (AssertionError) with uninitialized dist warns once.
    def raise_assert():
        raise AssertionError("tensor model parallel group is not initialized")

    monkeypatch.setattr(tp_mod, "get_tp_group", raise_assert)
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=draft_layers.__name__):
        assert DRAFT_ROUTE(spec_ok, 48, None, None, None) is FallbackReason.NOT_WARMED
        assert DRAFT_ROUTE(spec_ok, 48, None, None, None) is FallbackReason.NOT_WARMED
    msgs = _warnings(caplog)
    assert len(msgs) == 1 and "48 rows during capture: not_warmed" in msgs[0]

    # Missing vllm.distributed (ImportError) with dist rank != 0 stays silent.
    monkeypatch.setitem(sys.modules, "vllm.distributed", None)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_rank", lambda: 2)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=draft_layers.__name__):
        assert DRAFT_ROUTE(spec_ok, 96, None, None, None) is FallbackReason.NOT_WARMED
    assert not _warnings(caplog)


def test_verify_fp8kv_capture_not_warmed_warnings(capture_env, monkeypatch, caplog):
    state, tp_mod = capture_env

    # Committed request counts: [1, 2, 8, 16, 44, 48].
    def call(reqs: int):
        q = torch.zeros(reqs, 16)
        seq_lens = torch.zeros(reqs, dtype=torch.int32)
        return VERIFY_FP8KV_ROUTE(q, q, q, seq_lens, 7, 1.0, q, q, q)

    with caplog.at_level(logging.WARNING, logger=verify_fp8kv.__name__):
        assert call(8) is FallbackReason.NOT_WARMED
        assert call(8) is FallbackReason.NOT_WARMED
    msgs = _warnings(caplog)
    assert len(msgs) == 1 and "8 reqs during capture: not_warmed" in msgs[0]

    # Rank != 0 stays silent.
    state.rank_in_group = 2
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=verify_fp8kv.__name__):
        assert call(16) is FallbackReason.NOT_WARMED
    assert not _warnings(caplog)

    # Uninitialized TP (AssertionError) with uninitialized dist warns once.
    def raise_assert():
        raise AssertionError("tensor model parallel group is not initialized")

    monkeypatch.setattr(tp_mod, "get_tp_group", raise_assert)
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=verify_fp8kv.__name__):
        assert call(44) is FallbackReason.NOT_WARMED
        assert call(44) is FallbackReason.NOT_WARMED
    msgs = _warnings(caplog)
    assert len(msgs) == 1 and "44 reqs during capture: not_warmed" in msgs[0]

    # Missing vllm.distributed (ImportError) with dist rank != 0 stays silent.
    monkeypatch.setitem(sys.modules, "vllm.distributed", None)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_rank", lambda: 3)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=verify_fp8kv.__name__):
        assert call(48) is FallbackReason.NOT_WARMED
    assert not _warnings(caplog)
