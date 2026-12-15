# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The tail of DSpark's static verify graph in one launch (verify_tail, sglang 1.0.0), on stand-ins of sglang's verify
module and epilogue: which steps the launch takes, and which run sglang's own ``run_static``."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.plugins.sglang import hook
from aklr.plugins.sglang.speculative import verify_tail  # noqa: F401  (declares the route)

_VERIFY = "sglang.srt.speculative.dspark_components.dspark_verify"
RUN_STATIC = {declared.target: declared.route for declared in hook.routes()}[
    f"{_VERIFY}.DsparkVerifyEpilogue.run_static"
]
SGLANG_S = object()  # what sglang's own run_static returns


class Launched(Exception):
    """The launch's first read of the step (the target's argmax): the route took the step."""


def _device_like(*shape):
    """A device tensor's layout as the route reads it: contiguous rows of ``shape``."""
    strides = [1] * len(shape)
    for d in range(len(shape) - 2, -1, -1):
        strides[d] = strides[d + 1] * shape[d + 1]
    return SimpleNamespace(shape=shape, is_cuda=True, stride=lambda d: strides[d])


class Epilogue:
    """sglang's DsparkVerifyEpilogue as the route reads it: a greedy step, its fused accept tail served."""

    def __init__(self, **attrs):
        self.simulate_fold = False
        self._post_fold = False
        self.commit_ctx = None
        self.future_relay = None
        self.folds_commit = False
        self.inject_gate_buf = torch.zeros(1, dtype=torch.int32)
        self.out_tokens_buf = _device_like(8, 4)
        self.tail = True
        self.history = None
        self.block = None
        vars(self).update(attrs)

    def _accept_static_greedy(self, io, *, verify_lens, gate, gated):
        raise AssertionError("the route runs the accept itself or hands the step to sglang")

    greedy = _accept_static_greedy

    def _serves_accept_tail(self, bs):
        return self.tail

    def engram_history(self):
        return self.history

    def read_block_accept_lens(self, bs):
        return self.block


@pytest.fixture(autouse=True)
def verify(monkeypatch):
    module = ModuleType(_VERIFY)
    module.DsparkVerifyEpilogue = Epilogue

    def sampling_argmax(logits):
        raise Launched

    module.sampling_argmax = sampling_argmax
    monkeypatch.setitem(sys.modules, _VERIFY, module)
    return module


def _run(epilogue, io, accept, gate):
    calls = []

    def sglang(self, io, *, accept, gate, kv_projected=False):
        calls.append((self, io, accept, gate, kv_projected))
        return SGLANG_S

    assert RUN_STATIC(sglang, epilogue, io, accept=accept, gate=gate) is SGLANG_S
    assert calls == [(epilogue, io, accept, gate, False)]


def _io(rows=2, **fields):
    return SimpleNamespace(
        candidates=_device_like(rows, 4), req_pool_indices=_device_like(rows), logits=None, **fields
    )


def test_sglang_s_static_greedy_accept_with_its_fused_tail_is_taken():
    epilogue = Epilogue()
    with pytest.raises(Launched):
        RUN_STATIC(None, epilogue, _io(), accept=epilogue.greedy, gate=epilogue.inject_gate_buf)


@pytest.mark.parametrize(
    "attrs",
    [
        {"simulate_fold": True},
        {"tail": False},
        {"_post_fold": True, "commit_ctx": object()},
        {"history": torch.zeros(4, 0, dtype=torch.int32)},
        {"history": torch.zeros(3, 4, dtype=torch.int32).t()},
        {"block": torch.zeros(8, 2, dtype=torch.int32)[:, 0]},
        {"out_tokens_buf": torch.zeros(4, 8, dtype=torch.int64).t()},
    ],
    ids=[
        "simulated-bonus",
        "tail-not-served",
        "relay-not-built",
        "empty-history",
        "strided-history",
        "strided-block",
        "strided-out-tokens",
    ],
)
def test_a_step_the_launch_does_not_serve_runs_sglang_s_run_static(attrs):
    epilogue = Epilogue(**attrs)
    _run(epilogue, _io(), epilogue.greedy, epilogue.inject_gate_buf)


def test_another_accept_or_gate_runs_sglang_s_run_static():
    epilogue = Epilogue()
    _run(epilogue, _io(), Epilogue().greedy, epilogue.inject_gate_buf)
    _run(epilogue, _io(), epilogue.greedy, torch.zeros(1, dtype=torch.int32))


def test_a_host_step_runs_sglang_s_run_static():
    epilogue = Epilogue()
    io = SimpleNamespace(candidates=torch.zeros(2, 4, dtype=torch.int64), req_pool_indices=torch.zeros(2))
    _run(epilogue, io, epilogue.greedy, epilogue.inject_gate_buf)
