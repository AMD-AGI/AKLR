# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The DSpark draft's head of DeepSeek-V4.1 on vLLM (CPU): the post the draft's last layer owes is left to the
collapse, which serves both in one op call, or settles the post as vLLM does and runs vLLM's collapse."""

import sys
import types

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook
from aklr.plugins.vllm.models.deepseek_v41.hc_head import api

ROWS, HC, WIDTH = 5, 4, 32


def _route(callee):
    (route,) = [
        d.route for d in hook.routes() if d.route.__module__ == api.__name__ and d.callee.endswith(callee)
    ]
    return route


POST, COLLAPSE = _route(".mhc_post_torch"), _route("._hc_collapse")


def vllms_post(x, residual, post, comb):
    return (torch.einsum("tij,tih->tjh", comb, residual.float()) + post * x.float()[:, None]).bfloat16()


@pytest.fixture(autouse=True)
def mhc_torch(monkeypatch):
    """vLLM's mhc_post_torch, on the CPU."""
    module = types.ModuleType("vllm.model_executor.kernels.mhc.torch")
    module.mhc_post_torch = vllms_post
    monkeypatch.setitem(sys.modules, module.__name__, module)


@pytest.fixture
def op(monkeypatch):
    """The op's calls, served with a marker of the call."""
    calls = []

    def served(x, residual, post, comb, pre):
        calls.append((x, residual, post, comb, pre))
        return torch.full((x.shape[0], x.shape[1]), 7.0, dtype=torch.bfloat16)

    monkeypatch.setattr(api, "deepseek_v41_hc_head", served)
    return calls


def operands():
    torch.manual_seed(0)
    return (
        torch.randn(ROWS, WIDTH).bfloat16(),
        torch.randn(ROWS, HC, WIDTH).bfloat16(),
        torch.rand(ROWS, HC, 1),
        torch.rand(ROWS, HC, HC),
    )


def test_the_post_and_the_collapse_are_one_op_call(op):
    post, pre = operands(), torch.rand(ROWS, HC)
    streams = POST(*post)
    assert streams.shape == (ROWS, HC, WIDTH) and streams.dtype == torch.bfloat16
    out = COLLAPSE(streams, pre)
    assert torch.equal(out, torch.full((ROWS, WIDTH), 7.0, dtype=torch.bfloat16))
    ((*args, taken_pre),) = op
    assert all(a is b for a, b in zip(args, post)) and taken_pre is pre
    assert COLLAPSE(streams, pre) is FallbackReason.OUT_OF_CONTRACT  # nothing is left owed


def test_a_declined_call_gets_vllms_streams(monkeypatch):
    monkeypatch.setattr(api, "deepseek_v41_hc_head", lambda *args: FallbackReason.OUT_OF_CONTRACT)
    post = operands()
    streams = POST(*post)
    assert COLLAPSE(streams, torch.rand(ROWS, HC)) is FallbackReason.OUT_OF_CONTRACT
    assert torch.equal(streams, vllms_post(*post))


def test_a_collapse_of_other_streams_settles_the_post(op):
    post = operands()
    streams = POST(*post)
    assert COLLAPSE(torch.zeros(ROWS, HC, WIDTH, dtype=torch.bfloat16), torch.rand(ROWS, HC)) is (
        FallbackReason.OUT_OF_CONTRACT
    )
    assert torch.equal(streams, vllms_post(*post)) and not op


def test_a_post_the_op_does_not_take_is_vllms(op):
    x, residual, post, comb = operands()
    assert POST(x.float(), residual, post, comb) is FallbackReason.OUT_OF_CONTRACT
    assert POST(x, residual, post.double(), comb) is FallbackReason.OUT_OF_CONTRACT
    assert POST(x, residual[:, :2], post, comb) is FallbackReason.OUT_OF_CONTRACT
    assert COLLAPSE(residual, torch.rand(ROWS, HC)) is FallbackReason.OUT_OF_CONTRACT and not op
