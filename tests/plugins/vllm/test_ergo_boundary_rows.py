# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Ergo's fused boundary on steps of more than 16384 rows (CPU): vLLM runs such a step's all-reduces and boundary
unfused; the route has the fused entry take it whole up to 32768 rows, in equal blocks past that. The entry here is a
row-wise stand-in for the fused launch and its verdict."""

from types import SimpleNamespace

import pytest
import torch

from aklr.core.platform import env
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook
from aklr.plugins.vllm.models.ergo import boundary_rows

_ROUTES = {declared.callee.rsplit(".", 1)[-1]: declared.route for declared in hook.routes()}
STEP_ROWS = _ROUTES["step_rows"]
BLOCKER = _ROUTES["allreduce_residual_norm_blocker"]
LAUNCH = _ROUTES["allreduce_residual_norm"]

H = 8
W = torch.ones(H)
COMM = object()


@pytest.fixture
def entry(monkeypatch):
    """The entry's launch (each block's rows; residual_out = residual + partial + shared, next_input twice that in
    bf16) and its verdict (``verdict``, on the rows it was asked about)."""
    calls = SimpleNamespace(launched=[], judged=[], verdict=None)

    def launch(comm, partial, residual, *weights, shared, shared_scale, residual_out, next_input):
        assert all(t.is_contiguous() for t in (partial, residual, shared, residual_out, next_input))
        calls.launched.append(partial.shape[0])
        residual_out.copy_(residual + partial.float() + shared.float())
        next_input.copy_(residual_out * 2)

    def judge(comm, partial, *rest):
        calls.judged.append(partial.shape[0])
        return calls.verdict

    def fake(route):
        def call(*args):
            comm, partial, residual, post, branch, keep, nxt, eps, shared, scale, out, inp = args
            return launch(comm, partial, residual, post, branch, keep, nxt, eps, shared=shared, shared_scale=scale,
                          residual_out=out, next_input=inp)  # fmt: skip

        return call if route is LAUNCH else judge

    monkeypatch.setattr(boundary_rows, "original", fake)
    yield calls
    env.reset_cache("AKLR_DISABLE")


def step(rows):
    return torch.randn(rows, H).bfloat16(), torch.randn(rows, H), torch.randn(rows, H).bfloat16()


@pytest.mark.parametrize(
    "rows, launched", [(28400, [28400]), (40000, [20000, 20000])], ids=["whole", "blocks"]
)
def test_a_step_past_16384_rows_runs_in_launches_of_up_to_32768_into_its_outputs(entry, rows, launched):
    partial, residual, shared = step(rows)
    given = torch.empty(rows, H, dtype=torch.bfloat16)
    residual_out, next_input = LAUNCH(COMM, partial, residual, W, W, W, W, 1e-6, shared, W, None, given)
    assert entry.launched == launched
    assert next_input is given
    assert torch.equal(residual_out, residual + partial.float() + shared.float())
    assert torch.equal(next_input, (residual_out * 2).bfloat16())


def test_the_entry_judges_a_longer_step_by_its_first_16384_rows(entry):
    partial, residual, shared = step(20000)
    assert STEP_ROWS(20000, True) is True
    entry.verdict = "a reason"
    assert BLOCKER(COMM, partial, residual, W, W, W, W, 1e-6, shared, W) == "a reason"
    entry.verdict = None
    assert BLOCKER(COMM, partial, residual, W, W, W, W, 1e-6, shared, W) is None
    assert entry.judged == [16384, 16384]
    assert (
        BLOCKER(COMM, partial, residual[:-1], W, W, W, W, 1e-6, shared, W) is FallbackReason.OUT_OF_CONTRACT
    )


@pytest.mark.parametrize(
    "rows, disable", [(16384, "0"), (16385, boundary_rows.ROUTE_ID)], ids=["16384 rows", "off"]
)
def test_a_step_of_up_to_16384_rows_or_with_the_route_off_is_vllms(entry, monkeypatch, rows, disable):
    monkeypatch.setenv("AKLR_DISABLE", disable)
    env.reset_cache("AKLR_DISABLE")
    partial, residual, shared = step(rows)
    assert STEP_ROWS(rows, True) is FallbackReason.OUT_OF_CONTRACT
    assert BLOCKER(COMM, partial, residual, W, W, W, W, 1e-6, shared, W) is FallbackReason.OUT_OF_CONTRACT
    assert LAUNCH(COMM, partial, residual, W, W, W, W, 1e-6, shared, W) is FallbackReason.OUT_OF_CONTRACT
    assert entry.launched == entry.judged == []
