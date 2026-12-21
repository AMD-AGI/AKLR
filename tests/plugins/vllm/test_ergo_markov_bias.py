# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The FP32 Markov chain's bias as a Triton GEMV (CPU): the kernel, under Triton's interpreter, is the float32 product;
the route hands vLLM's ``_steps`` a bias of the requests' rows of ``embed`` and the rank's ``w2`` shard; a warm-up,
too many requests, another head and a route turned off are vLLM's own."""

import os
import subprocess
import sys
import textwrap
from types import SimpleNamespace

import pytest
import torch

from aklr.core.platform import env
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook
from aklr.plugins.vllm.models.ergo import markov_bias

(ROUTE,) = (declared.route for declared in hook.routes() if declared.route.__module__ == markov_bias.__name__)


def test_the_kernel_is_the_float32_product():
    # the interpreter is chosen when the kernel is defined, so in a process of its own. Its bf16 tl.dot is wrong
    # (Triton 3.7: off by 3e11 on values whose float32 copies come out exact), so the kernel's tiling and masks are
    # checked on float32 copies of bf16 values; the bf16 kernel itself was checked on the GPU
    script = textwrap.dedent(
        """
        import torch
        from aklr.plugins.vllm.models.ergo.markov_bias import gemv

        torch.manual_seed(0)
        for rows in (3, 20):
            x, w = torch.randn(rows, 256).bfloat16().float(), torch.randn(100, 256).bfloat16().float()
            torch.testing.assert_close(gemv(x, w), x @ w.t(), rtol=1e-5, atol=1e-5)
        """
    )
    done = subprocess.run(
        [sys.executable, "-c", script],
        env=dict(os.environ, TRITON_INTERPRET="1"),
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stderr[-2000:]


@pytest.fixture
def chain(monkeypatch):
    """vLLM's chain as the route reads it, its own ``_steps`` kept (each step's bias taken once), the GEMV in torch."""
    calls = []

    def steps(self, num_reqs, base, bias_fn, idx_map, sample_pos, warm):
        calls.append((num_reqs, base, idx_map, sample_pos, warm, [bias_fn(i) for i in range(6)]))

    monkeypatch.setattr(markov_bias, "original", lambda route: steps)
    monkeypatch.setattr(markov_bias, "gemv", lambda x, w: x.float() @ w.float().t())
    yield SimpleNamespace(
        calls=calls, w2_shard=torch.randn(64, 256).bfloat16(), embed=torch.randn(8, 256).bfloat16()
    )
    env.reset_cache("AKLR_DISABLE")


def test_each_step_takes_the_gemv_of_the_requests_rows(chain):
    assert ROUTE(chain, 3, "base", "vLLM's bias", "idx_map", "sample_pos", False) is None
    ((num_reqs, base, idx_map, sample_pos, warm, biases),) = chain.calls
    assert (num_reqs, base, idx_map, sample_pos, warm) == (3, "base", "idx_map", "sample_pos", False)
    want = chain.embed[:3].float() @ chain.w2_shard.float().t()
    assert all(torch.equal(bias, want) for bias in biases)


@pytest.mark.parametrize(
    ("case", "reason"),
    [
        ("turned off", FallbackReason.DISABLED),
        ("the warm-up", FallbackReason.NO_WORKLOAD),
        ("49 requests", FallbackReason.NO_WORKLOAD),
        ("a rank of 128", FallbackReason.OUT_OF_CONTRACT),
        ("a float32 head", FallbackReason.OUT_OF_CONTRACT),
    ],
)
def test_otherwise_vllms_own(chain, monkeypatch, case, reason):
    if case == "turned off":
        monkeypatch.setenv("AKLR_DISABLE", markov_bias.ROUTE_ID)
        env.reset_cache("AKLR_DISABLE")
    if case == "a rank of 128":
        chain.w2_shard = chain.w2_shard[:, :128].contiguous()
    if case == "a float32 head":
        chain.w2_shard = chain.w2_shard.float()
    rows, warm = 49 if case == "49 requests" else 3, case == "the warm-up"
    # a FallbackReason is the route's whole answer: the hook then runs vLLM's own (tests/plugins/vllm/test_hook.py)
    assert (
        ROUTE(chain, rows, "base", "vLLM's bias", "idx_map", "sample_pos", warm) is reason and not chain.calls
    )
