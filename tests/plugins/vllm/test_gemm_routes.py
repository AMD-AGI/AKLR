# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""vLLM's GEMMs that go to aiter's (CPU): its skinny GEMM calls aiter's gemm_a16w16, which AKLR's aiter provider
answers; without the provider vLLM keeps its own. Muse Spark's pooler and unpooler need no route: vLLM 0.35.0 runs
them through its own unquantized GEMM on gfx942 and gfx950."""

import sys
from types import ModuleType

import pytest
import torch

from aklr.plugins.vllm import hook
from aklr.plugins.vllm.layers.utils import api as utils

A, B, BIAS = torch.zeros(16, 8), torch.zeros(4, 8), torch.zeros(4)
# importing the api modules declares their routes
DECLARED = {declared.callee: declared.route for declared in hook.routes()}
assert utils.__name__ in {route.__module__ for route in DECLARED.values()}
WV_SPLIT_KRC = DECLARED["vllm._custom_ops.wvSplitKrc"]
WV_SPLIT_K = DECLARED["vllm._custom_ops.wvSplitK"]
ROUTES = {
    "wv_split_krc": lambda: WV_SPLIT_KRC(A, B, 80, BIAS),
    # vLLM's wvSplitK takes the weight first: aiter's GEMM takes the rows first
    "wv_split_k": lambda: WV_SPLIT_K(B, A, 80, BIAS),
}


@pytest.fixture
def aiter_calls(monkeypatch):
    calls = []
    aiter, tuned_gemm = ModuleType("aiter"), ModuleType("aiter.tuned_gemm")
    aiter.__path__ = []
    tuned_gemm.gemm_a16w16 = lambda *args: calls.append(args) or "aiter"
    monkeypatch.setitem(sys.modules, "aiter", aiter)
    monkeypatch.setitem(sys.modules, "aiter.tuned_gemm", tuned_gemm)
    return calls


@pytest.mark.parametrize("name", ROUTES)
def test_the_route_calls_aiters_gemm(aiter_calls, name):
    assert ROUTES[name]() == "aiter"
    ((a, b, bias),) = aiter_calls
    assert a is A and b is B and bias is BIAS


def test_muse_spark_pooler_linear_is_vllms():
    """vLLM 0.35.0 no longer gives Muse Spark's pooler and unpooler its PyTorch linear method on gfx942 and gfx950,
    and calls the method through ``apply_flattened``: AKLR declares no route on it."""
    assert not any(callee.endswith("MuseSparkTorchLinearMethod.apply") for callee in DECLARED)
