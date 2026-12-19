# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Ergo's FP32 lm_head at the draft's 6 and 48 rows (CPU): those rows go to vLLM's torch.mm into float32 as 7 and 56,
zero rows below them, and come back as the leading rows in the rows' shape; at any other row count the route
declines and vLLM's projection runs; any projection vLLM makes otherwise is vLLM's own. amd_kernels' lm_head method
(a subclass of vLLM's unquantized one, as the daily recipe serves it) is taken while its weight is in rows."""

import sys
import types
from types import SimpleNamespace

import pytest
import torch

from aklr.core.platform import env
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook
from aklr.plugins.vllm.models.ergo import lm_head_rows

(ROUTE,) = (
    declared.route for declared in hook.routes() if declared.route.__module__ == lm_head_rows.__name__
)
VOCAB, HIDDEN = 64, 32


class UnquantizedEmbeddingMethod:  # vLLM's
    pass


class UnquantizedLinearMethod:  # vLLM's
    pass


class ErgoShuffledLmHeadMethod(UnquantizedEmbeddingMethod):  # amd_kernels' route ergo_lm_head's
    pass


@pytest.fixture
def mm(monkeypatch):
    """vLLM's platform as the route reads it (one torch.mm takes, on this CPU) and torch.mm into float32 (which the
    CPU lacks), its calls kept."""
    platforms = types.ModuleType("vllm.platforms")
    platforms.current_platform = SimpleNamespace(is_cuda_alike=lambda: True, device_type="cpu")
    linear = types.ModuleType("vllm.model_executor.layers.linear")
    linear.UnquantizedLinearMethod = UnquantizedLinearMethod
    embedding = types.ModuleType("vllm.model_executor.layers.vocab_parallel_embedding")
    embedding.UnquantizedEmbeddingMethod = UnquantizedEmbeddingMethod
    for name in ("vllm", "vllm.model_executor", "vllm.model_executor.layers"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "vllm.platforms", platforms)
    monkeypatch.setitem(sys.modules, linear.__name__, linear)
    monkeypatch.setitem(sys.modules, embedding.__name__, embedding)
    calls = []

    def float32_mm(a, b, out_dtype=None):
        calls.append((a.clone(), out_dtype))
        return a.float() @ b.float()

    monkeypatch.setattr(torch, "mm", float32_mm)
    yield calls
    env.reset_cache("AKLR_DISABLE")


def head(rows=6, **overrides):
    """vLLM's LogitsProcessor (its head_dtype), a vocab shard of an lm_head and a step's rows."""
    lm_head = SimpleNamespace(
        weight=torch.randn(VOCAB, HIDDEN).bfloat16(), quant_method=UnquantizedEmbeddingMethod()
    )
    processor = SimpleNamespace(head_dtype=torch.float32)
    for name, value in overrides.items():
        setattr(lm_head if name in ("quant_method", "akr_shuffled") else processor, name, value)
    return processor, lm_head, torch.randn(rows, HIDDEN).bfloat16()


@pytest.mark.parametrize(("n", "padded"), [(6, 7), (48, 56)])
def test_the_drafts_rows_go_to_torch_mm_padded_and_come_back_as_the_leading_rows(mm, n, padded):
    processor, lm_head, rows = head(n)
    logits = ROUTE(processor, lm_head, rows, None)
    ((given, out_dtype),) = mm
    assert out_dtype == torch.float32 and given.shape == (padded, HIDDEN)
    assert torch.equal(given[:n], rows) and not given[n:].any()
    assert logits.shape == (n, VOCAB) and torch.equal(logits, rows.float() @ lm_head.weight.float().t())


@pytest.mark.parametrize("method", [ErgoShuffledLmHeadMethod, UnquantizedLinearMethod])
def test_amd_kernels_lm_head_method_in_rows_and_a_linear_method_are_taken(mm, method):
    processor, lm_head, rows = head(quant_method=method(), akr_shuffled=False)
    logits = ROUTE(processor, lm_head, rows, None)
    ((given, _),) = mm
    assert given.shape == (7, HIDDEN) and torch.equal(logits, rows.float() @ lm_head.weight.float().t())


@pytest.mark.parametrize("n", [7, 12, 56])
def test_at_any_other_row_count_the_route_declines_and_vllms_projection_runs(mm, n):
    processor, lm_head, rows = head(n)
    assert ROUTE(processor, lm_head, rows, None) is FallbackReason.NO_WORKLOAD
    ran = hook._around(ROUTE)(lambda *args: "vLLM's torch.mm", processor, lm_head, rows, None)
    assert ran == "vLLM's torch.mm" and not mm


@pytest.mark.parametrize(
    ("case", "overrides", "reason"),
    [
        ("turned off", {}, FallbackReason.DISABLED),
        ("the model's own dtype", {"head_dtype": None}, FallbackReason.OUT_OF_CONTRACT),
        ("a bias", {}, FallbackReason.OUT_OF_CONTRACT),
        ("a quantized lm_head", {"quant_method": object()}, FallbackReason.OUT_OF_CONTRACT),
        ("amd_kernels' permuted weight", {"akr_shuffled": True}, FallbackReason.OUT_OF_CONTRACT),
        (
            "amd_kernels' method, its weight permuted",
            {"quant_method": ErgoShuffledLmHeadMethod(), "akr_shuffled": True},
            FallbackReason.OUT_OF_CONTRACT,
        ),
    ],
)
def test_otherwise_vllms_own(mm, monkeypatch, case, overrides, reason):
    if case == "turned off":
        monkeypatch.setenv("AKLR_DISABLE", lm_head_rows.ROUTE_ID)
        env.reset_cache("AKLR_DISABLE")
    processor, lm_head, rows = head(**overrides)
    bias = torch.zeros(VOCAB) if case == "a bias" else None
    assert ROUTE(processor, lm_head, rows, bias) is reason and not mm
