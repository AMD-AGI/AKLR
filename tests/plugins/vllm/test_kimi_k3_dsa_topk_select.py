# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3.1's DSA top-k merge on vLLM 0.35.0 to AKLR's kimi_k3_vllm_dsa_topk_select: what the select_dcp_candidates
route hands the op, that a served call is written into vLLM's own buffer and returns what vLLM's does, and that a call
the op does not serve goes back to vLLM."""

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook
from aklr.plugins.vllm.models.kimi_k3.dsa_topk_select import api

CALLEE = "vllm.model_executor.kernels.attention.dsa.dcp_indexer_rocm.select_dcp_candidates"
(SELECT,) = (declared.route for declared in hook.routes() if declared.callee == CALLEE)

ROWS = 3


@pytest.fixture
def op(monkeypatch):
    """The op's calls; it serves each with the ids buffer it was handed."""
    calls = []

    def fake(*args, **kwargs):
        calls.append((args, kwargs))
        return kwargs["ids"]

    monkeypatch.setattr(api, "kimi_k3_vllm_dsa_topk_select", fake)
    return calls


@pytest.mark.parametrize(("ranks", "topk"), [(8, 2048), (4, 512)])
def test_a_served_selection_is_written_into_vllms_buffer_and_returns_none_as_vllms_does(op, ranks, topk):
    gathered = torch.zeros(ROWS, ranks * topk, dtype=torch.int64)
    out = torch.zeros(ROWS, topk, dtype=torch.int32)
    assert SELECT(gathered, out) is None
    ((args, kwargs),) = op
    assert len(args) == 1 and args[0] is gathered
    assert kwargs["ids"] is out
    assert (kwargs["dcp_size"], kwargs["topk"]) == (ranks, topk)


@pytest.mark.parametrize("reason", [FallbackReason.OUT_OF_CONTRACT, FallbackReason.NO_WORKLOAD])
def test_a_call_the_op_does_not_serve_goes_back_to_vllm(monkeypatch, reason):
    monkeypatch.setattr(api, "kimi_k3_vllm_dsa_topk_select", lambda *args, **kwargs: reason)
    out = torch.zeros(ROWS, 2048, dtype=torch.int32)
    assert SELECT(torch.zeros(ROWS, 8 * 2048, dtype=torch.int64), out) is reason
