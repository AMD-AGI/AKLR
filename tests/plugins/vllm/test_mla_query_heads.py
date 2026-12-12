# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import sys
from types import SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook
from aklr.plugins.vllm.layers.mla_query_heads import api

BACKEND = "vllm.v1.attention.backends.mla.rocm_aiter_mla"


@pytest.mark.parametrize("general_padding", [False, True], ids=["0.34", "0.35"])
def test_only_cprr_exclusive_padding_uses_aklr(monkeypatch, general_padding):
    helper = SimpleNamespace()
    if general_padding:
        helper.resolve_padded_mla_num_heads = lambda *args, **kwargs: 128
    monkeypatch.setitem(sys.modules, BACKEND, SimpleNamespace(AiterMLAHelper=helper))
    route = next(r.route for r in hook.routes() if r.callee == f"{BACKEND}.AiterMLAHelper.get_mla_padded_q")
    monkeypatch.setattr(api, "mla_query_heads", lambda q, out_heads: out_heads)
    q = torch.empty(8, 96, 576, dtype=torch.float8_e4m3fn)
    result = route(96, q, target_heads=128)
    assert result == (FallbackReason.OUT_OF_CONTRACT if general_padding else 128)
