# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook
from aklr.plugins.vllm.layers.mla_query_heads import api

BACKEND = "vllm.v1.attention.backends.mla.rocm_aiter_mla"


@pytest.mark.parametrize(
    ("heads", "target", "expected"),
    [
        (96, 128, 128),
        (96, 96, FallbackReason.OUT_OF_CONTRACT),
        (64, 128, FallbackReason.OUT_OF_CONTRACT),
        (96, None, FallbackReason.OUT_OF_CONTRACT),
    ],
    ids=["tile", "native", "repeat", "implicit"],
)
def test_general_decode_only_dispatches_dense_head_tiling(monkeypatch, heads, target, expected):
    route = next(r.route for r in hook.routes() if r.callee == f"{BACKEND}.AiterMLAHelper.get_mla_padded_q")
    monkeypatch.setattr(api, "mla_query_heads", lambda q, out_heads: out_heads)
    q = torch.empty(5, heads, 576, dtype=torch.float8_e4m3fn)
    assert route(heads, q, target_heads=target) == expected
