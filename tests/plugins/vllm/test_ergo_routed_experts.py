# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Ergo's routed experts on vLLM's amd_kernels path to AKLR's ergo_routed_experts: what the route takes and how it
hands it over."""

from types import SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook
from aklr.plugins.vllm.models.ergo.routed_experts import api

CALLEE = "amd_kernels.moe.relu2_norm_experts"
(EXPERTS,) = (declared.route for declared in hook.routes() if declared.callee == CALLEE)


@pytest.fixture
def op(monkeypatch):
    calls = []

    def call(*args, **kwargs):
        calls.append((args, kwargs))
        return "aklr"

    monkeypatch.setattr(api, "ergo_routed_experts", call)
    return calls


def operands(rows, codes=torch.uint8):
    """AkrExperts' arguments: the router's MXFP8 rows and amd_kernels' views of the experts."""
    w = SimpleNamespace(
        **{n: torch.zeros(2, 2, dtype=torch.uint8) for n in ("w1", "w1_scale", "w2", "w2_scale")}
    )
    return (
        torch.zeros(rows, 64, dtype=codes),
        torch.zeros(rows, 2, dtype=torch.uint8),
        w,
        torch.zeros(rows, 8),
        torch.zeros(rows, 8, dtype=torch.int32),
        torch.ones(2, 64),
        1e-12,
    )


@pytest.mark.parametrize(
    ("rows", "scales", "extra", "reason"),
    [
        (api.MAX_ROWS + 1, True, {}, FallbackReason.NOT_QUALIFIED),
        (7, False, {}, FallbackReason.NOT_QUALIFIED),
        (7, True, {"return_slots": True}, FallbackReason.OUT_OF_CONTRACT),
    ],
    ids=["above_max_rows", "bf16_rows", "unnormalized_slots"],
)
def test_what_the_route_does_not_take_stays_amd_kernels(op, rows, scales, extra, reason):
    x, x_scales, *rest = operands(rows)
    assert EXPERTS(x, x_scales if scales else None, *rest, **extra) is reason and op == []


def test_a_decode_step_hands_every_operand_over(op):
    x, x_scales, w, topk_weights, topk_ids, norm_scale, eps = operands(14)
    out = torch.empty(14, 64, dtype=torch.bfloat16)
    assert (
        EXPERTS(x, x_scales, w, topk_weights, topk_ids, norm_scale, eps, out=out, expert_offset=224) == "aklr"
    )
    ((args, kwargs),) = op
    assert args[0].dtype == torch.float8_e4m3fn and args[0].data_ptr() == x.data_ptr()
    assert args[1:] == (x_scales, w.w1, w.w1_scale, w.w2, w.w2_scale, topk_weights, topk_ids, norm_scale)
    assert kwargs == dict(eps=eps, expert_offset=224, out=out)
