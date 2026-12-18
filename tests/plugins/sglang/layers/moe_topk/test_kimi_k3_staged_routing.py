# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The routing Kimi-K3.1's MoE front stages for sglang's route_radix4 call that follows it: which call gets it,
and what whoever staged it learns of that."""

import threading

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.layers.moe_topk import api as moe_topk

TARGET = "sglang.kernels.ops.moe.moe_route_radix4.route_radix4"
(ROUTE_RADIX4,) = (declared.route for declared in hook.routes() if declared.target == TARGET)
EXPERTS, TOPK = 6, 16


@pytest.mark.parametrize("other", ["scores", "bias", "rows", "renormalize", "scale", "thread"])
def test_a_staged_kimi_k31_routing_goes_only_to_the_call_it_was_computed_for(other):
    """A routing is returned to the next route_radix4 call of its thread when that call is of the same scores
    and bias, normalization and scale; any other call is sglang's and leaves no routing behind for a later
    call."""
    scores, bias = torch.zeros(8, EXPERTS), torch.zeros(EXPERTS)
    staged = (torch.zeros(8, TOPK), torch.zeros(8, TOPK, dtype=torch.int32))
    moe_topk.stage_kimi_k3_routing(scores, bias, *staged, True, 1.0)
    call = {"scores": scores, "bias": bias, "topk": TOPK, "renormalize": True, "scale": 1.0}
    call.update(
        {
            "scores": {"scores": torch.zeros(8, EXPERTS)},
            "bias": {"bias": torch.zeros(EXPERTS)},
            "rows": {"scores": scores[:4]},
            "renormalize": {"renormalize": False},
            "scale": {"scale": 2.0},
            "thread": {},
        }[other]
    )
    results = []

    def route():
        results.append(ROUTE_RADIX4(*call.values()))

    if other == "thread":
        thread = threading.Thread(target=route)
        thread.start()
        thread.join()
        weights, ids = ROUTE_RADIX4(scores, bias, TOPK, True, 1.0)
        assert weights is staged[0] and ids is staged[1] and moe_topk.staged_routing_taken()
        assert results == [FallbackReason.OUT_OF_CONTRACT]
        return
    route()
    assert results == [FallbackReason.OUT_OF_CONTRACT]
    assert ROUTE_RADIX4(scores, bias, TOPK, True, 1.0) is FallbackReason.OUT_OF_CONTRACT
