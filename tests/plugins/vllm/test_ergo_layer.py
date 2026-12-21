# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Ergo's one decoder-layer route: a step goes to the layer routes asked for its rows, in order, and a step none serves
keeps the last one's reason."""

from types import SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook
from aklr.plugins.vllm.models.ergo import layer, prefill_overlap

# the decoder layer's one route, on ErgoDecoderLayer.forward
(ROUTE,) = [r.route for r in hook.routes() if r.route.__module__ == layer.__name__]


@pytest.mark.parametrize(
    ("rows", "serves", "expected"),
    [
        (prefill_overlap.MIN_ROWS, {"overlap"}, "overlap"),
        (prefill_overlap.MIN_ROWS, set(), FallbackReason.OUT_OF_CONTRACT),
        (336, {"router", "overlap"}, "router"),
        (336, set(), FallbackReason.NO_WORKLOAD),
    ],
    ids=["prefill_served", "prefill_declined", "decode_served", "decode_declined"],
)
def test_a_step_goes_to_the_routes_asked_for_its_rows(monkeypatch, rows, serves, expected):
    asked = []

    def body(name, reason):
        def run(self, positions, residual, attention_input, next_norm, next_input=None):
            asked.append(name)
            return name if name in serves else reason

        return run

    overlap_rows, router_rows = (pair[1] for pair in layer.LAYERS)
    monkeypatch.setattr(layer, "LAYERS", (
        (body("overlap", FallbackReason.OUT_OF_CONTRACT), overlap_rows),
        (body("router", FallbackReason.NO_WORKLOAD), router_rows),
    ))  # fmt: skip
    x = torch.zeros(rows, 1)
    assert ROUTE(SimpleNamespace(), None, x, x, None) == expected
    assert asked == ["overlap" if rows >= prefill_overlap.MIN_ROWS else "router"]
