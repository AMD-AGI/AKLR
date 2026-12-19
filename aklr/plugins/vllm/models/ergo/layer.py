# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Ergo's decoder layer, the one route ``ErgoDecoderLayer.forward`` takes: Ergo's layer routes, asked in ``LAYERS``' order,
each the steps of its rows; the first that serves a step runs it. The prefill overlap (``prefill_overlap``) takes the
prefill steps of at least its ``MIN_ROWS`` rows, the boundary router (``boundary_router``) the steps below, its own
committed rows deciding which it serves. A step none serves is vLLM's, with the reason of the last route asked, as that
route gave it. The route is in the boundary router's group, which its ``ErgoMoE._routing`` route needs installed beside
this one."""

from __future__ import annotations

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm.hook import vllm_route
from aklr.plugins.vllm.models.ergo import prefill_overlap
from aklr.plugins.vllm.models.ergo.boundary_router import api as boundary_router

__all__ = ["LAYERS"]

_MODEL = "vllm.models.ergo.amd.model"
# (the layer body, the step's rows it is asked for), in the order asked
LAYERS = (
    (prefill_overlap._layer, lambda rows: rows >= prefill_overlap.MIN_ROWS),
    (boundary_router._layer, lambda rows: rows < prefill_overlap.MIN_ROWS),
)


@vllm_route(
    f"{_MODEL}.ErgoModel.forward",
    f"{_MODEL}.ErgoDecoderLayer.forward",
    versions=boundary_router._VERSIONS,
    group=boundary_router._GROUP,
)
def _layer(self, positions, residual, attention_input, next_norm, next_input=None):
    """The first layer route that serves the step: what vLLM's forward returns, or the last one's reason."""
    out = FallbackReason.OUT_OF_CONTRACT
    for layer, asked in LAYERS:
        if asked(attention_input.shape[0]):
            out = layer(self, positions, residual, attention_input, next_norm, next_input)
            if not isinstance(out, FallbackReason):
                return out
    return out
