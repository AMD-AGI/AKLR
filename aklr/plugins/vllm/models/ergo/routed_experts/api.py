# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Ergo's routed experts, and where they stand in for amd_kernels' ``relu2_norm_experts`` in vLLM's ``AkrExperts``.

vLLM calls them once a MoE layer on the router's MXFP8 rows (amd_kernels' ``moe_router``, up to 288 rows), with the
weights amd_kernels holds as views of vLLM's AITER-shuffled experts. The route takes the router's MXFP8 rows of a
step of at most ``MAX_ROWS`` rows: decode steps (at six draft tokens, concurrency 8 and 16 are 56 and 112 rows) and
prefill steps (8192 to 32768 rows); bf16 rows (the stock router's: above 288 rows where no fused router serves the
step) and amd_kernels' other modes stay amd_kernels'."""

from __future__ import annotations

import torch

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.vllm.hook import vllm_route
from aklr.plugins.vllm.models.ergo.routed_experts.contract import ERGO_ROUTED_EXPERTS

__all__ = ["ergo_routed_experts"]

# vLLM's ROCm nightly 44d15cc4 with Ergo's AMD model, its amd_kernels routes and its mono decode over it
_VERSIONS = ("0.35.0rc1.dev928",)
# the largest step the route takes: amd_kernels' experts take up to 32768 rows (its fused launch up to 448, its prefill
# launches above)
MAX_ROWS = 32768


@api(ERGO_ROUTED_EXPERTS)
def ergo_routed_experts(
    x_codes,
    x_scales,
    w1,
    w1_scale,
    w2,
    w2_scale,
    topk_weights,
    topk_ids,
    norm_scale,
    eps=1e-12,
    expert_offset=0,
    out=None,
): ...


@vllm_route(
    "vllm.models.ergo.amd.ops.moe.AkrExperts.__call__",
    "amd_kernels.moe.relu2_norm_experts",
    versions=_VERSIONS,
)
def _relu2_norm_experts(x, x_scales, w, topk_weights, topk_ids, norm_scale, eps, **kwargs):
    """The rank's routed rows (each expert's output normed, the weighted top-k sum), before the all-reduce: the op
    on the router's MXFP8 rows of a step of at most ``MAX_ROWS`` rows, else amd_kernels'."""
    if x_scales is None or x.shape[0] > MAX_ROWS:
        return FallbackReason.NOT_QUALIFIED
    if set(kwargs) - {"out", "expert_offset"}:
        return FallbackReason.OUT_OF_CONTRACT  # amd_kernels' unnormalized slots (return_slots)
    codes = x.view(torch.float8_e4m3fn) if x.dtype == torch.uint8 else x
    return ergo_routed_experts(
        codes,
        x_scales,
        w.w1,
        w.w1_scale,
        w.w2,
        w.w2_scale,
        topk_weights,
        topk_ids,
        norm_scale,
        eps=eps,
        expert_offset=kwargs.get("expert_offset", 0),
        out=kwargs.get("out"),
    )
