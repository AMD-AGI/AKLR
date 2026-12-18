# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Ergo's routed experts, and where they stand in for amd_kernels' ``relu2_norm_experts`` in vLLM's ``AkrExperts``.

vLLM calls them once a MoE layer, with the weights amd_kernels holds as views of vLLM's AITER-shuffled experts: on the
router's MXFP8 rows where amd_kernels' ``moe_router`` routes the step (up to 288 rows), else on the stock router's
bf16 rows. The route takes a step of at most ``MAX_ROWS`` rows: MXFP8 rows to ``ergo_routed_experts``, or to
``ergo_routed_experts_balanced`` where the EP group's ranks hold the layer's replicas (``replicas.py``: every rank or
none, so the group's split is one), bf16 rows to ``ergo_routed_experts_bf16`` (which quantizes them as amd_kernels'
routing launch does); amd_kernels' other modes stay amd_kernels'."""

from __future__ import annotations

import torch

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.vllm.hook import vllm_route
from aklr.plugins.vllm.models.ergo.routed_experts.contract import ERGO_ROUTED_EXPERTS
from aklr.plugins.vllm.models.ergo.routed_experts.replicas import replicas_of
from aklr.plugins.vllm.models.ergo.routed_experts_balanced.api import ergo_routed_experts_balanced
from aklr.plugins.vllm.models.ergo.routed_experts_bf16.api import ergo_routed_experts_bf16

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
    """The rank's routed rows (each expert's output normed, the weighted top-k sum), before the all-reduce: the op on
    a step of at most ``MAX_ROWS`` rows, MXFP8 or bf16, else amd_kernels'."""
    if x.shape[0] > MAX_ROWS:
        return FallbackReason.NOT_QUALIFIED
    if set(kwargs) - {"out", "expert_offset"}:
        return FallbackReason.OUT_OF_CONTRACT  # amd_kernels' unnormalized slots (return_slots)
    experts = (w.w1, w.w1_scale, w.w2, w.w2_scale, topk_weights, topk_ids, norm_scale)
    rest = dict(eps=eps, expert_offset=kwargs.get("expert_offset", 0), out=kwargs.get("out"))
    if x_scales is None:  # the stock router's bf16 rows
        return ergo_routed_experts_bf16(x, *experts, **rest)
    codes = x.view(torch.float8_e4m3fn) if x.dtype == torch.uint8 else x
    rep = replicas_of(w)
    if rep is not None:
        held = (w.w1, w.w1_scale, w.w2, w.w2_scale, rep.w1, rep.w1_scale, rep.w2, rep.w2_scale)
        return ergo_routed_experts_balanced(
            codes, x_scales, *held, topk_weights, topk_ids, rep.rep_ids, rep.norm_scale, eps=eps, out=rest["out"]
        )
    return ergo_routed_experts(codes, x_scales, *experts, **rest)
