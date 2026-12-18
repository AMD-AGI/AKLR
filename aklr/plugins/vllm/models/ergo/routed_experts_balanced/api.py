# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Ergo's routed experts split over the EP group by replicas. ``ergo_routed_experts``' route calls it on MXFP8 rows
where the ranks hold the layer's replicas (``replicas.py``), every rank of the group alike."""

from aklr.core.runtime.dispatch import api
from aklr.plugins.vllm.models.ergo.routed_experts_balanced.contract import ERGO_ROUTED_EXPERTS_BALANCED

__all__ = ["ergo_routed_experts_balanced"]


@api(ERGO_ROUTED_EXPERTS_BALANCED)
def ergo_routed_experts_balanced(
    x_codes,
    x_scales,
    w1,
    w1_scale,
    w2,
    w2_scale,
    rep_w1,
    rep_w1_scale,
    rep_w2,
    rep_w2_scale,
    topk_weights,
    topk_ids,
    rep_ids,
    norm_scale,
    eps=1e-12,
    ep_size=8,
    out=None,
): ...
