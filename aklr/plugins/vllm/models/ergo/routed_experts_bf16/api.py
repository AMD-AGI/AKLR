# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Ergo's routed experts on bf16 rows. vLLM's call reaches it through ``routed_experts``' route (one route on
amd_kernels' ``relu2_norm_experts``), which hands it a step whose rows come without scales."""

from __future__ import annotations

from aklr.core.runtime.dispatch import api
from aklr.plugins.vllm.models.ergo.routed_experts_bf16.contract import ERGO_ROUTED_EXPERTS_BF16

__all__ = ["ergo_routed_experts_bf16"]


@api(ERGO_ROUTED_EXPERTS_BF16)
def ergo_routed_experts_bf16(
    x,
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
