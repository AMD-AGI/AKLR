# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

from aklr.core.runtime.dispatch import api
from aklr.plugins.aiter.provider.situv2_a4w4_moe_prequant.contract import SITUV2_A4W4_MOE_PREQUANT

__all__ = ["situv2_a4w4_moe_prequant"]


@api(SITUV2_A4W4_MOE_PREQUANT)
def situv2_a4w4_moe_prequant(
    hidden_states,
    w1,
    w2,
    topk_weights,
    topk_ids,
    w1_scale,
    w2_scale,
    a1_scale,
    beta,
    linear_beta,
    out_dtype=None,
    out=None,
): ...
