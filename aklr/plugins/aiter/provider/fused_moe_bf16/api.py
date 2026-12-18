# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

from aklr.core.runtime.dispatch import api
from aklr.plugins.aiter.provider.fused_moe_bf16.contract import FUSED_MOE_BF16

__all__ = ["fused_moe_bf16"]


@api(FUSED_MOE_BF16)
def fused_moe_bf16(hidden_states, w1, w2, topk_weights, topk_ids, out_dtype=None, out=None): ...
