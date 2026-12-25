# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""``kimi_k3_a8w4_gateup``'s api: ``sglang.kernels.ops.moe.k3_a8w4_gfx950._gateup``'s call."""

from aklr.core.runtime.dispatch import api
from aklr.plugins.sglang.models.kimi_k3.a8w4_gateup.contract import KIMI_K3_A8W4_GATEUP

__all__ = ["kimi_k3_a8w4_gateup"]


@api(KIMI_K3_A8W4_GATEUP)
def kimi_k3_a8w4_gateup(
    a, a_scale, w13, w13_scale, sorted_ids, expert_ids, num_valid, inter=None, inter_scale=None
): ...
