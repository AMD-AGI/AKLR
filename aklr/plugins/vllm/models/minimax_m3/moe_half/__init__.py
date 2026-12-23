# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""MiniMax-M3's decode MoE half (``DecodeGlue.run``): its route (``api``) and the op of its experts, the shared
expert in the routed experts' launches (``minimax_m3_routed_shared_moe``)."""

from aklr.plugins.vllm.models.minimax_m3.moe_half import api
from aklr.plugins.vllm.models.minimax_m3.moe_half.api import minimax_m3_routed_shared_moe

__all__ = ["api", "minimax_m3_routed_shared_moe"]
