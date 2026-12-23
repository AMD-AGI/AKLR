# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""MiniMax-M3's MoE half past the decode glue's rows (``M3Glue.moe_half``): its route (``api``)."""

from aklr.plugins.vllm.models.minimax_m3.moe_half384 import api

__all__ = ["api"]
