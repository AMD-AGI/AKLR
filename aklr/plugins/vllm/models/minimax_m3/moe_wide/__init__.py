# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""MiniMax-M3's MoE block past vLLM's decode glue (``MiniMaxM3MoE.forward``): its route (``api``) and the op
(``minimax_m3_moe_wide``)."""

from aklr.plugins.vllm.models.minimax_m3.moe_wide import api
from aklr.plugins.vllm.models.minimax_m3.moe_wide.api import minimax_m3_moe_wide

__all__ = ["api", "minimax_m3_moe_wide"]
