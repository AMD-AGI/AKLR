# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""MiniMax-M3 on ROCm (vLLM's ``models/minimax_m3``)."""

from aklr.plugins.vllm.models.minimax_m3 import index_score, sparse_attn

__all__ = ["index_score", "sparse_attn"]
