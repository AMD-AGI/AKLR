# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""MiniMax-M3's block-sparse prefill attention (vLLM's ``models/minimax_m3/amd/ops/sparse_attn.py``)."""

from aklr.plugins.vllm.models.minimax_m3.sparse_attn.api import minimax_m3_sparse_attn

__all__ = ["minimax_m3_sparse_attn"]
