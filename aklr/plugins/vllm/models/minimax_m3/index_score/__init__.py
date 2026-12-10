# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""MiniMax-M3's indexer block scores for prefill (vLLM's ``models/minimax_m3/amd/ops/index_topk.py``)."""

from aklr.plugins.vllm.models.minimax_m3.index_score.api import minimax_m3_index_score

__all__ = ["minimax_m3_index_score"]
