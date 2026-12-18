# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""MiniMax-M3's MSA prologue: the QK norms and RoPE of both branches and the KV and index-cache writes
(vLLM's ``MiniMaxM3SparseAttention.forward`` on its AITER path)."""

from aklr.plugins.vllm.models.minimax_m3.msa_prologue.api import minimax_m3_msa_prologue

__all__ = ["minimax_m3_msa_prologue"]
