# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""MiniMax-M3 on ROCm (vLLM's ``models/minimax_m3/amd``), whose forward vLLM runs uncompiled under full CUDA
graphs."""

from aklr.plugins.vllm.models.minimax_m3 import block_sparse_moe

__all__ = ["block_sparse_moe"]
