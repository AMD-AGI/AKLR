# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""MiniMax-M3's MoE block on vLLM's ROCm path with the shared expert fused in: the gate, the routing and the MXFP4
experts of a layer's rows in one op call (``MiniMaxM3MoE.forward``), before vLLM's all-reduce."""

from aklr.plugins.vllm.models.minimax_m3.block_sparse_moe.api import minimax_m3_mxfp4_moe

__all__ = ["minimax_m3_mxfp4_moe"]
