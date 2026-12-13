# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""MiniMax-M3 on ROCm (vLLM's ``models/minimax_m3``): its DSpark draft's Markov sampling."""

from aklr.plugins.vllm.models.minimax_m3 import dspark_markov

__all__ = ["dspark_markov"]
