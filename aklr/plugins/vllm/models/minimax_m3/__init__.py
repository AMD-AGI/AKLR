# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""MiniMax-M3 on ROCm (vLLM's ``models/minimax_m3``) and its DSpark draft (``models/minimax_m3/common/dspark.py``):
its context K/V write and its Markov sampling."""

from aklr.plugins.vllm.models.minimax_m3 import dspark_ctx_kv, dspark_markov

__all__ = ["dspark_ctx_kv", "dspark_markov"]
