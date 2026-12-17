# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""DeepSeek-V4.1-Flash's two Engram layers' wkv projections in one launch a rank, every rank ending with both layers'
whole outputs (the ranks exchange their rows and their output columns inside it), for vLLM's unsharded gate at each
layer."""

from aklr.plugins.vllm.models.deepseek_v41.engram_kv.api import deepseek_v41_engram_kv

__all__ = ["deepseek_v41_engram_kv"]
