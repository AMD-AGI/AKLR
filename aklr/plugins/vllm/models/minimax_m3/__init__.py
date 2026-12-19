# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""MiniMax-M3 on ROCm (vLLM's ``models/minimax_m3/amd``), whose forward vLLM runs uncompiled under breakable CUDA
graphs."""

from aklr.plugins.vllm.models.minimax_m3 import msa, prefill_ar

__all__ = ["msa", "prefill_ar"]
