# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""aiter's fused MoE on unquantized 16-bit experts, as sglang runs Qwen3.5-35B-A3B's."""

from aklr.plugins.aiter.provider.fused_moe_bf16 import api

__all__ = ["api"]
