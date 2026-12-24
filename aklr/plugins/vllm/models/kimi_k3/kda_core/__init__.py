# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""A Kimi-K3 KDA layer between its in-projection and o_proj in one launch: f_b_proj, the causal convolution, the
gated delta rule and the gated output norm of a speculative verify step, routed at the decoder layer's self-attention
call."""

from aklr.plugins.vllm.models.kimi_k3.kda_core.api import kimi_k3_kda_core

__all__ = ["kimi_k3_kda_core"]
