# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""A Kimi-K3 KDA layer up to o_proj in one launch (vLLM's K1 MonoKernel): the attention side's attention residual,
the in-projection, the causal convolution, the gated delta rule and the gated output norm of a speculative verify
step; with vLLM's fp8_per_channel in-projection (Kimi-K3's daily recipe), kimi_k3_kda_pre_fp8."""

from aklr.plugins.vllm.models.kimi_k3.kda_pre.api import kimi_k3_kda_pre, kimi_k3_kda_pre_fp8

__all__ = ["kimi_k3_kda_pre", "kimi_k3_kda_pre_fp8"]
