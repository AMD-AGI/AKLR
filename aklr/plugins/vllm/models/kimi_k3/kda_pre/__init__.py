# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""A Kimi-K3 KDA layer up to o_proj in one launch (vLLM's K1 MonoKernel): the attention side's attention residual,
the in-projection, the causal convolution, the gated delta rule and the gated output norm of a speculative verify
step."""

from aklr.plugins.vllm.models.kimi_k3.kda_pre.api import kimi_k3_kda_pre

__all__ = ["kimi_k3_kda_pre"]
