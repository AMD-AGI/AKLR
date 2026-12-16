# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3's KDA layer on a speculative-only verify step after its projections: the convolution, the recurrence and
the output's gated norm as one op (vLLM 0.35.0's KimiK3DeltaAttention._forward)."""

from aklr.plugins.vllm.models.kimi_k3.kda_spec_fused.api import kimi_k3_kda_spec_fused

__all__ = ["kimi_k3_kda_spec_fused"]
