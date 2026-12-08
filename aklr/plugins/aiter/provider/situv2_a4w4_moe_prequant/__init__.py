# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""aiter's fused MoE for SiTUv2 experts called with MXFP4 activations already quantized, the a4w4 path vLLM's
Kimi-K3 takes in sequence-parallel prefill: each rank quantizes its own rows and the experts run on all of them."""

from aklr.plugins.aiter.provider.situv2_a4w4_moe_prequant import api

__all__ = ["api"]
