# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3's KDA prefill convolution as sglang runs it on gfx950, writing the q, k and v planes."""

from aklr.plugins.sglang.layers.kda_prefill_conv.api import kimi_k3_sgl_kda_prefill_conv, takes

__all__ = ["kimi_k3_sgl_kda_prefill_conv", "takes"]
