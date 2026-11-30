# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Qwen3.8-Flash-Next's gated hyper-connection residual, as sglang runs it on ROCm."""

from aklr.plugins.sglang.layers.hyperconnection.api import (
    hc_combine_norm,
    hc_combine_norm_prefill,
    hc_mix,
    hc_mix_prefill,
)

__all__ = ["hc_combine_norm", "hc_combine_norm_prefill", "hc_mix", "hc_mix_prefill"]
