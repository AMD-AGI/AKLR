# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""A batched MXFP8 linear on a weight kept in aiter's (16, 16) shuffle, as sglang 1.0.0 runs DeepSeek-V4.1's
wo_a on ROCm (``deepseek_v4_wo_a_fp8._wo_a_bmm``)."""

from aklr.plugins.sglang.layers.mxfp8_batched_linear.api import mxfp8_batched_linear

__all__ = ["mxfp8_batched_linear"]
