# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""sglang's dense MXFP8 linear on gfx950's aiter route (``kernels/ops/gemm/mxfp8_aiter_gfx95.py``)."""

from aklr.plugins.sglang.layers.mxfp8_linear.api import mxfp8_linear

__all__ = ["mxfp8_linear"]
