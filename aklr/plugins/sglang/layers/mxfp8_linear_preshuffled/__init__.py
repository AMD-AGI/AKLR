# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""sglang's dense MXFP8 linear on gfx950's aiter route (``kernels/ops/gemm/mxfp8_aiter_gfx95.py``) on a weight
kept in aiter's (16, 16) shuffle; the route is ``mxfp8_linear``'s."""

from aklr.plugins.sglang.layers.mxfp8_linear_preshuffled.api import mxfp8_linear_preshuffled

__all__ = ["mxfp8_linear_preshuffled"]
