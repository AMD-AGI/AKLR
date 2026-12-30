# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""sglang's block-fp8 linear on gfx950's aiter route (``Fp8LinearMethod.apply`` into
``aiter_w8a8_block_fp8_linear``) for a bf16 input and a 16 x 16 preshuffled weight."""

from aklr.plugins.sglang.layers.block_fp8_linear.api import block_fp8_linear

__all__ = ["block_fp8_linear"]
