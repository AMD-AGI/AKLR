# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

from aklr.core.runtime.dispatch import api
from aklr.plugins.sglang.layers.mxfp8_linear_preshuffled.contract import MXFP8_LINEAR_PRESHUFFLED

__all__ = ["mxfp8_linear_preshuffled"]


# sglang's aiter_mxfp8_blockscaled_linear calls it with weight_preshuffled: its route is mxfp8_linear's
# (aklr/plugins/sglang/layers/mxfp8_linear/api.py), one route a target
@api(MXFP8_LINEAR_PRESHUFFLED)
def mxfp8_linear_preshuffled(x, x_scale, w, w_scale, out=None): ...
