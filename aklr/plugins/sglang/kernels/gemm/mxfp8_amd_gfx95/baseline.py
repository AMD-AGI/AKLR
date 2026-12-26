# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Baseline


class DotScaledMxfp8LinearBaseline(Baseline):
    """sglang's dot_scaled_mxfp8_blockscaled_linear."""

    def run(self, **inputs: Any) -> torch.Tensor:
        # on use: AKLR also loads without sglang
        from sglang.kernels.ops.gemm.mxfp8_amd_gfx95 import dot_scaled_mxfp8_blockscaled_linear

        return dot_scaled_mxfp8_blockscaled_linear(**inputs)
