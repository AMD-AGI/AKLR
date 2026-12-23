# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Baseline


class FusedMoEBaseline(Baseline):
    """Call the routed layer of aiter with its integer enums, a scale matrix spanning the experts in 2-D."""

    def run(self, **call: Any) -> torch.Tensor:
        from aiter.fused_moe import fused_moe_

        for name in ("w1_scale", "w2_scale"):
            scale = call[name]
            if scale.shape[0] == 1:
                call[name] = scale[0]
        return fused_moe_(**call)
