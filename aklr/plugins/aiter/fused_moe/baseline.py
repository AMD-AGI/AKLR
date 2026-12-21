# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Baseline
from aklr.plugins.aiter.fused_moe.layout import flat_scales


class FusedMoEBaseline(Baseline):
    """Call the routed layer of aiter with its integer enums and native scale ranks."""

    def run(self, **call: Any) -> torch.Tensor:
        from aiter.fused_moe import fused_moe_

        if flat_scales(call["activation"], call["gate_mode"]):
            for name in ("w1_scale", "w2_scale"):
                scale = call[name]
                call[name] = scale.view(-1, scale.shape[-1])
        return fused_moe_(**call)
