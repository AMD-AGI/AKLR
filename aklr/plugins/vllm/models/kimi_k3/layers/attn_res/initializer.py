# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, ScalarValue, TensorValue, Workload


class KimiK3AttnResInitializer(Initializer):
    """N(0, 1) in bf16, but for the score projection's weight, N(0, 1 / fan-in), which leaves the scores
    about N(0, 1).
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        sizes = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
        m, h = sizes["m"], sizes["h"]
        draw = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        shapes = {
            "prefix": (m, h),
            "delta": (m, h),
            "blocks": (m, sizes["b"], h),
            "norm_weight": (h,),
            "qk_weight": (h,),
            "output_norm_weight": (h,),
        }
        made: dict[str, Any] = {}
        for name, value in workload.inputs.items():
            if isinstance(value, ScalarValue):
                made[name] = value.value
            elif value == TensorValue(dtype=None):
                made[name] = None
            else:
                scale = h**-0.5 if name == "qk_weight" else 1.0
                made[name] = (scale * torch.randn(shapes[name], generator=draw)).to(torch.bfloat16)
        return [made]
