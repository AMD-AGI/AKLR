# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, ScalarValue, Workload


class MiniMaxM3DSparkSwigluMxfp8Initializer(Initializer):
    """gate_up N(0, 1)."""

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        sizes = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
        draw = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        made = {"gate_up": torch.randn(sizes["m"], sizes["gate_up"], generator=draw).to(torch.bfloat16)}
        return [made | {name: v.value for name, v in workload.inputs.items() if isinstance(v, ScalarValue)}]
