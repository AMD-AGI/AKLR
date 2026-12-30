# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, Workload


class KimiK3DSAIndexerKVInitializer(Initializer):
    """The rows N(0, 1), the weights N(0, 1 / fan-in)."""

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        sizes = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
        h = sizes["h"]
        draw = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        return [
            {
                "x": torch.randn(sizes["m"], h, generator=draw).to(torch.bfloat16),
                "k_weight": (torch.randn(sizes["d"], h, generator=draw) / h**0.5).to(torch.bfloat16),
                "v_weight": (torch.randn(sizes["heads"], h, generator=draw) / h**0.5).to(torch.bfloat16),
            }
        ]
