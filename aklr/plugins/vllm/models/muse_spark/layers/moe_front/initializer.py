# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, ScalarValue, Workload


class MuseSparkMoEFrontInitializer(Initializer):
    """The same inputs on every rank: rows N(0, 1), the router's and the pooler's weights N(0, 1 / fan-in),
    and a bias N(0, 1 / 32), which has some experts taken more than others.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        sizes = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        scalars = {name: v.value for name, v in workload.inputs.items() if isinstance(v, ScalarValue)}
        return [router_and_pooler(sizes["m"], sizes["h"], sizes["d"], sizes["e"], generator) | scalars]


def router_and_pooler(m: int, h: int, d: int, e: int, generator: torch.Generator) -> dict[str, Any]:
    return {
        "hidden_states": torch.randn(m, h, generator=generator).to(torch.bfloat16),
        "router_weight": torch.randn(e, h, generator=generator) / h**0.5,
        "expert_bias": torch.randn(e, generator=generator) / 32**0.5,
        "pooler_weight": (torch.randn(d, h, generator=generator) / h**0.5).to(torch.bfloat16),
    }
