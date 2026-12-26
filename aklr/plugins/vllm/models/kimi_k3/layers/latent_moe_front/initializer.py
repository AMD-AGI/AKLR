# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, ScalarValue, Workload


class KimiK3LatentMoEFrontInitializer(Initializer):
    """The rows N(0, 1), the weights N(0, 1 / fan-in), and a bias small beside the scores: one as wide as they
    are picks the same few experts for every token.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        sizes = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
        h, n = sizes["h"], sizes["n"]
        draw = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        made = {
            "x": torch.randn(sizes["m"], h, generator=draw).to(torch.bfloat16),
            "gate_weight": (torch.randn(n, h, generator=draw) / h**0.5).to(torch.bfloat16),
            "expert_bias": torch.randn(n, generator=draw) / 256,
            "down_weight": (torch.randn(sizes["latent"], h, generator=draw) / h**0.5).to(torch.bfloat16),
        }
        return [made | {name: v.value for name, v in workload.inputs.items() if isinstance(v, ScalarValue)}]
