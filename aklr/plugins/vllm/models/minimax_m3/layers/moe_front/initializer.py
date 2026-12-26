# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch
import torch.distributed as dist

from aklr.core.operator import FixedValue, Initializer, ScalarValue, Workload


class MiniMaxM3MoEFrontInitializer(Initializer):
    """Each rank's hidden_states its own, the rest the same on every rank: the rows N(0, 1), the norm's weight
    about 0, as one centred about 1 is, the router's N(0, 1 / fan-in) and its bias small beside the scores.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        sizes = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
        rows, h, n = (sizes["m"], sizes["h"]), sizes["h"], sizes["n"]
        device = torch.get_default_device()
        draw = torch.Generator(device=device).manual_seed(seed)  # the same on every rank
        own = torch.Generator(device=device).manual_seed(seed + 1 + dist.get_rank())
        made = {
            "hidden_states": torch.randn(rows, generator=own).to(torch.bfloat16),
            "residual": torch.randn(rows, generator=draw).to(torch.bfloat16),
            "norm_weight": (0.1 * torch.randn(h, generator=draw)).to(torch.bfloat16),
            "router_weight": torch.randn((n, h), generator=draw) / h**0.5,
            "expert_bias": 0.01 * torch.randn(n, generator=draw),
        }
        return [made | {name: v.value for name, v in workload.inputs.items() if isinstance(v, ScalarValue)}]
