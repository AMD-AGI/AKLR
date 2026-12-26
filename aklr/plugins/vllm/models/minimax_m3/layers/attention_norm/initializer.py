# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch
import torch.distributed as dist

from aklr.core.operator import FixedValue, Initializer, ScalarValue, Workload


class MiniMaxM3AttentionNormInitializer(Initializer):
    """Each rank's hidden_states its own, the rest the same on every rank, all N(0, 1) but the norm's weight,
    which is about 0, as one centred about 1 is.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        sizes = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
        rows = (sizes["m"], sizes["h"])
        device = torch.get_default_device()
        draw = torch.Generator(device=device).manual_seed(seed)  # the same on every rank
        own = torch.Generator(device=device).manual_seed(seed + 1 + dist.get_rank())
        made = {
            "hidden_states": torch.randn(rows, generator=own).to(torch.bfloat16),
            "residual": torch.randn(rows, generator=draw).to(torch.bfloat16),
            "norm_weight": (0.1 * torch.randn(sizes["h"], generator=draw)).to(torch.bfloat16),
        }
        return [made | {name: v.value for name, v in workload.inputs.items() if isinstance(v, ScalarValue)}]
