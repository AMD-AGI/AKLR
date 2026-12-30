# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch
import torch.distributed as dist

from aklr.core.operator import FixedValue, Initializer, ScalarValue, Workload


class MuseSparkAttentionTailInitializer(Initializer):
    """Each rank's heads, gate and columns of the projection its own, the rest the same on every rank."""

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        sizes = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
        m, h, width = sizes["m"], sizes["h"], sizes["width"]
        heads = (m, sizes["heads"], sizes["head_dim"])
        device = torch.get_default_device()
        draw = torch.Generator(device=device).manual_seed(seed)  # the same on every rank
        own = torch.Generator(device=device).manual_seed(seed + 1 + dist.get_rank())
        rows = torch.randn(m, 2 * width, generator=own).to(torch.bfloat16)
        beta = torch.randn(h, generator=draw).sigmoid()
        made = {
            "attn": torch.randn(heads, generator=own).to(torch.bfloat16),
            "gate": rows[:, width:].view(heads),
            "stream": torch.randn(m, h, generator=draw),
            "o_weight": (torch.randn(h, width, generator=own) / width**0.5).to(torch.bfloat16),
            "alpha": (1 - beta.square()).sqrt(),
            "beta": beta,
            "pre_weight": torch.randn(h, generator=draw).to(torch.bfloat16),
        }
        return [made | {name: v.value for name, v in workload.inputs.items() if isinstance(v, ScalarValue)}]
