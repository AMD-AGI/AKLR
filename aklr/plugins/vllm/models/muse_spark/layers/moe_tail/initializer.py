# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch
import torch.distributed as dist

from aklr.core.operator import FixedValue, Initializer, ScalarValue, Workload


class MuseSparkMoETailInitializer(Initializer):
    """Each route is one rank's, drawn evenly: N(0, 1) there and zeros on the others, as the experts leave it.
    The weights are the same on every rank: the routes' the shares of even draws, the norm's N(0, 1), the
    unpooler's N(0, 1 / fan-in).
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        sizes = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
        m, r, d, h = (sizes[name] for name in ("m", "r", "d", "h"))
        device = torch.get_default_device()
        draw = torch.Generator(device=device).manual_seed(seed)  # the same on every rank
        own = torch.Generator(device=device).manual_seed(seed + 1 + dist.get_rank())
        holder = torch.randint(dist.get_world_size(), (m, r, 1), generator=draw)
        weights = torch.rand(m, r, generator=draw)
        inputs = {
            "routed": torch.randn(m, r, d, generator=own)
            .masked_fill(holder != dist.get_rank(), 0)
            .to(torch.bfloat16),
            "topk_weights": weights / weights.sum(-1, keepdim=True),
            "norm_weight": torch.randn(d, generator=draw).to(torch.bfloat16),
            "unpooler_weight": (torch.randn(h, d, generator=draw) / d**0.5).to(torch.bfloat16),
        }
        return [inputs | {name: v.value for name, v in workload.inputs.items() if isinstance(v, ScalarValue)}]
