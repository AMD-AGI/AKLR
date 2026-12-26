# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch
import torch.distributed as dist

from aklr.core.operator import FixedValue, Initializer, ScalarValue, Workload

RANKS = 8  # those of the servers whose shared experts' rows a rank adds its columns into


class KimiK3LatentMoETailInitializer(Initializer):
    """N(0, 1), but for the projection's weight, N(0, 1 / fan-in). The norm's weight is the same on every
    rank, the rest each rank's own.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        sizes = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
        m, latent = sizes["m"], sizes["latent"]
        device = torch.get_default_device()
        draw = torch.Generator(device=device).manual_seed(seed)  # the same on every rank
        own = torch.Generator(device=device).manual_seed(seed + 1 + dist.get_rank())
        made = {
            "fused_output": torch.randn(m, latent, generator=own),
            "shared_output": torch.randn(m, sizes["h"], generator=own),
            "up_weight": torch.randn(sizes["columns"], latent, generator=own) / latent**0.5,
            "norm_weight": torch.randn(latent, generator=draw),
        }
        scalars = {name: v.value for name, v in workload.inputs.items() if isinstance(v, ScalarValue)}
        return [{name: value.to(torch.bfloat16) for name, value in made.items()} | scalars]


class KimiK3LatentUpProjInitializer(Initializer):
    """N(0, 1), but for the projection's weight, N(0, 1 / fan-in). hidden_shard is a rank's columns of wider
    rows, as in a server.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        sizes = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
        m, latent, columns = sizes["m"], sizes["latent"], sizes["columns"]
        draw = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        made = {
            "latent": torch.randn(m, latent, generator=draw),
            "hidden_shard": torch.randn(m, RANKS * columns, generator=draw),
            "up_weight": torch.randn(columns, latent, generator=draw) / latent**0.5,
            "norm_weight": torch.randn(latent, generator=draw),
        }
        call: dict[str, Any] = {name: value.to(torch.bfloat16) for name, value in made.items()}
        call["hidden_shard"] = call["hidden_shard"].narrow(-1, columns, columns)
        return [call | {name: v.value for name, v in workload.inputs.items() if isinstance(v, ScalarValue)}]
