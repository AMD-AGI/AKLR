# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch
import torch.distributed as dist

from aklr.core.operator import FixedValue, Initializer, ScalarValue, Workload
from aklr.plugins.vllm.models.muse_spark.layers.moe_experts.initializer import experts_weights
from aklr.plugins.vllm.models.muse_spark.layers.moe_front.initializer import router_and_pooler


class MuseSparkMoEBlockInitializer(Initializer):
    """What the initializers of the MoE's parts make: the rows and the replicated weights the same on every
    rank, each rank's experts its own, the ranks holding the experts in blocks one after another.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        sizes = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
        device, rank = torch.get_default_device(), dist.get_rank()
        draw = torch.Generator(device=device).manual_seed(seed)  # the same on every rank
        own = torch.Generator(device=device).manual_seed(seed + 1 + rank)
        h, d, held = sizes["h"], sizes["d"], sizes["e"]
        mask = torch.zeros(sizes["n"], dtype=torch.int32)
        mask[rank * held : (rank + 1) * held] = 1
        made = (
            router_and_pooler(sizes["m"], h, d, sizes["experts"], draw)
            | experts_weights(sizes, own)
            | {
                "pre_norm_weight": torch.randn(d, generator=draw).to(torch.bfloat16),
                "expert_mask": mask,
                "post_norm_weight": torch.randn(d, generator=draw).to(torch.bfloat16),
                "unpooler_weight": (torch.randn(h, d, generator=draw) / d**0.5).to(torch.bfloat16),
            }
            | {name: v.value for name, v in workload.inputs.items() if isinstance(v, ScalarValue)}
        )
        return [{name: made[name] for name in self.definition.inputs}]
