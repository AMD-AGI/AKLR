# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, ScalarValue, Workload

GPUS = 8  # of the server: a GPU holds this share of the experts


class MuseSparkMoEFinalizeInitializer(Initializer):
    """A token's experts drawn evenly without a repeat, their weights the shares of even draws, a mask of one
    GPU's block of the experts, and the rest N(0, 1), zeros for the routes to other GPUs' experts as vLLM's
    experts leave them. A second group has NaN there: experts that write a GPU's own routes leave anything.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        sizes = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
        m, r, d, n = (sizes[name] for name in ("m", "r", "d", "n"))
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        ids = torch.rand(m, n - 1, generator=generator).argsort(dim=-1)[:, :r].to(torch.int32).contiguous()
        weights = torch.rand(m, r, generator=generator)
        held = (n - 1) // GPUS
        gpu = int(torch.randint(GPUS, (1,), generator=generator))
        mask = torch.zeros(n, dtype=torch.int32)
        mask[gpu * held : (gpu + 1) * held] = 1
        routed = torch.randn(m, r, d, generator=generator).to(torch.bfloat16)
        elsewhere = (mask[ids.long()] == 0).unsqueeze(-1)
        inputs = {
            "output": torch.zeros(m, d, dtype=torch.bfloat16),
            "routed": routed.masked_fill(elsewhere, 0),
            "topk_weights": weights / weights.sum(-1, keepdim=True),
            "topk_ids": ids,
            "expert_mask": mask,
            "norm_weight": torch.randn(d, generator=generator).to(torch.bfloat16),
        } | {name: v.value for name, v in workload.inputs.items() if isinstance(v, ScalarValue)}
        return [inputs, inputs | {"routed": routed.masked_fill(elsewhere, float("nan"))}]
