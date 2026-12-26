# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch
import torch.distributed as dist

from aklr.core.operator import FixedValue, Initializer, ScalarValue, Tensor, Workload

PROJECTIONS = ("res_qk_weight", "qkv_weight", "q_b_weight", "w_uk", "gate_weight")
OWN = ("q_b_weight", "w_uk", "gate_weight")  # a rank's heads'; the rest is the same on every rank


class KimiK3MLAFrontInitializer(Initializer):
    """N(0, 1) in bf16, but for the weights that project, N(0, 1 / fan-in)."""

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        sizes = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
        device = torch.get_default_device()
        same = torch.Generator(device=device).manual_seed(seed)
        own = torch.Generator(device=device).manual_seed(seed + 1 + dist.get_rank())
        made: dict[str, Any] = {}
        for name, spec in self.definition.inputs.items():
            value = workload.inputs[name]
            if isinstance(value, ScalarValue):
                made[name] = value.value
                continue
            assert isinstance(spec, Tensor)
            shape = [sizes[axis.name] for axis in spec.shape]
            scale = shape[-1] ** -0.5 if name in PROJECTIONS else 1.0
            values = torch.randn(shape, generator=own if name in OWN else same)
            made[name] = (scale * values).to(torch.bfloat16)
        return [made]
