# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, TensorValue, Workload

BIAS_SPREAD = 0.02


class VisionGeluMLPInitializer(Initializer):
    """x as N(0, 1), each weight N(0, 1 / fan-in) and each bias given N(0, 0.02), all in bf16. Only a
    workload fixed in full: no call of the vision tower has been recorded to trace.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        if workload.traces:
            raise NotImplementedError(f"{type(self).__name__} makes only a workload fixed in full")
        sizes = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
        given = {
            name: value.dtype is not None
            for name, value in workload.inputs.items()
            if isinstance(value, TensorValue)
        }
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        m, k, mid, n = (sizes[name] for name in ("m", "k", "mid", "n"))

        def normal(*shape: int, spread: float) -> torch.Tensor:
            return (torch.randn(shape, generator=generator) * spread).bfloat16()

        inputs: dict[str, Any] = {
            "x": normal(m, k, spread=1.0),
            "linear_1_weight": normal(mid, k, spread=k**-0.5),
            "linear_2_weight": normal(n, mid, spread=mid**-0.5),
        }
        inputs["linear_1_bias"] = normal(mid, spread=BIAS_SPREAD) if given["linear_1_bias"] else None
        inputs["linear_2_bias"] = normal(n, spread=BIAS_SPREAD) if given["linear_2_bias"] else None
        return [inputs]
