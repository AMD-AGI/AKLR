# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import json
from pathlib import Path
from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, ScalarValue, Workload


class Qwen38HyperConnectionInitializer(Initializer):
    """The weights, the same for every count of tokens of a workload, and the tokens of each count.

    The counts are the workload's own if fixed, else those of its traces: files beside this one, a list of
    points such as [{"m": 17}, {"m": 25}]. Everything else is to be fixed.

    The block's output is N(0, 1), and so is a stream but for a scale of its own for each token, 1/4 to 4: a
    stream normalized by another's is seen. The logits are N(0, 1). The projections' weights are N(0, 1 /
    fan-in), times h where the product is divided by h, so what goes into a sigmoid is of the size of 1, and
    the norm's, which 1 is added to, N(0, 0.1).
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        fixed: dict[str, Any] = {}
        for name, value in (workload.axes | workload.inputs).items():
            if isinstance(value, FixedValue):
                fixed[name] = value.size
            elif isinstance(value, ScalarValue):
                fixed[name] = value.value
        counts = [
            point["m"]
            for trace in workload.traces
            for point in json.loads((Path(__file__).parent / trace).read_text())
        ] or [fixed["m"]]
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)

        def normal(*shape: int, std: float = 1.0) -> torch.Tensor:
            return (torch.randn(shape, generator=generator) * std).bfloat16()

        k, h, s, r = (fixed[name] for name in ("k", "h", "s", "r"))
        weights = {
            "norm_weight": normal(s, std=0.1),
            "eps": fixed["eps"],
            "down_weight": normal(r, s, std=h * s**-0.5),
            "up_weight": normal(s, r, std=r**-0.5),
            "inject_weight": normal(h, s, std=h * s**-0.5),
        }
        groups = []
        for m in counts:
            scale = torch.exp2(4 * torch.rand(m, h, 1, generator=generator) - 2).bfloat16()
            groups.append(
                {
                    "block_output": normal(m, k),
                    "residual": (normal(m, h, k) * scale).flatten(1),
                    "inject_logits": torch.randn(m, h, generator=generator),
                }
                | weights
            )
        return groups
