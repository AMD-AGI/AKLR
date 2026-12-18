# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import json
from pathlib import Path
from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, RangeValue, Workload


class SiluAndMulInitializer(Initializer):
    """x as N(0, 1) in bf16, at each point the workload is made at: its own sizes if fixed in full, else the
    fixed ones with each point of its traces, files beside this one giving the sizes of the axes written as
    ranges, such as [{"m": 17}, {"m": 25}].
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        fixed = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
        ranges = {name for name, value in workload.axes.items() if isinstance(value, RangeValue)}
        points = []
        for trace in workload.traces:
            for point in json.loads((Path(__file__).parent / trace).read_text()):
                if set(point) != ranges:
                    raise ValueError(
                        f"{trace}: {point} names {sorted(point)}, not the ranges' axes {sorted(ranges)}"
                    )
                points.append(fixed | point)
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        return [
            {"x": torch.randn(sizes["m"], sizes["n"], generator=generator).to(torch.bfloat16)}
            for sizes in points or [fixed]  # no trace: fixed in full
        ]
