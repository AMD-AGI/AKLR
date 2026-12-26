# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import json
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from aklr.core.operator import FixedValue, Initializer, Workload


class KimiK3AllReduceInitializer(Initializer):
    """N(0, 1), each rank's own. A workload's rows are those of its traces' lines."""

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        width = workload.axes["width"]
        assert isinstance(width, FixedValue)
        own = torch.Generator(device=torch.get_default_device()).manual_seed(seed + 1 + dist.get_rank())
        lines = [
            json.loads(line)
            for trace in workload.traces
            for line in (Path(__file__).parent / trace).read_text().splitlines()
        ]
        return [
            {"partial": torch.randn(line["m"], width.size, generator=own).to(torch.bfloat16)}
            for line in lines
        ]
