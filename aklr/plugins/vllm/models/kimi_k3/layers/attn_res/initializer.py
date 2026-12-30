# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import json
from pathlib import Path
from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, ScalarValue, TensorValue, Workload


class KimiK3AttnResInitializer(Initializer):
    """N(0, 1) in bf16, but for the score projection's weight, N(0, 1 / fan-in), at each m of the traces."""

    # A trace is a file of the token counts of the workload's range: [{"m": 17}, {"m": 20}].

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        fixed = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
        points = [
            fixed | point
            for trace in workload.traces
            for point in json.loads((Path(__file__).parent / trace).read_text())
        ]
        draw = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        return [_inputs(workload, sizes, draw) for sizes in points or [fixed]]  # no trace: fixed in full


def _inputs(workload: Workload, sizes: dict[str, int], draw: torch.Generator) -> dict[str, Any]:
    """The inputs of a call of the sizes."""
    m, h = sizes["m"], sizes["h"]
    shapes = {
        "prefix": (m, h),
        "delta": (m, h),
        "blocks": (m, sizes["b"], h),
        "norm_weight": (h,),
        "qk_weight": (h,),
        "output_norm_weight": (h,),
    }
    made: dict[str, Any] = {}
    for name, value in workload.inputs.items():
        if isinstance(value, ScalarValue):
            made[name] = value.value
        elif value == TensorValue(dtype=None):
            made[name] = None
        elif not torch.cuda.is_available():  # compiling ahead, without one, reads no values
            made[name] = torch.empty(shapes[name], dtype=torch.bfloat16)
        else:
            scale = h**-0.5 if name == "qk_weight" else 1.0
            made[name] = (scale * torch.randn(shapes[name], generator=draw)).to(torch.bfloat16)
    return made
