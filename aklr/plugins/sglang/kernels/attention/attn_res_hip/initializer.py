# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import json
import math
from pathlib import Path
from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, ScalarValue, TensorValue, Workload

ROW_SCALE = 2**-7  # of a row's values: their mean square is then a few times Kimi-K3's epsilons, 1e-5


class AttnResHipInitializer(Initializer):
    """A group of inputs at each point the workload is made at: its own sizes and scalars if fixed in full,
    else with each point of its traces that agrees with them, files beside this one giving what workloads
    leave open, such as [{"tokens": 19, "nvb": 3}, {"tokens": 23, "nvb": 8}]. A point that would write the
    prefix past the bank's last row is left out.

    The rows are normal, each of a size of its own, and small enough for an epsilon left out to show; the
    scores about N(0, 1), so that every row weighs in. What is not written yet is not finite: out, a
    prefix_out for an addend, and the bank's rows from nvb on, so that a kernel reading or leaving it fails.
    Without an addend prefix_out is prefix_sum itself, as sglang passes it.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        fixed = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
        fixed |= {n: value.value for n, value in workload.inputs.items() if isinstance(value, ScalarValue)}
        passed = {n: v.dtype for n, v in workload.inputs.items() if isinstance(v, TensorValue)}
        points = [] if workload.traces else [fixed]
        for trace in workload.traces:
            for point in json.loads((Path(__file__).parent / trace).read_text()):
                made = fixed | point
                if made == point | fixed and made["nvb"] + made["write_prefix"] <= made["bank_rows"]:
                    points.append(made)
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)

        def rows(*shape: int) -> torch.Tensor:
            if not torch.cuda.is_available():  # compiling ahead, without one, reads no values
                return torch.empty(shape, dtype=torch.bfloat16)
            size = ROW_SCALE * 2 ** (2 * torch.rand(*shape[:-1], 1, generator=generator) - 1)
            return (size * torch.randn(shape, generator=generator)).to(torch.bfloat16)

        groups = []
        for point in points:
            tokens, bank_rows, width = point["tokens"], point["bank_rows"], point["hidden_size"]
            prefix_sum, bank = rows(tokens, width), rows(tokens, bank_rows, width)
            if torch.cuda.is_available():
                bank[:, point["nvb"] :] = math.inf
            unwritten = torch.full_like(prefix_sum, math.nan)
            adds = passed["addend"] is not None
            tensors = {
                "prefix_sum": prefix_sum,
                "bank": bank,
                "cw": torch.randn(width, generator=generator) / width**0.5,
                "ow": (0.5 + torch.rand(width, generator=generator)).to(torch.bfloat16),
                "out": unwritten,
                "addend": rows(tokens, width) if adds else None,
                "prefix_out": unwritten.clone() if adds else prefix_sum,
            }
            groups.append({name: (tensors | point)[name] for name in self.definition.inputs})
        return groups
