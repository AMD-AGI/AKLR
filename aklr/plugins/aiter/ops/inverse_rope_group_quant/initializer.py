# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import json
from pathlib import Path
from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, Scalar, ScalarValue, TensorValue, Workload

THETA = 10000.0


def _read_points(workload: Workload) -> list[dict[str, Any]]:
    """What the workload writes as one value, by name, with each point of its traces."""
    written: dict[str, Any] = {
        name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)
    }
    written |= {
        name: value.value for name, value in workload.inputs.items() if isinstance(value, ScalarValue)
    }
    if not workload.traces:
        return [written]
    traces = [json.loads((Path(__file__).parent / trace).read_text()) for trace in workload.traces]
    return [written | point for trace in traces for point in trace]


class InverseRopeGroupQuantInitializer(Initializer):
    """N(0, 1) attention output, every head at a magnitude of its own, so a scale stored in another's place
    is wrong; positions drawn from the whole table, the table that of a RoPE of base 10000.

    A trace is a JSON list of points, each an object that names every axis and scalar the workload leaves
    open; quant_group_size and scale_layout may be left out of both. o's dtype is bf16 where the workload
    does not name it, and the table's follows o's.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        dtypes = {
            name: value.dtype for name, value in workload.inputs.items() if isinstance(value, TensorValue)
        }
        o_dtype = dtypes.get("o") or torch.bfloat16
        defaults = {
            name: arg.default for name, arg in self.definition.inputs.items() if isinstance(arg, Scalar)
        }
        groups = []
        for sizes in _read_points(workload):
            rows, heads, table_rows, pairs = (
                sizes[name] for name in ("n_rows", "heads", "table_rows", "rope_pairs")
            )
            magnitude = torch.exp2(torch.randint(-4, 4, (rows, heads, 1), generator=generator).float())
            values = torch.randn(rows, heads, sizes["head_dim"], generator=generator) * magnitude
            angles = torch.arange(table_rows)[:, None] * THETA ** (-torch.arange(pairs) / pairs)
            group = defaults | {name: value for name, value in sizes.items() if name in defaults}
            group |= {
                "o": values.to(o_dtype),
                "positions": torch.randint(table_rows, (sizes["n_positions"],), generator=generator),
                "cos_cache": angles.cos().to(dtypes.get("cos_cache") or o_dtype),
                "sin_cache": angles.sin().to(dtypes.get("sin_cache") or o_dtype),
            }
            groups.append({name: group[name] for name in self.definition.inputs})
        return groups
