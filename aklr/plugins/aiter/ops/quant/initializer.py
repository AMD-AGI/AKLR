# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import json
from pathlib import Path
from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, Scalar, ScalarValue, TensorValue, Workload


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
    return [
        written
        | {name: getattr(torch, value) if isinstance(value, str) else value for name, value in point.items()}
        for trace in traces
        for point in trace
    ]


class PerTokenQuantInitializer(Initializer):
    """N(0, 1) rows, each at a magnitude of its own, the last row zeros where there is more than one, their
    magnitudes where x's dtype has no sign. x_scale is uniform in [0.5, 1.5). A given scale is what the
    largest magnitude of its row of x * x_scale makes it, or of every row where all share one, times a number
    in [1, 2) of its own: no quotient is outside an integer's range.

    A trace is a JSON list of points, each an object that names every axis the workload leaves open and the
    scalars that are not at their default, a dtype by its name. scale and x_scale are not passed unless the
    workload names them; x's dtype is bf16 where it does not.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        dtypes = {
            name: value.dtype for name, value in workload.inputs.items() if isinstance(value, TensorValue)
        }
        defaults = {
            name: arg.default for name, arg in self.definition.inputs.items() if isinstance(arg, Scalar)
        }
        groups = []
        for point in _read_points(workload):
            rows, columns = point["n_rows"], point["n_columns"]
            magnitude = torch.exp2(torch.randint(-4, 4, (rows, 1), generator=generator).float())
            x = torch.randn(rows, columns, generator=generator) * magnitude
            if rows > 1:
                x[-1] = 0
            dtype = dtypes.get("x") or torch.bfloat16
            x = (x if dtype.is_signed else x.abs()).to(dtype)
            group = defaults | {name: value for name, value in point.items() if name in defaults}
            group |= {"x": x, "scale": None, "x_scale": None}
            scale_dtype, x_scale_dtype = dtypes.get("scale"), dtypes.get("x_scale")
            scaled = x.float()  # what the operator divides by the scale
            if x_scale_dtype is not None:
                shape = (point["x_scale_rows"], point["x_scale_columns"])
                x_scale = (0.5 + torch.rand(shape, generator=generator)).to(x_scale_dtype)
                group["x_scale"], scaled = x_scale, scaled * x_scale
            if scale_dtype is not None:
                largest = scaled.abs().amax(-1, keepdim=True)
                largest = largest.amax(0, keepdim=True) if point["scale_rows"] == 1 else largest
                spread = 1 + torch.rand(point["scale_rows"], point["scale_columns"], generator=generator)
                group["scale"] = (largest.clamp_min(1e-3) / 127 * spread).to(scale_dtype)
            groups.append({name: group[name] for name in self.definition.inputs})
        return groups


class PerGroupQuantInitializer(Initializer):
    """N(0, 1) rows with each group at a magnitude of its own, so that a scale stored in another's place is
    wrong, the last row zeros where there is more than one. With e8m0 scales each point gives its rows next
    to each other and again apart in memory. With num_rows each of those comes with a part of the rows and
    again with all: a CUDA graph captured on one count is replayed on the other.

    A trace is as PerTokenQuantInitializer's. num_rows is not passed unless the workload names it; x's dtype
    is bf16 where it does not.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        dtypes = {
            name: value.dtype for name, value in workload.inputs.items() if isinstance(value, TensorValue)
        }
        defaults = {
            name: arg.default for name, arg in self.definition.inputs.items() if isinstance(arg, Scalar)
        }
        groups = []
        for point in _read_points(workload):
            rows, columns = point["n_tokens"], point["hidden_size"]
            scalars: dict[str, Any] = defaults | {
                name: value for name, value in point.items() if name in defaults
            }
            spread = torch.randint(-4, 4, (rows, columns // scalars["group_size"]), generator=generator)
            magnitude = torch.exp2(spread.float()).repeat_interleave(scalars["group_size"], 1)
            x = torch.randn(rows, columns, generator=generator) * magnitude
            if rows > 1:
                x[-1] = 0
            x = x.to(dtypes.get("x") or torch.bfloat16)
            layouts = [x]
            counts: list[torch.Tensor | None] = [None]
            if scalars["scale_type"] == torch.float8_e8m0fnu:
                layouts.append(torch.nn.functional.pad(x, (0, 128))[:, :columns])
            if dtypes.get("num_rows") is not None:
                most = rows // scalars["num_rows_factor"]
                part = int(torch.randint(1, max(most, 2), (1,), generator=generator))
                counts = [torch.tensor([count], dtype=dtypes["num_rows"]) for count in (part, most)]
            for layout in layouts:
                for count in counts:
                    group = scalars | {"x": layout, "scale": None, "num_rows": count}
                    groups.append({name: group[name] for name in self.definition.inputs})
        return groups
