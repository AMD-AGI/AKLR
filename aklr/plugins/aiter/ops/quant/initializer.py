# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import dataclasses
from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, TensorValue, Workload


class PerGroupQuantInitializer(Initializer):
    """Activations with every group at a magnitude of its own, so a scale stored in another's place is wrong.

    E8M0 workloads get dense, padded and overlapping rows. With num_rows each of those comes twice, with a
    part of the rows and with all: a CUDA graph captured on one is then replayed on the other.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        without = dataclasses.replace(
            workload, inputs=workload.inputs | {"num_rows": TensorValue(dtype=None)}
        )
        (inputs,) = super().generate(without, seed)
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        x, group_size = inputs["x"], inputs["group_size"]
        rows, width = x.shape
        magnitude = torch.exp2(torch.randint(8, (rows, width // group_size), generator=generator).float())
        x = x * magnitude.to(x.dtype).repeat_interleave(group_size, 1)
        views = [x]
        if inputs["scale_type"] == torch.float8_e8m0fnu:
            views.append(torch.nn.functional.pad(x, (0, 128))[:, :width])
            views.append(x.as_strided(x.shape, (width // 2, 1)))
        counts = [None]
        if workload.inputs["num_rows"] != TensorValue(dtype=None):
            counts = self._row_counts(workload, rows // inputs["num_rows_factor"], generator)
        return [inputs | {"x": view, "num_rows": count} for view in views for count in counts]

    def _row_counts(self, workload: Workload, most: int, generator: torch.Generator) -> list[Any]:
        """num_rows for a part of the rows, at random, and for all: most, before num_rows_factor."""
        size = workload.axes["row_count"]
        assert isinstance(size, FixedValue)
        part = 1 + torch.randint(max(most - 1, 1), (size.size,), generator=generator, dtype=torch.int32)
        return [part, torch.full_like(part, most)]
