# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import json
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from aklr.core.operator import FixedValue, Initializer, TensorValue, Workload

SINKHORN_ROUNDS = 20
NORM_WEIGHT_RMS = 0.27  # the checkpoint's


class DeepseekV41FinalInitializer(Initializer):
    """A group for each count of rows the workload is made at (_rows), as the last layer leaves them. Each
    rank's part of the MoE's output is its own; all else is the same on every rank, drawn from the seed alone.
    The streams are normal, each row's four of its own sizes, from half to twice; the ranks' sum is half as
    large. post, comb and pre are what a hyper-connection makes of normal logits: sigmoids, and a matrix that
    Sinkhorn's rounds bring to rows and columns that sum to 1.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        sizes = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
        dtypes = {
            name: value.dtype for name, value in workload.inputs.items() if isinstance(value, TensorValue)
        }
        streams, hidden = sizes["streams"], sizes["hidden"]
        device = torch.get_default_device()
        shared = torch.Generator(device=device).manual_seed(seed)
        own = torch.Generator(device=device).manual_seed(seed + 1 + dist.get_rank())
        norm_weight = None
        if dtypes["norm_weight"] is not None:
            norm_weight = NORM_WEIGHT_RMS * torch.randn(hidden, generator=shared)
        groups = []
        for rows in _rows(workload):
            scales = torch.exp2(2 * torch.rand(rows, streams, 1, generator=shared) - 1)
            comb = torch.randn(rows, streams, streams, generator=shared).exp()
            for _ in range(SINKHORN_ROUNDS):
                comb = comb / comb.sum(2, keepdim=True)
                comb = comb / comb.sum(1, keepdim=True)
            made = {
                "mlp_out": 0.25 * torch.randn(rows, hidden, generator=own),
                "residual": scales * torch.randn(rows, streams, hidden, generator=shared),
                "post": 2 * torch.randn(rows, streams, generator=shared).sigmoid(),
                "comb": comb,
                "pre": torch.randn(rows, streams, generator=shared).sigmoid(),
                "norm_weight": norm_weight,
            }
            groups.append({name: None if v is None else v.to(dtypes[name]) for name, v in made.items()})
        return groups


def _rows(workload: Workload) -> list[int]:
    """The counts of rows the workload is made at: its own if it fixes one, else each point of its traces,
    files beside this one such as [{"rows": 5}, {"rows": 6}].
    """
    rows = workload.axes["rows"]
    if isinstance(rows, FixedValue):
        return [rows.size]
    return [
        point["rows"]
        for trace in workload.traces
        for point in json.loads((Path(__file__).parent / trace).read_text())
    ]
