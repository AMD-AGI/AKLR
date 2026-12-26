# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import json
from pathlib import Path
from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, ScalarValue, Workload

SCORE_STEP = 2**-10  # apart enough that a row's scores repeat, as rounded ones do


class KimiK3DSADCPSelectInitializer(Initializer):
    """The scores N(0, 1) in steps of SCORE_STEP, so that some equal the smallest kept, each rank's from the
    largest. The last 1 in 64 of a rank's candidates are none. The others are distinct positions of the
    pages, and the pages distinct below 2**31 KV rows. A trace's line is a call: its pages, rank and
    block_stride_rows.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        return [_call(point, seed) for point in _points(workload)]


def _call(point: dict[str, int], seed: int) -> dict[str, Any]:
    m, topk, pages = point["m"], point["topk"], point["pages"]
    draw = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
    scores = torch.randn(m, point["ranks"], topk, generator=draw).sort(-1, descending=True).values
    scores = (scores / SCORE_STEP).round() * SCORE_STEP
    scores[..., -(topk // 64) :] = -torch.inf
    positions = pages * point["page_size"]
    local = torch.stack([torch.randperm(positions, generator=draw)[:topk] for _ in range(m)])
    local[:, -(topk // 64) :] = -1
    most = 2**31 // point["block_stride_rows"] - 1
    table = torch.stack([torch.randperm(most, generator=draw)[:pages] for _ in range(m)])
    call = {
        "scores": scores,
        "local_indices": local.int(),
        "page_table": table.int(),
    }
    return call | {name: point[name] for name in ("rank", "page_size", "block_stride_rows")}


def _points(workload: Workload) -> list[dict[str, int]]:
    """The axes and the scalars of each test call: the workload's, with those of a line of its traces."""
    fixed = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
    fixed |= {name: v.value for name, v in workload.inputs.items() if isinstance(v, ScalarValue)}
    lines = [
        line for trace in workload.traces for line in (Path(__file__).parent / trace).read_text().splitlines()
    ]
    return [json.loads(line) | fixed for line in lines]
