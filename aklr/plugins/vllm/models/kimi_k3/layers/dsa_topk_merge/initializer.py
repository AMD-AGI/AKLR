# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import json
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from aklr.core.operator import FixedValue, Initializer, ScalarValue, Workload

PADDING = 256  # columns between one row's scores and the next's, as vLLM's scores have
NONE = torch.iinfo(torch.int64).min  # a key that is no candidate


class KimiK3DSATopkMergeInitializer(Initializer):
    """The chunk holds two requests, a half of the rows and of the columns each. The scores are N(0, 1), each
    rank's own. A row sees the first keys of its request, from a half of them at the request's first row to
    all of them at its last, and its candidates are the largest of those, then -1. A trace's line is a call:
    its rows and columns.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        return [_merge_call(point, seed) for point in _points(workload)]


class KimiK3DSATopkSelectInitializer(Initializer):
    """Keys of scores N(0, 1) at distinct positions. The last 1 in 64 of a row are no candidates. A
    trace's line is a call: its rows.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        return [_select_call(point, seed) for point in _points(workload)]


def _merge_call(point: dict[str, int], seed: int) -> dict[str, Any]:
    m, columns, topk = point["m"], point["columns"], point["topk"]
    own = torch.Generator(device=torch.get_default_device()).manual_seed(seed + dist.get_rank())
    logits = torch.randn(m, columns + PADDING, generator=own)[:, :columns]
    half, keys = m // 2, columns // 2
    candidates = torch.full((m, topk), -1, dtype=torch.int32)
    starts = torch.zeros(m, dtype=torch.int32)
    starts[half:] = keys
    for rows, start in ((slice(0, half), 0), (slice(half, m), keys)):
        scores = logits[rows, start : start + keys]
        visible = torch.linspace(keys / 2, keys, len(scores)).int()
        unseen = torch.arange(keys) >= visible[:, None]
        best = scores.masked_fill(unseen, -torch.inf).topk(min(topk, keys), dim=1)
        candidates[rows, : min(topk, keys)] = best.indices.where(best.values.isfinite(), -1).int()
    return {"logits": logits, "topk_indices": candidates, "row_starts": starts}


def _select_call(point: dict[str, int], seed: int) -> dict[str, Any]:
    m, candidates = point["m"], point["candidates"]
    draw = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
    bits = torch.randn(m, candidates, generator=draw).view(torch.int32).long()
    order = torch.where(bits < 0, -(bits & 0x7FFFFFFF) - 1, bits)
    keys = (order << 32) | (0xFFFFFFFF - torch.randperm(candidates, generator=draw))
    keys[:, -(candidates // 64) :] = NONE
    return {"keys": keys, "topk": point["topk"]}


def _points(workload: Workload) -> list[dict[str, int]]:
    """The axes and the scalars of each test call: the workload's, with those of a line of its traces."""
    fixed = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
    fixed |= {name: v.value for name, v in workload.inputs.items() if isinstance(v, ScalarValue)}
    lines = [
        line for trace in workload.traces for line in (Path(__file__).parent / trace).read_text().splitlines()
    ]
    return [json.loads(line) | fixed for line in lines]
