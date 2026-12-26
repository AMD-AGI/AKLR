# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import json
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from aklr.core.operator import FixedValue, Initializer, Workload

HEADS_ATTENDED = 128  # AITER's MLA decode pads the heads to these: the latent and its LSE are slices


class KimiK3DCPCombineInitializer(Initializer):
    """The partials N(0, 1), the LSEs N(0, 16). The step's rows are shared out to its requests in order; the
    last is padding where there are 8 or more. A rank holds no key of a quarter of the requests; the partials
    there are NaN, as those vLLM leaves unwritten may be. A trace's line is a call: its rows and requests.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        return [_call(point, seed)[0] for point in _points(workload)]


class KimiK3DCPCombineGateInitializer(Initializer):
    """As the merge's, and the gate N(0, 1) and the projection N(0, 1 / fan-in), the same on every rank."""

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        calls = []
        for point in _points(workload):
            call, own = _call({"width": point["latent"]} | point, seed)
            draw = torch.Generator(device=own.device).manual_seed(seed)  # the same on every rank
            shape = (point["heads"], point["latent"], point["value"])
            call["w_uv"] = (torch.randn(shape, generator=draw) / point["latent"] ** 0.5).to(torch.bfloat16)
            columns = point["heads"] // dist.get_world_size() * point["value"]
            call["gate"] = torch.randn(point["m"], columns, generator=own).to(torch.bfloat16)
            call["out"] = torch.zeros_like(call["gate"])
            order = ("partials", "lse", "w_uv", "gate", "seq_lens", "query_start_loc", "out")
            calls.append({name: call[name] for name in order})
        return calls


def _call(point: dict[str, int], seed: int) -> tuple[dict[str, Any], torch.Generator]:
    m, heads, width, requests = (point[name] for name in ("m", "heads", "width", "requests"))
    device = torch.get_default_device()
    own = torch.Generator(device=device).manual_seed(seed + 1 + dist.get_rank())
    end = m - 1 if m >= 8 else m
    starts = torch.arange(requests + 1, device=device) * end // requests
    lens = torch.randint(0, 4, (requests,), generator=own)
    row_lens = lens.repeat_interleave(starts.diff())
    values = torch.randn(m, HEADS_ATTENDED, width, generator=own).to(torch.bfloat16)
    values[:end][row_lens == 0] = torch.nan
    values[end:] = torch.nan
    call = {
        "partials": values[:, :heads],
        "lse": 4 * torch.randn(m, HEADS_ATTENDED, generator=own)[:, :heads],
        "seq_lens": lens.int(),
        "query_start_loc": starts.int(),
        "out": torch.zeros(m, heads // dist.get_world_size(), width, dtype=torch.bfloat16),
    }
    return call, own


def _points(workload: Workload) -> list[dict[str, int]]:
    """The axes of each test call: the workload's, with those of a line of its traces."""
    fixed = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
    lines = [
        line for trace in workload.traces for line in (Path(__file__).parent / trace).read_text().splitlines()
    ]
    return [json.loads(line) | fixed for line in lines]
