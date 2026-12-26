# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import json
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from aklr.core.operator import FixedValue, Initializer, ScalarValue, Workload

LATENT, GROUP = 512, 128  # an fp8_ds_mla record: its e4m3 values, and those of a scale
FP8_MAX = 448.0
ROWS = 65536  # KV rows drawn at once
SCALARS = ("ranks", "dcp_rank", "interleave", "block_size", "block_stride_rows", "scale")


class KimiK3DSASparseMLAInitializer(Initializer):
    """The query and the KV rows N(0, 1), the latent quantized as vLLM's fp8_ds_mla writer does: each 128
    values by the power of two at or above their largest over 448. The rows are shared out evenly to the
    requests, in order. A row attends to distinct positions up to its own, in no order, the last row of a
    request to its last position. A request fills half of its row of the block table.
    A trace's line is a call: the axes and the scalars its workload leaves open.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        return [_call(point, seed) for point in _points(workload)]


class KimiK3DSATokenShardInitializer(Initializer):
    """As the sparse MLA's, each rank's query heads, KV rows and block table its own, the rest the same on
    every rank, and the projection N(0, 1 / fan-in). A trace's line also has the length of its requests.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        return [_token_shard_call(point, seed) for point in _points(workload)]


def _call(point: dict[str, Any], seed: int) -> dict[str, Any]:
    device = torch.get_default_device()
    draw = torch.Generator(device=device).manual_seed(seed)
    length = point["blocks"] * point["block_size"] * point["ranks"] // 2
    table = _block_table(point, draw)
    query = torch.randn(point["m"], point["heads"], point["width"], generator=draw).to(torch.bfloat16)
    records = _records(point["kv_rows"], point["width"] - LATENT, draw)
    topk_indices, req_id = _attended(point, length, draw)
    call = {
        "q": query,
        "kv_cache": records,
        "topk_indices": topk_indices,
        "req_id": req_id,
        "block_table": table,
    }
    return call | {name: point[name] for name in SCALARS}


def _token_shard_call(point: dict[str, Any], seed: int) -> dict[str, Any]:
    device = torch.get_default_device()
    draw = torch.Generator(device=device).manual_seed(seed)  # the same on every rank
    own = torch.Generator(device=device).manual_seed(seed + 1 + dist.get_rank())
    m, owned, value = point["m"], point["owned"], point["value"]
    topk_indices, req_id = _attended(point, point["length"], draw)
    return {
        "q": torch.randn(m, owned, point["width"], generator=own).to(torch.bfloat16),
        "kv_cache": _records(point["kv_rows"], point["width"] - LATENT, own),
        "topk_indices": topk_indices,
        "req_id": req_id,
        "seq_lens": torch.full((point["requests"],), point["length"], dtype=torch.int32),
        "block_table": _block_table(point, own),
        "w_uv": (torch.randn(point["heads"], LATENT, value, generator=draw) / LATENT**0.5).to(torch.bfloat16),
        "block_size": point["block_size"],
        "block_stride_rows": point["block_stride_rows"],
        "scale": point["scale"],
        "out": torch.zeros(m, owned, value, dtype=torch.bfloat16),
    }


def _block_table(point: dict[str, Any], draw: torch.Generator) -> torch.Tensor:
    # a request's blocks are distinct; the requests share some where the cache is smaller than them all
    held = (point["kv_rows"] - point["block_size"]) // point["block_stride_rows"] + 1
    blocks = point["blocks"]
    rows = [
        torch.randperm(held, generator=draw).repeat(-(-blocks // held))[:blocks]
        for _ in range(point["requests"])
    ]
    return torch.stack(rows).int()


def _attended(point: dict[str, Any], length: int, draw: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """The positions each row attends to, and its request."""
    m, requests = point["m"], point["requests"]
    rows = torch.arange(m)
    req_id = rows * requests // m
    after = req_id.bincount(minlength=requests).cumsum(0)[req_id] - 1 - rows
    return _positions(length - after, point["topk"], draw), req_id.int()


def _points(workload: Workload) -> list[dict[str, Any]]:
    """The axes and the scalars of each test call: the workload's, with those of a line of its traces."""
    fixed = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
    fixed |= {name: v.value for name, v in workload.inputs.items() if isinstance(v, ScalarValue)}
    lines = [
        line for trace in workload.traces for line in (Path(__file__).parent / trace).read_text().splitlines()
    ]
    return [json.loads(line) | fixed for line in lines]


def _positions(visible: torch.Tensor, topk: int, draw: torch.Generator) -> torch.Tensor:
    """For each row, topk distinct positions below its visible: one of each of topk even parts, shuffled."""
    m = len(visible)
    edges = torch.arange(topk + 1) * visible[:, None] // topk
    inside = torch.rand(m, topk, generator=draw, dtype=torch.float64)
    positions = edges[:, :-1] + (inside * (edges[:, 1:] - edges[:, :-1])).long()
    return positions[:, torch.randperm(topk, generator=draw)].int()


def _records(kv_rows: int, rope: int, draw: torch.Generator) -> torch.Tensor:
    scales = LATENT // GROUP
    records = torch.empty(kv_rows, LATENT + 4 * scales + 2 * rope, dtype=torch.uint8)
    for start in range(0, kv_rows, ROWS):
        part = records[start : start + ROWS]
        rows = len(part)
        values = torch.randn(rows, scales, GROUP, generator=draw)
        scale = (values.abs().amax(-1, keepdim=True) / FP8_MAX).log2().ceil().exp2()
        part[:, :LATENT] = (values / scale).to(torch.float8_e4m3fn).view(torch.uint8).view(rows, LATENT)
        part[:, LATENT : LATENT + 4 * scales] = scale.view(rows, scales).contiguous().view(torch.uint8)
        part[:, LATENT + 4 * scales :] = (
            torch.randn(rows, rope, generator=draw).to(torch.bfloat16).view(torch.uint8)
        )
    return records
