# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import json
from pathlib import Path
from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, ScalarValue, TensorValue, Workload

PAGE = 64  # tokens of a page of the KV cache
TILE = 16  # the rows, and the bytes, of a tile of aiter's shuffle_weight
AT_ONCE = 2**18  # tokens of the KV cache drawn at a time
NEW_BLOCKS = 0.3  # of a row's blocks, those the row before has not: about as recorded of served steps


class Qwen38QsaAttendVerifyInitializer(Initializer):
    """Verify steps of the workload's traces, files beside this one such as

        {"server": {"slots": 3827008, "requests": 33, "context": 262215, ...},
         "steps": [{"m": 16, "requests": [[4, 70116], [4, 135]]}]}

    server has what a workload leaves open, the sizes the server's memory settings gave its KV cache, of slots
    tokens, and its table of slots, of requests and context. A request of a step is [q, kv]: its rows, and the
    tokens of its context its last row attends, itself included; the row before attends one less. m is the
    rows of the graph the step runs in: the rows past the requests' are the padding sglang fills a graph with,
    a context of 1 token in slot 0.

    A row attends every block of a context of no more than topk; of a longer one topk blocks, all but about
    NEW_BLOCKS of them the ones the request's row before attends. The KV cache is N(0, 1). A request's pages
    are drawn from its first half, no page twice while there are enough, so that the Baseline can time calls
    that each read other tokens. Page 0 is nobody's, as in sglang's pool.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        fixed: dict[str, Any] = {}
        for name, value in (workload.axes | workload.inputs).items():
            if isinstance(value, FixedValue):
                fixed[name] = value.size
            elif isinstance(value, ScalarValue):
                fixed[name] = value.value
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        layer = _fp8_linear(fixed["n"], fixed["k"], generator)
        cached = workload.inputs["key_cache"]
        assert isinstance(cached, TensorValue)
        assert cached.dtype is not None
        groups = []
        for name in workload.traces:
            trace = json.loads((Path(__file__).parent / name).read_text())
            server = trace["server"]
            shape = (server["slots"], fixed["kv"], fixed["d"])
            keys, values = _cache(shape, cached.dtype, generator), _cache(shape, cached.dtype, generator)
            for step in trace["steps"]:
                rows = _rows(step, server, fixed["topk"], fixed["compress_ratio"], generator)
                queries, gates = (
                    torch.randn(step["m"], fixed["h"], fixed["d"], generator=generator, dtype=torch.bfloat16)
                    for _ in range(2)
                )
                inputs = (
                    {"query": queries, "gate": gates, "key_cache": keys, "value_cache": values}
                    | rows
                    | layer
                    | {"scaling": fixed["scaling"], "compress_ratio": fixed["compress_ratio"]}
                )
                groups.append({name: inputs[name] for name in self.definition.inputs})
        return groups


def _rows(
    step: dict[str, Any], server: dict[str, int], topk: int, ratio: int, generator: torch.Generator
) -> dict[str, torch.Tensor]:
    """What the step's rows attend: the table of slots, and each row's request, blocks, place and context."""
    m = step["m"]
    table = torch.zeros(server["requests"], server["context"], dtype=torch.int32)
    blocks = torch.full((m, topk), -1, dtype=torch.int32)
    row_requests, lengths = torch.zeros(m, dtype=torch.int32), torch.ones(m, dtype=torch.int32)
    pages = torch.randperm(server["slots"] // PAGE // 2 - 1, generator=generator) + 1
    first = row = 0
    for request, (q, kv) in enumerate(step["requests"], start=1):
        own = -(-kv // PAGE)
        its = pages[(first + torch.arange(own)) % len(pages)]
        table[request, : own * PAGE] = (its[:, None] * PAGE + torch.arange(PAGE)).flatten()
        rows = slice(row, row + q)
        lengths[rows] = torch.arange(kv - q + 1, kv + 1, dtype=torch.int32)
        row_requests[rows] = request
        blocks[rows] = _selected(range(kv - q + 1, kv + 1), ratio, topk, generator)
        first, row = first + own, row + q
    return {
        "req_to_token": table,
        "row_requests": row_requests,
        "blocks": blocks,
        "positions": lengths - 1,
        "sequence_lengths": lengths,
    }


def _cache(shape: tuple[int, ...], dtype: torch.dtype, generator: torch.Generator) -> torch.Tensor:
    cache = torch.empty(shape, dtype=dtype)
    if not torch.cuda.is_available():  # compiling ahead, without one, reads no values
        return cache
    for part in cache.split(AT_ONCE):
        part.copy_(torch.randn(part.shape, generator=generator))
    return cache


def _selected(lengths: range, ratio: int, topk: int, generator: torch.Generator) -> torch.Tensor:
    """The blocks [rows, topk] of a request's rows of these contexts, in the order of the context."""
    rows: list[torch.Tensor] = []
    for length in lengths:
        whole = length // ratio
        score = torch.rand(max(whole, topk), generator=generator)  # the highest are taken
        score[whole:] = -1
        if rows:
            before = rows[-1][rows[-1] >= 0].long()
            score[before] += (torch.rand(len(before), generator=generator) >= NEW_BLOCKS).float()
        taken = score.topk(topk).indices.sort().values
        rows.append(torch.where(taken < whole, taken, -1).to(torch.int32))
    return torch.stack(rows)


def _fp8_linear(n: int, k: int, generator: torch.Generator) -> dict[str, torch.Tensor]:
    """An FP8 weight with a scale a row, a row's largest magnitude at 448, as Quark quantizes N(0, 1 / k)."""
    weight = torch.randn(n, k, generator=generator) * k**-0.5
    scale = weight.abs().amax(1, keepdim=True) / 448
    codes = (weight / scale).to(torch.float8_e4m3fn)
    tiles = codes.reshape(n // TILE, TILE, k // TILE, TILE).transpose(1, 2)
    return {"o_proj_weight": tiles.reshape(n, k).contiguous(), "o_proj_weight_scale": scale}
