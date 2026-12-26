# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import json
from pathlib import Path
from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, ScalarValue, Workload

BLOCK = 128  # tokens of a block
PAGES = 16  # pages of a cache block, 8 of keys and 8 of values


class MiniMaxM3SparseDecodeInitializer(Initializer):
    """Inputs as the engine makes them, one group a step of the workload's traces. A trace's first line says
    where the steps are from, then a line is a step: each request's [query rows, tokens], as aiter/mla's.

        {"model": "zai-org/GLM-5.2-FP8", ...}
        [[1, 140636], [1, 58397]]

    The caches hold the requests' blocks and no others, in a random order, no block two requests'. Queries,
    keys and values are N(0, 1), the caches' scales 1.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        if not workload.traces:
            raise NotImplementedError("how long the requests of a step are is in a trace")
        sizes = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
        scalars = {name: v.value for name, v in workload.inputs.items() if isinstance(v, ScalarValue)}
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        groups = []
        for trace in workload.traces:
            for line in (Path(__file__).parent / trace).read_text().splitlines()[1:]:
                step = json.loads(line)
                if len(step) != sizes["b"] or any(rows != scalars["query_len"] for rows, _ in step):
                    raise ValueError(f"{trace} has a step of other requests than the workload's")
                made = _step([kv for _, kv in step], sizes, generator) | scalars
                groups.append({name: made[name] for name in self.definition.inputs})
        return groups


def _step(lengths: list[int], sizes: dict[str, int], generator: torch.Generator) -> dict[str, Any]:
    d, blocks = sizes["d"], [-(-length // BLOCK) for length in lengths]
    held = sum(blocks)
    index_table = torch.zeros((sizes["b"], sizes["max_blocks"]), dtype=torch.int32)
    table = torch.zeros_like(index_table)
    index_order = torch.randperm(held, generator=generator).int()
    order = torch.randperm(held, generator=generator).int()
    start = 0
    for request, count in enumerate(blocks):
        index_table[request, :count] = index_order[start : start + count]
        table[request, :count] = order[start : start + count]
        start += count
    cache = _fp8((held * PAGES, 1, d // 16, 16, 16), generator)
    return {
        "q": torch.randn(sizes["m"], sizes["heads"], d, generator=generator).to(torch.bfloat16),
        "index_q": _fp8((sizes["m"], d), generator),
        "index_k_cache": _fp8((held, BLOCK, d), generator),
        "k_cache": cache,
        "v_cache": cache[PAGES // 2 :].view(-1, 1, 1, d, 16).clone(),
        "index_block_table": index_table,
        "block_table": table,
        "seq_lens": torch.tensor(lengths, dtype=torch.int32),
        "k_scale": torch.ones(1),
        "v_scale": torch.ones(1),
    }


def _fp8(shape: tuple[int, ...], generator: torch.Generator) -> torch.Tensor:
    """N(0, 1) in fp8, made a part at a time: the caches of long requests are large."""
    made = torch.empty(shape, dtype=torch.float8_e4m3fn)
    for part in made.split(2**16):
        part.copy_(torch.randn(part.shape, generator=generator))
    return made
