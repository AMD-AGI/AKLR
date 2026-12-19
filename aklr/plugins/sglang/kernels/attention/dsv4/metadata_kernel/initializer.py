# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import json
from pathlib import Path
from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, ScalarValue, TensorValue, Workload

SLOTS = 2**30  # KV slots a server may have: a slot is below it
PAGES = 2**24  # and KV pages


class InitCompressionMetadataInitializer(Initializer):
    """A group of inputs per step. A workload fixed in full is one step; any other names traces, a file a
    line per step after its first, which says where the steps are from: [rows, writes], the step's rows
    and how many of them write a KV slot.

        {"source": "..."}
        [6, 6]
        [768, 768]

    A row's length is drawn up to what its pages hold, then left as drawn, taken down to a multiple of 4, or
    down to a multiple of 128, one row in three each: so there are rows that write an entry of a compressed
    cache and rows that write none. Its position is that less 1; the slots written and the page table are
    drawn whole. The workload fixes pages and page_size.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        sizes = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
        scalars = {n: value.value for n, value in workload.inputs.items() if isinstance(value, ScalarValue)}
        dtypes = {n: value.dtype for n, value in workload.inputs.items() if isinstance(value, TensorValue)}
        if "pages" not in sizes or "page_size" not in scalars:
            raise ValueError("a workload fixes pages and page_size: no trace has them")
        steps = [] if workload.traces else [[sizes["rows"], sizes["writes"]]]
        for trace in workload.traces:
            lines = (Path(__file__).parent / trace).read_text().splitlines()
            steps += [json.loads(line) for line in lines[1:] if line.strip()]
        device = torch.get_default_device()
        generator = torch.Generator(device=device).manual_seed(seed)

        def draw(below: int, *shape: int) -> torch.Tensor:
            return torch.randint(below, shape, generator=generator, device=device)

        pages, multiples = sizes["pages"], torch.tensor([1, 4, 128], device=device)
        groups = []
        for rows, writes in steps:
            lengths = 1 + draw(scalars["page_size"] * pages, rows)
            multiple = multiples[draw(3, rows)]
            seq_lens = torch.maximum(lengths // multiple * multiple, multiple)
            step = {
                "seq_lens": seq_lens,
                "positions": seq_lens - 1,
                "raw_out_loc": draw(SLOTS, writes),
                "page_table": draw(PAGES, rows, pages),
            }
            groups.append({name: value.to(dtypes[name]) for name, value in step.items()} | scalars)
        return groups
