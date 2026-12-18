# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, ScalarValue, TensorValue, Workload

SLOTS = 2**30  # KV slots a server may have: a slot is below it
PAGES = 2**24  # and KV pages


class InitCompressionMetadataInitializer(Initializer):
    """Three steps for a workload fixed in full. A row's length is drawn up to what its pages hold, its
    position that less 1; the slots written and the page table are drawn whole. The three differ in the
    lengths: as drawn, down to a multiple of 4, down to a multiple of 128. So at any number of rows there
    are rows that write an entry of a compressed cache and rows that write none.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        if workload.traces:
            raise NotImplementedError("a step is drawn, not read from a trace")
        sizes = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
        rows, writes, pages = sizes["rows"], sizes["writes"], sizes["pages"]
        scalars = {n: value.value for n, value in workload.inputs.items() if isinstance(value, ScalarValue)}
        dtypes = {n: value.dtype for n, value in workload.inputs.items() if isinstance(value, TensorValue)}
        device = torch.get_default_device()
        generator = torch.Generator(device=device).manual_seed(seed)

        def draw(name: str, below: int, *shape: int) -> torch.Tensor:
            return torch.randint(below, shape, generator=generator, device=device).to(dtypes[name])

        lengths = 1 + draw("seq_lens", scalars["page_size"] * pages, rows)
        raw_out_loc = draw("raw_out_loc", SLOTS, writes)
        page_table = draw("page_table", PAGES, rows, pages)
        groups = []
        for multiple in (1, 4, 128):
            seq_lens = (lengths // multiple * multiple).clamp(min=multiple)
            positions = (seq_lens - 1).to(dtypes["positions"])
            step = {"seq_lens": seq_lens, "positions": positions, "raw_out_loc": raw_out_loc}
            groups.append(step | {"page_table": page_table} | scalars)
        return groups
