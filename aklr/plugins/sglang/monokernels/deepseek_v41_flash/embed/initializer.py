# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import json
from pathlib import Path
from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, TensorValue, Workload


class DeepseekV41EmbedInitializer(Initializer):
    """A group for each count of rows the workload is made at (_rows): the tokens the same on every rank, as
    sglang gives each rank the step's, and any of the whole vocabulary; each rank's rows of the table its own,
    normal, and the same in every group.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        sizes = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
        input_ids, embed_weight = workload.inputs["input_ids"], workload.inputs["embed_weight"]
        assert isinstance(input_ids, TensorValue) and isinstance(embed_weight, TensorValue)
        device = torch.get_default_device()
        rank = torch.distributed.get_rank()
        table = torch.randn(
            sizes["vocab_rows"],
            sizes["hidden"],
            device=device,
            generator=torch.Generator(device=device).manual_seed(seed + 1 + rank),
        ).to(embed_weight.dtype)
        draw = torch.Generator(device=device).manual_seed(seed)  # the same tokens on every rank
        vocab = sizes["ranks"] * sizes["vocab_rows"]
        groups = []
        for rows in _rows(workload):
            tokens = torch.randint(vocab, (rows,), dtype=input_ids.dtype, device=device, generator=draw)
            groups.append({"input_ids": tokens, "embed_weight": table})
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
