# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import json
from pathlib import Path
from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, TensorValue, Workload


class Glm53HeadInitializer(Initializer):
    """A group for each count of rows the workload is made at (_rows): the hidden states normal and the same
    on every rank, as the ranks of a server hold the step's; each rank's rows of the LM head its own, LeCun
    normal (N(0, 1 / d_model), so the logits are about N(0, 1)), and the same in every group.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        sizes = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
        hidden_states, lm_head_weight = workload.inputs["hidden_states"], workload.inputs["lm_head_weight"]
        assert isinstance(hidden_states, TensorValue) and isinstance(lm_head_weight, TensorValue)
        device = torch.get_default_device()
        rank = torch.distributed.get_rank()
        d_model = sizes["d_model"]
        head = torch.randn(
            sizes["vocab_rows"],
            d_model,
            device=device,
            generator=torch.Generator(device=device).manual_seed(seed + 1 + rank),
        )
        head = (head / d_model**0.5).to(lm_head_weight.dtype)
        draw = torch.Generator(device=device).manual_seed(seed)  # the same hidden states on every rank
        groups = []
        for rows in _rows(workload):
            hidden = torch.randn(rows, d_model, device=device, generator=draw).to(hidden_states.dtype)
            groups.append({"hidden_states": hidden, "lm_head_weight": head})
        return groups


def _rows(workload: Workload) -> list[int]:
    """The counts of rows the workload is made at: its own if it fixes one, else each point of its traces,
    files beside this one such as [{"rows": 4}, {"rows": 8}].
    """
    rows = workload.axes["rows"]
    if isinstance(rows, FixedValue):
        return [rows.size]
    return [
        point["rows"]
        for trace in workload.traces
        for point in json.loads((Path(__file__).parent / trace).read_text())
    ]
