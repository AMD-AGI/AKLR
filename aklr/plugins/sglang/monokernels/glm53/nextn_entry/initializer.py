# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import json
from pathlib import Path
from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, ScalarValue, TensorValue, Workload


class Glm53NextnEntryInitializer(Initializer):
    """A group for each count of rows the workload is made at (_rows). The tokens, any of the whole
    vocabulary, the hidden states, the norms' weights and eh_proj's are the same on every rank, as sglang's
    ranks hold them, so every rank draws them from the seed; each rank's rows of the table are its own.
    All normal, but eh_proj's weight, normal over its columns' count, as a linear's is. The weights are the
    same in every group.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        sizes = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
        dtypes = {
            name: value.dtype for name, value in workload.inputs.items() if isinstance(value, TensorValue)
        }
        eps = workload.inputs["eps"]
        assert isinstance(eps, ScalarValue)
        device = torch.get_default_device()
        rank = torch.distributed.get_rank()
        d_model, eh_cols = sizes["d_model"], sizes["eh_cols"]
        table = torch.randn(
            sizes["vocab_rows"],
            d_model,
            device=device,
            generator=torch.Generator(device=device).manual_seed(seed + 1 + rank),
        ).to(dtypes["embed_weight"])
        draw = torch.Generator(device=device).manual_seed(seed)  # the same on every rank
        weights = {
            "enorm_weight": _normal(draw, d_model).to(dtypes["enorm_weight"]),
            "hnorm_weight": _normal(draw, d_model).to(dtypes["hnorm_weight"]),
            "eh_proj_weight": (_normal(draw, d_model, eh_cols) * eh_cols**-0.5).to(dtypes["eh_proj_weight"]),
        }
        vocab = sizes["ranks"] * sizes["vocab_rows"]
        groups = []
        for rows in _rows(workload):
            tokens = torch.randint(vocab, (rows,), dtype=dtypes["input_ids"], device=device, generator=draw)
            hidden = _normal(draw, rows, d_model).to(dtypes["hidden_states"])
            groups.append(
                {
                    "input_ids": tokens,
                    "hidden_states": hidden,
                    "embed_weight": table,
                    **weights,
                    "eps": eps.value,
                }
            )
        return groups


def _normal(draw: torch.Generator, *shape: int) -> torch.Tensor:
    return torch.randn(shape, device=draw.device, generator=draw)


def _rows(workload: Workload) -> list[int]:
    """The counts of rows the workload is made at: its own if it fixes one, else each point of its traces,
    files beside this one such as [{"rows": 1}, {"rows": 8}].
    """
    rows = workload.axes["rows"]
    if isinstance(rows, FixedValue):
        return [rows.size]
    return [
        point["rows"]
        for trace in workload.traces
        for point in json.loads((Path(__file__).parent / trace).read_text())
    ]
