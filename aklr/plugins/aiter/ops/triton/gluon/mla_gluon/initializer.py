# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import json
from pathlib import Path
from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, ScalarValue, Tensor, TensorValue, Workload


def _make_group(
    sizes: dict[str, Any], dtypes: dict[str, torch.dtype | None], generator: torch.Generator
) -> dict[str, Any]:
    batch, columns = sizes["batch"], sizes["table_columns"]
    shortest = max(sizes["queries"], sizes.get("min_kv_seq_len", 1))
    if sizes["use_2d_view"]:
        if columns < shortest:
            raise ValueError(f"a table of {columns} columns has no room for the {shortest} rows of a request")
        lengths = torch.randint(shortest, columns + 1, (batch,), generator=generator)
        lengths[0] = columns
        seq_info = torch.nn.functional.pad(lengths, (0, sizes["n_lengths"] - batch))
    else:
        lengths = torch.tensor(_make_sequence_lengths(columns, batch))
        if int(lengths.min()) < shortest:
            raise ValueError(f"{columns} rows are too few for {batch} requests of {shortest} or more")
        seq_info = torch.nn.functional.pad(lengths, (1, sizes["n_lengths"] - batch - 1)).cumsum(0)
    # the engine splits one tensor into the two parts
    d_latent, d_rope = sizes["d_latent"], sizes["d_rope"]
    query = torch.randn(batch, sizes["queries"], sizes["heads"], d_latent + d_rope, generator=generator)
    q_nope, q_pe = query.to(dtypes["q_nope"]).split((d_latent, d_rope), dim=-1)
    values = {
        "kv_c": torch.randn(sizes["kv_rows"], sizes["kv_columns"], generator=generator),
        "o": torch.zeros(batch, sizes["queries"], sizes["heads"], d_latent),
        "page_table": torch.randint(sizes["kv_rows"], (sizes["table_rows"], columns), generator=generator),
        "seq_info": seq_info,
    }
    if dtypes["k_pe"] is not None:
        values["k_pe"] = torch.randn(sizes["kv_rows"], sizes["rope_columns"], generator=generator)
    group = {"k_pe": None, "min_kv_seq_len": int(lengths.min())} | sizes
    group |= {name: value.to(dtypes[name]) for name, value in values.items()}
    return group | {"q_nope": q_nope, "q_pe": q_pe}


def _make_sequence_lengths(total: int, parts: int) -> list[int]:
    """total rows in parts requests, the first some twice as long as the others."""
    if parts == 1:
        return [total]
    first = min(total, -(-2 * total // (parts + 1)))
    each, longer = divmod(total - first, parts - 1)
    return [first, *(each + (i < longer) for i in range(parts - 1))]


def _read_points(workload: Workload) -> list[dict[str, Any]]:
    """What the workload writes as one value, by name, with each point of its traces."""
    written: dict[str, Any] = {
        name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)
    }
    written |= {
        name: value.value for name, value in workload.inputs.items() if isinstance(value, ScalarValue)
    }
    if not workload.traces:
        return [written]
    traces = [json.loads((Path(__file__).parent / trace).read_text()) for trace in workload.traces]
    return [written | point for trace in traces for point in trace]


class MlaPagedDecodeInitializer(Initializer):
    """N(0, 1) queries and KV rows, each request's rows drawn from the whole cache, its length at least the
    queries it has and min_kv_seq_len. In a table with a row a request, the first request fills its row and
    the others are of any length; in a flat one, the first is some twice as long as the others. A seq_info
    with room for more requests has them empty.

    A trace is a JSON list of points, each an object that names every axis and scalar the workload leaves
    open. An open min_kv_seq_len may be left out, and is then what the shortest request has; so may a
    tensor's dtype, which is then its first.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        dtypes: dict[str, torch.dtype | None] = {
            name: arg.dtypes[0] for name, arg in self.definition.inputs.items() if isinstance(arg, Tensor)
        }
        dtypes |= {
            name: value.dtype for name, value in workload.inputs.items() if isinstance(value, TensorValue)
        }
        return [
            {name: group[name] for name in self.definition.inputs}
            for group in (_make_group(point, dtypes, generator) for point in _read_points(workload))
        ]
