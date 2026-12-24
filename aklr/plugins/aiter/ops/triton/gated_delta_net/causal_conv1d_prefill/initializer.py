# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import json
import math
from pathlib import Path
from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, ScalarValue, Tensor, TensorValue, Workload

HINTS = ("block_m", "block_n", "num_warps", "metadata")  # of aiter's kernel: they do not set the result


def _make_groups(
    sizes: dict[str, Any],
    scalars: dict[str, Any],
    dtypes: dict[str, torch.dtype | None],
    generator: torch.Generator,
) -> list[dict[str, Any]]:
    sequences = sizes["n_offsets"] - 1
    pad = scalars["pad_slot_id"]
    lines = torch.randperm(sizes["n_lines"], generator=generator, device=generator.device)
    if dtypes["cache_indices"] is not None:
        lines = lines[lines <= torch.iinfo(dtypes["cache_indices"]).max]
        lines = lines if pad is None else lines[lines != pad]
    if lines.shape[0] < sequences:
        raise ValueError(f"{sequences} sequences need a state line each, of {lines.shape[0]}")
    unread = sizes.get("n_indices", sequences) - sequences  # values of cache_indices past the sequences'
    if unread < 0:
        raise ValueError(f"{sequences} sequences need a value of cache_indices each, {-unread} are missing")
    lengths = torch.tensor(_make_sequence_lengths(sizes["n_tokens"], sequences))
    # x and the states are views of rows of q | k | v, as vLLM's are
    states = torch.randn(sizes["n_lines"], sizes["state_columns"], sizes["dim"], generator=generator)
    values = {
        "x": torch.randn(sizes["n_tokens"], sizes["dim"], generator=generator).T,
        "weight": torch.randn(sizes["dim"], sizes["width"], generator=generator) / math.sqrt(sizes["width"]),
        "bias": torch.randn(sizes["dim"], generator=generator),
        "conv_states": states.transpose(1, 2),
        "query_start_loc": torch.nn.functional.pad(lengths.cumsum(0), (1, 0)),
        "cache_indices": torch.nn.functional.pad(lines[:sequences], (0, unread)),
        "has_initial_state": torch.arange(sizes.get("n_flags", sequences)) % 2 == 0,
    }
    group: dict[str, Any] = dict(scalars)
    for name, value in values.items():
        dtype = dtypes[name]
        group[name] = None if dtype is None else value.to(dtype)
    if pad is None or sequences < 2 or group["cache_indices"] is None:
        return [group]
    padded = group["cache_indices"].clone()
    padded[sequences - 1] = pad
    return [group, group | {"cache_indices": padded}]


def _make_sequence_lengths(total: int, parts: int) -> list[int]:
    """total tokens in parts sequences, the first some twice as long as the others. Where there are too few
    for one each, the last are empty.
    """
    if total <= parts:
        return [1] * total + [0] * (parts - total)
    first = min(total - (parts - 1), -(-2 * total // (parts + 1)))
    if parts == 1:
        return [total]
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


class CausalConv1dSplitQkvInitializer(Initializer):
    """Sequences of uneven lengths back to back, their state lines drawn from all lines, every other one
    resuming. x and the states are N(0, 1), the taps LeCun normal. Where more than one sequence is run and
    pad_slot_id is set, a second group has its last sequence padded.

    A trace is a JSON list of points, each an object that names every axis and scalar the workload leaves
    open. The scalars in HINTS may be left out of both, and a tensor's dtype, which is then its first, and
    n_indices and n_flags, which are then the number of sequences.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        dtypes: dict[str, torch.dtype | None] = {
            name: arg.dtypes[0] for name, arg in self.definition.inputs.items() if isinstance(arg, Tensor)
        }
        dtypes |= {
            name: value.dtype for name, value in workload.inputs.items() if isinstance(value, TensorValue)
        }
        hints = {name: getattr(self.definition.inputs[name], "default", None) for name in HINTS}
        groups = []
        for point in _read_points(workload):
            scalars = hints | {name: point[name] for name in self.definition.inputs if name in point}
            groups += _make_groups(point, scalars, dtypes, generator)
        return groups
