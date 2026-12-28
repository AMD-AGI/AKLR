# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import json
from pathlib import Path
from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, Scalar, ScalarValue, TensorValue, Workload


def _make_tensors(
    sizes: dict[str, Any], dtypes: dict[str, torch.dtype | None], generator: torch.Generator
) -> dict[str, Any]:
    """The tensors of a group, and the longest lengths."""
    sequences = sizes["n_offsets"] - 1
    q_rows, k_rows = sizes["q_rows"], sizes["k_rows"]
    offsets_q, padded_q, longest_q = _make_offsets(
        q_rows, sequences, dtypes.get("cu_seqlens_q_padded") is not None
    )
    offsets_k, padded_k, longest_k = _make_offsets(
        k_rows, sequences, dtypes.get("cu_seqlens_k_padded") is not None
    )
    dtype = dtypes.get("q") or torch.bfloat16
    heads, heads_k, d_qk, d_v = (sizes[name] for name in ("heads", "heads_k", "d_qk", "d_v"))
    values = {
        "q": torch.randn(q_rows, heads, d_qk, generator=generator),
        "k": torch.randn(k_rows, heads_k, d_qk, generator=generator),
        "v": torch.randn(k_rows, heads_k, d_v, generator=generator),
    }
    tensors: dict[str, Any] = {name: value.to(dtypes.get(name) or dtype) for name, value in values.items()}
    tensors |= {
        "cu_seqlens_q": offsets_q,
        "cu_seqlens_k": offsets_q if torch.equal(offsets_q, offsets_k) else offsets_k,
        "cu_seqlens_q_padded": padded_q,
        "cu_seqlens_k_padded": padded_k,
        "max_seqlen_q": longest_q,
        "max_seqlen_k": longest_k,
    }
    if dtypes.get("out") is not None:
        tensors["out"] = torch.zeros(q_rows, heads, d_v, dtype=dtypes["out"])
    if dtypes.get("bias") is not None:
        bias = torch.randn(sizes["bias_rows"], sizes["bias_columns"], generator=generator)
        tensors["bias"] = bias.to(dtypes["bias"])
    if dtypes.get("alibi_slopes") is not None:
        slopes = 2.0 ** (-8 * torch.arange(1, heads + 1) / heads)
        tensors["alibi_slopes"] = slopes.repeat(sizes["alibi_rows"], 1).to(dtypes["alibi_slopes"])
    if dtypes.get("sink_ptr") is not None:
        tensors["sink_ptr"] = torch.randn(heads, generator=generator).to(dtypes["sink_ptr"])
    for name in ("q_descale", "k_descale", "v_descale"):
        if dtypes.get(name) is not None:
            shape = (sizes[f"{name[0]}_scale_rows"], sizes[f"{name[0]}_scale_heads"])
            tensors[name] = (0.5 + torch.rand(shape, generator=generator)).to(dtypes[name])
    return tensors


def _make_offsets(rows: int, sequences: int, padded: bool) -> tuple[torch.Tensor, torch.Tensor | None, int]:
    """The offsets of sequences in rows, the padded ones, and the longest sequence. The first is some twice
    as long as the others; with padding, a quarter of each sequence's rows are it.
    """
    first = rows if sequences == 1 else min(rows, -(-2 * rows // (sequences + 1)))
    each, longer = divmod(rows - first, max(sequences - 1, 1))
    room = torch.tensor([first, *(each + (i < longer) for i in range(sequences - 1))])
    lengths = room - room // 4 if padded else room
    offsets, starts = (
        torch.nn.functional.pad(sizes.cumsum(0), (1, 0)).to(torch.int32) for sizes in (lengths, room)
    )
    return offsets, starts if padded else None, int(lengths.max())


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


class FlashAttnVarlenInitializer(Initializer):
    """N(0, 1) queries, keys and values. The first sequence is some twice as long as the others; where there
    are as many keys as queries, the two have the same lengths, in one tensor. With padded offsets, some
    of each sequence's rows are padding.

    A trace is a JSON list of points, each an object that names every axis the workload leaves open and the
    scalars that are not at their default. max_seqlen_q and max_seqlen_k are the longest sequence's where
    neither names them. An optional tensor that the workload does not name is not passed; q's dtype is then
    bf16, and k and v follow q's.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        dtypes = {
            name: value.dtype for name, value in workload.inputs.items() if isinstance(value, TensorValue)
        }
        defaults: dict[str, Any] = {
            name: arg.default for name, arg in self.definition.inputs.items() if isinstance(arg, Scalar)
        }
        groups = []
        for point in _read_points(workload):
            group = defaults | _make_tensors(point, dtypes, generator)
            group |= {name: value for name, value in point.items() if name in self.definition.inputs}
            group["window_size"] = tuple(group["window_size"])  # a list in JSON
            groups.append({name: group.get(name) for name in self.definition.inputs})
        return groups
