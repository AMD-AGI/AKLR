# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import functools
import json
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from aklr.core.operator import FixedValue, Initializer, RangeValue, ScalarValue, Workload
from aklr.plugins.sglang.models.glm53.moe.initializer import ROUTE_LOGITS, mxfp4_weight
from aklr.plugins.sglang.models.glm53.moe_ep.window import (
    PREFILL_BYTES,
    PREFILL_ROWS,
    VERIFY_BYTES,
    open_windows,
)


class _Glm53MoEEpInitializer(Initializer):
    """Steps of the workload's traces, which are files beside this one. A trace is a list of steps; a step has
    a list for each GPU, which says how many of the GPU's rows went to each expert.

    The hidden states are drawn so that as many rows go to each expert, by a margin that no rounding crosses.
    The gate and the shared expert are the same on all GPUs. The weights are as in Glm53MoEMxfp4Initializer.
    """

    window_bytes: int

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        sizes = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
        scalars = {
            name: value.value for name, value in workload.inputs.items() if isinstance(value, ScalarValue)
        }
        rank, n, k, top_k = dist.get_rank(), sizes["n"], sizes["k"], scalars["top_k"]
        device = torch.get_default_device()
        of_all, of_rank = (torch.Generator(device=device).manual_seed(seed - turn) for turn in (0, 1 + rank))
        gate_weight = (torch.randn(n, k, generator=of_all) * 0.02).bfloat16()
        shared = _experts("shared_", 1, sizes["g"], k, of_all)
        layer = scalars | {
            "gate_weight": gate_weight,
            "e_score_correction_bias": 8 + 0.01 * torch.randn(n, generator=of_all),
            **_experts("", sizes["rank_experts"], sizes["g"], k, of_rank),
            **{name: _first(weights) for name, weights in shared.items()},
            "windows": _windows(self.window_bytes),
            "rank": rank,
        }
        gate = gate_weight.float()
        onto = torch.linalg.solve(gate @ gate.T, gate)  # logits @ onto: hidden states with these logits
        groups = []
        for name in workload.traces:
            for step in json.loads((Path(__file__).parent / name).read_text()):
                loads = torch.tensor(step)
                rows = _routed_rows(loads[rank], top_k, gate, onto, of_rank)
                groups.append(layer | self._rows(rows, loads.sum(1) // top_k, sizes.get("m")))
        return groups

    def _rows(self, rows: torch.Tensor, by_rank: torch.Tensor, m: int | None) -> dict[str, Any]:
        """The inputs that hold this GPU's rows, given every GPU's number of rows, and m if it is fixed."""
        raise NotImplementedError


class Glm53MoEEpVerifyInitializer(_Glm53MoEEpInitializer):
    """A step in a CUDA graph for m rows, or for as many as the GPU with the most has. A GPU's rows past its
    own are zeros.
    """

    window_bytes = VERIFY_BYTES

    def _rows(self, rows: torch.Tensor, by_rank: torch.Tensor, m: int | None) -> dict[str, Any]:
        padding = rows.new_zeros((m or int(by_rank.max())) - len(rows), rows.shape[1])
        return {
            "hidden_states": torch.cat([rows, padding]),
            "num_tokens": torch.tensor([len(rows)], dtype=torch.int32),
        }


class Glm53MoEEpPrefillInitializer(_Glm53MoEEpInitializer):
    """A prefill: each GPU has its own rows only."""

    window_bytes = PREFILL_BYTES

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        if workload.axes["m"] != RangeValue(min=0, max=PREFILL_ROWS):  # see Glm53MoEEpPrefill
            raise ValueError(f"a prefill's workload has every m from 0 to {PREFILL_ROWS}")
        return super().generate(workload, seed)

    def _rows(self, rows: torch.Tensor, by_rank: torch.Tensor, m: int | None) -> dict[str, Any]:
        return {"hidden_states": rows, "num_tokens_by_rank": by_rank.cpu()}


@functools.cache  # all calls of a process share the windows, as a server's layers do
def _windows(size: int) -> torch.Tensor:
    return open_windows(size)


def _experts(
    prefix: str, experts: int, g: int, k: int, generator: torch.Generator
) -> dict[str, torch.Tensor]:
    w13, w13_scale = mxfp4_weight(experts, g, k, torch.uint8, generator)
    w2, w2_scale = mxfp4_weight(experts, k, g // 2, torch.uint8, generator)
    return {
        f"{prefix}w13_weight": w13,
        f"{prefix}w13_weight_scale": w13_scale,
        f"{prefix}w2_weight": w2,
        f"{prefix}w2_weight_scale": w2_scale,
    }


def _first(weights: torch.Tensor) -> torch.Tensor:
    """The first expert's, with the mark of a shuffled weight if all have it."""
    first = weights[0]
    first.__dict__.update(weights.__dict__)
    return first


def _routed_rows(
    loads: torch.Tensor, top_k: int, gate: torch.Tensor, onto: torch.Tensor, generator: torch.Generator
) -> torch.Tensor:
    """Hidden states [m, k] in bf16, of which loads[e] go to expert e, m being loads.sum() / top_k. They are
    N(0, 1), changed so that a row's logits are in ROUTE_LOGITS for its experts and 0 for the others.
    """
    n, k = gate.shape
    m = int(loads.sum()) // top_k
    order = torch.randperm(n, generator=generator)
    # Column by column, m to a column: an expert with m rows at most is never twice in a row.
    experts = order.repeat_interleave(loads[order]).view(top_k, m).T[torch.randperm(m, generator=generator)]
    least, most = ROUTE_LOGITS
    drawn = least + (most - least) * torch.rand(m, top_k, generator=generator)
    logits = torch.zeros(m, n).scatter_(1, experts, drawn)
    hidden_states = torch.randn(m, k, generator=generator)
    return (hidden_states - (hidden_states @ gate.T - logits) @ onto).bfloat16()
