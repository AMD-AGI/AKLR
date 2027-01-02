# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import json
from pathlib import Path
from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, ScalarValue, Tensor, TensorValue, Workload
from aklr.plugins.aiter.fused_moe.reference import Activation, flat_scales

EXPERTS = ("w1", "w2", "w1_scale", "w2_scale")


def _scales(
    shape: tuple[int, ...],
    fan_in: int,
    shift: int,
    flat: bool,
    dtype: torch.dtype,
    generator: torch.Generator,
) -> torch.Tensor:
    high = 127 + shift + 1 - fan_in.bit_length() // 2
    data = torch.randint(high - 6, high + 1, shape, dtype=torch.uint8, generator=generator)
    # Columns past fan_in are padding. In shuffled order a column is 8 * tile + 4 * half + lane.
    tiles = data.view(-1, shape[-1] // 8, 4, 16, 2, 2)
    column = 8 * torch.arange(tiles.shape[1]).view(-1, 1, 1, 1, 1) + 4 * torch.arange(2).view(-1, 1)
    column = column + torch.arange(4).view(-1, 1, 1, 1)
    tiles.masked_fill_(column >= -(-fan_in // 32), 127 if flat else 0)
    return data.view(dtype)


class FusedMoEInitializer(Initializer):
    """Draw packed experts, finite block scales and distinct global expert IDs per token.

    One group for a workload fixed in full. Else one for each point of its traces, files beside this one,
    all with the same experts. A point gives each axis written as a range and each scalar left out, such as
    {"n_tokens": 577, "moe_sorting_dispatch_policy": 2}.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        gen = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        traces = [json.loads((Path(__file__).parent / trace).read_text()) for trace in workload.traces]
        groups: list[dict[str, Any]] = []
        for point in [point for trace in traces for point in trace] or [{}]:
            experts = {name: groups[0][name] for name in EXPERTS} if groups else {}
            groups.append(self._group(workload, point, experts, gen))
        return groups

    def _group(
        self, workload: Workload, point: dict[str, Any], drawn: dict[str, Any], gen: torch.Generator
    ) -> dict[str, Any]:
        """The inputs at a point, those in drawn taken as they are."""
        dims = {k: v.size for k, v in workload.axes.items() if isinstance(v, FixedValue)}
        call: dict[str, Any] = {
            k: v.value if isinstance(v, ScalarValue) else None for k, v in workload.inputs.items()
        }
        for k, v in point.items():
            (dims if k in workload.axes else call)[k] = v
        call |= drawn
        experts = dims["n_experts"]
        total = dims.get("global_experts", experts)
        width = dims["model_dim"]
        flat = flat_scales(call["activation"], call["gate_mode"])
        for name, arg in self.definition.inputs.items():
            value = workload.inputs.get(name)
            if (
                name in drawn
                or not isinstance(arg, Tensor)
                or not isinstance(value, TensorValue)
                or value.dtype is None
            ):
                continue
            shape = tuple(dims[axis.name] for axis in arg.shape)
            if name in ("w1", "w2"):
                weight = torch.randint(256, shape, generator=gen, dtype=torch.uint8).view(value.dtype)
                weight.is_shuffled = True  # type: ignore[attr-defined]  # aiter's weight layout mark
                if flat and name == "w1":
                    interleaved = call["gate_mode"] == "interleave"
                    weight.gate_up_interleave = interleaved  # type: ignore[attr-defined]  # aiter's row order
                call[name] = weight
            elif name in ("w1_scale", "w2_scale"):
                fan_in = width if name == "w1_scale" else dims["inter_bytes"] * 2
                shift = 2 if name == "w1_scale" and call["activation"] == Activation.SWIGLU else 0
                call[name] = _scales(shape, fan_in, shift, flat, value.dtype, gen)
            elif name == "topk_ids":
                scores = torch.rand(dims["n_tokens"], total, generator=gen)
                call[name] = scores.topk(dims["topk"], dim=1).indices.int()
            elif name == "expert_mask":
                mask = torch.zeros(total, dtype=value.dtype)
                mask[torch.randperm(total, generator=gen)[:experts]] = 1
                call[name] = mask
            elif name == "num_local_tokens":
                call[name] = torch.full(shape, dims["n_tokens"], dtype=value.dtype)
            else:
                call[name] = torch.randn(shape, generator=gen, dtype=value.dtype)
        return call
