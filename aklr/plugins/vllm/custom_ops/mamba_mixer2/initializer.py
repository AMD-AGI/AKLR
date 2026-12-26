# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch
import torch.distributed as dist

from aklr.core.operator import FixedValue, Initializer, ScalarValue, TensorValue, Workload


class Mixer2RMSNormGatedInitializer(Initializer):
    """The whole x and gate as N(0, 1) and a whole weight as U(0, 1), as vLLM v0.35.0's
    tests/kernels/mamba/test_mamba_mixer2.py L94-L96 makes them, drawn alike on every rank, of which a rank
    keeps its columns: tp_size columns blocks in rank order, as vLLM's sharded weight loader and in_proj
    give them. The scalars as the workload has them, for a workload fixed in full.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        if workload.traces:
            raise ValueError(f"{workload.operator}: {type(self).__name__} makes fixed workloads only")
        sizes = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
        scalars = {
            name: value.value for name, value in workload.inputs.items() if isinstance(value, ScalarValue)
        }
        x_value, weight_value = workload.inputs["x"], workload.inputs["weight"]
        if not isinstance(x_value, TensorValue) or x_value.dtype is None:
            raise ValueError(f"{workload.operator}: x must be written as a tensor of a dtype")
        tp_size = scalars["tp_size"]
        rank = dist.get_rank() if tp_size > 1 else 0
        columns = slice(rank * sizes["k"], (rank + 1) * sizes["k"])
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        whole = (sizes["m"], sizes["k"] * tp_size)
        x = torch.randn(whole, generator=generator)[:, columns].to(x_value.dtype)
        gate = torch.randn(whole, generator=generator)[:, columns].to(x_value.dtype)
        weight = None
        if isinstance(weight_value, TensorValue) and weight_value.dtype is not None:
            whole_weight = torch.rand(sizes["k"] * tp_size, generator=generator)
            weight = whole_weight[columns].to(weight_value.dtype)
        return [{"x": x.contiguous(), "gate": gate.contiguous(), "weight": weight} | scalars]
