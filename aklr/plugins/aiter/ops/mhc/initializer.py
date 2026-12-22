# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import math
from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, ScalarValue, Tensor, TensorValue, Workload

# Base-2 exponent bounds from the upstream mHC contract.
_LOG_UNIFORM = {
    "post_layer_mix": (-3.32, -0.15),
    "comb_res_mix": (-4.0, 0.0),
    "hc_scale": (0.0, 0.0),
    "norm_weight": (-1.0, 0.58),
}


def _pack_projection(fn: torch.Tensor) -> torch.Tensor:
    """Interleave the BF16 high part and the rounded remainder, one K block at a time."""
    block = 8  # mhc_shuffle_fn on gfx950
    high = fn.bfloat16()
    low = (fn - high.float()).bfloat16()
    pairs = torch.stack((high.reshape(-1, block), low.reshape(-1, block)), dim=1)
    return pairs.view(torch.int32).reshape(fn.shape)


class MhcInitializer(Initializer):
    """Draw normal activations and biases, LeCun-normal projections and log-uniform mix weights."""

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        if workload.traces:
            raise NotImplementedError(f"{workload.operator} expects fixed workloads without traces")
        sizes = {name: axis.size for name, axis in workload.axes.items() if isinstance(axis, FixedValue)}
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        group: dict[str, Any] = {}
        for name, arg in self.definition.inputs.items():
            value = workload.inputs[name]
            if isinstance(value, ScalarValue):
                group[name] = value.value
            elif isinstance(arg, Tensor) and isinstance(value, TensorValue):
                if value.dtype is None:
                    group[name] = None
                    continue
                shape = [sizes[axis.name] for axis in arg.shape]
                if arg.mutable:
                    group[name] = torch.zeros(shape, dtype=value.dtype)
                elif name in _LOG_UNIFORM:
                    exponents = torch.empty(shape).uniform_(*_LOG_UNIFORM[name], generator=generator)
                    group[name] = exponents.exp2_().to(value.dtype)
                else:
                    draws = torch.randn(shape, generator=generator)
                    if name == "fn":
                        draws.div_(math.sqrt(sizes["projection_size"]))
                    if name == "fn" and value.dtype == torch.int32:
                        group[name] = _pack_projection(draws)
                    else:
                        group[name] = draws.to(value.dtype)
        return [group]
