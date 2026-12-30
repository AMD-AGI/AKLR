# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, Tensor, TensorValue, Workload


class MambaMixer2DecodeInitializer(Initializer):
    """Synthetic single-step batches. Follow test_mamba_ssm.py for negative A, dt bias and distinct slots."""

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        if workload.traces:
            raise ValueError("MambaMixer2 decode expects fixed workloads")
        sizes = {k: v.size for k, v in workload.axes.items() if isinstance(v, FixedValue)}
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        rows, slots = sizes["rows"], sizes["slots"]
        if slots <= rows:
            raise ValueError("reserve block zero and one distinct state block per request")
        ids = torch.randperm(slots - 1, generator=generator, dtype=torch.int32)[:rows] + 1
        inputs: dict[str, Any] = {"indices": ids[:, None]}
        for name, arg in self.definition.inputs.items():
            if name == "indices":
                continue
            value = workload.inputs[name]
            if not isinstance(arg, Tensor) or not isinstance(value, TensorValue):
                raise ValueError(f"expected tensor input {name}")
            shape = [sizes[axis.name] for axis in arg.shape]
            if value.dtype is None:
                inputs[name] = None
            elif name == "a":
                inputs[name] = -torch.rand(shape, generator=generator, dtype=value.dtype) - 1
            elif name == "dt_bias":
                inputs[name] = (torch.rand(shape, generator=generator, dtype=torch.float32) - 4).to(
                    value.dtype
                )
            else:
                inputs[name] = torch.randn(shape, generator=generator, dtype=value.dtype)
        return [inputs]
