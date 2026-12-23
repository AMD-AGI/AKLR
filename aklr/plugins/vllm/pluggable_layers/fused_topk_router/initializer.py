# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, ScalarValue, TensorValue, Workload


class FusedTopKRouterInitializer(Initializer):
    """hidden_states and router_logits as N(0, 1) in the workload's dtypes, no input_ids, and the scalars
    the workload writes, for a workload fixed in full.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        if workload.traces:
            raise ValueError(f"{workload.operator}: {type(self).__name__} makes fixed workloads only")
        sizes = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
        tensors = {}
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        for name, shape in (("hidden_states", ("m", "h")), ("router_logits", ("m", "e"))):
            value = workload.inputs[name]
            if not isinstance(value, TensorValue) or value.dtype is None:
                raise ValueError(f"{workload.operator}: {name} must be written as a tensor of a dtype")
            tensors[name] = torch.randn(*(sizes[axis] for axis in shape), generator=generator).to(value.dtype)
        scalars = {
            name: value.value for name, value in workload.inputs.items() if isinstance(value, ScalarValue)
        }
        return [tensors | {"input_ids": None} | scalars]
