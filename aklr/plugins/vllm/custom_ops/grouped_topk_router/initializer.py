# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, ScalarValue, TensorValue, Workload


class GroupedTopkInitializer(Initializer):
    """hidden_states and gating_output as N(0, 1), e_score_correction_bias as N(0, 0.01), and the scalars
    the workload writes, for a workload fixed in full.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        if workload.traces:
            raise ValueError(f"{workload.operator}: {type(self).__name__} makes fixed workloads only")
        sizes = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
        inputs = {name: value for name, value in workload.inputs.items() if isinstance(value, ScalarValue)}
        hidden_dtype = workload.inputs["hidden_states"]
        bias = workload.inputs["e_score_correction_bias"]
        if not isinstance(hidden_dtype, TensorValue) or hidden_dtype.dtype is None:
            raise ValueError(f"{workload.operator}: hidden_states must be written as a tensor of a dtype")
        if not isinstance(bias, TensorValue) or bias.dtype is None:
            raise ValueError(
                f"{workload.operator}: e_score_correction_bias must be written as a tensor of a dtype"
            )
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        hidden_states = torch.randn(sizes["m"], sizes["h"], generator=generator).to(hidden_dtype.dtype)
        gating_output = torch.randn(sizes["m"], sizes["e"], generator=generator)
        correction_bias = (torch.randn(sizes["e"], generator=generator) * 0.01).to(bias.dtype)
        return [
            {
                "hidden_states": hidden_states,
                "gating_output": gating_output,
                "e_score_correction_bias": correction_bias,
            }
            | {name: value.value for name, value in inputs.items()}
        ]
