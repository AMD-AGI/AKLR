# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, ScalarValue, TensorValue, Workload


class FusedTopKBiasRouterInitializer(Initializer):
    """hidden_states and router_logits as N(0, 1), e_score_correction_bias as N(0, 0.01), no input_ids, hash
    table or vision bias, and the scalars the workload writes, for a workload fixed in full.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        if workload.traces:
            raise ValueError(f"{workload.operator}: {type(self).__name__} makes fixed workloads only")
        sizes = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
        hidden = workload.inputs["hidden_states"]
        if not isinstance(hidden, TensorValue) or hidden.dtype is None:
            raise ValueError(f"{workload.operator}: hidden_states must be written as a tensor of a dtype")
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        hidden_states = torch.randn(sizes["m"], sizes["h"], generator=generator).to(hidden.dtype)
        router_logits = torch.randn(sizes["m"], sizes["e"], generator=generator)
        correction_bias = torch.randn(sizes["e"], generator=generator) * 0.01
        scalars = {
            name: value.value for name, value in workload.inputs.items() if isinstance(value, ScalarValue)
        }
        return [
            {
                "hidden_states": hidden_states,
                "router_logits": router_logits,
                "e_score_correction_bias": correction_bias,
                "input_ids": None,
                "hash_indices_table": None,
                "bias_vl": None,
            }
            | scalars
        ]
