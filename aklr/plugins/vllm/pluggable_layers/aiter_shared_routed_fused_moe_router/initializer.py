# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, ScalarValue, TensorValue, Workload


class AiterSharedRoutedFusedMoERouterInitializer(Initializer):
    """hidden_states as N(0, 1); router_logits as N(0, 9) in their dtype, as vLLM's ROCm router test draws
    them; and both buffers as vLLM's init_aiter_topK_meta_data leaves them without EP, the shared-expert
    columns holding ids e onwards at weight 1.0, with every routed slot holding a stale route of an earlier,
    larger batch: an expert id and a weight in [0, 1). The scalars are the workload's. For fixed workloads.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        if workload.traces:
            raise ValueError(f"{workload.operator}: {type(self).__name__} makes fixed workloads only")
        sizes = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
        hidden = workload.inputs["hidden_states"]
        logits = workload.inputs["router_logits"]
        if not isinstance(hidden, TensorValue) or hidden.dtype is None:
            raise ValueError(f"{workload.operator}: hidden_states must be written as a tensor of a dtype")
        if not isinstance(logits, TensorValue) or logits.dtype is None:
            raise ValueError(f"{workload.operator}: router_logits must be written as a tensor of a dtype")
        scalars = {
            name: value.value for name, value in workload.inputs.items() if isinstance(value, ScalarValue)
        }
        top_k = scalars["top_k"]
        shared = scalars["num_fused_shared_experts"]
        experts, rows, columns = sizes["e"], sizes["b"], sizes["w"]
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        hidden_states = torch.randn(sizes["m"], sizes["h"], generator=generator).to(hidden.dtype)
        router_logits = (torch.randn(sizes["m"], experts, generator=generator) * 3).to(logits.dtype)
        weights_buffer = torch.rand(rows, columns, generator=generator)
        ids_buffer = torch.randint(0, experts, (rows, columns), generator=generator, dtype=torch.int32)
        weights_buffer[:, top_k : top_k + shared] = 1.0
        ids_buffer[:, top_k : top_k + shared] = torch.arange(experts, experts + shared, dtype=torch.int32)
        return [
            {
                "hidden_states": hidden_states,
                "router_logits": router_logits,
                "topk_weights_buffer": weights_buffer,
                "topk_ids_buffer": ids_buffer,
            }
            | scalars
        ]
