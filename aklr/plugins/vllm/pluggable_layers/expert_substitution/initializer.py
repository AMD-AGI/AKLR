# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, ScalarValue, TensorValue, Workload


class SubstitutedRoutedExpertsInitializer(Initializer):
    """The upstream substitution test's inputs: x as N(0, 1), compact weights and constants as N(0, 0.01),
    and softmax top-k routes from N(0, 1) logits without renormalization. Substituted expert ids are drawn
    from the seed and sorted, as ConstantExpertSubstitution stores them.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        if workload.traces:
            raise ValueError(f"{workload.operator}: {type(self).__name__} makes fixed workloads only")
        sizes = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
        ids_value = workload.inputs["topk_ids"]
        if not isinstance(ids_value, TensorValue) or ids_value.dtype is None:
            raise ValueError(f"{workload.operator}: topk_ids must be written as a tensor of a dtype")
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        x = torch.randn(sizes["m"], sizes["h"], generator=generator).to(torch.bfloat16)
        router_logits = torch.randn(sizes["m"], sizes["e"], generator=generator)
        topk_weights, topk_ids = router_logits.softmax(dim=-1).topk(sizes["k"], dim=-1)
        w13_weight = (torch.randn(sizes["c"], sizes["n"], sizes["h"], generator=generator) * 0.01).to(
            torch.bfloat16
        )
        w2_weight = (torch.randn(sizes["c"], sizes["h"], sizes["i"], generator=generator) * 0.01).to(
            torch.bfloat16
        )
        values = (torch.randn(sizes["s"], sizes["h"], generator=generator) * 0.01).to(torch.bfloat16)
        substituted = torch.randperm(sizes["e"], generator=generator)[: sizes["s"]].sort().values
        retained = torch.ones(sizes["e"], dtype=torch.bool)
        retained[substituted] = False
        routes = torch.empty(sizes["e"], dtype=torch.int32)
        routes[retained] = torch.arange(sizes["c"], dtype=torch.int32)
        routes[substituted] = -1 - torch.arange(sizes["s"], dtype=torch.int32)
        scalars = {
            name: value.value for name, value in workload.inputs.items() if isinstance(value, ScalarValue)
        }
        return [
            {
                "x": x,
                "topk_weights": topk_weights,
                "topk_ids": topk_ids.to(ids_value.dtype),
                "w13_weight": w13_weight,
                "w2_weight": w2_weight,
                "values": values,
                "routes": routes,
            }
            | scalars
        ]
