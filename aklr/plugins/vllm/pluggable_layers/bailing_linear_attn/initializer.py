# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Initializer, Workload
from aklr.core.operator.workload import FixedValue, ScalarValue, TensorValue


class BailingLinearAttentionDecodeInitializer(Initializer):
    """One group for a workload fixed in full. q, k and v N(0, 1), q times head_dim ** -0.5 as the layer
    scales it; kv_cache N(0, 1) in its dtype; slope_rate the geometric rates vLLM's _build_slope_tensor gives
    that many heads, 2 ** (-8 (h + 1) / heads), times a layer's factor drawn from [1e-5, 1 + 1e-5];
    state_indices_tensor_d distinct slots drawn at random, none padded.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        if workload.traces:
            raise NotImplementedError(f"{type(self).__name__} makes only a workload fixed in full")
        sizes = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
        values = {name: value for name, value in workload.inputs.items() if isinstance(value, ScalarValue)}
        cache = workload.inputs["kv_cache"]
        if not isinstance(cache, TensorValue) or cache.dtype is None:
            raise NotImplementedError(f"{type(self).__name__} needs kv_cache's dtype")
        if sizes["slots"] < sizes["decodes"]:
            raise ValueError(f"{sizes['decodes']} distinct slots asked of {sizes['slots']}")
        device = torch.get_default_device()
        generator = torch.Generator(device=device).manual_seed(seed)
        rows = (sizes["tokens"], sizes["heads"], sizes["d"])
        q = torch.randn(rows, generator=generator) * sizes["d"] ** -0.5
        k = torch.randn(rows, generator=generator)
        v = torch.randn(rows, generator=generator)
        states = (sizes["slots"], sizes["heads"], sizes["d"], sizes["d"])
        kv_cache = torch.randn(states, generator=generator).to(cache.dtype)
        exponents = torch.arange(1, sizes["heads"] + 1, dtype=torch.float32) * (-8 / sizes["heads"])
        layer_factor = torch.rand((), generator=generator) + 1e-5
        slope_rate = (torch.exp2(exponents) * layer_factor).reshape(sizes["heads"], 1, 1)
        slot_ids = torch.randperm(sizes["slots"], generator=generator, device=device)[: sizes["decodes"]]
        return [
            {
                "q": q,
                "k": k,
                "v": v,
                "kv_cache": kv_cache,
                "slope_rate": slope_rate,
                "state_indices_tensor_d": slot_ids.to(torch.int32),
                "num_decode_tokens": values["num_decode_tokens"].value,
                "num_decodes": values["num_decodes"].value,
            }
        ]
