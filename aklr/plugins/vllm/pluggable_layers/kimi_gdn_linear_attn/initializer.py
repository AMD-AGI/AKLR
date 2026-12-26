# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, ScalarValue, TensorValue, Workload


class KimiDeltaAttentionDecodeInitializer(Initializer):
    """One decode step for a workload fixed in full, with tests/models/kimi_k3/test_amd_kda_decode.py's
    KdaDecodeInputs values: q, k and v N(0, 0.5), conv weight N(0, 0.3), conv state N(0, 0.5), recurrent
    state N(0, 0.1), g1 and g2 N(0, 0.5), beta N(0, 1), A_log N(0, 0.5), dt_bias N(0, 0.1) and norm weight
    1 + N(0, 0.1). As the low-rank layer lays them out, mixed_qkv and beta are views of one projection of
    q, k, v, beta and f_a columns, and the conv state is the transposed view of an SD cache of
    (slot, tap, channel). The first num_decodes state indices are distinct slots drawn from 1 on, the others
    NULL_BLOCK_ID 0, as a FULL CUDA graph pads them; core_attn_out starts as NaN.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        if workload.traces or not all(isinstance(value, FixedValue) for value in workload.axes.values()):
            raise NotImplementedError(f"{type(self).__name__} makes only a workload fixed in full")
        sizes = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
        scalars = {
            name: value.value for name, value in workload.inputs.items() if isinstance(value, ScalarValue)
        }
        dtypes = {
            name: value.dtype
            for name, value in workload.inputs.items()
            if isinstance(value, TensorValue) and value.dtype is not None
        }
        if sizes["slots"] <= scalars["num_decodes"]:
            raise ValueError(f"{scalars['num_decodes']} decodes need as many slots besides the null block")
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)

        def normal(*shape: int, std: float = 1.0, dtype: torch.dtype = torch.float32) -> torch.Tensor:
            return (torch.randn(shape, generator=generator) * std).to(dtype)

        count, heads, d, activation = sizes["tokens"], sizes["heads"], sizes["d"], dtypes["mixed_qkv"]
        projection = torch.cat(
            (normal(count, sizes["qkv"], std=0.5), normal(count, heads), normal(count, d)), dim=-1
        ).to(activation)
        mixed_qkv, beta, _ = projection.split((sizes["qkv"], heads, d), dim=-1)
        cache = normal(sizes["slots"], sizes["taps"], sizes["qkv"], std=0.5, dtype=dtypes["conv_state"])
        slots = torch.randperm(sizes["slots"] - 1, generator=generator, device=generator.device) + 1
        state_indices = torch.zeros(sizes["batch"], dtype=torch.int32)
        state_indices[: scalars["num_decodes"]] = slots[: scalars["num_decodes"]].to(torch.int32)
        return [
            {
                "mixed_qkv": mixed_qkv,
                "g1": normal(1, count, heads, d, std=0.5, dtype=dtypes["g1"]),
                "g2": normal(count, heads, d, std=0.5, dtype=dtypes["g2"]),
                "beta": beta.unsqueeze(0),
                "core_attn_out": torch.full((1, count, heads, d), torch.nan, dtype=dtypes["core_attn_out"]),
                "conv_state": cache.transpose(-1, -2),
                "conv_weight": normal(sizes["qkv"], sizes["width"], std=0.3),
                "recurrent_state": normal(
                    sizes["slots"], heads, d, d, std=0.1, dtype=dtypes["recurrent_state"]
                ),
                "A_log": normal(heads, std=0.5),
                "dt_bias": normal(sizes["projection"], std=0.1),
                "norm_weight": (1 + normal(d, std=0.1)).to(dtypes["norm_weight"]),
                "state_indices": state_indices,
            }
            | scalars
        ]
