# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Initializer, Workload
from aklr.core.operator.workload import FixedValue, TensorValue


class ShortConvDecodeInitializer(Initializer):
    """One group for a workload fixed in full. hidden_states, output, conv_state, conv_weight and conv_bias
    N(0, 1), as vLLM 0.35.0's test_causal_conv1d_update_with_batch_gather draws x, the conv state, weight
    and bias (tests/kernels/mamba/test_causal_conv1d.py L212-L243); output's values are the caller's
    buffer, left in the rows the step does not write. in_proj and out_proj's weights and biases
    U(-1 / sqrt(dim), 1 / sqrt(dim)), torch.nn.Linear's own initialization, so each projection keeps its
    input's size. state_indices distinct slots drawn at random from 1 on, slot 0 being vLLM's null block, as
    that test draws them (L218-L221), one for each of the first slots - 1 rows at the most; rows past them
    are padding of slot 0, as vLLM's metadata pads a step captured at a larger batch size
    (vllm/v1/attention/backends/mamba_attn.py L656) and as that test pads its batch (L224-L232). All in
    float32, then cast to the workload's dtypes.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        if workload.traces:
            raise NotImplementedError(f"{type(self).__name__} makes only a workload fixed in full")
        sizes = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
        if sizes["slots"] < 2:
            raise ValueError(f"no slot other than vLLM's null block 0 among {sizes['slots']}")
        device = torch.get_default_device()
        generator = torch.Generator(device=device).manual_seed(seed)
        bound = sizes["dim"] ** -0.5
        shapes = {
            "hidden_states": (sizes["tokens"], sizes["dim"]),
            "output": (sizes["tokens"], sizes["dim"]),
            "conv_state": (sizes["slots"], sizes["state_len"], sizes["dim"]),
            "in_proj_weight": (sizes["projected"], sizes["dim"]),
            "conv_weight": (sizes["dim"], sizes["width"]),
            "out_proj_weight": (sizes["dim"], sizes["dim"]),
            "in_proj_bias": (sizes["projected"],),
            "conv_bias": (sizes["dim"],),
            "out_proj_bias": (sizes["dim"],),
        }
        inputs: dict[str, Any] = {}
        for name, shape in shapes.items():
            value = workload.inputs[name]
            if not isinstance(value, TensorValue) or value.dtype is None:
                inputs[name] = None
            elif name.startswith(("in_proj", "out_proj")):
                inputs[name] = ((2 * torch.rand(shape, generator=generator) - 1) * bound).to(value.dtype)
            else:
                inputs[name] = torch.randn(shape, generator=generator).to(value.dtype)
        slots = torch.randperm(sizes["slots"] - 1, generator=generator, device=device)[: sizes["decodes"]] + 1
        padding = torch.zeros(sizes["decodes"] - slots.shape[0], dtype=slots.dtype, device=device)
        inputs["state_indices"] = torch.cat([slots, padding]).to(torch.int32)
        return [{name: inputs[name] for name in self.definition.inputs}]
