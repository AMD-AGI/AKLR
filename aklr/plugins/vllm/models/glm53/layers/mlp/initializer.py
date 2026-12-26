# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, TensorValue, Workload

BLOCK = 128
CODE_SPREAD = 80  # the standard deviation of a weight's fp8 codes, within e4m3fnuz's 240 and e4m3fn's 448
# vLLM's VLLM_ROCM_FP8_PADDING, on by default: a weight whose rows are a multiple of 512 bytes gets 256
# bytes more between them (_maybe_pad_fp8_weight in vLLM's fp8_utils.py)
PADDED_ROW_BYTES = 512
ROW_PADDING = 256


class Glm53MLPFp8Initializer(Initializer):
    """x as N(0, 1) in bf16, and each weight fp8 codes of N(0, 80) with a scale per block that makes its
    values N(0, 1 / fan-in) times 0.5 to 2, its rows laid out as vLLM lays them out by default. Only a
    workload fixed in full: the MLP is called with any number of tokens, and no trace of them is kept.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        if workload.traces:
            raise NotImplementedError(f"{type(self).__name__} makes only a workload fixed in full")
        sizes = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
        dtypes = {
            name: value.dtype
            for name, value in workload.inputs.items()
            if isinstance(value, TensorValue) and value.dtype is not None
        }
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        m, k, g, i = (sizes[name] for name in ("m", "k", "g", "i"))
        x = torch.randn(m, k, generator=generator).to(dtypes["x"])
        gate_up_weight, gate_up_weight_scale_inv = _fp8_weight(g, k, dtypes["gate_up_weight"], generator)
        down_weight, down_weight_scale_inv = _fp8_weight(k, i, dtypes["down_weight"], generator)
        return [
            {
                "x": x,
                "gate_up_weight": gate_up_weight,
                "gate_up_weight_scale_inv": gate_up_weight_scale_inv,
                "down_weight": down_weight,
                "down_weight_scale_inv": down_weight_scale_inv,
            }
        ]


def _fp8_weight(
    rows: int, cols: int, dtype: torch.dtype, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """A weight [rows, cols] of fp8 codes, padded as vLLM pads it, and its float32 scale per block."""
    largest = torch.finfo(dtype).max
    codes = (torch.randn(rows, cols, generator=generator) * CODE_SPREAD).clamp(-largest, largest).to(dtype)
    padding = ROW_PADDING if cols * dtype.itemsize % PADDED_ROW_BYTES == 0 else 0
    padded = torch.zeros(rows, cols + padding, dtype=dtype)
    padded[:, :cols] = codes
    blocks = (-(-rows // BLOCK), -(-cols // BLOCK))
    spread = 2 ** (torch.rand(blocks, generator=generator) * 2 - 1)
    return padded[:, :cols], spread / (CODE_SPREAD * cols**0.5)
