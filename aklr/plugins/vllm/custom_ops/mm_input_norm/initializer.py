# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, ScalarValue, Tensor, TensorValue, Workload


class PixelInitializer(Initializer):
    """Fixed-size pixels and DeepSeek V4's processor coefficients, mean and std 0.5 with rescale 1 / 255, as
    vLLM v0.35.0's tests/model_executor/layers/test_mm_input_norm.py dtype tests make them (L195-L212 and
    L285-L306): bytes U{0, ..., 255}, floating-point pixels U(0, 1) drawn in float32 and cast.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        values = workload.inputs["pixel_values"]
        if not isinstance(values, TensorValue) or values.dtype is None:
            raise ValueError("PixelInitializer requires pixels of a dtype")
        if workload.traces:
            raise NotImplementedError("PixelInitializer requires fixed axes")
        sizes = {key: a.size for key, a in workload.axes.items() if isinstance(a, FixedValue)}
        pixels = self.definition.inputs["pixel_values"]
        dtype = workload.inputs["visual_dtype"]
        if not isinstance(pixels, Tensor) or not isinstance(dtype, ScalarValue):
            raise ValueError("PixelInitializer requires tensor pixels and a scalar visual_dtype")
        shape = tuple(sizes[axis.name] for axis in pixels.shape)
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        if values.dtype == torch.uint8:
            pixel_values = torch.randint(256, shape, generator=generator, dtype=torch.uint8)
        else:
            pixel_values = torch.rand(shape, generator=generator).to(values.dtype)
        return [
            {
                "pixel_values": pixel_values,
                "visual_dtype": dtype.value,
                "weight": torch.full((sizes["channels"],), 2 / 255, dtype=torch.float32),
                "bias": torch.full((sizes["channels"],), -1.0, dtype=torch.float32),
            }
        ]
