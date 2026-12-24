# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.operator import Reference, ToleranceCriterion

ONE_STEP = ToleranceCriterion(atol=1, rtol=0)  # a scale rounded another way moves a value across an integer
INT32_STEP = ToleranceCriterion(atol=1, rtol=2**-22)  # where a step of the float32 quotient is up to 128
FP8_STEP = ToleranceCriterion(atol=2**-9, rtol=2**-3)  # and across an fp8 tie: a step of 3 bits of mantissa
FP32_SCALE = ToleranceCriterion(atol=0, rtol=1e-4)  # a scale may be 1e-9: an atol would pass any
BF16_SCALE = ToleranceCriterion(atol=0, rtol=1e-2)  # a step of bf16 is up to 2**-7 of the scale
FP16_SCALE = ToleranceCriterion(atol=2**-24, rtol=1e-2)  # and one of an fp16 subnormal is 2**-24


class PerTokenQuantReference(Reference):
    """Each row over its scale in float32, rounded to an fp8 or cut to an integer."""

    criteria = {
        "quantized": {
            torch.int8: ONE_STEP,
            torch.uint8: ONE_STEP,
            torch.int16: ONE_STEP,
            torch.int32: INT32_STEP,
            torch.float8_e4m3fn: FP8_STEP,
            torch.float8_e4m3fnuz: FP8_STEP,
        },
        "y_scale": {
            torch.float32: FP32_SCALE,
            torch.bfloat16: BF16_SCALE,
            torch.float16: FP16_SCALE,
            torch.float64: FP32_SCALE,
        },
    }

    def run(
        self,
        x: torch.Tensor,
        scale: torch.Tensor | None = None,
        x_scale: torch.Tensor | None = None,
        scale_dtype: torch.dtype = torch.float32,
        quant_dtype: torch.dtype = torch.int8,
        dtypeMax: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if quant_dtype not in self.criteria["quantized"] or scale_dtype not in self.criteria["y_scale"]:
            raise NotImplementedError(
                f"pertoken_quant has no reference with quant_dtype {quant_dtype} and scale_dtype"
                f" {scale_dtype}: a workload writes two that the Definition's outputs may have"
            )
        rows = x.float() if x_scale is None else x.float() * x_scale
        if scale is None:
            info = torch.finfo if quant_dtype.is_floating_point else torch.iinfo
            largest = info(quant_dtype).max if dtypeMax is None else dtypeMax
            scale = rows.abs().amax(dim=-1, keepdim=True) / largest
            scale = scale.where(scale != 0, 1.0)
        return (rows / scale).to(quant_dtype), scale.to(scale_dtype)
