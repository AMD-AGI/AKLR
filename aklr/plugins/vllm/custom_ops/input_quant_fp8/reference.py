# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Correctness, Reference
from aklr.core.operator.criteria import FP8_E4M3_SNR, FP32_TOLERANCE


def fp8_dtype(device: torch.device) -> torch.dtype:
    """vLLM's fp8 dtype on the device: e4m3fnuz on a gfx94x GPU, as ROCm's is_fp8_fnuz, else e4m3fn."""
    if device.type == "cuda" and "gfx94" in torch.cuda.get_device_properties(device).gcnArchName:
        return torch.float8_e4m3fnuz
    return torch.float8_e4m3fn


class QuantFP8Reference(Reference):
    """Compute dynamic scales and divide x by them in float32."""

    criteria = {
        "out": {torch.float8_e4m3fn: FP8_E4M3_SNR, torch.float8_e4m3fnuz: FP8_E4M3_SNR},
        "out_scale": {torch.float32: FP32_TOLERANCE},
    }

    def run(
        self,
        x: torch.Tensor,
        static: bool,
        group_rows: int,
        group_cols: int,
        column_major_scales: bool,
        tma_aligned_scales: bool,
        use_ue8m0: bool,
        use_deep_gemm_supported: bool,
        use_aiter: bool,
        num_token_padding: int | None = None,
        use_triton: bool = False,
        scale: torch.Tensor | None = None,
        scale_ub: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dtype = fp8_dtype(x.device)
        # vLLM's get_fp8_min_max: 224, not 240, for e4m3fnuz
        fp8_max = 224.0 if dtype == torch.float8_e4m3fnuz else torch.finfo(dtype).max
        tokens, hidden = x.shape
        group_size = hidden if group_cols == -1 else group_cols
        values = x.float().view(tokens, hidden // group_size, group_size)
        absmax = values.abs().amax(dim=-1)
        if group_cols == -1 and scale_ub is not None:
            absmax = absmax.clamp(max=scale_ub.float())
        scales = (absmax / fp8_max).clamp(min=1 / (fp8_max * 512))
        if group_cols != -1 and use_ue8m0:
            scales = torch.exp2(torch.ceil(torch.log2(scales)))
        quotient = values / scales.unsqueeze(-1)
        out = quotient.clamp(-fp8_max, fp8_max).view(tokens, hidden).to(dtype)
        if column_major_scales and group_cols != -1:
            scales = scales.t().contiguous().t()
        return out, scales

    def check(self, actual: dict[str, Any], expected: dict[str, Any]) -> Correctness:
        """As Reference's, and that out_scale is laid out as the reference's."""
        # A GEMM that reads column-major scales goes by out_scale's strides, so they are compared too.
        correctness = super().check(actual, expected)
        got, want = actual["out_scale"], expected["out_scale"]
        if got.shape != want.shape or _layout(got) == _layout(want):
            return correctness
        failure = f"strides {got.stride()}, expected {want.stride()}"
        return Correctness(
            metrics=correctness.metrics, failures=correctness.failures | {"out_scale layout": failure}
        )


def _layout(tensor: torch.Tensor) -> tuple[int, ...]:
    """The tensor's strides along its dims of more than one element."""
    return tuple(stride for size, stride in zip(tensor.shape, tensor.stride(), strict=True) if size > 1)
