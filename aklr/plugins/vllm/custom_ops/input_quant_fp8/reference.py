# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from dataclasses import dataclass
from typing import Any

import torch

from aklr.core.operator import Correctness, Criterion, Reference, ToleranceCriterion


@dataclass(frozen=True, kw_only=True)
class MismatchRatioCriterion(Criterion):
    """Right when fewer than max_ratio of the elements differ."""

    max_ratio: float

    def measure(self, actual: torch.Tensor, expected: torch.Tensor) -> float:
        """The fraction of elements that differ after conversion to float32."""
        return (actual.float() != expected.float()).float().mean().item()

    def passes(self, value: float) -> bool:
        return value < self.max_ratio


# torch.testing.assert_close's float32 defaults, as test_dynamic_per_token_fp8_quant compares out after
# conversion to float32 and out_scale (tests/kernels/quantization/test_fp8_quant.py)
FLOAT32_ASSERT_CLOSE = ToleranceCriterion(atol=1e-5, rtol=1.3e-6)
# test_quantfp8_group_functionality's QuantFP8 native/HIP bounds (tests/kernels/quantization/
# test_fp8_quant_group.py): fewer than 0.2% different fp8 values and scales within 2e-7 relative
GROUP_CRITERIA = {
    "out": MismatchRatioCriterion(max_ratio=0.002),
    "out_scale": ToleranceCriterion(atol=2e-8, rtol=2e-7),
}


def fp8_dtype(device: torch.device) -> torch.dtype:
    """vLLM's fp8 dtype on the device: e4m3fnuz on a gfx94x GPU, as ROCm's is_fp8_fnuz, else e4m3fn."""
    if device.type == "cuda" and "gfx94" in torch.cuda.get_device_properties(device).gcnArchName:
        return torch.float8_e4m3fnuz
    return torch.float8_e4m3fn


class QuantFP8Reference(Reference):
    """Compute dynamic scales and divide x by them in float32. Round the quotient to fp8 once.
    Check token scales as test_dynamic_per_token_fp8_quant does and group scales as
    test_quantfp8_group_functionality does. Check the layout of out_scale as well.
    """

    criteria = {
        "out": {torch.float8_e4m3fn: FLOAT32_ASSERT_CLOSE, torch.float8_e4m3fnuz: FLOAT32_ASSERT_CLOSE},
        "out_scale": {torch.float32: FLOAT32_ASSERT_CLOSE},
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
        """Token scales by criteria and group scales by GROUP_CRITERIA. out_scale must also have the
        reference's strides along the dims of more than one element, which a GEMM reading column-major
        scales goes by.
        """
        if expected["group_cols"] == -1:
            correctness = super().check(actual, expected)
        else:
            metrics: dict[str, float] = {}
            failures: dict[str, str] = {}
            for name, criterion in GROUP_CRITERIA.items():
                value, failure = criterion.compare(actual[name], expected[name])
                if value is not None:
                    metrics[name] = value
                if failure:
                    failures[name] = failure
            correctness = Correctness(metrics=metrics, failures=failures)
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
