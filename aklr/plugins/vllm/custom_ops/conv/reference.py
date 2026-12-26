# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from types import EllipsisType
from typing import Any

import torch

from aklr.core.operator import Correctness, Criterion, Reference, ToleranceCriterion
from aklr.core.operator.criteria import BF16_TOLERANCE, FP16_TOLERANCE, FP32_TOLERANCE

_CRITERIA: dict[str, dict[torch.dtype, Criterion]] = {
    "out": {torch.bfloat16: BF16_TOLERANCE, torch.float16: FP16_TOLERANCE, torch.float32: FP32_TOLERANCE}
}
# The patch path, kernel_size equal to stride, zero padding and one group, is the one vLLM v0.35.0's
# tests/model_executor/layers/test_conv.py checks: bf16 at 0.02 on a GPU (L31, L67, run on ROCm by
# .buildkite/test-amd.yaml L1568), and float32 at 1e-5 on CPU. It has no float16 case.
_PATCH_CRITERIA: dict[str, dict[torch.dtype, Criterion]] = {
    "out": {
        torch.bfloat16: ToleranceCriterion(atol=2e-2, rtol=2e-2),
        torch.float16: FP16_TOLERANCE,
        torch.float32: ToleranceCriterion(atol=1e-5, rtol=1e-5),
    }
}


def _is_patch_call(inputs: dict[str, Any], dimensions: tuple[str, ...]) -> bool:
    """Whether the call takes the patch path vLLM's test_conv.py covers."""
    kernel = list(inputs["weight"].shape[2:])
    strides = [inputs[f"stride_{dimension}"] for dimension in dimensions]
    paddings = [inputs[f"padding_{dimension}"] for dimension in dimensions]
    return kernel == strides and not any(paddings) and inputs["groups"] == 1


def _convolve(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    strides: tuple[int, ...],
    paddings: tuple[int, ...],
    dilations: tuple[int, ...],
    groups: int,
) -> torch.Tensor:
    """A convolution with zero padding over the spatial dimensions after batch and channels, summed in
    float32 from strided windows of x and rounded to x's dtype once. It calls no convolution of torch's.
    """
    spatial = len(strides)
    pad_sizes: list[int] = []
    for padding in reversed(paddings):  # pad takes the last dimension first, before and after it
        pad_sizes += [padding, padding]
    windows = torch.nn.functional.pad(x.float(), pad_sizes)
    for dimension, (kernel, stride, dilation) in enumerate(
        zip(weight.shape[2:], strides, dilations, strict=True)
    ):
        windows = windows.unfold(2 + dimension, dilation * (kernel - 1) + 1, stride)
    # windows: batch, channels, the output positions, then each position's span, of which every
    # dilation-th element meets the kernel
    dilated: tuple[EllipsisType | slice, ...] = (
        ...,
        *(slice(None, None, dilation) for dilation in dilations),
    )
    windows = windows[dilated]
    batch, channels, *positions = windows.shape[: 2 + spatial]
    windows = windows.reshape(batch, groups, channels // groups, *windows.shape[2:])
    kernels = weight.float().reshape(groups, weight.shape[0] // groups, *weight.shape[1:])
    position_letters, kernel_letters = "tuv"[:spatial], "xyz"[:spatial]
    out = torch.einsum(
        f"bgc{position_letters}{kernel_letters},goc{kernel_letters}->bgo{position_letters}", windows, kernels
    )
    out = out.reshape(batch, weight.shape[0], *positions)
    if bias is not None:
        out = out + bias.float().reshape(-1, *([1] * spatial))
    return out.to(x.dtype)


class Conv2dLayerReference(Reference):
    """The 2D convolution, as _convolve computes it. test_conv.py's oracle, torch.nn.Conv2d in x's dtype,
    accumulates in float32 and rounds once as _convolve does; _convolve keeps the reference apart from the
    torch convolution vLLM's forward_native calls off the patch path.
    """

    criteria = _CRITERIA

    def check(self, actual: dict[str, Any], expected: dict[str, Any]) -> Correctness:
        """As Reference's, with test_conv.py's criteria on the patch path."""
        checker = type(self)()
        checker.criteria = _PATCH_CRITERIA if _is_patch_call(expected, ("height", "width")) else _CRITERIA
        return Reference.check(checker, actual, expected)

    def run(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        stride_height: int,
        stride_width: int,
        padding_height: int,
        padding_width: int,
        dilation_height: int,
        dilation_width: int,
        groups: int,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return _convolve(
            x,
            weight,
            bias,
            (stride_height, stride_width),
            (padding_height, padding_width),
            (dilation_height, dilation_width),
            groups,
        )


class Conv3dLayerReference(Reference):
    """The 3D convolution, as _convolve computes it; see Conv2dLayerReference."""

    criteria = _CRITERIA

    def check(self, actual: dict[str, Any], expected: dict[str, Any]) -> Correctness:
        """As Reference's, with test_conv.py's criteria on the patch path."""
        is_patch_call = _is_patch_call(expected, ("time", "height", "width"))
        checker = type(self)()
        checker.criteria = _PATCH_CRITERIA if is_patch_call else _CRITERIA
        return Reference.check(checker, actual, expected)

    def run(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        stride_time: int,
        stride_height: int,
        stride_width: int,
        padding_time: int,
        padding_height: int,
        padding_width: int,
        dilation_time: int,
        dilation_height: int,
        dilation_width: int,
        groups: int,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return _convolve(
            x,
            weight,
            bias,
            (stride_time, stride_height, stride_width),
            (padding_time, padding_height, padding_width),
            (dilation_time, dilation_height, dilation_width),
            groups,
        )
