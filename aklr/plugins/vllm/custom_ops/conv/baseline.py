# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import functools
import math
from typing import Any

import torch

from aklr.core.operator import Baseline

# the spatial dimensions of each layer, in the order of x's axes and of the layer's tuples
CONV2D_DIMENSIONS = ("height", "width")
CONV3D_DIMENSIONS = ("time", "height", "width")


class Conv2dLayerBaseline(Baseline):
    """vLLM's Conv2dLayer.forward_native on a layer of the call's configuration holding its weight and
    bias: the method vLLM's forward runs on ROCm under its default compilation settings, and the one
    Kimi-K3's vision tower calls itself.
    """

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
        return _forward_native(
            "Conv2dLayer",
            x,
            weight,
            bias,
            (stride_height, stride_width),
            (padding_height, padding_width),
            (dilation_height, dilation_width),
            groups,
        )

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        return {"TFLOPS": _tflops(inputs, CONV2D_DIMENSIONS, ms)}


class Conv3dLayerBaseline(Baseline):
    """vLLM's Conv3dLayer.forward_native on a layer of the call's configuration holding its weight and
    bias: the method vLLM's forward runs on ROCm under its default compilation settings.
    """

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
        return _forward_native(
            "Conv3dLayer",
            x,
            weight,
            bias,
            (stride_time, stride_height, stride_width),
            (padding_time, padding_height, padding_width),
            (dilation_time, dilation_height, dilation_width),
            groups,
        )

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        return {"TFLOPS": _tflops(inputs, CONV3D_DIMENSIONS, ms)}


def _forward_native(
    class_name: str,
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    strides: tuple[int, ...],
    paddings: tuple[int, ...],
    dilations: tuple[int, ...],
    groups: int,
) -> torch.Tensor:
    layer, forward_native = _vllm_conv_layer(
        class_name,
        x.shape[1],
        tuple(weight.shape),
        weight.dtype,
        bias is not None,
        strides,
        paddings,
        dilations,
        groups,
    )
    # the layer is one for every call of its configuration, the weight and bias a call's own
    layer.weight.data = weight
    if bias is not None:
        layer.bias.data = bias
    return forward_native(layer, x)


def output_spatial_shape(call: dict[str, Any], dimensions: tuple[str, ...]) -> list[int]:
    """The sizes of out along each spatial dimension, as torch's convolution computes them."""
    x, weight = call["x"], call["weight"]
    return [
        (size + 2 * call[f"padding_{dimension}"] - call[f"dilation_{dimension}"] * (kernel - 1) - 1)
        // call[f"stride_{dimension}"]
        + 1
        for dimension, size, kernel in zip(dimensions, x.shape[2:], weight.shape[2:], strict=True)
    ]


def _tflops(inputs: dict[str, Any], dimensions: tuple[str, ...], ms: float) -> float:
    """Two for each multiply-add: every element of out sums group_in_channels times the kernel's size."""
    positions = math.prod(output_spatial_shape(inputs, dimensions))
    return 2 * inputs["x"].shape[0] * positions * inputs["weight"].numel() / ms / 1e9


@functools.cache
def _vllm_conv_layer(
    class_name: str,
    in_channels: int,
    weight_shape: tuple[int, ...],
    dtype: torch.dtype,
    bias: bool,
    strides: tuple[int, ...],
    paddings: tuple[int, ...],
    dilations: tuple[int, ...],
    groups: int,
) -> tuple[Any, Any]:
    """A layer of vLLM's class_name in vllm.model_executor.layers.conv, and vLLM's forward_native of the
    class, which runs vLLM's own code on the layer also where AKLR's plugin has vLLM build its subclass. It
    is built under a default config.
    """
    # on use: AKLR also loads without vLLM
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers import conv

    layer_class = getattr(conv, class_name)
    with set_current_vllm_config(VllmConfig()):
        layer = layer_class(
            in_channels,
            weight_shape[0],
            kernel_size=weight_shape[2:],
            stride=strides,
            padding=paddings,
            dilation=dilations,
            groups=groups,
            bias=bias,
            params_dtype=dtype,
        )
    return layer, layer_class.forward_native
