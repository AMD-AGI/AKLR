# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.vllm.custom_ops.conv.baseline import (
    CONV2D_DIMENSIONS,
    CONV3D_DIMENSIONS,
    Conv2dLayerBaseline,
    Conv3dLayerBaseline,
    output_spatial_shape,
)
from aklr.plugins.vllm.custom_ops.conv.initializer import ConvLayerInitializer
from aklr.plugins.vllm.custom_ops.conv.reference import Conv2dLayerReference, Conv3dLayerReference

batch = Axis(name="batch", description="inputs convolved at once, such as an image's patches")
in_channels = Axis(name="in_channels", description="channels of x")
out_channels = Axis(name="out_channels", description="channels of out: the layer's out_channels")
group_in_channels = Axis(
    name="group_in_channels", description="channels of x a group reads: in_channels / groups"
)
time = Axis(name="time", description="frames of x")
height = Axis(name="height", description="rows of x")
width = Axis(name="width", description="columns of x")
kernel_time = Axis(name="kernel_time", description="frames of the kernel")
kernel_height = Axis(name="kernel_height", description="rows of the kernel")
kernel_width = Axis(name="kernel_width", description="columns of the kernel")
out_time = Axis(name="out_time", description="frames of out")
out_height = Axis(name="out_height", description="rows of out")
out_width = Axis(name="out_width", description="columns of out")


def _layer_scalars(dimensions: tuple[str, ...]) -> dict[str, Scalar]:
    """The layer's stride, padding and dilation, an int per spatial dimension, and its groups."""
    scalars = {
        f"{setting}_{dimension}": Scalar(
            type=int, description=f"the layer's {setting} along {dimension}: an element of self.{setting}"
        )
        for setting in ("stride", "padding", "dilation")
        for dimension in dimensions
    }
    return scalars | {"groups": Scalar(type=int, description="the layer's groups")}


def _supports(call: dict[str, Any], dimensions: tuple[str, ...]) -> bool:
    """Whether the call is a convolution torch accepts, and one vLLM's methods compute as written."""
    # Where kernel_size equals stride, padding is zero and groups is 1, forward_native, and Conv3dLayer's
    # forward_cuda, multiply patches by the weight and ignore dilation. Such a call with a dilation other than
    # 1 is left to vLLM.
    x, weight, bias, groups = call["x"], call["weight"], call["bias"], call["groups"]
    strides = [call[f"stride_{dimension}"] for dimension in dimensions]
    paddings = [call[f"padding_{dimension}"] for dimension in dimensions]
    dilations = [call[f"dilation_{dimension}"] for dimension in dimensions]
    kernel = list(weight.shape[2:])
    patch_matmul = kernel == strides and not any(paddings) and groups == 1
    return (
        weight.dtype == x.dtype
        and (bias is None or bias.dtype == x.dtype)
        and groups >= 1
        and x.shape[1] == groups * weight.shape[1]
        and weight.shape[0] % groups == 0
        and min(strides) >= 1
        and min(dilations) >= 1
        and min(paddings) >= 0
        and min(output_spatial_shape(call, dimensions)) >= 1
        and not (patch_matmul and max(dilations) != 1)
    )


def _infer_outputs(call: dict[str, Any], dimensions: tuple[str, ...]) -> dict[str, torch.Tensor]:
    shape = (call["x"].shape[0], call["weight"].shape[0], *output_spatial_shape(call, dimensions))
    return {"out": torch.empty(shape, dtype=call["x"].dtype, device="meta")}


class Conv2dLayer(Operator):
    """vLLM's Conv2dLayer, a 2D convolution, such as the patch embedding of a vision encoder."""

    name = "vllm.conv2d@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "out = conv2d(x, weight, bias, stride, padding, dilation, groups) with zero padding: vLLM's"
            " Conv2dLayer.forward_native and forward_cuda. x is their argument, the rest what the layer"
            " holds; its stride, padding and dilation tuples are passed an element at a time. padding_mode"
            " is not an input: neither method reads it. Where kernel_size equals stride, padding is zero,"
            " groups is 1 and dilation is not 1, forward_native ignores dilation; such calls are not taken"
        ),
        inputs={
            "x": Tensor(
                shape=(batch, in_channels, height, width),
                dtypes=(torch.bfloat16, torch.float16, torch.float32),
                description="the input",
            ),
            "weight": Tensor(
                shape=(out_channels, group_in_channels, kernel_height, kernel_width),
                dtypes=(torch.bfloat16, torch.float16, torch.float32),
                description="the layer's weight, of x's dtype",
            ),
            **_layer_scalars(CONV2D_DIMENSIONS),
            "bias": Tensor(
                shape=(out_channels,),
                dtypes=(torch.bfloat16, torch.float16, torch.float32),
                description="the layer's bias, of x's dtype; None for a layer without one",
                optional=True,
            ),
        },
        outputs={
            "out": Tensor(
                shape=(batch, out_channels, out_height, out_width),
                dtypes=(torch.bfloat16, torch.float16, torch.float32),
                description="the convolution, of x's dtype",
                mutable=True,
            ),
        },
    )

    reference = Conv2dLayerReference
    baseline = Conv2dLayerBaseline
    initializer = ConvLayerInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, and as _supports says."""
        return super().supports(call) and _supports(call, CONV2D_DIMENSIONS)

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        return _infer_outputs(call, CONV2D_DIMENSIONS)


class Conv3dLayer(Operator):
    """vLLM's Conv3dLayer, a 3D convolution, such as the patch embedding of a video encoder."""

    name = "vllm.conv3d@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "out = conv3d(x, weight, bias, stride, padding, dilation, groups) with zero padding: vLLM's"
            " Conv3dLayer.forward_native and forward_cuda. x is their argument, the rest what the layer"
            " holds; its stride, padding and dilation tuples are passed an element at a time. padding_mode"
            " is not an input: neither method reads it. Where kernel_size equals stride, padding is zero,"
            " groups is 1 and dilation is not 1, both methods ignore dilation; such calls are not taken"
        ),
        inputs={
            "x": Tensor(
                shape=(batch, in_channels, time, height, width),
                dtypes=(torch.bfloat16, torch.float16, torch.float32),
                description="the input",
            ),
            "weight": Tensor(
                shape=(out_channels, group_in_channels, kernel_time, kernel_height, kernel_width),
                dtypes=(torch.bfloat16, torch.float16, torch.float32),
                description="the layer's weight, of x's dtype",
            ),
            **_layer_scalars(CONV3D_DIMENSIONS),
            "bias": Tensor(
                shape=(out_channels,),
                dtypes=(torch.bfloat16, torch.float16, torch.float32),
                description="the layer's bias, of x's dtype; None for a layer without one",
                optional=True,
            ),
        },
        outputs={
            "out": Tensor(
                shape=(batch, out_channels, out_time, out_height, out_width),
                dtypes=(torch.bfloat16, torch.float16, torch.float32),
                description="the convolution, of x's dtype",
                mutable=True,
            ),
        },
    )

    reference = Conv3dLayerReference
    baseline = Conv3dLayerBaseline
    initializer = ConvLayerInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, and as _supports says."""
        return super().supports(call) and _supports(call, CONV3D_DIMENSIONS)

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        return _infer_outputs(call, CONV3D_DIMENSIONS)
