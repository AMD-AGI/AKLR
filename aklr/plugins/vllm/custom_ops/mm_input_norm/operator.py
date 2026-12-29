# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.vllm.custom_ops.mm_input_norm.baseline import ImageBaseline, PatchBaseline
from aklr.plugins.vllm.custom_ops.mm_input_norm.initializer import PixelInitializer
from aklr.plugins.vllm.custom_ops.mm_input_norm.reference import PixelReference

channels = Axis(name="channels", description="image channels")
patches = Axis(name="patches", description="patch count")
packed = Axis(name="packed", description="channels times elements per patch channel")
batch = Axis(name="batch", description="number of images")
height = Axis(name="height", description="image height")
width = Axis(name="width", description="image width")


def _definition(shape: tuple[Axis, ...]) -> Definition:
    return Definition(
        description="Normalize every pixel by its channel's affine transform in float32 and cast.",
        inputs={
            "pixel_values": Tensor(
                shape=shape,
                dtypes=(torch.uint8, *(torch.bfloat16, torch.float16, torch.float32)),
                description="image data",
            ),
            "visual_dtype": Scalar(
                type=torch.dtype,
                values=(torch.bfloat16, torch.float16, torch.float32),
                description="vision encoder dtype",
            ),
            "weight": Tensor(shape=(channels,), dtypes=(torch.float32,), description="rescale factor / std"),
            "bias": Tensor(shape=(channels,), dtypes=(torch.float32,), description="negative mean / std"),
        },
        outputs={
            "out": Tensor(
                shape=shape,
                dtypes=(torch.bfloat16, torch.float16, torch.float32),
                description="normalized pixels",
                mutable=True,
            ),
        },
    )


class PatchNorm(Operator):
    """Normalize patches laid out as flattened channel-major rows."""

    name = "vllm.mm_input_norm_pcl@1"
    requires = {"vllm": "==0.35.0"}
    definition = _definition((patches, packed))
    reference = PixelReference
    baseline = PatchBaseline
    initializer = PixelInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        if not super().supports(call):
            return False
        count = call["weight"].numel()
        return count > 0 and call["pixel_values"].shape[1] % count == 0

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        return {"out": torch.empty(call["pixel_values"].shape, dtype=call["visual_dtype"], device="meta")}


class ImageNorm(Operator):
    """Normalize channel-first image batches."""

    name = "vllm.mm_input_norm_bchw@1"
    requires = {"vllm": "==0.35.0"}
    definition = _definition((batch, channels, height, width))
    reference = PixelReference
    baseline = ImageBaseline
    initializer = PixelInitializer

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        return {"out": torch.empty(call["pixel_values"].shape, dtype=call["visual_dtype"], device="meta")}
