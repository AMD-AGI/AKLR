# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from types import SimpleNamespace

import torch

from aklr.core.operator import Baseline


class PatchBaseline(Baseline):
    """Run vLLM's original ROCm implementation with the processor's precomputed buffers."""

    layout = "pcl"

    def run(
        self, pixel_values: torch.Tensor, visual_dtype: torch.dtype, weight: torch.Tensor, bias: torch.Tensor
    ) -> torch.Tensor:
        from vllm.model_executor.layers.fusion.mm_input_norm import FusedMMInputNorm

        layer = SimpleNamespace(layout=self.layout, channel=weight.numel(), weight=weight, bias=bias)
        layer._unpack_2d = FusedMMInputNorm._unpack_2d
        layer._patch_size = FusedMMInputNorm._patch_size.__get__(layer)
        layer._unpack = FusedMMInputNorm._unpack.__get__(layer)
        return FusedMMInputNorm.forward_cuda(layer, pixel_values, visual_dtype)


class ImageBaseline(PatchBaseline):
    """Use vLLM's channel-first layout."""

    layout = "bchw"
