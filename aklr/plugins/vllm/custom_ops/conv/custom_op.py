# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from collections.abc import Callable
from typing import Any

import torch
from vllm.model_executor.layers.conv import Conv2dLayer, Conv3dLayer

from aklr.core.operator import Operator
from aklr.core.runtime import select
from aklr.plugins.vllm.custom_ops import vllm_custom_op
from aklr.plugins.vllm.custom_ops.conv import operator


def _conv_dispatch(
    op: type[Operator], original: Callable[[torch.Tensor], torch.Tensor]
) -> Callable[..., torch.Tensor]:
    """Keep native strides under compilation, including the permuted linear path."""

    # dispatcher's fake output is contiguous. Tracing the original method preserves the
    # layout chosen by vLLM for the actual input and convolution parameters.
    def dispatch(x: torch.Tensor, *held: Any) -> torch.Tensor:
        args = (x, *held)
        choice = select(op, args, {})
        if choice is None:
            return original(x)
        return choice.run(*args)

    return dispatch


@vllm_custom_op(target="vllm.model_executor.layers.conv.Conv2dLayer", version="==0.35.0")
class AklrConv2dLayer(Conv2dLayer):  # type: ignore[misc]  # vLLM's class, not installed where lint runs
    """vLLM's Conv2dLayer with forward_native and forward_cuda served by AKLR: the kernel picked for a call,
    else vLLM's own method. forward runs forward_native on ROCm under vLLM's default compilation settings,
    and forward_hip, which runs forward_cuda, where conv2d is enabled. Kimi-K3's vision tower calls
    forward_native itself.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._dispatch_native = _conv_dispatch(operator.Conv2dLayer, super().forward_native)
        self._dispatch_cuda = _conv_dispatch(operator.Conv2dLayer, super().forward_cuda)

    def forward_native(self, x: torch.Tensor) -> torch.Tensor:
        return self._dispatch_native(
            x, self.weight, *self.stride, *self.padding, *self.dilation, self.groups, self.bias
        )

    def forward_cuda(self, x: torch.Tensor) -> torch.Tensor:
        return self._dispatch_cuda(
            x, self.weight, *self.stride, *self.padding, *self.dilation, self.groups, self.bias
        )


@vllm_custom_op(target="vllm.model_executor.layers.conv.Conv3dLayer", version="==0.35.0")
class AklrConv3dLayer(Conv3dLayer):  # type: ignore[misc]  # vLLM's class, not installed where lint runs
    """vLLM's Conv3dLayer with forward_native and forward_cuda served by AKLR: the kernel picked for a call,
    else vLLM's own method. forward runs forward_native on ROCm under vLLM's default compilation settings,
    and forward_hip, which runs forward_cuda, where conv3d is enabled.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._dispatch_native = _conv_dispatch(operator.Conv3dLayer, super().forward_native)
        self._dispatch_cuda = _conv_dispatch(operator.Conv3dLayer, super().forward_cuda)

    def forward_native(self, x: torch.Tensor) -> torch.Tensor:
        return self._dispatch_native(
            x, self.weight, *self.stride, *self.padding, *self.dilation, self.groups, self.bias
        )

    def forward_cuda(self, x: torch.Tensor) -> torch.Tensor:
        return self._dispatch_cuda(
            x, self.weight, *self.stride, *self.padding, *self.dilation, self.groups, self.bias
        )
