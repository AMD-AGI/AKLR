# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import functools
from typing import Any

import torch

from aklr.core.operator import Baseline


class SiluAndMulBaseline(Baseline):
    """The forward_cuda of sglang's SiluAndMul, sgl_kernel's silu_and_mul: what the forward of the class
    runs on AMD GPUs in a server left at sglang's defaults for it.
    """

    def run(self, x: torch.Tensor) -> torch.Tensor:
        activation, forward_cuda = _sglang_silu_and_mul()
        return forward_cuda(activation, x)

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """GB/s read and written: x, and out, half its size."""
        return {"GB/s": 1.5 * inputs["x"].nbytes / ms / 1e6}


@functools.cache
def _sglang_silu_and_mul() -> tuple[Any, Any]:
    """An object of sglang's SiluAndMul and the class's forward_cuda. The class is sglang's own also where
    a plugin has put a subclass in its place: the one its module defines.
    """
    from sglang.srt.layers import activation  # on use: AKLR also loads without sglang

    own = next(cls for cls in activation.SiluAndMul.__mro__ if cls.__module__ == activation.__name__)
    return own(), own.forward_cuda
