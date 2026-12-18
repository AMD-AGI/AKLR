# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch
from sglang.srt.layers.activation import SiluAndMul

from aklr.core.runtime import dispatcher
from aklr.plugins.sglang.layers import sgl_layer
from aklr.plugins.sglang.layers.activation import operator


@sgl_layer(target="sglang.srt.layers.activation.SiluAndMul", version="==1.0.0")
class AklrSiluAndMul(SiluAndMul):  # type: ignore[misc]  # sglang's class, not installed where lint runs
    """sglang's SiluAndMul with its forward_cuda, which its forward runs on AMD GPUs, served by AKLR: the
    kernel picked for a call, else sglang's own.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # sglang's own by super(): once this class is in the place of sglang's, SiluAndMul names it here too
        self._dispatch = dispatcher(operator.SiluAndMul, fallback=super().forward_cuda)

    def forward_cuda(self, x: torch.Tensor) -> torch.Tensor:
        return self._dispatch(x)
