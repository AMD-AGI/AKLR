# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch
from vllm.model_executor.layers.activation import SiluAndMul

from aklr.core.runtime import dispatcher
from aklr.plugins.vllm.custom_ops import vllm_custom_op
from aklr.plugins.vllm.custom_ops.activation import operator


@vllm_custom_op(target="vllm.model_executor.layers.activation.SiluAndMul", version="==0.35.0")
class AklrSiluAndMul(SiluAndMul):  # type: ignore[misc]  # vLLM's class, not installed where lint runs
    """vLLM's SiluAndMul with its forward served by AKLR: the kernel picked for a call, else vLLM's own."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._dispatch = dispatcher(operator.SiluAndMul, fallback=super().forward)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._dispatch(x)
