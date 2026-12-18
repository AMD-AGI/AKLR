# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch
from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear

from aklr.core.runtime import dispatcher
from aklr.plugins.vllm.pluggable_layers import vllm_pluggable_layer
from aklr.plugins.vllm.pluggable_layers.gate_linear import operator


@vllm_pluggable_layer(
    target="vllm.model_executor.layers.fused_moe.router.gate_linear.GateLinear", version="==0.35.0"
)
class AklrGateLinear(GateLinear):  # type: ignore[misc]  # vLLM's class, not installed where lint runs
    """vLLM's GateLinear with its forward served by AKLR: the kernel picked for a call, else vLLM's own."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._dispatch = dispatcher(
            operator.GateLinear,
            fallback=lambda x, weight, bias, out_dtype, return_bias: GateLinear.forward(self, x),
        )

    def forward(self, x: torch.Tensor) -> Any:
        # a layer with a quantized weight has no weight: None, which the operator does not take
        return self._dispatch(x, getattr(self, "weight", None), self.bias, self.out_dtype, self.return_bias)
