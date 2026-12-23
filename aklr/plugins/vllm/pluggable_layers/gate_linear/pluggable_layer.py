# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch
from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear

from aklr.core.runtime import select
from aklr.plugins.vllm.pluggable_layers import vllm_pluggable_layer
from aklr.plugins.vllm.pluggable_layers.gate_linear import operator


@vllm_pluggable_layer(
    target="vllm.model_executor.layers.fused_moe.router.gate_linear.GateLinear", version="==0.35.0"
)
class AklrGateLinear(GateLinear):  # type: ignore[misc]  # vLLM's class, not installed where lint runs
    """vLLM's GateLinear with its forward served by AKLR: the kernel picked for a call, else vLLM's own.

    forward asks select for a kernel and runs vLLM's own forward where there is none, as a dispatcher would:
    the operator has an optional output, so a dispatcher has no torch custom op either, and select is None
    while compiling. Only a kernel's result is reshaped into what the layer returns. vLLM's callers unpack
    it, as in `router_logits, _ = self.gate(x)`, and a bare tensor would be split into its rows.
    """

    def forward(self, x: torch.Tensor) -> Any:
        # a layer with a quantized weight has no weight: None, which the operator does not take
        args = (x, getattr(self, "weight", None), self.bias, self.out_dtype, self.return_bias)
        choice = select(operator.GateLinear, args, {})
        if choice is None:
            return GateLinear.forward(self, x)
        output = _kernel_output(choice.run(*args))
        return (output, None) if self.return_bias else output


def _kernel_output(returned: Any) -> torch.Tensor:
    """The output of a kernel, which returns output, (output,) or (output, None) as Evaluation takes them."""
    if isinstance(returned, torch.Tensor):
        return returned
    if (
        not isinstance(returned, tuple)
        or len(returned) not in (1, 2)
        or not isinstance(returned[0], torch.Tensor)
        or (len(returned) == 2 and returned[1] is not None)
    ):
        raise TypeError(f"a gate kernel returned {type(returned).__name__}, not output or (output, None)")
    return returned[0]
