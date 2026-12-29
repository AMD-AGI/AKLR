# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch
from vllm.model_executor.layers.quantization.input_quant_fp8 import QuantFP8

from aklr.core.runtime import select
from aklr.plugins.vllm.custom_ops import vllm_custom_op
from aklr.plugins.vllm.custom_ops.input_quant_fp8 import operator


@vllm_custom_op(target="vllm.model_executor.layers.quantization.input_quant_fp8.QuantFP8", version="==0.35.0")
class AklrQuantFP8(QuantFP8):  # type: ignore[misc]  # vLLM's class, not installed where lint runs
    """vLLM's QuantFP8 with its forward served by AKLR: the kernel picked for a call, else vLLM's own."""

    # It picks with select, not dispatcher: a static object's forward returns its scale argument itself, which
    # a torch custom op may not return, and vLLM's fusion passes match aiter's quant ops by name. Compiled
    # code then runs vLLM's own forward.

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)

        def dispatch(*call: Any) -> Any:
            choice = select(operator.QuantFP8, call, {})
            if choice is not None:
                return choice.run(*call)
            x, *_settings, use_triton, scale, scale_ub = call
            return QuantFP8.forward(self, x, scale, scale_ub, use_triton)

        self._dispatch = dispatch

    def forward(
        self,
        x: torch.Tensor,
        scale: torch.Tensor | None = None,
        scale_ub: torch.Tensor | None = None,
        use_triton: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self._dispatch(
            x,
            self.static,
            self.group_shape.row,
            self.group_shape.col,
            self.column_major_scales,
            self.tma_aligned_scales,
            self.use_ue8m0,
            self.use_deep_gemm_supported,
            self.use_aiter,
            self.num_token_padding,
            use_triton,
            scale,
            scale_ub,
        )
