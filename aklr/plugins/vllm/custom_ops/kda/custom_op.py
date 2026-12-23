# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch
from vllm.third_party.flash_linear_attention.ops.kda import FusedRMSNormGated

from aklr.core.runtime import dispatcher
from aklr.plugins.vllm.custom_ops import vllm_custom_op
from aklr.plugins.vllm.custom_ops.kda import operator


@vllm_custom_op(
    target="vllm.third_party.flash_linear_attention.ops.kda.FusedRMSNormGated", version="==0.35.0"
)
class AklrFusedRMSNormGated(FusedRMSNormGated):  # type: ignore[misc]  # vLLM is absent at lint time
    """Serve the gated norm of Kimi's KDA output, preserving the native prenorm pair on a miss."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)

        def original(
            x: torch.Tensor,
            g: torch.Tensor,
            eps: float,
            activation: str,
            weight: torch.Tensor | None,
            residual: torch.Tensor | None,
            prenorm: bool,
            residual_in_fp32: bool,
        ) -> Any:
            return FusedRMSNormGated.forward(self, x, g, residual, prenorm, residual_in_fp32)

        self._dispatch = dispatcher(operator.FusedRMSNormGated, fallback=original)

    def forward(
        self,
        x: torch.Tensor,
        g: torch.Tensor,
        residual: torch.Tensor | None = None,
        prenorm: bool = False,
        residual_in_fp32: bool = False,
    ) -> Any:
        result = self._dispatch(
            x, g, self.eps, self.activation, self.weight, residual, prenorm, residual_in_fp32
        )
        if not prenorm and isinstance(result, tuple):
            return result[0]
        return result
