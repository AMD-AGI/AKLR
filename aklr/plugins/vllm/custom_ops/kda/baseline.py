# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import functools
from typing import Any

import torch

from aklr.core.operator import Baseline


@functools.cache
def _layer(width: int, eps: float, activation: str, affine: bool) -> tuple[Any, Any]:
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.third_party.flash_linear_attention.ops.kda import FusedRMSNormGated

    with set_current_vllm_config(VllmConfig()):
        layer = FusedRMSNormGated(width, affine, eps, activation, dtype=torch.bfloat16)
        return layer, FusedRMSNormGated.forward


class GatedNormBaseline(Baseline):
    """Run the original KDA normalization on the call's own scale and inputs."""

    def run(
        self,
        x: torch.Tensor,
        g: torch.Tensor,
        eps: float,
        activation: str,
        weight: torch.Tensor | None,
        residual: torch.Tensor | None,
        prenorm: bool,
        residual_in_fp32: bool,
    ) -> torch.Tensor:
        layer, forward = _layer(x.shape[-1], eps, activation, weight is not None)
        if weight is not None:
            layer.weight.data = weight
        return forward(layer, x, g, residual, prenorm, residual_in_fp32)
