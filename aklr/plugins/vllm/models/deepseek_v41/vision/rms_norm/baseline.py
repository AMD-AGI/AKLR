# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import functools
from typing import Any

import torch

from aklr.core.operator import Baseline


class DeepseekV41VisionRMSNormBaseline(Baseline):
    """vLLM's DeepseekV4RMSNorm.forward on a norm of the call's dim and eps holding its weight."""

    def run(self, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        norm, forward = _vllm_norm(weight.shape[0], eps)
        norm.weight.data = weight  # the norm is one for every call of its sizes, the weight a call's own
        return forward(norm, x)

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """x read and out written."""
        return {"GB/s": 2 * inputs["x"].nbytes / ms / 1e6}


@functools.cache
def _vllm_norm(dim: int, eps: float) -> tuple[Any, Any]:
    """A norm of vLLM's DeepseekV4RMSNorm, and its forward, which runs vLLM's own code on it also where
    AKLR's plugin has vLLM build AKLR's class in a model.
    """
    from vllm.models.deepseek_v4.common.vision import (
        DeepseekV4RMSNorm,
    )  # on use: AKLR also loads without vLLM

    return DeepseekV4RMSNorm(dim, eps).to(torch.get_default_device()), DeepseekV4RMSNorm.forward
