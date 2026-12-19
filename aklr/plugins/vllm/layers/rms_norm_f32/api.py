# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import torch

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.vllm.hook import vllm_route
from aklr.plugins.vllm.layers.rms_norm_f32.contract import RMS_NORM_F32

__all__ = ["rms_norm_f32"]

_RMSNORM = "vllm.model_executor.layers.layernorm.RMSNorm"
# the ROCm nightly 44d15cc4 with Ergo's AMD path (vllm/vllm-openai-rocm:amazon-fmr-ergo-36a9c105)
_VERSIONS = ("0.35.0rc1.dev928",)


@api(RMS_NORM_F32)
def rms_norm_f32(x, weight, eps, out=None): ...


@vllm_route(f"{_RMSNORM}.forward_cuda", f"{_RMSNORM}.forward_native", versions=_VERSIONS)
def _forward_native(self, x, residual=None):
    """An fp32 RMSNorm of 2-D rows with an fp32 weight and no residual as one op call; any other is vLLM's."""
    if (
        residual is not None
        or not self.pass_weight
        or self.variance_size_override is not None
        or x.dtype != torch.float32
        or self.weight.dtype != torch.float32
        or x.dim() != 2
    ):
        return FallbackReason.OUT_OF_CONTRACT
    return rms_norm_f32(x, self.weight.data, self.variance_epsilon)
