# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The Gemma RMS norm of MiniMax-M3, AKLR's in the place of vLLM's MiniMAXGemmaRMSNorm: a decoder layer's
input and post-attention norms, the backbone's final norm, the MTP layer's norms and the DSpark draft's
layer, context and final norms.
"""

import torch
from vllm import envs
from vllm.models.minimax_m3.amd.model import MiniMAXGemmaRMSNorm as VllmGemmaRMSNorm

from aklr.core.runtime import dispatcher
from aklr.plugins.vllm.models.minimax_m3.layers.gemma_rms_norm import operator


class MiniMAXGemmaRMSNorm(VllmGemmaRMSNorm):  # type: ignore[misc]  # vLLM is optional
    """vLLM's MiniMAXGemmaRMSNorm with forward served by AKLR: the kernel picked for a call, else vLLM's own.
    vLLM's fused MXFP8 and all-reduce paths read its weight and do not call forward.
    MonoLayerWeights.from_layer checks both layer norms by class name during specialized decode setup.
    """

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__(hidden_size, eps)

        def native(
            x: torch.Tensor, residual: torch.Tensor | None, weight: torch.Tensor, variance_epsilon: float
        ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
            return VllmGemmaRMSNorm.forward(self, x, residual)

        self._dispatch = dispatcher(operator.GemmaRMSNorm, fallback=native)

    def forward(
        self, x: torch.Tensor, residual: torch.Tensor | None = None
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if envs.VLLM_BATCH_INVARIANT:
            return super().forward(x, residual)  # type: ignore[no-any-return]  # vLLM's
        result = self._dispatch(x, residual, self.weight, self.variance_epsilon)
        if residual is None and isinstance(result, tuple):
            return result[0]
        return result
