# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The Gemma RMS norm of MiniMax-M3, AKLR's in the place of vLLM's MiniMAXGemmaRMSNorm."""

import torch
from vllm import envs
from vllm.models.minimax_m3.amd.model import MiniMAXGemmaRMSNorm as VllmGemmaRMSNorm

from aklr.core.runtime import dispatcher
from aklr.plugins.vllm.models.minimax_m3.layers.gemma_rms_norm import operator


class MiniMAXGemmaRMSNorm(VllmGemmaRMSNorm):  # type: ignore[misc]  # vLLM is optional
    """vLLM's MiniMAXGemmaRMSNorm with forward served by AKLR."""

    # MonoLayerWeights.from_layer checks both layer norms by class name, so the class keeps vLLM's name.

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
