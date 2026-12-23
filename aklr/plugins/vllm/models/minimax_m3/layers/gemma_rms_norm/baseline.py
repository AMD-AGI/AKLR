# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from types import SimpleNamespace
from typing import Any

import torch

from aklr.core.operator import Baseline


class GemmaRMSNormBaseline(Baseline):
    """vLLM's MiniMAXGemmaRMSNorm.forward on ROCm, its Triton norm, with or without the residual add."""

    def run(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None,
        weight: torch.Tensor,
        variance_epsilon: float,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        # on use: AKLR also loads without vLLM
        from vllm.models.minimax_m3.amd.model import MiniMAXGemmaRMSNorm

        layer = SimpleNamespace(weight=weight, variance_epsilon=variance_epsilon)
        return MiniMAXGemmaRMSNorm.forward(layer, x, residual)

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """GB/s read and written: x, weight and out, and residual and residual_out when given."""
        tensors = 2 if inputs["residual"] is None else 4
        return {"GB/s": (tensors * inputs["x"].nbytes + inputs["weight"].nbytes) / ms / 1e6}
