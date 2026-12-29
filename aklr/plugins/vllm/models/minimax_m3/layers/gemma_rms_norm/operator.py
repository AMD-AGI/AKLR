# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Initializer, Operator, Scalar, Tensor
from aklr.plugins.vllm.models.minimax_m3.layers.gemma_rms_norm.baseline import GemmaRMSNormBaseline
from aklr.plugins.vllm.models.minimax_m3.layers.gemma_rms_norm.reference import GemmaRMSNormReference

m = Axis(name="m", description="tokens")
hidden = Axis(name="hidden", description="the normalized size: hidden_size")


class GemmaRMSNorm(Operator):
    """The forward of vLLM's MiniMAXGemmaRMSNorm on ROCm, with or without its fused residual add."""

    name = "vllm.minimax_m3_gemma_rms_norm@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "The forward of MiniMax-M3's MiniMAXGemmaRMSNorm (vllm/models/minimax_m3/amd/model.py) on a"
            " row a token, vLLM's Triton gemma_rmsnorm and gemma_fused_add_rmsnorm. Without residual, out"
            " normalizes x. With residual, residual_out = x + residual in bf16, and out normalizes the"
            " float32 sum before that rounding. A row s becomes s / sqrt(mean(s * s) + variance_epsilon)"
            " * (1 + weight) in float32, then bf16. x and residual are left unchanged; the outputs are new"
            " tensors"
        ),
        inputs={
            "x": Tensor(shape=(m, hidden), dtypes=(torch.bfloat16,), description="the hidden states"),
            "residual": Tensor(
                shape=(m, hidden),
                dtypes=(torch.bfloat16,),
                description="the residual stream added before the norm; None for a norm alone",
                optional=True,
            ),
            "weight": Tensor(
                shape=(hidden,), dtypes=(torch.bfloat16,), description="the layer's weight, w in 1 + w"
            ),
            "variance_epsilon": Scalar(type=float, description="the layer's variance_epsilon"),
        },
        outputs={
            "out": Tensor(
                shape=(m, hidden), dtypes=(torch.bfloat16,), description="the normalized rows", mutable=True
            ),
            "residual_out": Tensor(
                shape=(m, hidden),
                dtypes=(torch.bfloat16,),
                description="x + residual in bf16; None without residual",
                optional=True,
                mutable=True,
            ),
        },
    )

    reference = GemmaRMSNormReference
    baseline = GemmaRMSNormBaseline
    initializer = Initializer

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        """The residual sum is returned only for a fused add."""
        outputs = {"out": torch.empty_like(call["x"], device="meta")}
        if call["residual"] is not None:
            outputs["residual_out"] = torch.empty_like(call["x"], device="meta")
        return outputs
