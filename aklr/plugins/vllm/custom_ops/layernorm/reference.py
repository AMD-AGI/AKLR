# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Correctness, Criterion, Reference, ToleranceCriterion
from aklr.core.operator.criteria import BF16_TOLERANCE, FP16_TOLERANCE, FP32_TOLERANCE

FLOAT_TOLERANCES: dict[torch.dtype, Criterion] = {
    torch.bfloat16: BF16_TOLERANCE,
    torch.float16: FP16_TOLERANCE,
    torch.float32: FP32_TOLERANCE,
}
# vLLM v0.35.0's tests/kernels/core/test_layernorm.py, run on ROCm by .buildkite/test-amd.yaml L1180:
# test_rms_norm holds both outputs of the weighted norm to 0.01 in every dtype (L75-L78), and
# test_rms_norm_weightless the weightless one to rms_norm's IR tolerances (L115-L120): the defaults of
# vllm/ir/tolerances.py L12 with float16 overridden in vllm/ir/ops/layernorm.py L40.
WEIGHTED_RMS_NORM_TOLERANCES: dict[torch.dtype, Criterion] = dict.fromkeys(
    FLOAT_TOLERANCES, ToleranceCriterion(atol=1e-2, rtol=1e-2)
)
WEIGHTLESS_RMS_NORM_TOLERANCES: dict[torch.dtype, Criterion] = {
    torch.bfloat16: ToleranceCriterion(atol=1e-3, rtol=1.6e-2),
    torch.float16: ToleranceCriterion(atol=1e-2, rtol=2e-3),
    torch.float32: ToleranceCriterion(atol=1e-5, rtol=1.3e-6),
}


class RMSNormReference(Reference):
    """RMSNorm in float32, with x + residual rounded to x's dtype for residual_out."""

    criteria = {"out": WEIGHTED_RMS_NORM_TOLERANCES, "residual_out": WEIGHTED_RMS_NORM_TOLERANCES}

    def check(self, actual: dict[str, Any], expected: dict[str, Any]) -> Correctness:
        """As Reference's, with test_layernorm.py's criteria of the weighted or weightless call."""
        uses_weight = expected["pass_weight"] if expected["residual"] is None else expected["pass_weight_add"]
        by_dtype = WEIGHTED_RMS_NORM_TOLERANCES if uses_weight else WEIGHTLESS_RMS_NORM_TOLERANCES
        checker = type(self)()
        checker.criteria = {"out": by_dtype, "residual_out": by_dtype}
        return Reference.check(checker, actual, expected)

    def run(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None,
        weight: torch.Tensor,
        variance_epsilon: float,
        variance_size_override: int | None,
        pass_weight: bool,
        pass_weight_add: bool,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        hidden_states = x.float()
        uses_weight = pass_weight
        residual_out = None
        if residual is not None:
            hidden_states = hidden_states + residual.float()
            residual_out = hidden_states.to(x.dtype)
            uses_weight = pass_weight_add
        variance_input = hidden_states[:, :variance_size_override]
        variance = variance_input.square().mean(dim=-1, keepdim=True)
        normalized = hidden_states * torch.rsqrt(variance + variance_epsilon)
        if uses_weight:
            normalized = normalized.to(weight.dtype) * weight
        out = normalized.to(x.dtype)
        return out if residual_out is None else (out, residual_out)


class GemmaRMSNormReference(Reference):
    """GemmaRMSNorm in float32, with x + residual rounded to x's dtype for residual_out."""

    criteria = {"out": FLOAT_TOLERANCES, "residual_out": FLOAT_TOLERANCES}

    def run(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None,
        weight: torch.Tensor,
        variance_epsilon: float,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        hidden_states = x.float()
        residual_out = None
        if residual is not None:
            hidden_states = hidden_states + residual.float()
            residual_out = hidden_states.to(x.dtype)
        variance = hidden_states.square().mean(dim=-1, keepdim=True)
        normalized = hidden_states * torch.rsqrt(variance + variance_epsilon)
        out = (normalized * (weight.float() + 1.0)).to(x.dtype)
        return out if residual_out is None else (out, residual_out)


class LayerNormReference(Reference):
    """LayerNorm in float32, rounded once to x's dtype."""

    criteria = {"out": FLOAT_TOLERANCES}

    def run(
        self, x: torch.Tensor, weight: torch.Tensor, eps: float, bias: torch.Tensor | None = None
    ) -> torch.Tensor:
        hidden_states = x.float()
        mean = hidden_states.mean(dim=-1, keepdim=True)
        centered = hidden_states - mean
        variance = centered.square().mean(dim=-1, keepdim=True)
        out = centered * torch.rsqrt(variance + eps) * weight.float()
        if bias is not None:
            out = out + bias.float()
        return out.to(x.dtype)


class RMSNormGatedReference(Reference):
    """RMSNormGated in float32, rounded once to x's dtype."""

    criteria = {"out": FLOAT_TOLERANCES}

    def run(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        norm_before_gate: bool,
        activation: str,
        z: torch.Tensor | None = None,
        group_size: int | None = None,
    ) -> torch.Tensor:
        hidden_states = x.float()
        gate = None
        if z is not None:
            gate = (
                torch.sigmoid(z.float()) if activation == "sigmoid" else torch.nn.functional.silu(z.float())
            )
        if gate is not None and not norm_before_gate:
            hidden_states = hidden_states * gate
        size = hidden_states.shape[-1] if group_size is None else group_size
        groups = hidden_states.unflatten(-1, (hidden_states.shape[-1] // size, size))
        variance = groups.square().mean(dim=-1, keepdim=True)
        out = (groups * torch.rsqrt(variance + eps)).flatten(-2) * weight.float()
        if gate is not None and norm_before_gate:
            out = out * gate
        return out.to(x.dtype)
