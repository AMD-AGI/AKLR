# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.operator import Criterion, Reference
from aklr.core.operator.criteria import BF16_TOLERANCE, FP16_TOLERANCE, FP32_TOLERANCE

FLOAT_TOLERANCES: dict[torch.dtype, Criterion] = {
    torch.bfloat16: BF16_TOLERANCE,
    torch.float16: FP16_TOLERANCE,
    torch.float32: FP32_TOLERANCE,
}


class RMSNormReference(Reference):
    """RMSNorm in float32, with x + residual rounded to x's dtype for residual_out."""

    criteria = {"out": FLOAT_TOLERANCES, "residual_out": FLOAT_TOLERANCES}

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
