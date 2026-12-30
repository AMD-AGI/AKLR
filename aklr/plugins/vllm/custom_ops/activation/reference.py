# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import math

import torch

from aklr.core.operator import Criterion, Reference
from aklr.core.operator.criteria import (
    BF16_TOLERANCE,
    FP16_TOLERANCE,
    FP32_TOLERANCE,
    ToleranceCriterion,
)

FLOAT_TOLERANCES: dict[torch.dtype, Criterion] = {
    torch.bfloat16: BF16_TOLERANCE,
    torch.float16: FP16_TOLERANCE,
    torch.float32: FP32_TOLERANCE,
}


# test_act_and_mul explicitly uses compile_native=False. The serving path builds SiluAndMul()
# with compilation enabled, fusing SiLU and multiply before the only BF16 store.
class SiluAndMulReference(Reference):
    """out = silu(x[:, :d]) * x[:, d:], computed in float32 and rounded to bf16 once."""

    criteria = {"out": {torch.bfloat16: BF16_TOLERANCE}}

    def run(self, x: torch.Tensor) -> torch.Tensor:
        d = x.shape[1] // 2
        gate, up = x[:, :d].float(), x[:, d:].float()
        return (torch.nn.functional.silu(gate) * up).to(torch.bfloat16)


class FastGeluReference(Reference):
    """out = 0.5 x (1 + tanh(x 0.7978845608 (1 + 0.044715 x x))) in x's dtype."""

    criteria = {"out": FLOAT_TOLERANCES}

    def run(self, x: torch.Tensor) -> torch.Tensor:
        return 0.5 * x * (1.0 + torch.tanh(x * 0.7978845608 * (1.0 + 0.044715 * x * x)))


class FatreluAndMulReference(Reference):
    """out = threshold(x[:, :d], threshold, 0) * x[:, d:] in x's dtype, as vLLM's forward_native rounds it."""

    criteria = {"out": FLOAT_TOLERANCES}

    def run(self, x: torch.Tensor, threshold: float) -> torch.Tensor:
        d = x.shape[1] // 2
        return torch.nn.functional.threshold(x[:, :d], threshold, 0.0) * x[:, d:]


class GeluReference(Reference):
    """out = PyTorch's exact GELU in x's dtype, as vLLM's forward_native computes it."""

    criteria = {"out": FLOAT_TOLERANCES}

    def run(self, x: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.gelu(x, approximate="none")


class GeluTanhReference(Reference):
    """out = 0.5 x (1 + tanh(sqrt(2 / pi) (x + 0.044715 x^3))), computed in float32 and rounded once."""

    criteria = {"out": FLOAT_TOLERANCES}

    def run(self, x: torch.Tensor) -> torch.Tensor:
        value = x.float()
        inner = math.sqrt(2 / math.pi) * (value + 0.044715 * value.pow(3))
        return (0.5 * value * (1 + torch.tanh(inner))).to(x.dtype)


class GeluAndMulReference(Reference):
    """out = PyTorch's exact GELU(x[:, :d]) * x[:, d:] in x's dtype, as vLLM's forward_native rounds it."""

    criteria = {"out": FLOAT_TOLERANCES}

    def run(self, x: torch.Tensor, approximate: str) -> torch.Tensor:
        d = x.shape[1] // 2
        return torch.nn.functional.gelu(x[:, :d], approximate="none") * x[:, d:]


class GeluAndMulSparseReference(Reference):
    """out = GELU(relu(g - (mean(g) + std(g) std_multiplier))) * x[:, d:], g = x[:, :d], in x's dtype."""

    criteria = {"out": FLOAT_TOLERANCES}

    def run(self, x: torch.Tensor, std_multiplier: float, approximate: str) -> torch.Tensor:
        d = x.shape[1] // 2
        gate = x[:, :d]
        mean = torch.mean(gate, dim=-1, keepdim=True)
        std = torch.std(gate, dim=-1, keepdim=True, unbiased=False)
        sparse = torch.nn.functional.relu(gate - (mean + std * std_multiplier))
        return torch.nn.functional.gelu(sparse, approximate=approximate) * x[:, d:]


class MulAndSiluReference(Reference):
    """out = x[:, :d] * silu(x[:, d:]) in x's dtype, as vLLM's forward_native rounds it."""

    criteria = {"out": FLOAT_TOLERANCES}

    def run(self, x: torch.Tensor) -> torch.Tensor:
        d = x.shape[1] // 2
        return x[:, :d] * torch.nn.functional.silu(x[:, d:])


class NewGeluReference(Reference):
    """out = 0.5 x (1 + tanh(sqrt(2 / pi) (x + 0.044715 x^3))) in x's dtype."""

    criteria = {"out": FLOAT_TOLERANCES}

    def run(self, x: torch.Tensor) -> torch.Tensor:
        scale = math.sqrt(2.0 / math.pi)
        return 0.5 * x * (1.0 + torch.tanh(scale * (x + 0.044715 * torch.pow(x, 3.0))))


class QuickGeluReference(Reference):
    """out = x sigmoid(1.702 x) in x's dtype, as vLLM's forward_native rounds it."""

    criteria = {"out": FLOAT_TOLERANCES}

    def run(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(1.702 * x)


class ReluSquaredReference(Reference):
    """out = relu(x)^2 in x's dtype, as vLLM's forward_native rounds it."""

    criteria = {"out": FLOAT_TOLERANCES}

    def run(self, x: torch.Tensor) -> torch.Tensor:
        return torch.square(torch.nn.functional.relu(x))


class SiluAndMulWithClampReference(Reference):
    """out = g sigmoid(alpha g) (u + beta), g = min(x[:, :d], limit), u = clamp(x[:, d:], -limit, limit)."""

    # vLLM's compiled forward keeps in float32 what this rounds to bf16 at each step, which BF16_TOLERANCE
    # does not allow for: the bound of vLLM v0.35.0's tests/kernels/core/test_activation.py
    criteria = {"out": FLOAT_TOLERANCES | {torch.bfloat16: ToleranceCriterion(atol=1e-3, rtol=2e-2)}}

    def run(self, x: torch.Tensor, swiglu_limit: float, alpha: float, beta: float) -> torch.Tensor:
        d = x.shape[1] // 2
        gate = torch.clamp(x[:, :d], max=swiglu_limit)
        up = torch.clamp(x[:, d:], min=-swiglu_limit, max=swiglu_limit)
        return gate * torch.sigmoid(alpha * gate) * (up + beta)


class SituAndMulReference(Reference):
    """out = beta tanh(g / beta) sigmoid(g) u', g = x[:, :d], u' = x[:, d:] or its linear_beta soft clip."""

    criteria = {"out": FLOAT_TOLERANCES}

    def run(self, x: torch.Tensor, beta: float, linear_beta: float | None) -> torch.Tensor:
        d = x.shape[1] // 2
        gate, up = x[:, :d].float(), x[:, d:].float()
        if linear_beta is not None:
            up = linear_beta * torch.tanh(up / linear_beta)
        return (beta * torch.tanh(gate / beta) * torch.sigmoid(gate) * up).to(x.dtype)


class SwigluOaiAndMulReference(Reference):
    """out = g sigmoid(alpha g) (u + 1), g = min(x[:, 0::2], limit), u = clamp(x[:, 1::2], -limit, limit)."""

    criteria = {"out": FLOAT_TOLERANCES}

    def run(self, x: torch.Tensor, alpha: float, limit: float) -> torch.Tensor:
        gate = x[:, 0::2].clamp(min=None, max=limit)
        up = x[:, 1::2].clamp(min=-limit, max=limit)
        return (up + 1) * (gate * torch.sigmoid(gate * alpha))


class SwigluStepAndMulReference(Reference):
    """out = min(silu(x[:, :d]), limit) clamp(x[:, d:], -limit, limit)."""

    criteria = {"out": FLOAT_TOLERANCES}

    def run(self, x: torch.Tensor, limit: float) -> torch.Tensor:
        gate, up = x.chunk(2, dim=-1)
        return torch.nn.functional.silu(gate).clamp(max=limit) * up.clamp(min=-limit, max=limit)


class XieluReference(Reference):
    """out = a_p x^2 + beta x where x > 0, else a_n (expm1(min(x, eps)) - x) + beta x."""

    # vLLM rounds the nonlinear and the linear term apart, and they cancel: at x = -3.75 it gives 0.359375 for
    # 0.345703125, past BF16_TOLERANCE. vLLM has no test or benchmark of XIELU to take a bound from.
    criteria = {"out": FLOAT_TOLERANCES | {torch.bfloat16: ToleranceCriterion(atol=0.0105, rtol=0.01)}}

    def run(
        self,
        input: torch.Tensor,  # noqa: A002 - vLLM's name of the argument
        alpha_p: torch.Tensor,
        alpha_n: torch.Tensor,
        beta: torch.Tensor,
        eps: torch.Tensor,
    ) -> torch.Tensor:
        x = input.float()
        beta_value = beta.float()
        positive = torch.nn.functional.softplus(alpha_p.float())
        negative = beta_value + torch.nn.functional.softplus(alpha_n.float())
        out = torch.where(
            x > 0,
            positive * x.square() + beta_value * x,
            (torch.expm1(torch.minimum(x, eps.float())) - x) * negative + beta_value * x,
        )
        return out.to(input.dtype)
