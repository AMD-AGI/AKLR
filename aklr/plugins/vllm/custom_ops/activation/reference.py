# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import math
from dataclasses import dataclass

import torch

from aklr.core.operator import Criterion, Reference
from aklr.core.operator.criteria import (
    BF16_TOLERANCE,
    FP16_TOLERANCE,
    FP32_TOLERANCE,
    EqualCriterion,
    ToleranceCriterion,
)

FLOAT_TOLERANCES: dict[torch.dtype, Criterion] = {
    torch.bfloat16: BF16_TOLERANCE,
    torch.float16: FP16_TOLERANCE,
    torch.float32: FP32_TOLERANCE,
}

# vLLM v0.35.0 tests/kernels/allclose_default.py, used by tests/kernels/core/test_activation.py.
VLLM_DEFAULT_TOLERANCES: dict[torch.dtype, Criterion] = {
    torch.float16: ToleranceCriterion(atol=1e-3, rtol=1e-3),
    torch.bfloat16: ToleranceCriterion(atol=1e-3, rtol=1.6e-2),
    torch.float32: ToleranceCriterion(atol=1e-5, rtol=1.3e-6),
}

# vLLM v0.35.0 tests/kernels/core/test_activation.py: the clamped SwiGLU variants keep the default atol
# and use these rtol values.
VLLM_CLAMPED_SWIGLU_TOLERANCES: dict[torch.dtype, Criterion] = {
    torch.float16: ToleranceCriterion(atol=1e-3, rtol=2e-3),
    torch.bfloat16: ToleranceCriterion(atol=1e-3, rtol=2e-2),
    torch.float32: ToleranceCriterion(atol=1e-5, rtol=1.3e-6),
}

# vLLM v0.35.0 tests/kernels/core/test_activation.py: SiluAndMul, MulAndSilu, exact GeluAndMul and
# FatreluAndMul compare the ROCm kernel to forward_native with atol=0 and rtol=0.
VLLM_EXACT: dict[torch.dtype, Criterion] = {
    torch.float16: EqualCriterion(),
    torch.bfloat16: EqualCriterion(),
    torch.float32: EqualCriterion(),
}


@dataclass(frozen=True, kw_only=True)
class ToleranceAndZeroMaskCriterion(Criterion):
    """vLLM's GeluAndMulSparse IR test: allclose and less than 0.1% of zero-mask positions changed."""

    atol: float
    rtol: float
    max_zero_mismatch: float = 1e-3

    def measure(self, actual: torch.Tensor, expected: torch.Tensor) -> float:
        """The fraction of positions whose zero test differs, or inf when an element is out of tolerance."""
        close = torch.isclose(actual.double(), expected.double(), rtol=self.rtol, atol=self.atol)
        if not bool(close.all()):
            return math.inf
        return (torch.count_nonzero((actual == 0) != (expected == 0)) / actual.numel()).item()

    def passes(self, value: float) -> bool:
        return value < self.max_zero_mismatch


# vLLM v0.35.0 vllm/ir/tolerances.py and tests/kernels/ir/test_activation.py.
VLLM_GELU_AND_MUL_SPARSE_CRITERIA: dict[torch.dtype, Criterion] = {
    torch.float16: ToleranceAndZeroMaskCriterion(atol=1e-3, rtol=1e-3),
    torch.bfloat16: ToleranceAndZeroMaskCriterion(atol=1e-3, rtol=1.6e-2),
    torch.float32: ToleranceAndZeroMaskCriterion(atol=1e-5, rtol=1.3e-6),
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
    """out = 0.5 x (1 + tanh(x 0.7978845608 (1 + 0.044715 x x))) in x's dtype, as vLLM's forward_native
    rounds it.
    """

    criteria = {"out": VLLM_DEFAULT_TOLERANCES}

    def run(self, x: torch.Tensor) -> torch.Tensor:
        return 0.5 * x * (1.0 + torch.tanh(x * 0.7978845608 * (1.0 + 0.044715 * x * x)))


class FatreluAndMulReference(Reference):
    """out = threshold(x[:, :d], threshold, 0) * x[:, d:] in x's dtype, as vLLM's forward_native rounds it.
    vLLM's ROCm test requires its kernel to equal this expression exactly.
    """

    criteria = {"out": VLLM_EXACT}

    def run(self, x: torch.Tensor, threshold: float) -> torch.Tensor:
        d = x.shape[1] // 2
        return torch.nn.functional.threshold(x[:, :d], threshold, 0.0) * x[:, d:]


class GeluReference(Reference):
    """out = PyTorch's exact GELU in x's dtype, as vLLM's forward_native computes it. The criteria are
    those vLLM's CPU test applies to the same GELU forward_native.
    """

    criteria = {"out": VLLM_DEFAULT_TOLERANCES}

    def run(self, x: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.gelu(x, approximate="none")


class GeluTanhReference(Reference):
    """out = 0.5 x (1 + tanh(sqrt(2 / pi) (x + 0.044715 x^3))), computed in float32 and rounded once. vLLM
    has no matching numerical test for GELUTanh, so this independent calculation uses AKLR's defaults.
    """

    criteria = {"out": FLOAT_TOLERANCES}

    def run(self, x: torch.Tensor) -> torch.Tensor:
        value = x.float()
        inner = math.sqrt(2 / math.pi) * (value + 0.044715 * value.pow(3))
        return (0.5 * value * (1 + torch.tanh(inner))).to(x.dtype)


class GeluAndMulReference(Reference):
    """out = PyTorch's exact GELU(x[:, :d]) * x[:, d:] in x's dtype, as vLLM's forward_native rounds it.
    vLLM's ROCm test requires its kernel to equal this expression exactly.
    """

    criteria = {"out": VLLM_EXACT}

    def run(self, x: torch.Tensor, approximate: str) -> torch.Tensor:
        d = x.shape[1] // 2
        return torch.nn.functional.gelu(x[:, :d], approximate="none") * x[:, d:]


class GeluAndMulSparseReference(Reference):
    """out = GELU(relu(g - (mean(g) + std(g) std_multiplier))) * x[:, d:], g = x[:, :d], in x's dtype as
    vLLM's native IR implementation computes it. std is each row's population standard deviation.
    """

    criteria = {"out": VLLM_GELU_AND_MUL_SPARSE_CRITERIA}

    def run(self, x: torch.Tensor, std_multiplier: float, approximate: str) -> torch.Tensor:
        d = x.shape[1] // 2
        gate = x[:, :d]
        mean = torch.mean(gate, dim=-1, keepdim=True)
        std = torch.std(gate, dim=-1, keepdim=True, unbiased=False)
        sparse = torch.nn.functional.relu(gate - (mean + std * std_multiplier))
        return torch.nn.functional.gelu(sparse, approximate=approximate) * x[:, d:]


class MulAndSiluReference(Reference):
    """out = x[:, :d] * silu(x[:, d:]) in x's dtype, as vLLM's forward_native rounds it. vLLM's ROCm test
    requires its kernel to equal this expression exactly.
    """

    criteria = {"out": VLLM_EXACT}

    def run(self, x: torch.Tensor) -> torch.Tensor:
        d = x.shape[1] // 2
        return x[:, :d] * torch.nn.functional.silu(x[:, d:])


class NewGeluReference(Reference):
    """out = 0.5 x (1 + tanh(sqrt(2 / pi) (x + 0.044715 x^3))) in x's dtype, as vLLM's forward_native
    rounds it.
    """

    criteria = {"out": VLLM_DEFAULT_TOLERANCES}

    def run(self, x: torch.Tensor) -> torch.Tensor:
        scale = math.sqrt(2.0 / math.pi)
        return 0.5 * x * (1.0 + torch.tanh(scale * (x + 0.044715 * torch.pow(x, 3.0))))


class QuickGeluReference(Reference):
    """out = x sigmoid(1.702 x) in x's dtype, as vLLM's forward_native rounds it."""

    criteria = {"out": VLLM_DEFAULT_TOLERANCES}

    def run(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(1.702 * x)


class ReluSquaredReference(Reference):
    """out = relu(x)^2 in x's dtype, as vLLM's forward_native rounds it."""

    criteria = {"out": VLLM_DEFAULT_TOLERANCES}

    def run(self, x: torch.Tensor) -> torch.Tensor:
        return torch.square(torch.nn.functional.relu(x))


class SiluAndMulWithClampReference(Reference):
    """out = g sigmoid(alpha g) (u + beta), g = min(x[:, :d], limit), u = clamp(x[:, d:], -limit, limit), in
    x's dtype as vLLM's forward_native rounds it.
    """

    criteria = {"out": VLLM_CLAMPED_SWIGLU_TOLERANCES}

    def run(self, x: torch.Tensor, swiglu_limit: float, alpha: float, beta: float) -> torch.Tensor:
        d = x.shape[1] // 2
        gate = torch.clamp(x[:, :d], max=swiglu_limit)
        up = torch.clamp(x[:, d:], min=-swiglu_limit, max=swiglu_limit)
        return gate * torch.sigmoid(alpha * gate) * (up + beta)


class SituAndMulReference(Reference):
    """out = beta tanh(g / beta) sigmoid(g) u', g = x[:, :d], u' = x[:, d:] or its linear_beta soft clip,
    computed in float32 and rounded once as vLLM's forward_native does. vLLM has no matching standalone
    numerical test for SituAndMul, so its criteria are AKLR's defaults.
    """

    criteria = {"out": FLOAT_TOLERANCES}

    def run(self, x: torch.Tensor, beta: float, linear_beta: float | None) -> torch.Tensor:
        d = x.shape[1] // 2
        gate, up = x[:, :d].float(), x[:, d:].float()
        if linear_beta is not None:
            up = linear_beta * torch.tanh(up / linear_beta)
        return (beta * torch.tanh(gate / beta) * torch.sigmoid(gate) * up).to(x.dtype)


class SwigluOaiAndMulReference(Reference):
    """out = g sigmoid(alpha g) (u + 1), g = min(x[:, 0::2], limit), u = clamp(x[:, 1::2], -limit, limit),
    in x's dtype as vLLM's forward_native rounds it.
    """

    criteria = {"out": VLLM_CLAMPED_SWIGLU_TOLERANCES}

    def run(self, x: torch.Tensor, alpha: float, limit: float) -> torch.Tensor:
        gate = x[:, 0::2].clamp(min=None, max=limit)
        up = x[:, 1::2].clamp(min=-limit, max=limit)
        return (up + 1) * (gate * torch.sigmoid(gate * alpha))


class SwigluStepAndMulReference(Reference):
    """out = min(silu(x[:, :d]), limit) clamp(x[:, d:], -limit, limit), in x's dtype as vLLM's
    forward_native rounds it.
    """

    criteria = {"out": VLLM_CLAMPED_SWIGLU_TOLERANCES}

    def run(self, x: torch.Tensor, limit: float) -> torch.Tensor:
        gate, up = x.chunk(2, dim=-1)
        return torch.nn.functional.silu(gate).clamp(max=limit) * up.clamp(min=-limit, max=limit)


class XieluReference(Reference):
    """out = a_p x^2 + beta x where x > 0, else a_n (expm1(min(x, eps)) - x) + beta x, a_p =
    softplus(alpha_p), a_n = beta + softplus(alpha_n), computed in float32 and rounded once. vLLM has no
    independent numerical test for XIELU. The local BF16 exception covers cancellation between the
    separately rounded nonlinear and linear terms in vLLM 0.35.0's XIELU._xielu_python. For example,
    at x = -3.75 the eager result is 0.359375 versus 0.345703125 with one final rounding.
    Only BF16 atol differs from AKLR's defaults. Keep FP16, FP32 and other activations independent.
    """

    criteria = {
        "out": FLOAT_TOLERANCES | {torch.bfloat16: ToleranceCriterion(atol=0.0105, rtol=0.01)},
    }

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
