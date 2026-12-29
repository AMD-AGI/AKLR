# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.vllm.custom_ops.activation.baseline import (
    FastGeluBaseline,
    FatreluAndMulBaseline,
    GeluAndMulBaseline,
    GeluAndMulSparseBaseline,
    GeluBaseline,
    GeluTanhBaseline,
    MulAndSiluBaseline,
    NewGeluBaseline,
    QuickGeluBaseline,
    ReluSquaredBaseline,
    SiluAndMulBaseline,
    SiluAndMulWithClampBaseline,
    SituAndMulBaseline,
    SwigluOaiAndMulBaseline,
    SwigluStepAndMulBaseline,
    XieluBaseline,
)
from aklr.plugins.vllm.custom_ops.activation.initializer import ActivationInitializer, XieluInitializer
from aklr.plugins.vllm.custom_ops.activation.reference import (
    FastGeluReference,
    FatreluAndMulReference,
    GeluAndMulReference,
    GeluAndMulSparseReference,
    GeluReference,
    GeluTanhReference,
    MulAndSiluReference,
    NewGeluReference,
    QuickGeluReference,
    ReluSquaredReference,
    SiluAndMulReference,
    SiluAndMulWithClampReference,
    SituAndMulReference,
    SwigluOaiAndMulReference,
    SwigluStepAndMulReference,
    XieluReference,
)

m = Axis(name="m", description="tokens")
n = Axis(name="n", description="columns of x, even: the gate's, then as many of the up projection's")
d = Axis(name="d", description="columns of out: n / 2")
columns = Axis(name="n", description="columns of x and out")
one = Axis(name="one", description="1: the size of each of XIELU's parameters")


def _gated_output(x: torch.Tensor) -> dict[str, torch.Tensor]:
    # torch.compile asks for the native fallback's shape even when no kernel
    # supports the input. Only the last dimension is split into gate and value.
    shape = (*x.shape[:-1], x.shape[-1] // 2)
    return {"out": torch.empty(shape, dtype=x.dtype, device="meta")}


class SiluAndMul(Operator):
    """vLLM's SiluAndMul, the activation of an MLP whose gate and up projections are one layer."""

    name = "vllm.silu_and_mul@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "out = silu(x[:, :d]) * x[:, d:], d = n / 2: the forward of vLLM's SiluAndMul on a row a token."
            " Of the shapes vLLM's takes (any number of axes before the last) only this is taken"
        ),
        inputs={
            "x": Tensor(
                shape=(m, n),
                dtypes=(torch.bfloat16,),
                description="the gate and up projections' output, merged",
            ),
        },
        outputs={
            "out": Tensor(
                shape=(m, d), dtypes=(torch.bfloat16,), description="silu(x[:, :d]) * x[:, d:]", mutable=True
            ),
        },
    )

    reference = SiluAndMulReference
    baseline = SiluAndMulBaseline
    initializer = ActivationInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, and x has an even number of columns: vLLM's raises on an odd one."""
        return super().supports(call) and call["x"].shape[1] % 2 == 0

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        return _gated_output(call["x"])


class FastGELU(Operator):
    """vLLM's FastGELU, a tanh approximation of GELU."""

    name = "vllm.fast_gelu@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "out = 0.5 x (1 + tanh(0.7978845608 x (1 + 0.044715 x^2))): the forward of vLLM's FastGELU on"
            " a row a token. Of the shapes vLLM's takes (any number of axes) only this is taken"
        ),
        inputs={
            "x": Tensor(
                shape=(m, columns),
                dtypes=(torch.bfloat16, torch.float16, torch.float32),
                description="the activation's input",
            ),
        },
        outputs={
            "out": Tensor(
                shape=(m, columns),
                dtypes=(torch.bfloat16, torch.float16, torch.float32),
                description="FastGELU(x)",
                mutable=True,
            ),
        },
    )

    reference = FastGeluReference
    baseline = FastGeluBaseline
    initializer = ActivationInitializer

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        return {"out": torch.empty_like(call["x"], device="meta")}


class FatreluAndMul(Operator):
    """vLLM's FatreluAndMul, the thresholded ReLU activation of a gated MLP."""

    name = "vllm.fatrelu_and_mul@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "out = where(x[:, :d] > threshold, x[:, :d], 0) * x[:, d:], d = n / 2: the forward of vLLM's"
            " FatreluAndMul on a row a token. x is forward's argument, threshold the object's. Of the shapes"
            " vLLM's takes (any number of axes before the last) only this is taken"
        ),
        inputs={
            "x": Tensor(
                shape=(m, n),
                dtypes=(torch.bfloat16, torch.float16, torch.float32),
                description="the gate and up projections' output",
            ),
            "threshold": Scalar(type=float, description="the object's threshold", default=0.0),
        },
        outputs={
            "out": Tensor(
                shape=(m, d),
                dtypes=(torch.bfloat16, torch.float16, torch.float32),
                description="the gated product",
                mutable=True,
            ),
        },
    )

    reference = FatreluAndMulReference
    baseline = FatreluAndMulBaseline
    initializer = ActivationInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, and x has an even number of columns."""
        return super().supports(call) and call["x"].shape[1] % 2 == 0

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        return _gated_output(call["x"])


class GELU(Operator):
    """vLLM's GELU, the exact form of the Gaussian error linear unit."""

    name = "vllm.gelu@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "out = 0.5 x (1 + erf(x / sqrt(2))): the forward of vLLM's GELU on a row a token. Of the shapes"
            " vLLM's takes (any number of axes) only this is taken"
        ),
        inputs={
            "x": Tensor(
                shape=(m, columns),
                dtypes=(torch.bfloat16, torch.float16, torch.float32),
                description="the activation's input",
            ),
        },
        outputs={
            "out": Tensor(
                shape=(m, columns),
                dtypes=(torch.bfloat16, torch.float16, torch.float32),
                description="GELU(x)",
                mutable=True,
            ),
        },
    )

    reference = GeluReference
    baseline = GeluBaseline
    initializer = ActivationInitializer

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        return {"out": torch.empty_like(call["x"], device="meta")}


class GELUTanh(Operator):
    """vLLM's GELUTanh, GELU with PyTorch's tanh approximation."""

    name = "vllm.gelu_tanh@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "out = 0.5 x (1 + tanh(sqrt(2 / pi) (x + 0.044715 x^3))): the forward of vLLM's GELUTanh on a"
            " row a token. Of the shapes vLLM's takes (any number of axes) only this is taken"
        ),
        inputs={
            "x": Tensor(
                shape=(m, columns),
                dtypes=(torch.bfloat16, torch.float16, torch.float32),
                description="the activation's input",
            ),
        },
        outputs={
            "out": Tensor(
                shape=(m, columns),
                dtypes=(torch.bfloat16, torch.float16, torch.float32),
                description="GELUTanh(x)",
                mutable=True,
            ),
        },
    )

    reference = GeluTanhReference
    baseline = GeluTanhBaseline
    initializer = ActivationInitializer

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        return {"out": torch.empty_like(call["x"], device="meta")}


class GeluAndMul(Operator):
    """vLLM's GeluAndMul, the GeGLU activation of a gated MLP."""

    name = "vllm.gelu_and_mul@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "out = GELU(x[:, :d]) * x[:, d:], d = n / 2, GELU's exact form: the forward of vLLM's GeluAndMul"
            " on a row a token. x is forward's argument, approximate the object's. Only approximate"
            ' "none" is taken: on ROCm vLLM computes "tanh" with tanh when the op is enabled and without it'
            " otherwise. Of the shapes vLLM's takes (any number of axes before the last) only this is taken"
        ),
        inputs={
            "x": Tensor(
                shape=(m, n),
                dtypes=(torch.bfloat16, torch.float16, torch.float32),
                description="the gate and up projections' output",
            ),
            "approximate": Scalar(
                type=str, values=("none",), description="the object's GELU approximation", default="none"
            ),
        },
        outputs={
            "out": Tensor(
                shape=(m, d),
                dtypes=(torch.bfloat16, torch.float16, torch.float32),
                description="the gated product",
                mutable=True,
            ),
        },
    )

    reference = GeluAndMulReference
    baseline = GeluAndMulBaseline
    initializer = ActivationInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, and x has an even number of columns."""
        return super().supports(call) and call["x"].shape[1] % 2 == 0

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        return _gated_output(call["x"])


class GeluAndMulSparse(Operator):
    """vLLM's GeluAndMulSparse, Gemma3n's sparse GeGLU activation."""

    name = "vllm.gelu_and_mul_sparse@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "out = GELU(relu(g - (mean(g) + std(g) std_multiplier))) * x[:, d:], g = x[:, :d], d = n / 2, a"
            " row's mean and population standard deviation, GELU's exact form: the forward of vLLM's"
            " GeluAndMulSparse on a row a token. x is forward's argument, the rest the object's. On ROCm"
            ' vLLM builds the object with approximate "none". Of the shapes vLLM\'s takes (any number of'
            " axes before the last) only this is taken"
        ),
        inputs={
            "x": Tensor(
                shape=(m, n),
                dtypes=(torch.bfloat16, torch.float16, torch.float32),
                description="the gate and up projections' output",
            ),
            "std_multiplier": Scalar(
                type=float,
                description="the object's normal quantile of its activation_sparsity",
                default=1.6448536269514722,
            ),
            "approximate": Scalar(
                type=str, values=("none",), description="the object's GELU approximation", default="none"
            ),
        },
        outputs={
            "out": Tensor(
                shape=(m, d),
                dtypes=(torch.bfloat16, torch.float16, torch.float32),
                description="the gated product",
                mutable=True,
            ),
        },
    )

    reference = GeluAndMulSparseReference
    baseline = GeluAndMulSparseBaseline
    initializer = ActivationInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, and x has an even number of columns."""
        return super().supports(call) and call["x"].shape[1] % 2 == 0

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        return _gated_output(call["x"])


class MulAndSilu(Operator):
    """vLLM's MulAndSilu, a SwiGLU activation that applies SiLU to the second half."""

    name = "vllm.mul_and_silu@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "out = x[:, :d] * silu(x[:, d:]), d = n / 2: the forward of vLLM's MulAndSilu on a row a token."
            " Of the shapes vLLM's takes (any number of axes before the last) only this is taken"
        ),
        inputs={
            "x": Tensor(
                shape=(m, n),
                dtypes=(torch.bfloat16, torch.float16, torch.float32),
                description="the two projections' output",
            ),
        },
        outputs={
            "out": Tensor(
                shape=(m, d),
                dtypes=(torch.bfloat16, torch.float16, torch.float32),
                description="the gated product",
                mutable=True,
            ),
        },
    )

    reference = MulAndSiluReference
    baseline = MulAndSiluBaseline
    initializer = ActivationInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, and x has an even number of columns."""
        return super().supports(call) and call["x"].shape[1] % 2 == 0

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        return _gated_output(call["x"])


class NewGELU(Operator):
    """vLLM's NewGELU, the tanh approximation of GELU used by GPT-2 models."""

    name = "vllm.new_gelu@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "out = 0.5 x (1 + tanh(sqrt(2 / pi) (x + 0.044715 x^3))): the forward of vLLM's NewGELU on a"
            " row a token. Of the shapes vLLM's takes (any number of axes) only this is taken"
        ),
        inputs={
            "x": Tensor(
                shape=(m, columns),
                dtypes=(torch.bfloat16, torch.float16, torch.float32),
                description="the activation's input",
            ),
        },
        outputs={
            "out": Tensor(
                shape=(m, columns),
                dtypes=(torch.bfloat16, torch.float16, torch.float32),
                description="NewGELU(x)",
                mutable=True,
            ),
        },
    )

    reference = NewGeluReference
    baseline = NewGeluBaseline
    initializer = ActivationInitializer

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        return {"out": torch.empty_like(call["x"], device="meta")}


class QuickGELU(Operator):
    """vLLM's QuickGELU, the sigmoid approximation of GELU."""

    name = "vllm.quick_gelu@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "out = x sigmoid(1.702 x): the forward of vLLM's QuickGELU on a row a token. Of the shapes"
            " vLLM's takes (any number of axes) only this is taken"
        ),
        inputs={
            "x": Tensor(
                shape=(m, columns),
                dtypes=(torch.bfloat16, torch.float16, torch.float32),
                description="the activation's input",
            ),
        },
        outputs={
            "out": Tensor(
                shape=(m, columns),
                dtypes=(torch.bfloat16, torch.float16, torch.float32),
                description="QuickGELU(x)",
                mutable=True,
            ),
        },
    )

    reference = QuickGeluReference
    baseline = QuickGeluBaseline
    initializer = ActivationInitializer

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        return {"out": torch.empty_like(call["x"], device="meta")}


class ReLUSquaredActivation(Operator):
    """vLLM's ReLUSquaredActivation, the squared ReLU activation."""

    name = "vllm.relu_squared@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "out = relu(x)^2: the forward of vLLM's ReLUSquaredActivation on a row a token. Of the shapes"
            " vLLM's takes (any number of axes) only this is taken"
        ),
        inputs={
            "x": Tensor(
                shape=(m, columns),
                dtypes=(torch.bfloat16, torch.float16, torch.float32),
                description="the activation's input",
            ),
        },
        outputs={
            "out": Tensor(
                shape=(m, columns),
                dtypes=(torch.bfloat16, torch.float16, torch.float32),
                description="relu(x)^2",
                mutable=True,
            ),
        },
    )

    reference = ReluSquaredReference
    baseline = ReluSquaredBaseline
    initializer = ActivationInitializer

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        return {"out": torch.empty_like(call["x"], device="meta")}


class SiluAndMulWithClamp(Operator):
    """vLLM's SiluAndMulWithClamp, a SwiGLU activation with clamped inputs."""

    name = "vllm.silu_and_mul_with_clamp@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "out = g sigmoid(alpha g) (u + beta), g = min(x[:, :d], swiglu_limit),"
            " u = clamp(x[:, d:], -swiglu_limit, swiglu_limit), d = n / 2: the forward of vLLM's"
            " SiluAndMulWithClamp on a row a token. x is forward's argument, the rest the object's. Of the"
            " shapes vLLM's takes (any number of axes before the last) only this is taken"
        ),
        inputs={
            "x": Tensor(
                shape=(m, n),
                dtypes=(torch.bfloat16, torch.float16, torch.float32),
                description="the gate and up projections' output",
            ),
            "swiglu_limit": Scalar(type=float, description="the object's clamp limit"),
            "alpha": Scalar(type=float, description="the object's sigmoid scale", default=1.0),
            "beta": Scalar(type=float, description="the object's up projection bias", default=0.0),
        },
        outputs={
            "out": Tensor(
                shape=(m, d),
                dtypes=(torch.bfloat16, torch.float16, torch.float32),
                description="the gated product",
                mutable=True,
            ),
        },
    )

    reference = SiluAndMulWithClampReference
    baseline = SiluAndMulWithClampBaseline
    initializer = ActivationInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, and x has an even number of columns."""
        return super().supports(call) and call["x"].shape[1] % 2 == 0

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        return _gated_output(call["x"])


class SituAndMul(Operator):
    """vLLM's SituAndMul, the SituGLU activation of Kimi models."""

    name = "vllm.situ_and_mul@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "out = beta tanh(g / beta) sigmoid(g) u, g = x[:, :d], u = x[:, d:] or, with linear_beta,"
            " linear_beta tanh(x[:, d:] / linear_beta), d = n / 2: the forward of vLLM's SituAndMul on a"
            " row a token. x is forward's argument, the rest the object's. Of the shapes vLLM's takes"
            " (any number of axes before the last) only this is taken"
        ),
        inputs={
            "x": Tensor(
                shape=(m, n),
                dtypes=(torch.bfloat16, torch.float16, torch.float32),
                description="the gate and up projections' output",
            ),
            "beta": Scalar(type=float, description="the object's gate soft-clip scale", default=1.0),
            "linear_beta": Scalar(
                type=float, description="the object's up soft-clip scale; None for none", optional=True
            ),
        },
        outputs={
            "out": Tensor(
                shape=(m, d),
                dtypes=(torch.bfloat16, torch.float16, torch.float32),
                description="the gated product",
                mutable=True,
            ),
        },
    )

    reference = SituAndMulReference
    baseline = SituAndMulBaseline
    initializer = ActivationInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, and x has an even number of columns."""
        return super().supports(call) and call["x"].shape[1] % 2 == 0

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        return _gated_output(call["x"])


class SwigluOAIAndMul(Operator):
    """vLLM's SwigluOAIAndMul, GPT-OSS's clamped SwiGLU activation."""

    name = "vllm.swigluoai_and_mul@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "out = g sigmoid(alpha g) (u + 1), g = min(x[:, 0::2], limit),"
            " u = clamp(x[:, 1::2], -limit, limit): the forward of vLLM's SwigluOAIAndMul on a row a token."
            " x is forward's argument, the rest the object's. Of the shapes vLLM's takes (any number of"
            " axes before the last) only this is taken"
        ),
        inputs={
            "x": Tensor(
                shape=(m, n),
                dtypes=(torch.bfloat16, torch.float16, torch.float32),
                description="gate and up values, interleaved by column",
            ),
            "alpha": Scalar(type=float, description="the object's sigmoid scale", default=1.702),
            "limit": Scalar(type=float, description="the object's clamp limit", default=7.0),
        },
        outputs={
            "out": Tensor(
                shape=(m, d),
                dtypes=(torch.bfloat16, torch.float16, torch.float32),
                description="the gated product",
                mutable=True,
            ),
        },
    )

    reference = SwigluOaiAndMulReference
    baseline = SwigluOaiAndMulBaseline
    initializer = ActivationInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, and x has an even number of columns."""
        return super().supports(call) and call["x"].shape[1] % 2 == 0

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        return _gated_output(call["x"])


class SwigluStepAndMul(Operator):
    """vLLM's SwigluStepAndMul, a SwiGLU activation with clamped output and up projection."""

    name = "vllm.swiglustep_and_mul@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "out = min(silu(x[:, :d]), limit) clamp(x[:, d:], -limit, limit), d = n / 2: the forward of"
            " vLLM's SwigluStepAndMul on a row a token. x is forward's argument, limit the object's. Of the"
            " shapes vLLM's takes (any number of axes before the last) only this is taken"
        ),
        inputs={
            "x": Tensor(
                shape=(m, n),
                dtypes=(torch.bfloat16, torch.float16, torch.float32),
                description="the gate and up projections' output",
            ),
            "limit": Scalar(type=float, description="the object's clamp limit", default=7.0),
        },
        outputs={
            "out": Tensor(
                shape=(m, d),
                dtypes=(torch.bfloat16, torch.float16, torch.float32),
                description="the gated product",
                mutable=True,
            ),
        },
    )

    reference = SwigluStepAndMulReference
    baseline = SwigluStepAndMulBaseline
    initializer = ActivationInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, and x has an even number of columns."""
        return super().supports(call) and call["x"].shape[1] % 2 == 0

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        return _gated_output(call["x"])


class XIELU(Operator):
    """vLLM's XIELU, the xIELU activation of Apertus models."""

    name = "vllm.xielu@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "out = a_p x^2 + beta x where x > 0, else a_n (expm1(min(x, eps)) - x) + beta x,"
            " a_p = softplus(alpha_p), a_n = beta + softplus(alpha_n): the forward of vLLM's XIELU without"
            " its optional xIELU extension, on a row a token. input is forward's argument, the rest the"
            " object's parameters and buffers, of input's dtype. Of the shapes vLLM's takes (any number of"
            " axes) only this is taken"
        ),
        inputs={
            "input": Tensor(
                shape=(m, columns),
                dtypes=(torch.bfloat16, torch.float16, torch.float32),
                description="the activation's input",
            ),
            "alpha_p": Tensor(
                shape=(one,),
                dtypes=(torch.bfloat16, torch.float16, torch.float32),
                description="the object's positive parameter",
            ),
            "alpha_n": Tensor(
                shape=(one,),
                dtypes=(torch.bfloat16, torch.float16, torch.float32),
                description="the object's negative parameter",
            ),
            "beta": Tensor(
                shape=(),
                dtypes=(torch.bfloat16, torch.float16, torch.float32),
                description="the object's beta buffer",
            ),
            "eps": Tensor(
                shape=(),
                dtypes=(torch.bfloat16, torch.float16, torch.float32),
                description="the object's eps buffer",
            ),
        },
        outputs={
            "out": Tensor(
                shape=(m, columns),
                dtypes=(torch.bfloat16, torch.float16, torch.float32),
                description="XIELU(input)",
                mutable=True,
            ),
        },
    )

    reference = XieluReference
    baseline = XieluBaseline
    initializer = XieluInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, and the parameters and buffers are of input's dtype."""
        dtype = call["input"].dtype
        same_dtype = all(call[name].dtype == dtype for name in ("alpha_p", "alpha_n", "beta", "eps"))
        return super().supports(call) and same_dtype and call["alpha_p"].numel() == 1

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        """out in the dtype torch promotes input and the parameters to; the buffers do not change it."""
        parameters = torch.promote_types(call["alpha_p"].dtype, call["alpha_n"].dtype)
        dtype = torch.promote_types(call["input"].dtype, parameters)
        return {"out": torch.empty_like(call["input"], dtype=dtype, device="meta")}
