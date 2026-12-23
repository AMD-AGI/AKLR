# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import functools
from typing import Any

import torch

from aklr.core.operator import Baseline


class SiluAndMulBaseline(Baseline):
    """The forward of vLLM's SiluAndMul, of an object built as a server with vLLM's default compilation
    settings builds it: forward_native compiled by torch.compile, which vLLM's forward calls.
    """

    def run(self, x: torch.Tensor) -> torch.Tensor:
        activation, forward = _vllm_silu_and_mul()
        return forward(activation, x)

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """GB/s read and written: x, and out, half its size."""
        return {"GB/s": 1.5 * inputs["x"].nbytes / ms / 1e6}


class _ElementwiseBaseline(Baseline):
    """The forward of a vLLM activation class taking x alone, of an object built under vLLM's default
    config.
    """

    vllm_class: str

    def run(self, x: torch.Tensor) -> torch.Tensor:
        activation, forward = _vllm_activation(self.vllm_class)
        return forward(activation, x)

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """GB/s read and written: x, and out of its size."""
        return {"GB/s": 2 * inputs["x"].nbytes / ms / 1e6}


class FastGeluBaseline(_ElementwiseBaseline):
    """The forward of vLLM's FastGELU, of an object built under vLLM's default config."""

    vllm_class = "FastGELU"


class GeluBaseline(_ElementwiseBaseline):
    """The forward of vLLM's GELU, of an object built under vLLM's default config."""

    vllm_class = "GELU"


class GeluTanhBaseline(_ElementwiseBaseline):
    """The forward of vLLM's GELUTanh, of an object built under vLLM's default config."""

    vllm_class = "GELUTanh"


class NewGeluBaseline(_ElementwiseBaseline):
    """The forward of vLLM's NewGELU, of an object built under vLLM's default config."""

    vllm_class = "NewGELU"


class QuickGeluBaseline(_ElementwiseBaseline):
    """The forward of vLLM's QuickGELU, of an object built under vLLM's default config."""

    vllm_class = "QuickGELU"


class ReluSquaredBaseline(_ElementwiseBaseline):
    """The forward of vLLM's ReLUSquaredActivation, of an object built under vLLM's default config."""

    vllm_class = "ReLUSquaredActivation"


class FatreluAndMulBaseline(Baseline):
    """The forward of vLLM's FatreluAndMul, of an object built with the threshold given under vLLM's default
    config.
    """

    def run(self, x: torch.Tensor, threshold: float) -> torch.Tensor:
        activation, forward = _vllm_activation("FatreluAndMul", (("threshold", threshold),))
        return forward(activation, x)

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """GB/s read and written: x, and out, half its size."""
        return {"GB/s": 1.5 * inputs["x"].nbytes / ms / 1e6}


class GeluAndMulBaseline(Baseline):
    """The forward of vLLM's GeluAndMul, of an object built with the approximation given under vLLM's
    default config.
    """

    def run(self, x: torch.Tensor, approximate: str) -> torch.Tensor:
        activation, forward = _vllm_activation("GeluAndMul", (("approximate", approximate),))
        return forward(activation, x)

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """GB/s read and written: x, and out, half its size."""
        return {"GB/s": 1.5 * inputs["x"].nbytes / ms / 1e6}


class GeluAndMulSparseBaseline(Baseline):
    """The forward of vLLM's GeluAndMulSparse, of an object built under vLLM's default config and holding
    the std_multiplier given.
    """

    def run(self, x: torch.Tensor, std_multiplier: float, approximate: str) -> torch.Tensor:
        # any sparsity builds the object: std_multiplier, what forward reads of it, is the call's own
        activation, forward = _vllm_activation("GeluAndMulSparse", (("activation_sparsity", 0.5),))
        activation.std_multiplier = std_multiplier
        return forward(activation, x)

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """GB/s read and written: x, and out, half its size."""
        return {"GB/s": 1.5 * inputs["x"].nbytes / ms / 1e6}


class MulAndSiluBaseline(Baseline):
    """The forward of vLLM's MulAndSilu, of an object built under vLLM's default config."""

    def run(self, x: torch.Tensor) -> torch.Tensor:
        activation, forward = _vllm_activation("MulAndSilu")
        return forward(activation, x)

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """GB/s read and written: x, and out, half its size."""
        return {"GB/s": 1.5 * inputs["x"].nbytes / ms / 1e6}


class SiluAndMulWithClampBaseline(Baseline):
    """The forward of vLLM's SiluAndMulWithClamp, of an object built with the limit, alpha and beta given
    under vLLM's default config.
    """

    def run(self, x: torch.Tensor, swiglu_limit: float, alpha: float, beta: float) -> torch.Tensor:
        arguments = (("swiglu_limit", swiglu_limit), ("alpha", alpha), ("beta", beta))
        activation, forward = _vllm_activation("SiluAndMulWithClamp", arguments)
        return forward(activation, x)

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """GB/s read and written: x, and out, half its size."""
        return {"GB/s": 1.5 * inputs["x"].nbytes / ms / 1e6}


class SituAndMulBaseline(Baseline):
    """The forward of vLLM's SituAndMul, of an object built with the betas given under vLLM's default
    config.
    """

    def run(self, x: torch.Tensor, beta: float, linear_beta: float | None) -> torch.Tensor:
        arguments = (("beta", beta), ("linear_beta", linear_beta))
        activation, forward = _vllm_activation("SituAndMul", arguments)
        return forward(activation, x)

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """GB/s read and written: x, and out, half its size."""
        return {"GB/s": 1.5 * inputs["x"].nbytes / ms / 1e6}


class SwigluOaiAndMulBaseline(Baseline):
    """The forward of vLLM's SwigluOAIAndMul, of an object built with the alpha and limit given under vLLM's
    default config.
    """

    def run(self, x: torch.Tensor, alpha: float, limit: float) -> torch.Tensor:
        activation, forward = _vllm_activation("SwigluOAIAndMul", (("alpha", alpha), ("limit", limit)))
        return forward(activation, x)

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """GB/s read and written: x, and out, half its size."""
        return {"GB/s": 1.5 * inputs["x"].nbytes / ms / 1e6}


class SwigluStepAndMulBaseline(Baseline):
    """The forward of vLLM's SwigluStepAndMul, of an object built with the limit given under vLLM's default
    config.
    """

    def run(self, x: torch.Tensor, limit: float) -> torch.Tensor:
        activation, forward = _vllm_activation("SwigluStepAndMul", (("limit", limit),))
        return forward(activation, x)

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """GB/s read and written: x, and out, half its size."""
        return {"GB/s": 1.5 * inputs["x"].nbytes / ms / 1e6}


class XieluBaseline(Baseline):
    """The forward of vLLM's XIELU, of an object built under vLLM's default config in input's dtype and
    holding the parameters and buffers given.
    """

    def run(
        self,
        input: torch.Tensor,  # noqa: A002 - vLLM's name of the argument
        alpha_p: torch.Tensor,
        alpha_n: torch.Tensor,
        beta: torch.Tensor,
        eps: torch.Tensor,
    ) -> torch.Tensor:
        activation, forward = _vllm_activation("XIELU", (("dtype", input.dtype),))
        activation.alpha_p.data = alpha_p
        activation.alpha_n.data = alpha_n
        activation.beta = beta
        activation.eps = eps
        # The contract covers vLLM's Python path, which reads both buffers on device.
        # Its optional external kernel uses host scalars and has different capture semantics.
        if activation._xielu_cuda_obj is not None:
            raise RuntimeError("XIELU baseline requires vLLM without the optional xielu CUDA extension")
        return forward(activation, input)

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """GB/s read and written: input, and out of its size."""
        return {"GB/s": 2 * inputs["input"].nbytes / ms / 1e6}


@functools.cache
def _vllm_silu_and_mul() -> tuple[Any, Any]:
    """An object of vLLM's SiluAndMul, and vLLM's forward of the class, which runs vLLM's own code on the
    object also where AKLR's plugin has vLLM build its subclass. Made once a process: building it compiles.
    It is built under a default config.
    """
    # on use: AKLR also loads without vLLM
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.activation import SiluAndMul

    with set_current_vllm_config(VllmConfig()):
        return SiluAndMul(), SiluAndMul.forward


@functools.cache
def _vllm_activation(class_name: str, arguments: tuple[tuple[str, Any], ...] = ()) -> tuple[Any, Any]:
    """An object of vLLM's activation class, and vLLM's forward of the class, which runs vLLM's own code on
    the object also where AKLR's plugin has vLLM build its subclass. It is built with arguments, by name,
    under a default config.
    """
    # on use: AKLR also loads without vLLM
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers import activation

    activation_class = getattr(activation, class_name)
    with set_current_vllm_config(VllmConfig()):
        return activation_class(**dict(arguments)), activation_class.forward
