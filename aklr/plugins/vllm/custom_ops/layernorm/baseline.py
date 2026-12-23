# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import functools
from contextlib import ExitStack
from types import MethodType, SimpleNamespace
from typing import Any

import torch

from aklr.core.operator import Baseline


class RMSNormBaseline(Baseline):
    """vLLM's RMSNorm.forward_native under the IR priority and torch wrapping of a default VllmConfig with
    AITER on: AITER's rms_norm.
    """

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
        # on use: AKLR also loads without vLLM
        from vllm._aiter_ops import rocm_aiter_ops
        from vllm.utils.system_utils import set_env_var

        # vLLM caches what it reads: restore the environment, then refresh the cache
        with ExitStack() as stack:
            stack.callback(rocm_aiter_ops.refresh_env_variables)
            stack.enter_context(set_env_var("VLLM_ROCM_USE_AITER", "1"))
            rocm_aiter_ops.refresh_env_variables()
            from vllm import ir
            from vllm.model_executor.layers.layernorm import RMSNorm

            config = _default_vllm_config()
            layer = SimpleNamespace(
                weight=weight,
                variance_epsilon=variance_epsilon,
                variance_size_override=variance_size_override,
                pass_weight=pass_weight,
                pass_weight_add=pass_weight_add,
            )
            with (
                config.kernel_config.ir_op_priority.set_priority(),
                ir.enable_torch_wrap(config.compilation_config.ir_enable_torch_wrap),
            ):
                return RMSNorm.forward_native(layer, x, residual)

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """GB/s read and written: x, weight and out, and residual and residual_out when given."""
        tensors = 2 if inputs["residual"] is None else 4
        return {"GB/s": (tensors * inputs["x"].nbytes + inputs["weight"].nbytes) / ms / 1e6}


class LayerNormBaseline(Baseline):
    """vLLM's LayerNorm.forward_native."""

    def run(
        self, x: torch.Tensor, weight: torch.Tensor, eps: float, bias: torch.Tensor | None = None
    ) -> torch.Tensor:
        from vllm.model_executor.layers.layernorm import LayerNorm  # on use: AKLR also loads without vLLM

        layer = SimpleNamespace(normalized_shape=(x.shape[1],), weight=weight, bias=bias, eps=eps)
        layer._compute_dtype = MethodType(LayerNorm._compute_dtype, layer)
        return LayerNorm.forward_native(layer, x)

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """GB/s read and written: x, weight, bias when given, and out."""
        bias = inputs["bias"]
        parameters = inputs["weight"].nbytes + (0 if bias is None else bias.nbytes)
        return {"GB/s": (2 * inputs["x"].nbytes + parameters) / ms / 1e6}


class RMSNormGatedBaseline(Baseline):
    """vLLM's RMSNormGated.forward on a layer built with the op enabled, as for an unquantized model on ROCm:
    forward_hip, FLA's Triton kernel. A quantized model leaves it disabled and runs forward_native.
    """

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
        from vllm.model_executor.layers.layernorm import RMSNormGated  # on use: AKLR also loads without vLLM

        layer = _rms_norm_gated(x.shape[-1], eps, group_size, norm_before_gate, activation)
        layer.weight.data = weight
        return RMSNormGated.forward(layer, x, z)

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """GB/s read and written: x, z when given, weight and out."""
        gate = inputs["z"]
        activations = 2 * inputs["x"].nbytes + (0 if gate is None else gate.nbytes)
        return {"GB/s": (activations + inputs["weight"].nbytes) / ms / 1e6}


class GemmaRMSNormBaseline(Baseline):
    """vLLM's GemmaRMSNorm.forward_native under a default VllmConfig's IR priority and torch wrapping."""

    def run(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None,
        weight: torch.Tensor,
        variance_epsilon: float,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        # on use: AKLR also loads without vLLM
        from vllm._aiter_ops import rocm_aiter_ops
        from vllm.utils.system_utils import set_env_var

        # vLLM caches what it reads: restore the environment, then refresh the cache
        with ExitStack() as stack:
            stack.callback(rocm_aiter_ops.refresh_env_variables)
            stack.enter_context(set_env_var("VLLM_ROCM_USE_AITER", "1"))
            rocm_aiter_ops.refresh_env_variables()
            from vllm import ir
            from vllm.model_executor.layers.layernorm import GemmaRMSNorm

            config = _default_vllm_config()
            layer = SimpleNamespace(weight=weight, variance_epsilon=variance_epsilon)
            with (
                config.kernel_config.ir_op_priority.set_priority(),
                ir.enable_torch_wrap(config.compilation_config.ir_enable_torch_wrap),
            ):
                return GemmaRMSNorm.forward_native(layer, x, residual)

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """GB/s read and written: x, weight and out, and residual and residual_out when given."""
        tensors = 2 if inputs["residual"] is None else 4
        return {"GB/s": (tensors * inputs["x"].nbytes + inputs["weight"].nbytes) / ms / 1e6}


@functools.cache
def _default_vllm_config() -> Any:
    """A default VllmConfig, whose platform defaults set the IR priority vLLM's workers install. The priority
    follows VLLM_ROCM_USE_AITER as it is when this is first called.
    """
    from vllm.config import VllmConfig  # on use: AKLR also loads without vLLM

    return VllmConfig()


@functools.cache
def _rms_norm_gated(
    hidden_size: int, eps: float, group_size: int | None, norm_before_gate: bool, activation: str
) -> Any:
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.layernorm import RMSNormGated

    config = VllmConfig()
    config.compilation_config.enable_custom_op_by_default("rms_norm_gated")
    with set_current_vllm_config(config):
        return RMSNormGated(hidden_size, eps, group_size, norm_before_gate, activation=activation)
