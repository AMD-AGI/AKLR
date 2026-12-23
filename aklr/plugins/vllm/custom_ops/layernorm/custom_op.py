# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch
from vllm.model_executor.layers.layernorm import GemmaRMSNorm, LayerNorm, RMSNorm, RMSNormGated

from aklr.core.runtime import dispatcher
from aklr.plugins.vllm.custom_ops import vllm_custom_op
from aklr.plugins.vllm.custom_ops.layernorm import operator


@vllm_custom_op(target="vllm.model_executor.layers.layernorm.RMSNorm", version="==0.35.0")
class AklrRMSNorm(RMSNorm):  # type: ignore[misc]  # vLLM's class, not installed where lint runs
    """vLLM's RMSNorm with forward_native served by AKLR: the kernel picked for a call, else vLLM's own."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)

        def native(x: torch.Tensor, residual: torch.Tensor | None, *_layer_inputs: Any) -> Any:
            return RMSNorm.forward_native(self, x, residual)

        self._dispatch = dispatcher(operator.RMSNorm, fallback=native)

    def forward_native(
        self, x: torch.Tensor, residual: torch.Tensor | None = None
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        result = self._dispatch(
            x,
            residual,
            self.weight,
            self.variance_epsilon,
            self.variance_size_override,
            self.pass_weight,
            self.pass_weight_add,
        )
        if residual is None and isinstance(result, tuple):
            return result[0]
        return result


@vllm_custom_op(target="vllm.model_executor.layers.layernorm.GemmaRMSNorm", version="==0.35.0")
class AklrGemmaRMSNorm(GemmaRMSNorm):  # type: ignore[misc]  # vLLM's class, not installed where lint runs
    """vLLM's GemmaRMSNorm with forward_native served by AKLR: the kernel picked for a call, else vLLM's
    own.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)

        def native(x: torch.Tensor, residual: torch.Tensor | None, *_layer_inputs: Any) -> Any:
            return GemmaRMSNorm.forward_native(self, x, residual)

        self._dispatch = dispatcher(operator.GemmaRMSNorm, fallback=native)

    def forward_native(
        self, x: torch.Tensor, residual: torch.Tensor | None = None
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        result = self._dispatch(x, residual, self.weight, self.variance_epsilon)
        if residual is None and isinstance(result, tuple):
            return result[0]
        return result


@vllm_custom_op(target="vllm.model_executor.layers.layernorm.LayerNorm", version="==0.35.0")
class AklrLayerNorm(LayerNorm):  # type: ignore[misc]  # vLLM's class, not installed where lint runs
    """vLLM's LayerNorm with forward_native served by AKLR: the kernel picked for a call, else vLLM's own."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)

        def native(x: torch.Tensor, *_layer_inputs: Any) -> torch.Tensor:
            return LayerNorm.forward_native(self, x)

        self._dispatch = dispatcher(operator.LayerNorm, fallback=native)

    def forward_native(self, x: torch.Tensor) -> torch.Tensor:
        return self._dispatch(x, self.weight, self.eps, self.bias)


@vllm_custom_op(target="vllm.model_executor.layers.layernorm.RMSNormGated", version="==0.35.0")
class AklrRMSNormGated(RMSNormGated):  # type: ignore[misc]  # vLLM's class, not installed where lint runs
    """vLLM's RMSNormGated with its forward served by AKLR: the kernel picked for a call, else vLLM's own."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)

        def native(
            x: torch.Tensor,
            weight: torch.Tensor,
            eps: float,
            norm_before_gate: bool,
            activation: str,
            z: torch.Tensor | None = None,
            group_size: int | None = None,
        ) -> torch.Tensor:
            return RMSNormGated.forward(self, x, z)

        self._dispatch = dispatcher(operator.RMSNormGated, fallback=native)

    def forward(self, x: torch.Tensor, z: torch.Tensor | None = None) -> torch.Tensor:
        return self._dispatch(
            x, self.weight, self.eps, self.norm_before_gate, self.activation, z, self.group_size
        )
