# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch
from vllm.model_executor.layers.mamba.gdn.olmo_gdn_linear_attn import OlmoHybridGatedDeltaNetAttention
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import QwenGatedDeltaNetAttention

from aklr.core.runtime import dispatcher
from aklr.plugins.vllm.pluggable_layers import vllm_pluggable_layer
from aklr.plugins.vllm.pluggable_layers.qwen_gdn_linear_attn.operator import GDNOutputProjection


def output_projection_call(layer: Any, core_attn_out: torch.Tensor, z: torch.Tensor) -> dict[str, Any]:
    """GDNOutputProjection's call for layer._output_projection(core_attn_out, z): its arguments and what the
    layer holds, by name.
    """
    return GDNOutputProjection.definition.bind(
        (
            core_attn_out,
            z,
            layer.norm.weight,
            getattr(layer.out_proj, "weight", None),
            layer.norm.eps,
            layer.norm.activation,
            layer.norm.norm_before_gate,
            layer.out_proj.tp_size,
            layer.out_proj.__class__.__name__,
            layer.out_proj.quant_method.__class__.__name__,
            layer.norm.group_size,
        ),
        {},
    )


@vllm_pluggable_layer(
    target="vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn.QwenGatedDeltaNetAttention",
    version="==0.35.0",
)
class AklrQwenGatedDeltaNetAttention(QwenGatedDeltaNetAttention):  # type: ignore[misc]  # vLLM is optional
    """vLLM's QwenGatedDeltaNetAttention with its _output_projection served by AKLR: the kernel picked for a
    call, else vLLM's own. Its forward paths are vLLM's; those that fuse the gated norm into another kernel
    do not call _output_projection and stay so.

    A call the operator does not take, such as one through a quantized, LoRA-wrapped or weightless out_proj
    or of fp16 activations, runs vLLM's method without the dispatcher: under torch.compile the compiler then
    traces vLLM's method as it would without AKLR, and never asks the operator for outputs it cannot infer.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._dispatch_output_projection = dispatcher(
            GDNOutputProjection,
            fallback=lambda core_attn_out, z, *held: QwenGatedDeltaNetAttention._output_projection(
                self, core_attn_out, z
            ),
        )

    def _output_projection(self, core_attn_out: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        call = output_projection_call(self, core_attn_out, z)
        if not GDNOutputProjection.supports(call):
            return QwenGatedDeltaNetAttention._output_projection(self, core_attn_out, z)
        return self._dispatch_output_projection(*call.values())


@vllm_pluggable_layer(
    target="vllm.model_executor.layers.mamba.gdn.olmo_gdn_linear_attn.OlmoHybridGatedDeltaNetAttention",
    version="==0.35.0",
)
class AklrOlmoHybridGatedDeltaNetAttention(OlmoHybridGatedDeltaNetAttention):  # type: ignore[misc]  # vLLM is optional
    """vLLM's OlmoHybridGatedDeltaNetAttention with the _output_projection it inherits from
    QwenGatedDeltaNetAttention served by AKLR: the kernel picked for a call, else vLLM's own. Its forward,
    vLLM's olmo_hybrid_gdn_full_forward op, runs QwenGatedDeltaNetAttention.forward on this layer, which
    calls it. A call the operator does not take runs vLLM's method without the dispatcher.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._dispatch_output_projection = dispatcher(
            GDNOutputProjection,
            fallback=lambda core_attn_out, z, *held: OlmoHybridGatedDeltaNetAttention._output_projection(
                self, core_attn_out, z
            ),
        )

    def _output_projection(self, core_attn_out: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        call = output_projection_call(self, core_attn_out, z)
        if not GDNOutputProjection.supports(call):
            return OlmoHybridGatedDeltaNetAttention._output_projection(self, core_attn_out, z)
        return self._dispatch_output_projection(*call.values())
