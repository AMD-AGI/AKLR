# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.model_executor.layers.mamba.short_conv import ShortConv
from vllm.v1.attention.backends.short_conv_attn import ShortConvAttentionMetadata

from aklr.core.runtime import dispatcher
from aklr.plugins.vllm.pluggable_layers import vllm_pluggable_layer
from aklr.plugins.vllm.pluggable_layers.short_conv.operator import ShortConvDecode


def _plain(linear: Any) -> bool:
    """Whether a projection of the layer is vLLM's unsharded, unquantized linear layer: no LoRA wrapper,
    tensor parallel size 1.
    """
    return (
        isinstance(linear, LinearBase)
        and linear.tp_size == 1
        and isinstance(linear.quant_method, UnquantizedLinearMethod)
    )


def decode_call(layer: Any, hidden_states: torch.Tensor, output: torch.Tensor) -> dict[str, Any] | None:
    """ShortConvDecode's call for layer.forward_cuda(hidden_states, output) in the current step: its
    arguments, the layer's weights and conv state, and the step's decode slots, all as they are. None for a
    step that is not of decode requests only, of speculative tokens, of the conv state stored dim first, or
    of a layer whose projections are sharded, quantized or wrapped. It reads no device value.
    """
    metadata = get_forward_context().attn_metadata
    step = metadata.get(layer.prefix) if isinstance(metadata, dict) else None
    if not (
        isinstance(step, ShortConvAttentionMetadata)
        and step.num_prefills == 0
        and step.num_decode_tokens > 0
        and step.num_accepted_tokens is None
        and step.state_indices_tensor_d is not None
        and step.state_indices_tensor_d.ndim == 2
        and step.state_indices_tensor_d.shape[1] == 1
        and not is_conv_state_dim_first()
        and all(_plain(linear) for linear in (layer.in_proj, layer.conv, layer.out_proj))
    ):
        return None
    conv_weight = layer.conv.weight
    return ShortConvDecode.definition.bind(
        (
            hidden_states,
            output,
            layer.kv_cache[0],
            step.state_indices_tensor_d[: step.num_decode_tokens, 0],
            layer.in_proj.weight,
            conv_weight.view(conv_weight.size(0), conv_weight.size(2)),
            layer.out_proj.weight,
            layer.in_proj.bias,
            layer.conv.bias,
            layer.out_proj.bias,
        ),
        {},
    )


@vllm_pluggable_layer(target="vllm.model_executor.layers.mamba.short_conv.ShortConv", version="==0.35.0")
class AklrShortConv(ShortConv):  # type: ignore[misc]  # vLLM is optional
    """vLLM's ShortConv with forward_cuda served by AKLR on a decode-only step: the kernel picked for the
    call, else vLLM's own. forward still calls torch.ops.vllm.short_conv, which vLLM keeps out of compiled
    graphs and runs eagerly in a captured one, and which calls forward_cuda on ROCm.

    A step the operator does not take, such as a profile run, a step with prefill or speculative tokens, or
    a layer with sharded or quantized projections, runs vLLM's method. The choice is made before anything is
    written; the dispatcher's fallback runs vLLM's method on the same step.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._dispatch_decode = dispatcher(
            ShortConvDecode,
            fallback=lambda hidden_states, output, *held: ShortConv.forward_cuda(self, hidden_states, output),
        )

    def forward_cuda(self, hidden_states: torch.Tensor, output: torch.Tensor) -> Any:
        call = decode_call(self, hidden_states, output)
        if call is None or not ShortConvDecode.supports(call):
            return ShortConv.forward_cuda(self, hidden_states, output)
        return self._dispatch_decode(*call.values())
