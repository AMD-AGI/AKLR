# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.mamba.gdn.kimi_gdn_linear_attn import KimiGatedDeltaNetAttention
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

from aklr.core.runtime import dispatcher
from aklr.plugins.vllm.pluggable_layers import vllm_pluggable_layer
from aklr.plugins.vllm.pluggable_layers.kimi_gdn_linear_attn.operator import KimiDeltaAttentionDecode


@vllm_pluggable_layer(
    target="vllm.model_executor.layers.mamba.gdn.kimi_gdn_linear_attn.KimiGatedDeltaNetAttention",
    version="==0.35.0",
)
class AklrKimiGatedDeltaNetAttention(KimiGatedDeltaNetAttention):  # type: ignore[misc]  # vLLM is optional
    """vLLM's KimiGatedDeltaNetAttention with the plain decode steps of its _forward served by AKLR: the
    kernel picked for a call, else vLLM's own. The step's metadata and the layer's states are read at the
    call and passed explicitly. Prefill, mixed and speculative steps, and steps without this layer's metadata,
    run vLLM's method; its projections and o_proj in forward stay vLLM's.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)

        # by the operator's names: the dispatcher may pass the inputs by name. The extracted ones are dropped:
        # vLLM's method, decorated as it is, reads them again from the same forward context and layer. Its
        # graph break sees no open capture segment inside this method's own break, so it runs the method.
        def original(
            mixed_qkv: torch.Tensor,
            g1: torch.Tensor,
            g2: torch.Tensor,
            beta: torch.Tensor,
            core_attn_out: torch.Tensor,
            *extracted: Any,
            **named: Any,
        ) -> None:
            KimiGatedDeltaNetAttention._forward(self, mixed_qkv, g1, g2, beta, core_attn_out)

        self._dispatch_decode = dispatcher(KimiDeltaAttentionDecode, fallback=original)

    @eager_break_during_capture
    def _forward(
        self,
        mixed_qkv: torch.Tensor,
        g1: torch.Tensor,
        g2: torch.Tensor,
        beta: torch.Tensor,
        core_attn_out: torch.Tensor,
    ) -> None:
        attn_metadata = get_forward_context().attn_metadata
        step = attn_metadata.get(self.prefix) if isinstance(attn_metadata, dict) else None
        if not (
            isinstance(step, GDNAttentionMetadata)
            and step.num_prefills == 0
            and step.spec_sequence_masks is None
            and step.non_spec_state_indices_tensor is not None
            and self.conv1d.bias is None
        ):
            return KimiGatedDeltaNetAttention._forward(self, mixed_qkv, g1, g2, beta, core_attn_out)
        conv_state, recurrent_state = self.kv_cache
        weight = self.conv1d.weight
        self._dispatch_decode(
            mixed_qkv,
            g1,
            g2,
            beta,
            core_attn_out,
            conv_state if is_conv_state_dim_first() else conv_state.transpose(-1, -2),
            weight.view(weight.size(0), weight.size(2)),
            recurrent_state,
            self.A_log,
            self.dt_bias,
            self.o_norm.weight,
            step.non_spec_state_indices_tensor,
            step.num_actual_tokens,
            step.num_decodes,
            self.o_norm.eps,
            self.gate_lower_bound,
        )
        return None
