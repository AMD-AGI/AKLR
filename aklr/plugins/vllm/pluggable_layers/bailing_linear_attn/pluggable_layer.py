# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from types import SimpleNamespace
from typing import Any

import torch
from vllm.model_executor.layers.mamba.linear.bailing_linear_attn import BailingMoELinearAttention

from aklr.core.runtime import dispatcher
from aklr.plugins.vllm.pluggable_layers import vllm_pluggable_layer
from aklr.plugins.vllm.pluggable_layers.bailing_linear_attn.operator import BailingLinearAttentionDecode


@vllm_pluggable_layer(
    target="vllm.model_executor.layers.mamba.linear.bailing_linear_attn.BailingMoELinearAttention",
    version="==0.35.0",
)
class AklrBailingMoELinearAttention(BailingMoELinearAttention):  # type: ignore[misc]  # vLLM is optional
    """vLLM's BailingMoELinearAttention with its _decode_infer served by AKLR: the kernel picked for a call,
    else vLLM's own. _forward calls it for a step of decode tokens only, and linear_attention_prefill_and_mix
    for the decode tokens of a mixed step; prefill and the layer's projections, norms and rotary embedding
    stay vLLM's.

    A step of speculative decoding, whose state_indices_tensor_d has two dims, or one without that tensor
    runs vLLM's method on the layer's own attn_metadata. Of any other the method reads only
    state_indices_tensor_d, num_decode_tokens and num_decodes, so the dispatcher's fallback runs it on those.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._dispatch_decode = dispatcher(
            BailingLinearAttentionDecode,
            fallback=lambda q, k, v, kv_cache, slope_rate, indices, count, decodes: (
                BailingMoELinearAttention._decode_infer(
                    self,
                    q,
                    k,
                    v,
                    kv_cache,
                    None,
                    SimpleNamespace(
                        state_indices_tensor_d=indices, num_decode_tokens=count, num_decodes=decodes
                    ),
                )
            ),
        )

    def _decode_infer(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        kv_cache: torch.Tensor,
        state_indices_tensor: torch.Tensor,
        attn_metadata: Any,
    ) -> torch.Tensor:
        indices = getattr(attn_metadata, "state_indices_tensor_d", None)
        if indices is None or indices.dim() != 1:
            return BailingMoELinearAttention._decode_infer(
                self, q, k, v, kv_cache, state_indices_tensor, attn_metadata
            )
        hidden = self._dispatch_decode(
            q,
            k,
            v,
            kv_cache,
            self.tp_slope,
            indices,
            attn_metadata.num_decode_tokens,
            attn_metadata.num_decodes,
        )
        # Evaluation takes out alone or as a tuple of one; vLLM's callers take the tensor
        return hidden[0] if isinstance(hidden, tuple) else hidden
