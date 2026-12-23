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

    A call the operator does not take, such as one of speculative decoding, runs vLLM's method on the
    layer's own attn_metadata. One it takes reads only state_indices_tensor_d, num_decode_tokens and
    num_decodes of it, so the dispatcher's fallback runs vLLM's method on those.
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
        call = BailingLinearAttentionDecode.definition.bind(
            (
                q,
                k,
                v,
                kv_cache,
                self.tp_slope,
                getattr(attn_metadata, "state_indices_tensor_d", None),
                attn_metadata.num_decode_tokens,
                attn_metadata.num_decodes,
            ),
            {},
        )
        if not BailingLinearAttentionDecode.supports(call):
            return BailingMoELinearAttention._decode_infer(
                self, q, k, v, kv_cache, state_indices_tensor, attn_metadata
            )
        hidden = self._dispatch_decode(*call.values())
        # Evaluation takes out alone or as a tuple of one; vLLM's callers take the tensor
        return hidden[0] if isinstance(hidden, tuple) else hidden
