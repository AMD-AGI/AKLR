# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.vllm.hook import vllm_route
from aklr.plugins.vllm.models.ergo.qkv_insert.contract import ERGO_QKV_INSERT

__all__ = ["ergo_qkv_norm_rope_insert"]

_ATTENTION = "vllm.models.ergo.amd.attention.ErgoAttention"
# the ROCm nightly 44d15cc4 with Ergo's AMD path (vllm/vllm-openai-rocm:amazon-fmr-ergo-36a9c105)
_ERGO_NIGHTLY = "0.35.0rc1.dev928"


@api(ERGO_QKV_INSERT)
def ergo_qkv_norm_rope_insert(
    x,
    weight,
    positions,
    slots,
    cos_sin_cache,
    q_norm_weight,
    k_norm_weight,
    eps,
    kv_cache,
    k_scale,
    v_scale,
    *,
    storage="row_major",
    q=None,
): ...


@vllm_route(f"{_ATTENTION}.forward", f"{_ATTENTION}.core", versions=(_ERGO_NIGHTLY,))
def _core(self, positions, x):
    """A verify step of decode rows alone: the layer's front as one op call that leaves the query dense and k / v in
    the cache, then vLLM's attention on the query without k / v (as vLLM's own path after amd_kernels' launch). Any
    other step, and a layer whose wqkv vLLM did not pack for amd_kernels (route attn_qkv_fused off), is vLLM's."""
    from vllm.model_executor.layers.attention.attention import get_attention_context
    from vllm.models.ergo.amd.akr_attention import decode_only

    attn, akr = self.attn, self.akr
    if akr.wqkv_packed is None or not decode_only(attn.layer_name):
        return FallbackReason.OUT_OF_CONTRACT
    _, _, kv_cache, slots = get_attention_context(attn.layer_name)
    if slots is None or kv_cache.numel() == 0:
        return FallbackReason.OUT_OF_CONTRACT
    # the cache in the dtype vLLM's backend reads it as (an fp8 cache's e4m3 view)
    kv_cache = kv_cache.view(attn.impl._split_kv_cache(kv_cache, use_typed=True)[0].dtype)
    q = ergo_qkv_norm_rope_insert(
        x,
        akr.wqkv_packed,
        positions,
        slots,
        self.rotary_emb.cos_sin_cache if akr.is_local else None,
        self.q_norm.weight,
        self.k_norm.weight,
        self.eps,
        kv_cache,
        # the layer's 0-d scales as one element (a view: graph replays read the same buffers)
        attn._k_scale.view(1),
        attn._v_scale.view(1),
        storage="ergo_vllm",
    )
    if isinstance(q, FallbackReason):
        return q
    return attn(q, None, None)
