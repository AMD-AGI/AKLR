# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import sys

from aklr.core.platform import env
from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.sglang.hook import sglang_route
from aklr.plugins.sglang.layers.dsv4_sparse_prefill.contract import DSV4_SPARSE_PREFILL

__all__ = ["dsv4_sparse_prefill"]


@api(DSV4_SPARSE_PREFILL)
def dsv4_sparse_prefill(
    q,
    kv,
    indices,
    indptr,
    attn_sink,
    sm_scale=512**-0.5,
    extend_kv=None,
    extend_indices=None,
    extend_indptr=None,
    output=None,
): ...


# DeepSeek-V4's sparse prefill on gfx950 (DeepseekV4HipRadixBackend._forward_prefill_opus, sglang 1.0.0). The method
# calls sglang's opus_sparse_prefill, which calls aiter's pa_sparse_prefill_opus; neither is routed by the aiter
# the image ships, so the route replaces the method. It runs sglang's own preparation as the method does (the
# step's cached OPUS state and SWA CSR, the layer's dequantized SWA rows and, for ratios 1 and 2, the compressed
# rows and their top-k CSR), hands the attention to dsv4_sparse_prefill instead of opus_sparse_prefill, and applies
# sglang's inverse RoPE to the result. Where the op falls back, sglang's opus_sparse_prefill runs on the inputs
# already prepared: nothing is prepared twice. Where AKLR_DISABLE names the contract, sglang's own method runs.
_HIP = "sglang.srt.layers.attention.deepseek_v4_backend_hip_radix"


@sglang_route(f"{_HIP}.DeepseekV4HipRadixBackend._forward_prefill_opus", versions=("1.0.0",))
def _forward_prefill_opus(
    self, q, layer_id, compress_ratio, forward_batch, core_attn_metadata, attn_sink, inv_rope
):
    """_forward_prefill_opus with the attention as one op call, returned as it returns it, [tokens, heads, 512]."""
    if DSV4_SPARSE_PREFILL.contract_id in env.disabled_contracts():
        return FallbackReason.DISABLED
    hip = sys.modules[_HIP]
    pool = self.token_to_kv_pool
    num_tokens = q.shape[0]
    state = self._opus_prefill_state
    if state is None or state.cache.num_qo_tokens != num_tokens:
        cache = self._build_opus_prefill_cache(forward_batch, core_attn_metadata, num_tokens)
        swa_csr = hip.combined_to_csr(
            cache.c0_combined_indices, cache.c0_combined_lens, 0, cache.swa_token_ids.shape[0]
        )
        state = self._opus_prefill_state = hip._OpusPrefillState(cache, swa_csr)
    cache = state.cache
    num_swa_rows = cache.swa_token_ids.shape[0]
    swa_rows = self.opus_prefill_workspace.get(num_swa_rows)
    hip.dequantize_k_cache_paged_dsv4(
        pool.get_swa_key_buffer_radix(layer_id),
        cache.swa_token_ids,
        page_size=cache.swa_page_size,
        out=swa_rows,
        layout=pool.get_swa_key_layout(),
    )
    swa_kv = swa_rows.view(num_swa_rows, -1)
    if compress_ratio == 0:
        kv, csr, extend = swa_kv, state.swa_csr, {}
    else:
        kv, csr = self._opus_compressed_inputs(state, layer_id, compress_ratio, core_attn_metadata)
        extend = {"extend_kv": swa_kv, "extend_csr": state.swa_csr}
    q = q.contiguous()
    out = _attention(q, kv, csr, attn_sink, self.softmax_scale, **extend)
    if isinstance(out, FallbackReason):
        out = hip.opus_sparse_prefill(q, kv, csr, attn_sink, self.softmax_scale, **extend)
    if inv_rope is not None:
        hip._apply_inverse_rope(out, inv_rope)
    return out


def _attention(q, kv, csr, attn_sink, softmax_scale, extend_kv=None, extend_csr=None):
    """opus_sparse_prefill's call as one dsv4_sparse_prefill call; a FallbackReason where the op does not take it."""
    indices, indptr = csr
    extend = {}
    if extend_kv is not None:
        extend = {"extend_kv": extend_kv, "extend_indices": extend_csr[0], "extend_indptr": extend_csr[1]}
    return dsv4_sparse_prefill(
        q=q, kv=kv, indices=indices, indptr=indptr, attn_sink=attn_sink, sm_scale=softmax_scale, **extend
    )
