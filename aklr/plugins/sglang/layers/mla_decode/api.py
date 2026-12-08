# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.aiter.provider.mla import flash_mla_with_kvcache
from aklr.plugins.sglang.hook import sglang_route
from aklr.plugins.sglang.layers.mla_decode.contract import MLA_DECODE

__all__ = ["dcp_target_verify", "key_buffer", "mla_decode"]


@api(MLA_DECODE)
def mla_decode(q, kv_cache, kv_indptr, kv_indices, sm_scale=192**-0.5, output=None): ...


@sglang_route(
    "sglang.srt.layers.attention.triton_backend.TritonAttnBackend.forward_decode",
    versions=("0.5.22", "0.5.23", "1.0.0"),
)
def _forward_decode(
    self, q, k, v, layer, forward_batch, save_kv_cache=True, sinks=None, score_mod=None, aux_tensors=None
):
    """MLA decode with a page-size-1 latent cache and no extras as one op, after sglang's own KV
    write; every other decode runs sglang's forward_decode."""
    if (
        not self.use_mla
        or self.dcp_size > 1
        or self.page_size != 1
        or self.enable_deterministic
        or sinks is not None
        or score_mod is not None
        or aux_tensors is not None
        or layer.k_scale is not None
        or layer.tp_k_head_num != 1
        or layer.logit_cap
        or (layer.sliding_window_size is not None and layer.sliding_window_size > -1)
        or (layer.xai_temperature_len or -1) > 0
    ):
        return FallbackReason.OUT_OF_CONTRACT
    metadata = self.forward_metadata
    arguments = {
        "q": q.reshape(-1, layer.tp_q_head_num, layer.qk_head_dim),
        "kv_cache": key_buffer(self, layer.layer_id),
        "kv_indptr": metadata.kv_indptr,
        "kv_indices": metadata.kv_indices,
        "sm_scale": layer.scaling,
    }
    reason = mla_decode.fallback_reason(**arguments)
    if reason is not None:
        return reason
    if save_kv_cache:
        from sglang.srt.layers.attention.triton_backend import KVWriteLoc

        if getattr(self, "kv_layers", None) is not None:
            # sglang 1.0.0: through the layer's KV router, with every window sub-pool's write ids
            loc = KVWriteLoc.for_batch(forward_batch, window_locs=self._window_write_locs())
            self.kv_layers.layer(layer.layer_id).store(layer, loc, k, v)
        else:
            loc = KVWriteLoc.for_batch(forward_batch, swa_loc=metadata.swa_out_cache_loc)
            self.token_to_kv_pool.set_kv_buffer(layer, loc, k, v)
    output = mla_decode(**arguments)
    if isinstance(output, FallbackReason):
        raise RuntimeError(f"mla_decode declined after its KV write: {output}")
    return output.view(-1, layer.tp_q_head_num * layer.v_head_dim)


# the lse sglang gives a row that sees none of this rank's tokens; the cross-rank merge weighs it as nothing
_EMPTY_LSE = -1e30


def dcp_target_verify(self, q, layer, k_descale, n_rows):
    """DCP target verify on aiter's cp schedule as one op call: each query row reads this rank's shard
    of its request, prefix and window, up to its own global position, which is the causal mask.
    Returns the partial and its natural-log lse for sglang's cross-rank merge. Kimi-K3's route of
    AiterAttnBackend._forward_verify_asm_cprr calls it for every query its core did not pack; the hook
    takes one route a target."""
    import torch

    if layer.logit_cap or self.page_size != 1:
        return FallbackReason.OUT_OF_CONTRACT
    metadata = self.forward_metadata
    heads, table = layer.tp_q_head_num, metadata.verify_token_table
    kv_cache = key_buffer(self, layer.layer_id)
    if kv_cache.dtype == torch.uint8:
        kv_cache = kv_cache.view(self.kv_cache_dtype)
    arguments = {
        "q": q.view(n_rows, 1, heads, layer.qk_head_dim),
        "kv_cache": kv_cache.view(-1, 1, 1, layer.qk_head_dim),
        "block_table": table,
        "head_dim_v": layer.v_head_dim,
        "sm_scale": layer.scaling,
        "kv_cache_format": "fp8_e4m3",
        "kv_scale": self._resolve_fp8_kv_scale_float(layer, k_descale),
        "return_lse": True,
    }
    stand_in = table.new_empty((n_rows,))
    reason = flash_mla_with_kvcache.fallback_reason(cache_seqlens=stand_in, **arguments)
    if reason is not None:
        return reason
    lens, empty = _causal_shard_lens(self, metadata, n_rows)
    result = flash_mla_with_kvcache(cache_seqlens=lens, **arguments)
    if isinstance(result, FallbackReason):
        raise RuntimeError(f"flash_mla_with_kvcache declined after its dispatch check: {result}")
    output, lse = result
    # sglang masks only requests whose whole shard is empty, not rows empty under the causal limit
    output = output.view(n_rows, heads, -1).masked_fill_(empty[:, None, None], 0)
    return output, lse.view(n_rows, heads).masked_fill_(empty[:, None], _EMPTY_LSE)


def key_buffer(backend, layer_id):
    """The layer's key buffer as the attention backend reads it: through its KV layer router (sglang 1.0.0), else
    from its pool."""
    layers = getattr(backend, "kv_layers", None)
    if layers is not None:
        return layers.read(layer_id).key()
    return backend.token_to_kv_pool.get_key_buffer(layer_id)


def _causal_shard_lens(backend, metadata, n_rows):
    """Per query row, this rank's tokens at or before the row's global position: row i of a request of
    global length L (window included) reads the first ceil((L - q_len + i + 1 - rank) / size) entries
    of the shard. Rows of length 0 get their first table entry, which the kernel reads anyway, set to
    the padding slot 0. Once a forward; a cuda graph capture recomputes (its warm-up shares the metadata)."""
    import torch
    from sglang.srt.runtime_context import get_parallel

    capturing = torch.cuda.is_current_stream_capturing()
    cached = getattr(metadata, "_aklr_causal_shard_lens", None)
    if cached is not None and cached[0] == capturing:
        return cached[1:]

    size, rank, q_len = backend.dcp_world_size, get_parallel().attn_dcp_rank, metadata.max_q_len
    indptr = metadata.global_kv_indptr
    bs = n_rows // q_len
    visible = (indptr[1 : bs + 1] - indptr[:bs] - q_len + 1 - rank + size - 1).unsqueeze(1)
    visible = visible + torch.arange(q_len, dtype=indptr.dtype, device=indptr.device)
    lens = (visible.clamp_min(0) // size).view(n_rows).to(torch.int32)
    empty = lens == 0
    metadata.verify_token_table[:n_rows, 0].masked_fill_(empty, 0)
    metadata._aklr_causal_shard_lens = (capturing, lens, empty)
    return lens, empty
