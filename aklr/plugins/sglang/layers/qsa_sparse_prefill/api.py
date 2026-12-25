# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.sglang.hook import sglang_route
from aklr.plugins.sglang.layers.qsa_sparse_prefill.contract import QSA_SPARSE_PREFILL

__all__ = ["qsa_sparse_prefill"]


@api(QSA_SPARSE_PREFILL)
def qsa_sparse_prefill(
    q,
    k_cache,
    v_cache,
    req_to_token,
    req_pool_indices,
    cu_seqlens_q,
    seq_lens,
    topk_indices,
    sm_scale=0.0625,
    output=None,
): ...


# A chunk with no cached prefix attends only its own rows, which sglang's kernel reads from the chunk's K/V without
# packing anything: below this many rows it is faster than the op (measured on MI355X).
NO_PREFIX_MIN_ROWS = 1024
# A chunk without a cached prefix on an fp8 pool reaches the op through a table of 2 * rows positions a request (as
# wide as the contract's Points need): past this many entries (16 MiB) such a chunk of many requests stays with sglang.
CHUNK_TABLE_MAX_ENTRIES = 1 << 22


def _takes(self, layer, forward_batch, save_kv_cache, topk_indices):
    """Where the op reads forward_extend's call from: "pool" for the plain prefill branch, whose current chunk is
    written to the pool; "chunk" for one with no cached prefix on an fp8 pool, which sglang attends with the chunk's
    own bf16 K/V rather than the pool's fp8 copy (the op reads them as they are); None for what stays with sglang:
    the speculative branches (verify, draft extend), context parallelism, a call that does not write the chunk, a pool
    that keeps only this rank's pages (sglang 1.0.0's logical-page KV sharding: its extend reads the prefix from the
    shard scratch by that scratch's slot table), a chunk with no cached prefix and few rows, and one on an fp8 pool of
    so many requests that its table would pass CHUNK_TABLE_MAX_ENTRIES."""
    import torch

    if topk_indices is None or not save_kv_cache:
        return None
    if self._kv_shard_pool is not None:
        return None
    if self._is_speculative_paged_mode(forward_batch.forward_mode):
        return None
    if getattr(forward_batch, "attn_cp_metadata", None) is not None:
        from sglang.srt.layers.cp.utils import is_cp_active

        if is_cp_active(forward_batch):
            return None
    extend = forward_batch.extend_seq_lens_cpu
    lengths = forward_batch.seq_lens_cpu
    if extend is None or lengths is None or sum(int(x) for x in extend) != topk_indices.shape[0]:
        return None
    if any(int(n) != int(e) for n, e in zip(lengths, extend)):
        return "pool"
    if topk_indices.shape[0] < NO_PREFIX_MIN_ROWS:
        return None
    # the layer's pool as the write below reaches it (no wait for a load-back: only its dtype is read)
    if self.kv_layers.layer(layer.layer_id).key().dtype == torch.bfloat16:
        return "pool"
    return "chunk" if len(extend) * 2 * topk_indices.shape[0] <= CHUNK_TABLE_MAX_ENTRIES else None


def _chunk_as_pool(k, v, layer, extend, cu_seqlens_q):
    """The chunk's own K/V as a pool of its rows and a table of 2 * rows positions a request that puts request b's
    position p at row cu_seqlens_q[b] + p (positions past a request's rows, which no row attends, clamped into the
    chunk)."""
    import torch

    rows = sum(extend)
    k_rows = k[:rows].reshape(rows, -1, layer.head_dim).contiguous()
    v_rows = v[:rows].reshape(rows, -1, layer.head_dim).contiguous()
    positions = torch.arange(2 * rows, dtype=torch.int32, device=cu_seqlens_q.device)
    table = (cu_seqlens_q[:-1, None] + positions[None, :]).clamp_(max=rows - 1)
    requests = torch.arange(len(extend), dtype=torch.int32, device=cu_seqlens_q.device)
    return k_rows, v_rows, table, requests


# QwenSparseAttnBackend's sparse attention for prefill (forward_extend's non-speculative branch): the chunk's K/V go
# to the pool as sglang writes them, then the op reads every selected token straight from the pool; sglang packs every
# request's whole context into a bf16 copy and runs its Triton kernel on that (or, without a cached prefix, on the
# chunk's own bf16 K/V, which a bf16 pool holds unchanged and the op reads in place of an fp8 pool). Around sglang's
# call: when the op declines after the write, sglang's own chain runs without writing the chunk again. sglang 1.0.0
# writes and reads a layer's K and V through the pool's layer router (0.5.23 through the pool's own set_kv_buffer and
# get_key_buffer), as the route does.
@sglang_route(
    "sglang.srt.layers.attention.qwen_sparse_attn_backend.QwenSparseAttnBackend.forward_extend",
    versions=("1.0.0",),
    around=True,
)
def _forward_extend(
    orig, self, q, k, v, layer, forward_batch, save_kv_cache=True, topk_indices=None, **kwargs
):
    """forward_extend's prefill attention as one op call after the pool write, returned as it returns it,
    [rows, heads * dim] (DP padding rows zero); sglang's own call for what the op does not take."""
    import torch
    import torch.nn.functional as F

    source = _takes(self, layer, forward_batch, save_kv_cache, topk_indices)
    if source is None:
        return orig(
            self,
            q,
            k,
            v,
            layer,
            forward_batch,
            save_kv_cache=save_kv_cache,
            topk_indices=topk_indices,
            **kwargs,
        )
    # sglang's own write, then the layer's K and V as its attention reads them (once a layer-wise host load-back
    # brought them in), or the chunk's own
    self.kv_layers.layer(layer.layer_id).store(layer, forward_batch.out_cache_loc, k, v)
    q = q.reshape(-1, layer.tp_q_head_num, layer.head_dim)
    rows = topk_indices.shape[0]
    cu_seqlens_q = F.pad(forward_batch.extend_seq_lens.to(q.device).cumsum(0, dtype=torch.int32), (1, 0))
    if source == "chunk":
        k_cache, v_cache, req_to_token, req_pool_indices = _chunk_as_pool(
            k, v, layer, [int(x) for x in forward_batch.extend_seq_lens_cpu], cu_seqlens_q
        )
    else:
        kv = self.kv_layers.read(layer.layer_id)
        k_cache, v_cache = kv.key(), kv.value()
        req_to_token = self.req_to_token_pool.req_to_token
        req_pool_indices = forward_batch.req_pool_indices.to(torch.int32)
    output = qsa_sparse_prefill(
        q=q[:rows].contiguous(),
        k_cache=k_cache,
        v_cache=v_cache,
        req_to_token=req_to_token,
        req_pool_indices=req_pool_indices,
        cu_seqlens_q=cu_seqlens_q,
        seq_lens=forward_batch.seq_lens.to(torch.int32),
        topk_indices=topk_indices.to(torch.int32).contiguous(),
        sm_scale=layer.scaling,
    )
    if isinstance(output, FallbackReason):
        return orig(
            self, q, k, v, layer, forward_batch, save_kv_cache=False, topk_indices=topk_indices, **kwargs
        )
    return self._pad_extend_output(output, q.shape[0])
