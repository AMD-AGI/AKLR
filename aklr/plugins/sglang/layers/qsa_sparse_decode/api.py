# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.sglang.hook import sglang_route
from aklr.plugins.sglang.layers.qsa_sparse_decode.contract import QSA_SPARSE_DECODE

__all__ = ["qsa_sparse_decode"]


@api(QSA_SPARSE_DECODE)
def qsa_sparse_decode(
    q,
    k_cache,
    v_cache,
    req_to_token,
    req_pool_indices,
    topk_indices,
    seq_lens,
    sm_scale=0.0625,
    compress_ratio=1,
    output=None,
): ...


# QwenSparseAttnBackend's sparse attention for decode (forward_decode) and speculative verify and draft extend
# (forward_extend's speculative paged branch): the top-k as the indexer hands it over, compressed blocks
# (defer_block_expansion) or positions, goes to the op unexpanded; sglang's chain expands it, gathers the selected
# K/V rows into a packed scratch and runs its Triton kernel on that.
@sglang_route(
    "sglang.srt.layers.attention.qwen_sparse_attn_backend.QwenSparseAttnBackend._forward_paged_attention",
    versions=("0.5.23", "1.0.0"),
)
def _forward_paged_attention(self, q, layer, forward_batch, topk_indices):
    """The attention of _forward_paged_attention as one op call, returned as it returns it, [rows, heads * dim];
    sglang's own path for what the op does not take (a CPU call among them)."""
    import torch

    compress_ratio = 1
    if self._uses_block_indices(topk_indices):
        compress_ratio = int(self.compress_ratio)
        # sglang keeps the first `budget` tokens of the expanded blocks; the op expands them all
        if self.qsa_profile.budget != topk_indices.shape[1] * compress_ratio:
            return FallbackReason.OUT_OF_CONTRACT
    metadata = self._resolve_metadata(forward_batch)
    rows = metadata.row_req_pool_indices
    if rows is None:
        rows = forward_batch.req_pool_indices
    k_cache, v_cache = _kv_buffers(self.token_to_kv_pool, layer.layer_id)
    output = qsa_sparse_decode(
        q=q.contiguous(),
        k_cache=k_cache,
        v_cache=v_cache,
        req_to_token=self.req_to_token_pool.req_to_token,
        # a CUDA graph's rows are int32; an eager step's are the batch's int64 ones
        req_pool_indices=rows.to(torch.int32),
        topk_indices=topk_indices.to(torch.int32).contiguous(),
        seq_lens=metadata.sequence_lengths.to(torch.int32),
        sm_scale=layer.scaling,
        compress_ratio=compress_ratio,
    )
    if isinstance(output, FallbackReason):
        return output
    return output.reshape(q.shape[0], -1)


def _kv_buffers(pool, layer_id):
    """The layer's K and V buffers: through the pool's layer router (sglang 1.0.0), else the pool's own."""
    router = getattr(pool, "layer_router", None)
    if router is not None:
        layer = router.read(layer_id)
        return layer.key(), layer.value()
    return pool.get_key_buffer(layer_id), pool.get_value_buffer(layer_id)
