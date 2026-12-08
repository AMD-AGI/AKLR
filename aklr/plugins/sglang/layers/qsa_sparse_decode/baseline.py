# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What sglang 0.5.23 and 1.0.0 run on ROCm for qsa_sparse_decode: QwenSparseAttnBackend._forward_paged_attention itself,
on a backend that holds only what the method reads, set up as a decode or verify CUDA graph sets it (the FA2
counts and offsets preallocated, the packed K/V scratch zeroed once and kept). Its chain: the blocks' expansion
(compress_ratio 4), the valid counts and their prefix sum, the gather of the selected K/V rows into the scratch
(bf16, an fp8 pool converted), the relative indices, and the Triton sparse GQA kernel."""

from __future__ import annotations

import functools
from types import SimpleNamespace

from aklr.core.contract.baseline import OpBaseline

__all__ = ["QsaSparseDecodeBaseline"]


@functools.cache
def _backend(device, rows, topk, compress_ratio):
    """A QwenSparseAttnBackend holding what _forward_paged_attention reads, its graph metadata buffers, and the
    holder of its query positions (_decode_positions); one per call shape, as a CUDA graph's metadata and scratch
    are one per captured batch."""
    import torch
    from sglang.srt.layers.attention.qwen_sparse_attn_backend import QwenSparseAttnBackend

    backend = object.__new__(QwenSparseAttnBackend)
    # the 0.5.23 profile: block_topk compressed blocks over a budget of block_topk * compress_ratio tokens
    backend.qsa_profile = (
        SimpleNamespace(block_topk=topk, budget=topk * compress_ratio) if compress_ratio > 1 else None
    )
    backend.compress_ratio = compress_ratio
    backend._fa2_scratch = {}
    backend._cuda_graph_max_tokens = rows
    buffers = {
        "fa2_valid_counts": torch.zeros(rows, dtype=torch.int32, device=device),
        "fa2_cu_seqlens_k": torch.zeros(rows + 1, dtype=torch.int32, device=device),
        "fa2_cu_seqlens_q": torch.arange(rows + 1, dtype=torch.int32, device=device),
    }
    return backend, buffers, {}


def _decode_positions(made, lengths):
    """seq_len - 1, the backend's decode_logical_positions (-1 for an empty row expands as the backend's 0
    does). The backend makes them once a step for every layer, so no timed call makes them: they are made when
    a call brings lengths the call before did not (another tensor, or the same one written since, where torch
    counts its writes), which a timed call, repeating the inputs of the call that warmed it, does not. A call
    that meets new lengths inside a CUDA graph capture makes them in the graph and keeps none."""
    import torch

    version = None if lengths.is_inference() else lengths._version
    if made.get("lengths") is lengths and made["version"] == version:
        return made["positions"]
    positions = lengths - 1
    if not (lengths.is_cuda and torch.cuda.is_current_stream_capturing()):
        made.update(lengths=lengths, version=version, positions=positions)
    return positions


class QsaSparseDecodeBaseline(OpBaseline):
    def baseline(
        self, *, q, k_cache, v_cache, req_to_token, req_pool_indices, topk_indices, seq_lens, sm_scale,
        compress_ratio=1, output=None,
    ):  # fmt: skip
        """_forward_paged_attention on the call's pool, table and rows; with blocks, at the query positions
        the backend expands them at (_decode_positions)."""
        import torch

        rows, topk = topk_indices.shape
        backend, buffers, made = _backend(q.device, rows, topk, int(compress_ratio))
        # 0.5.23 reads the pool's buffers, 1.0.0 the layer's through the pool's layer router
        layer_kv = SimpleNamespace(key=lambda: k_cache, value=lambda: v_cache)
        backend.token_to_kv_pool = SimpleNamespace(
            get_key_buffer=lambda layer_id: k_cache,
            get_value_buffer=lambda layer_id: v_cache,
            layer_router=SimpleNamespace(read=lambda layer_id: layer_kv),
        )
        backend.req_to_token_pool = SimpleNamespace(req_to_token=req_to_token)
        lengths = seq_lens.to(torch.int32)
        positions = _decode_positions(made, lengths) if int(compress_ratio) > 1 else None
        backend.forward_metadata = SimpleNamespace(
            indexer_metadata=SimpleNamespace(
                decode_logical_positions=positions, get_seqlens_int32=lambda: lengths
            ),
            sequence_lengths=lengths,
            row_req_pool_indices=req_pool_indices,
            is_cuda_graph=True,
            **buffers,
        )
        layer = SimpleNamespace(layer_id=0, scaling=float(sm_scale))
        attended = type(backend)._forward_paged_attention(backend, q, layer, None, topk_indices)
        return {"output": attended.view(q.shape)}
