# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What sglang 0.5.23 runs on ROCm for qsa_sparse_prefill: the GPU work of QwenSparseAttnBackend.forward_extend's
non-speculative branch once the chunk's K/V are in the pool, with sglang's own functions in its order. With a cached
prefix: the query and context offsets (cumsum, pad), pack_qsa_prefill_kv of every request's whole context (bf16, an
fp8 pool converted), and sparse_gqa_fwd_interface_triton_ck, its Triton kernel, on the packed copy. Without: the
query offsets and sparse_gqa_fwd_interface_triton on the chunk's own K/V, which the model hands over (here gathered
from the pool once). forward_extend itself cannot be timed in a CUDA graph: it copies the host context lengths to the
GPU and reads the longest query run back (.item()), a host round trip each, no GPU work; those values are made once a
step here, and the longest query run is handed to the kernel's interface (its max_q)."""

from __future__ import annotations

import weakref

from aklr.core.contract.baseline import OpBaseline

__all__ = ["QsaSparsePrefillBaseline"]


def _version(t):
    return None if t.is_inference() else t._version


def _step(made, cu_seqlens_q, seq_lens, k_cache, v_cache, req_to_token, req_pool_indices):
    """What sglang has on the host a step, made once for every layer: the context and query lengths, the context
    lengths on the GPU, and, for a chunk without a cached prefix, its K/V. Made anew by every call outside a CUDA graph
    capture, which reads the host; a call inside one, which cannot, takes what the call before it made from the same
    tensors: alive (an address of a freed tensor reused is not the same tensor), every one it read, and none written
    since (a tensor that counts its writes; an inference tensor does not, and is taken unchanged since that call). A
    timed call repeats the inputs of the call that warmed it; a capture that meets other inputs keeps none."""
    import torch

    inputs = (cu_seqlens_q, seq_lens, k_cache, v_cache, req_to_token, req_pool_indices)
    versions = tuple(_version(t) for t in inputs)
    capturing = torch.cuda.is_current_stream_capturing()
    if capturing and made.get("versions") == versions and all(r() is t for r, t in zip(made["refs"], inputs)):
        return made
    extend = cu_seqlens_q.diff()
    lengths = seq_lens.tolist()
    extend_cpu = extend.tolist()
    chunk = None
    if not any(n - e for n, e in zip(lengths, extend_cpu)):
        # no request has a cached prefix: forward_extend reads the chunk's own K/V, not the pool
        request = torch.repeat_interleave(torch.arange(len(lengths), device=extend.device), extend)
        position = torch.arange(int(extend.sum()), device=extend.device) - cu_seqlens_q.long()[request]
        slots = req_to_token[req_pool_indices.long()[request], position].long()
        chunk = (k_cache[slots].to(torch.bfloat16), v_cache[slots].to(torch.bfloat16))
    step = dict(
        refs=tuple(weakref.ref(t) for t in inputs),
        versions=versions,
        extend=extend,
        max_q=max(extend_cpu),
        lengths=lengths,
        lengths_gpu=torch.tensor(lengths, dtype=torch.int32, device=seq_lens.device),
        chunk=chunk,
    )
    if not capturing:
        made.clear()
        made.update(step)
    return step


class QsaSparsePrefillBaseline(OpBaseline):
    def __init__(self):
        super().__init__()
        self._made = {}

    def baseline(
        self, *, q, k_cache, v_cache, req_to_token, req_pool_indices, cu_seqlens_q, seq_lens, topk_indices, sm_scale,
        output=None,
    ):  # fmt: skip
        """forward_extend's chain on the call's pool, table and requests."""
        import torch
        import torch.nn.functional as F
        from sglang.srt.layers.attention.qsa.sparse_attn import (
            pack_qsa_prefill_kv,
            sparse_gqa_fwd_interface_triton,
            sparse_gqa_fwd_interface_triton_ck,
        )

        step = _step(self._made, cu_seqlens_q, seq_lens, k_cache, v_cache, req_to_token, req_pool_indices)
        topk_indices = topk_indices.to(torch.int32).contiguous()
        cu_q = F.pad(step["extend"].to(q.device, dtype=torch.int32).cumsum(0), (1, 0)).contiguous()
        lengths = step["lengths"]
        if step["chunk"] is not None:
            k, v = step["chunk"]
            attended = sparse_gqa_fwd_interface_triton(
                q.contiguous(), k, v, max(lengths, default=1), topk_indices, cu_q, float(sm_scale)
            )
            return {"output": attended.view(q.shape)}
        lengths_gpu = step["lengths_gpu"]
        cu_k = F.pad(lengths_gpu.cumsum(0), (1, 0)).contiguous()
        packed_k, packed_v = pack_qsa_prefill_kv(
            k=k_cache,
            v=v_cache,
            req_to_token=req_to_token,
            req_indices=req_pool_indices,
            cu_k=cu_k,
            total_k=sum(lengths),
            max_k=max(lengths, default=1),
            output_dtype=q.dtype,
        )
        attended = sparse_gqa_fwd_interface_triton_ck(
            q.contiguous(),
            packed_k,
            packed_v,
            topk_indices,
            cu_q,
            cu_k,
            lengths_gpu,
            float(sm_scale),
            max_q=step["max_q"],
        )
        return {"output": attended.view(q.shape)}
