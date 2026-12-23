# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What vLLM 0.35.0 runs for the stretch, call for call, over vLLM's TP group (which has the DCP group's ranks in the
deployment, TP8 with DCP8), set up over the caller's process group on the first call: the query gather along the
heads (``GroupCoordinator.all_gather``), ``triton_filter_and_convert_dcp_index`` and aiter's sparse MLA
(``rocm_aiter_ops.triton_sparse_mla_fwd``, ``has_invalid``, ``return_lse``) over this rank's 656-byte fp8_ds_mla
records, then ``dcp_a2a_v_up_proj_lse_reduce`` (W_UV on every head's partial, the all-to-all, the merge by LSE).

vLLM hands aiter its KV cache as one record a row; the op's three parts are packed into one such buffer once a pool
(the last pool seen, by the tensors' identity: not in a timed call)."""

import weakref

import torch

from aklr.core.contract.baseline import DistOpBaseline
from aklr.plugins.vllm.models.kimi_k3.dsa_token_shard.reference import (
    KV_LORA_RANK,
    QK_ROPE_HEAD_DIM,
    RECORD_BYTES,
    ROPE_OFFSET,
    SCALE_OFFSET,
    V_HEAD_DIM,
)
from aklr.plugins.vllm.models.kimi_k3.latent_moe.baseline import _captures_in_vllm_graph_capture, _vllm_tp

__all__ = ["KimiK3VllmDsaTokenShardAttnBaseline"]

# what vLLM holds before its forward, made for the last call's inputs: weak references to them with their versions,
# and the made tensors
_PREPARED: list = []


def _prepared(kv_latent, kv_scale, kv_rope, seq_lens, req_id, rank, dcp_size):
    """What vLLM has before the stretch runs, made outside the timed calls: the [n_rows, 656] uint8 records of the
    three parts (vLLM's cache is those records; the bench hands them over as three buffers), this rank's local lengths
    and each request's first row (vLLM's metadata). Made again where any input is another tensor, or one written in
    place since (its version)."""
    inputs = (kv_latent, kv_scale, kv_rope, seq_lens, req_id)
    key = (tuple(t._version for t in inputs), rank, dcp_size)
    if (
        _PREPARED
        and _PREPARED[1] == key
        and all(ref() is t for ref, t in zip(_PREPARED[0], inputs, strict=True))
    ):
        return _PREPARED[2]
    n_rows = kv_latent.shape[0]
    records = torch.empty((n_rows, RECORD_BYTES), dtype=torch.uint8, device=kv_latent.device)
    records[:, :SCALE_OFFSET] = kv_latent.view(torch.uint8)
    records[:, SCALE_OFFSET:ROPE_OFFSET] = kv_scale.contiguous().view(torch.uint8).view(n_rows, -1)
    records[:, ROPE_OFFSET:] = kv_rope.contiguous().view(torch.uint8).view(n_rows, -1)
    # this rank's local lengths (interleave 1): vLLM's empty-shard mask reads them
    local_lens = ((seq_lens - rank + dcp_size - 1) // dcp_size).clamp(min=0).to(torch.int32)
    # each request's first row, counted on the device (a CUDA graph's capture cannot take bincount's host read)
    reqs = torch.arange(seq_lens.shape[0], device=seq_lens.device)
    starts = torch.zeros(seq_lens.shape[0] + 1, dtype=torch.int32, device=seq_lens.device)
    starts[1:] = (req_id.long()[None, :] <= reqs[:, None]).sum(1)
    _PREPARED[:] = [tuple(weakref.ref(t) for t in inputs), key, (records, local_lens, starts)]
    return _PREPARED[2]


class KimiK3VllmDsaTokenShardAttnBaseline(DistOpBaseline):
    """vLLM's stretch needs no setup of its own: vLLM's TP group is set up at the first call."""

    def profile(self, fn):
        """DistOpBaseline's, its graphs captured as vLLM captures them (``_captures_in_vllm_graph_capture``)."""
        with _captures_in_vllm_graph_capture():
            return super().profile(fn)

    def baseline(
        self,
        *,
        q,
        kv_latent,
        kv_scale,
        kv_rope,
        topk_indices,
        req_id,
        seq_lens,
        block_table,
        w_uv,
        dcp_size=8,
        cp_interleave=1,
        storage="row_major",
        block_size=1024,
        block_stride=8192,
        sm_scale=0.07216878235340118,
        out=None,
    ):
        """vLLM's out [n_tokens, n_local_heads, 128]: this rank's heads, merged and up-projected."""
        try:
            from vllm._aiter_ops import rocm_aiter_ops
            from vllm.distributed.parallel_state import get_tp_group
            from vllm.v1.attention.backends.mla.sparse_utils import triton_filter_and_convert_dcp_index
            from vllm.v1.attention.ops.dcp import dcp_a2a_v_up_proj_lse_reduce
        except ImportError as e:
            raise NotImplementedError("the stretch's baseline is vLLM 0.35.0's") from e
        _, rank = _vllm_tp(dcp_size, q.device)
        records, local_lens, starts = _prepared(
            kv_latent, kv_scale, kv_rope, seq_lens, req_id, rank, dcp_size
        )
        tp = get_tp_group()
        n_tokens, topk = topk_indices.shape
        local = q.shape[1]
        q_all = tp.all_gather(q.contiguous(), dim=1)
        indices = triton_filter_and_convert_dcp_index(
            req_id,
            block_table,
            topk_indices,
            dcp_size,
            rank,
            cp_interleave,
            BLOCK_SIZE=int(block_size),
            BLOCK_STRIDE_ROWS=int(block_stride),
            NUM_TOPK_TOKENS=topk,
            compact_valid_to_front=False,
        )
        indptr = torch.arange(n_tokens + 1, dtype=torch.int32, device=q.device) * topk
        partials = torch.empty(
            (n_tokens, q_all.shape[1], KV_LORA_RANK), dtype=torch.bfloat16, device=q.device
        )
        lse = rocm_aiter_ops.triton_sparse_mla_fwd(
            q_all,
            records.unsqueeze(1),
            partials,
            float(sm_scale),
            indptr,
            indices.flatten(),
            kv_lora_rank=KV_LORA_RANK,
            qk_rope_head_dim=QK_ROPE_HEAD_DIM,
            has_invalid=True,
            return_lse=True,
        )
        if out is None:
            out = torch.empty((n_tokens, local, V_HEAD_DIM), dtype=torch.bfloat16, device=q.device)
        dcp_a2a_v_up_proj_lse_reduce(
            partials,
            lse,
            w_uv,
            out.view(n_tokens, local * V_HEAD_DIM),
            tp,
            seq_lens=local_lens,
            query_start_loc=starts,
        )
        return {"out": out}
