# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.sglang.hook import sglang_route
from aklr.plugins.sglang.layers.minimax_sparse_decode.contract import MINIMAX_SPARSE_DECODE

__all__ = ["minimax_sparse_decode"]


@api(MINIMAX_SPARSE_DECODE)
def minimax_sparse_decode(
    q,
    k_cache,
    v_cache,
    req_to_token,
    req_pool_indices,
    topk_indices,
    seq_lens,
    block_size=128,
    output=None,
): ...


# MiniMax-M3's sparse decode attention after the indexer's block top-k (minimax_sparse_decode's step 3, the
# Triton path sglang 1.0.0 takes for a bf16 or fp8 KV pool off SM100): sglang's tensors go to the op as they are.
@sglang_route(
    "sglang.kernels.ops.attention.minimax_sparse.decode.topk_sparse.flash_decode_with_gqa_share_sparse",
    versions=("1.0.0",),
)
def _flash_decode_with_gqa_share_sparse(
    q,
    sink,
    k_cache,
    v_cache,
    req_to_token,
    seq_lens,
    slot_ids,
    block_size,
    topk_idx,
    sm_scale=None,
    page_size=0,
    q_scale=None,
    k_scale=None,
    v_scale=None,
    hisparse_slots=None,
    out_quant="",
):
    """The attention as one op call, [rows, q heads, head dim] as sglang returns it; sglang's own path for what
    the op does not compute: a sink, an NVFP4 cache, HiSparse's pre-resolved slots, a quantized output, a q, k or v
    scale other than 1, another softmax scale than head_dim ** -0.5, and a page size whose pages hold whole blocks
    (sglang then reads a block's slots from its first one)."""
    import torch

    if (
        sink is not None
        or hisparse_slots is not None
        or out_quant
        or not isinstance(k_cache, torch.Tensor)
        or not isinstance(v_cache, torch.Tensor)
        or any(scale is not None and scale != 1 for scale in (q_scale, k_scale, v_scale))
        or (sm_scale is not None and sm_scale != q.shape[-1] ** -0.5)
        or (page_size >= block_size and page_size % block_size == 0)
    ):
        return FallbackReason.OUT_OF_CONTRACT
    return minimax_sparse_decode(
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        req_to_token=req_to_token,
        req_pool_indices=slot_ids,
        topk_indices=topk_idx,
        seq_lens=seq_lens,
        block_size=block_size,
    )
