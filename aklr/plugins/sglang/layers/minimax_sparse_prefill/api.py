# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.sglang.hook import sglang_route
from aklr.plugins.sglang.layers.minimax_sparse_prefill.contract import MINIMAX_SPARSE_PREFILL

__all__ = ["minimax_sparse_prefill"]

_PREFILL = "sglang.kernels.ops.attention.minimax_sparse.prefill"
_BLOCK = 128
# the contexts sglang's Gluon prefill has scratch for, 512 MiB of keys and as much of values; past them it runs
# its Triton kernel, which takes none (_MAX_SCRATCH_PAGES pages of 64 tokens in its gluon_prefill.py)
_GLUON_CONTEXT_TOKENS = 2**21
# the Triton prefill is handed no host lengths, so the table's width alone bounds a context: 128 MiB of scratch
_TRITON_CONTEXT_TOKENS = 2**18


@api(MINIMAX_SPARSE_PREFILL)
def minimax_sparse_prefill(
    q,
    k_cache,
    v_cache,
    req_to_token,
    slot_ids,
    topk_idx,
    cu_seqlens,
    seq_lens,
    prefix_lens,
    sm_scale=128**-0.5,
    k_scale=1.0,
    v_scale=1.0,
    context_tokens=2**21,
    fresh=False,
    out=None,
): ...


def _unit(scale):
    return 1.0 if scale is None else float(scale)


def _attend(**call):
    """The op's output, or a FallbackReason also where its scratch does not fit: sglang then runs its own prefill,
    which falls back to a kernel without scratch."""
    import torch

    try:
        return minimax_sparse_prefill(**call)
    except torch.OutOfMemoryError:
        return FallbackReason.OUT_OF_CONTRACT


def _whole_blocks(tokens):
    return -(-tokens // _BLOCK) * _BLOCK


def _is_pool(cache):
    """A tensor pool (sglang's NVFP4 pool is an Nvfp4Cache of several tensors)."""
    import torch

    return isinstance(cache, torch.Tensor)


# minimax_sparse_prefill's step 3 on gfx950 (SGLANG_OPT_USE_MINIMAX_GLUON_PREFILL, sglang 1.0.0's default): the
# Gluon prefill, which minimax_sparse_prefill imports at each call.
@sglang_route(f"{_PREFILL}.gluon_prefill.gluon_sparse_prefill", versions=("1.0.0",))
def _gluon_sparse_prefill(
    q,
    k_cache,
    v_cache,
    topk_idx,
    req_to_token,
    req_pool_indices,
    cu_seqlens,
    seq_lens,
    prefix_lens,
    seq_lens_cpu,
    block_size_k,
    sm_scale=None,
    k_scale=None,
    v_scale=None,
    out_quant="",
    q_lens_cpu=None,
):
    """The Gluon prefill as one op call, its output [rows, heads, dim]; an NVFP4 pool, other key blocks, contexts
    past its scratch, and an output quantized for o_proj where the 16-head pair kernel would return one, stay on
    sglang."""
    if block_size_k != _BLOCK or not (_is_pool(k_cache) and _is_pool(v_cache)):
        return FallbackReason.OUT_OF_CONTRACT
    if out_quant:
        import torch
        from sglang.kernels.ops.attention.minimax_sparse.prefill.gluon_prefill import (
            gluon_prefill_pair_gfx950,
        )

        fp8_pool = k_cache.dtype == torch.float8_e4m3fn
        if gluon_prefill_pair_gfx950 is not None and gluon_prefill_pair_gfx950.can_use_pair_prefill(
            q, fp8_pool
        ):
            return FallbackReason.OUT_OF_CONTRACT
    contexts = seq_lens_cpu.tolist()
    context_tokens = sum(_whole_blocks(tokens) for tokens in contexts)
    if context_tokens > _GLUON_CONTEXT_TOKENS:
        return FallbackReason.OUT_OF_CONTRACT
    call = dict(
        q=q.contiguous(),
        k_cache=k_cache,
        v_cache=v_cache,
        req_to_token=req_to_token,
        slot_ids=req_pool_indices,
        topk_idx=topk_idx.contiguous(),
        cu_seqlens=cu_seqlens,
        seq_lens=seq_lens,
        prefix_lens=prefix_lens,
        sm_scale=q.shape[-1] ** -0.5 if sm_scale is None else float(sm_scale),
        k_scale=_unit(k_scale),
        v_scale=_unit(v_scale),
        context_tokens=context_tokens,
    )
    # the host lengths say whether every request is new: its context is its new rows
    if q_lens_cpu is not None and contexts == list(q_lens_cpu):
        output = _attend(**call, fresh=True)
        if not isinstance(output, FallbackReason):
            return output
    return _attend(**call, fresh=False)


# minimax_sparse_prefill's step 3 elsewhere (the Gluon prefill off or past its scratch, no MSA): the Triton kernel,
# which minimax_sparse.py imports at its top. A query row a query block, as the MiniMax sparse backend runs it.
@sglang_route(f"{_PREFILL}.topk_sparse.flash_prefill_with_gqa_share_sparse", versions=("1.0.0",))
def _flash_prefill_with_gqa_share_sparse(
    q,
    k_cache,
    v_cache,
    sink,
    req_to_token,
    slot_ids,
    topk_idx,
    block_size_q,
    block_size_k,
    cu_seqlens,
    seq_lens,
    prefix_lens,
    max_seqlen_q,
    sm_scale=None,
    cu_seqblocks_q=None,
    max_seqblock_q=None,
    q_scale=None,
    k_scale=None,
    v_scale=None,
    loc_mapping=None,
):
    """The Triton prefill as one op call, q_scale folded into sm_scale as sglang folds it; a sink, query blocks
    of several rows, other key blocks, HiSparse's slot remap, an NVFP4 pool and a table too wide to size scratch by
    stay on sglang."""
    if (
        sink is not None
        or block_size_q != 1
        or block_size_k != _BLOCK
        or loc_mapping is not None
        or not (_is_pool(k_cache) and _is_pool(v_cache))
    ):
        return FallbackReason.OUT_OF_CONTRACT
    context_tokens = seq_lens.shape[0] * _whole_blocks(req_to_token.shape[1])
    if context_tokens > _TRITON_CONTEXT_TOKENS:
        return FallbackReason.OUT_OF_CONTRACT
    scale = q.shape[-1] ** -0.5 if sm_scale is None else float(sm_scale)
    return _attend(
        q=q.contiguous(),
        k_cache=k_cache,
        v_cache=v_cache,
        req_to_token=req_to_token,
        slot_ids=slot_ids,
        topk_idx=topk_idx.contiguous(),
        cu_seqlens=cu_seqlens,
        seq_lens=seq_lens,
        prefix_lens=prefix_lens,
        sm_scale=scale * _unit(q_scale),
        k_scale=_unit(k_scale),
        v_scale=_unit(v_scale),
        context_tokens=context_tokens,
        fresh=False,
    )
