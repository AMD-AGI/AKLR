# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.vllm.hook import vllm_route
from aklr.plugins.vllm.layers.triton_unified_attention.contract import TRITON_UNIFIED_ATTENTION

__all__ = ["triton_unified_attention"]


@api(TRITON_UNIFIED_ATTENTION)
def triton_unified_attention(
    q,
    k,
    v,
    cu_seqlens_q,
    seqused_k,
    block_table,
    softmax_scale,
    max_seqlen_q,
    window_size=(-1, -1),
    causal=True,
    kv_cache_storage="row_major",
    softcap=0.0,
    q_descale=None,
    k_descale=None,
    v_descale=None,
    out_dtype=None,
    out=None,
): ...


def _first(scale):
    """The one scale vLLM's kernel reads of a descale it hands expanded to [requests, KV heads]."""
    return None if scale is None else scale.reshape(-1)[:1]


def _batch_invariant() -> bool:
    """Whether vLLM runs batch-invariant (``VLLM_BATCH_INVARIANT``): its ``unified_attention`` then never takes its
    split-K launch, so a request's output does not depend on the batch. This op's segment count follows the batch
    size (``segments_for``), so it stays vLLM's there."""
    try:
        from vllm import envs
    except ImportError:
        return False
    return bool(envs.VLLM_BATCH_INVARIANT)


@vllm_route(
    "vllm.v1.attention.backends.triton_attn.TritonAttentionImpl.forward",
    "vllm.v1.attention.backends.triton_attn.unified_attention",
    versions=("0.35.0", "0.36.0"),
)
def _unified_attention(
    q,
    k,
    v,
    out,
    cu_seqlens_q,
    max_seqlen_q,
    seqused_k,
    max_seqlen_k,
    softmax_scale,
    causal,
    window_size,
    block_table,
    softcap,
    q_descale,
    k_descale,
    v_descale,
    seq_threshold_3D=None,
    num_par_softmax_segments=None,
    softmax_segm_output=None,
    softmax_segm_max=None,
    softmax_segm_expsum=None,
    alibi_slopes=None,
    output_scale=None,
    qq_bias=None,
    sinks=None,
    mm_prefix_range=None,
    rswa_prefix_lens=None,
    rswa_window=None,
    use_alibi_sqrt=False,
    kv_quant_mode=None,
    k_scale_cache=None,
    v_scale_cache=None,
    chunk_lookback=-1,
    use_td=False,
    mm_prefix_clamp_sliding_window=False,
    window_aware_segments=True,
):
    """vLLM's TRITON_ATTN backend runs a call of a request's new tokens over its paged cache in one Triton
    kernel. A non-causal call of several new tokens a request (a draft block's queries) never takes vLLM's
    split-K launch: one program a query block reads the request's whole window. The op takes the calls of plain
    attention over a bf16, fp16 or FP8-per-tensor cache (K and V halves of one cache, vLLM's layout), causal or
    not, at most 8 new tokens a request; every other call (ALiBi, sinks, a soft cap, a fused output quantizer,
    per-token-head scales, prefix or chunked masks, a per-request causal tensor) stays vLLM's."""
    if (
        not isinstance(causal, bool)
        or alibi_slopes is not None
        or output_scale is not None
        or qq_bias is not None
        or sinks is not None
        or mm_prefix_range is not None
        or rswa_prefix_lens is not None
        or rswa_window is not None
        or k_scale_cache is not None
        or v_scale_cache is not None
        or chunk_lookback != -1
        or use_td
        or mm_prefix_clamp_sliding_window
        or softcap
        or not 1 <= max_seqlen_q <= 8
        or q.dim() != 3
        or k.dim() != 4
        or k.dtype != q.dtype
        or v.dtype != q.dtype
        or kv_quant_mode not in (None, 0, 1)  # vLLM's KVQuantMode: NONE, FP8_PER_TENSOR
        or _batch_invariant()
        or k.element_size() == 1
        and (k_descale is None or v_descale is None)
        or q.element_size() == 1
        and q_descale is None
    ):
        return FallbackReason.OUT_OF_CONTRACT
    result = triton_unified_attention(
        q,
        k,
        v,
        cu_seqlens_q,
        seqused_k,
        block_table,
        softmax_scale,
        max_seqlen_q,
        window_size=tuple(window_size),
        causal=causal,
        kv_cache_storage="kv_split_pages",
        softcap=0.0,
        q_descale=_first(q_descale),
        k_descale=_first(k_descale),
        v_descale=_first(v_descale),
        out_dtype=out.dtype,
        out=out,
    )
    return result if isinstance(result, FallbackReason) else None
