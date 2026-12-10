# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The launches' entry functions, which ``spec.py`` and ``draft.py`` call."""

from __future__ import annotations

from aklr.core.runtime.dispatch import api
from aklr.plugins.sglang.monokernels.deepseek_v41.contract import (
    DEEPSEEK_V41_ATTN_FFN,
    DEEPSEEK_V41_ATTN_FRONT,
    DEEPSEEK_V41_COMPRESS_ATTN_FRONT,
    DEEPSEEK_V41_DRAFT_INJECT,
    DEEPSEEK_V41_INDEX_ATTN_FFN,
    DEEPSEEK_V41_INDEX_ATTN_FRONT,
    DEEPSEEK_V41_INDEX_LOGITS,
    DEEPSEEK_V41_INDEX_MAP_COMPACT,
    DEEPSEEK_V41_INDEX_QUERY_ATTN_FRONT,
    DEEPSEEK_V41_INDEX_REINDEX_LOGITS,
    DEEPSEEK_V41_INDEX_REINDEX_TABLE,
    DEEPSEEK_V41_INDEX_WALK_PLAN,
    DEEPSEEK_V41_POST_COMBINE,
    DEEPSEEK_V41_POST_COMBINE_NORM,
    DEEPSEEK_V41_POST_GATE,
)

__all__ = [
    "deepseek_v41_attn_ffn",
    "deepseek_v41_attn_front",
    "deepseek_v41_compress_attn_front",
    "deepseek_v41_draft_inject",
    "deepseek_v41_index_attn_ffn",
    "deepseek_v41_index_attn_front",
    "deepseek_v41_index_logits",
    "deepseek_v41_index_map_compact",
    "deepseek_v41_index_query_attn_front",
    "deepseek_v41_index_reindex_logits",
    "deepseek_v41_index_reindex_table",
    "deepseek_v41_index_walk_plan",
    "deepseek_v41_post_combine",
    "deepseek_v41_post_combine_norm",
    "deepseek_v41_post_gate",
]


@api(DEEPSEEK_V41_ATTN_FRONT)
def deepseek_v41_attn_front(
    x,
    residual,
    post,
    comb,
    pre,
    positions,
    slots,
    swa_cache,  # written in place
    window_slots,
    window_lens,
    topk_slots,
    topk_lens,
    captures,  # written in place
    hc_fn,
    hc_scale,
    hc_base,
    norm_weight,
    wqkv,
    wqkv_scale,
    q_norm_weight,
    kv_norm_weight,
    wqb,
    wqb_scale,
    cos_sin,
    q,
    fold=True,
    token_parallel=False,
    tp_size=2,
    layout="row_major",
    capture=-1,
    residual_out=None,
    post_out=None,
    comb_out=None,
    pre_out=None,
    key_table=None,
    key_lens=None,
): ...


@api(DEEPSEEK_V41_INDEX_ATTN_FRONT)
def deepseek_v41_index_attn_front(
    x,
    residual,
    post,
    comb,
    pre,
    positions,
    slots,
    swa_cache,  # written in place
    hc_fn,
    hc_scale,
    hc_base,
    norm_weight,
    wqkv,
    wqkv_scale,
    q_norm_weight,
    kv_norm_weight,
    wqb,
    wqb_scale,
    cos_sin,
    q,
    fold=True,
    token_parallel=False,
    tp_size=2,
    layout="row_major",
    residual_out=None,
    post_out=None,
    comb_out=None,
    pre_out=None,
    normed=None,
    qr=None,
): ...


@api(DEEPSEEK_V41_INDEX_QUERY_ATTN_FRONT)
def deepseek_v41_index_query_attn_front(
    x,
    residual,
    post,
    comb,
    pre,
    positions,
    slots,
    swa_cache,  # written in place
    hc_fn,
    hc_scale,
    hc_base,
    norm_weight,
    wqkv,
    wqkv_scale,
    q_norm_weight,
    kv_norm_weight,
    wqb,
    wqb_scale,
    cos_sin,
    index_wq_b,
    index_wq_b_scale,
    index_weights_proj,
    q,
    fold=True,
    token_parallel=False,
    tp_size=2,
    layout="row_major",
    index_weight_scale=0.0625,
    residual_out=None,
    post_out=None,
    comb_out=None,
    pre_out=None,
    normed=None,
    qr=None,
    index_q=None,
    index_q_scale=None,
    index_weights=None,
): ...


@api(DEEPSEEK_V41_COMPRESS_ATTN_FRONT)
def deepseek_v41_compress_attn_front(
    x,
    residual,
    post,
    comb,
    pre,
    positions,
    slots,
    swa_cache,  # written in place
    hc_fn,
    hc_scale,
    hc_base,
    norm_weight,
    wqkv,
    wqkv_scale,
    q_norm_weight,
    kv_norm_weight,
    wqb,
    wqb_scale,
    cos_sin,
    index_wq_b,
    index_wq_b_scale,
    index_weights_proj,
    comp_weight,
    comp_norm_weight,
    comp_freqs,
    req_indices,
    comp_slots,
    index_slots,
    kv_ring,  # written in place
    comp_cache,  # written in place
    wk,
    k_norm_weight,
    index_k,  # written in place
    index_k_scale,  # written in place
    q,
    fold=True,
    rows_per_request=1,
    ring_size=2,
    tp_size=2,
    layout="row_major",
    index_weight_scale=0.0625,
    comp_eps=1e-06,
    k_norm_eps=1e-06,
    residual_out=None,
    post_out=None,
    comb_out=None,
    pre_out=None,
    normed=None,
    qr=None,
    index_q=None,
    index_q_scale=None,
    index_weights=None,
): ...


@api(DEEPSEEK_V41_ATTN_FFN)
def deepseek_v41_attn_ffn(
    q,
    swa_cache,
    sink,
    cos_sin,
    woa,
    woa_scale,
    wob,
    wob_scale,
    residual,
    post,
    comb,
    pre,
    hc_fn,
    hc_scale,
    hc_base,
    norm_weight,
    router_weight,
    correction_bias,
    w13,
    w13_scale,
    w2,
    w2_scale,
    shared_gate_up,
    shared_gate_up_scale,
    shared_down,
    shared_down_scale,
    key_table,
    key_lens,
    positions,
    token_parallel=False,
    topk=6,
    tp_size=2,
    layout="row_major",
    comp_cache=None,
    out=None,
    residual_out=None,
    post_out=None,
    comb_out=None,
    pre_out=None,
): ...


@api(DEEPSEEK_V41_INDEX_ATTN_FFN)
def deepseek_v41_index_attn_ffn(
    q,
    swa_cache,
    positions,
    sink,
    cos_sin,
    woa,
    woa_scale,
    wob,
    wob_scale,
    residual,
    post,
    comb,
    pre,
    hc_fn,
    hc_scale,
    hc_base,
    norm_weight,
    router_weight,
    correction_bias,
    w13,
    w13_scale,
    w2,
    w2_scale,
    shared_gate_up,
    shared_gate_up_scale,
    shared_down,
    shared_down_scale,
    comp_cache,
    slots,
    window_slots,
    window_lens,
    topk_slots,
    topk_lens,
    token_parallel=False,
    topk=6,
    tp_size=2,
    layout="row_major",
    out=None,
    residual_out=None,
    post_out=None,
    comb_out=None,
    pre_out=None,
): ...


@api(DEEPSEEK_V41_INDEX_LOGITS)
def deepseek_v41_index_logits(
    index_q,
    index_q_scale,
    index_weights,
    index_k,
    index_k_scale,
    page_table,
    seq_lens,
    walk_plan,
    logits,
    rows_per_request=1,
    page8=False,
): ...


@api(DEEPSEEK_V41_INDEX_REINDEX_LOGITS)
def deepseek_v41_index_reindex_logits(
    index_q,
    index_q_scale,
    index_weights,
    index_k,
    index_k_scale,
    block_table,
    block_lens,
    rows_per_request=1,
    page8=False,
    logits=None,
): ...


@api(DEEPSEEK_V41_INDEX_WALK_PLAN)
def deepseek_v41_index_walk_plan(
    seq_lens,
    rows_per_request=1,
    walk_plan=None,
): ...


@api(DEEPSEEK_V41_INDEX_REINDEX_TABLE)
def deepseek_v41_index_reindex_table(
    block_ids,
    page_table,
    seq_lens,
    rows_per_request=1,
    block_ids_out=None,
    block_table=None,
    block_lens=None,
): ...


@api(DEEPSEEK_V41_INDEX_MAP_COMPACT)
def deepseek_v41_index_map_compact(
    compact_cols,
    block_ids,
    page_table,
    raw_out=None,
    page_out=None,
): ...


@api(DEEPSEEK_V41_POST_COMBINE)
def deepseek_v41_post_combine(
    x,
    residual,
    post,
    comb,
    pre,
    residual_out=None,
    combined=None,
): ...


@api(DEEPSEEK_V41_POST_COMBINE_NORM)
def deepseek_v41_post_combine_norm(
    x,
    residual,
    post,
    comb,
    pre,
    norm_weight,
    eps=1e-06,
    residual_out=None,
    combined=None,
    normed=None,
): ...


@api(DEEPSEEK_V41_POST_GATE)
def deepseek_v41_post_gate(
    x,
    residual,
    post,
    comb,
    kv,
    q_weight,
    k_weight,
    image_tokens=False,
    input_ids=None,
    image_token_id=0,
    eps=1e-06,
    clamp_value=1e-06,
    out=None,
): ...


@api(DEEPSEEK_V41_DRAFT_INJECT)
def deepseek_v41_draft_inject(
    kv,
    kv_norm_weight,
    freqs,
    positions,
    cache_loc,
    full_to_swa,
    commit_lens,
    swa_cache_0,  # written in place
    swa_cache_1,  # written in place
    swa_cache_2,  # written in place
    rows_per_request=6,
    layout="row_major",
    eps=1e-06,
    swa_slots=None,
): ...
