# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The mono candidate layer's api and its part of the mono layer's vLLM route.

vLLM's mono decode runs its candidate source (the ratio-1 KV source writing the candidate pool) as K1, its
``_select`` (the compressor, the index keys' write, the indexer's query, logits with block scores and top-k kernels)
and K2. Its call on one request's verify step is served as one launch a rank, decided as
``compress_index_layer.api.serve_source`` decides; ``AKLR_DISABLE=deepseek_v41_mono_candidate_layer@1.0`` hands every
call to vLLM."""

from __future__ import annotations

from aklr.core.runtime.dispatch import api
from aklr.plugins.vllm.models.deepseek_v41.candidate_layer.contract import DEEPSEEK_V41_MONO_CANDIDATE_LAYER
from aklr.plugins.vllm.models.deepseek_v41.compress_index_layer.api import serve_source

__all__ = ["deepseek_v41_mono_candidate_layer", "serve"]


@api(DEEPSEEK_V41_MONO_CANDIDATE_LAYER)
def deepseek_v41_mono_candidate_layer(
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
    token_to_req,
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
    sink,
    woa,
    woa_scale,
    wob,
    wob_scale,
    ffn_hc_fn,
    ffn_hc_scale,
    ffn_hc_base,
    ffn_norm_weight,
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
    comp_cache,  # written in place
    comp_block_table,
    index_wqb,
    index_wqb_scale,
    index_weights_proj,
    index_k,  # written in place
    index_block_table,
    comp_wkv_gate,
    comp_norm_weight,
    index_wk,
    index_k_norm_weight,
    candidates,  # written in place
    x_partial=False,
    out_partial=False,
    shard_in=False,
    shard_out=False,
    fold=True,
    rows_per_request=6,
    topk=6,
    tp_size=4,
    layout="moe_shuffled",
    out=None,
    residual_out=None,
    post_out=None,
    comb_out=None,
    pre_out=None,
    topk_indices=None,
): ...


def serve(runner, layer, w, x, residual, post_mix, res_mix, pre_mix, positions, slot_mapping, swa_cache, swa_indices,
          swa_lens, token_to_req, comp_cache, comp_block_table, fold, agreed, left, leaves, whole=False):  # fmt: skip
    """The mono layer route's candidate source call (``layer``'s) served as one launch, else why not
    (``serve_source``; ``left`` / ``leaves``: its hand-offs, ``index_layer.api.serve``'s)."""
    return serve_source(
        deepseek_v41_mono_candidate_layer, "candidate", runner, layer, w, x, residual, post_mix, res_mix, pre_mix,
        positions, slot_mapping, swa_cache, swa_indices, swa_lens, token_to_req, comp_cache, comp_block_table,
        fold=fold, agreed=agreed, left=left, leaves=leaves, ratio=1, whole=whole,
    )  # fmt: skip
