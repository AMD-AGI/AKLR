# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The mono compress index layer's api and its part of the mono layer's vLLM route.

vLLM's mono decode runs a KV source as K1, its ``_select`` (the compressor, the index keys' write, the indexer's
query, logits and top-k kernels) and K2. A ratio-2 source's call on one request's verify step is served as one launch
a rank. The decisions read what is the same on every rank, the ranks agreeing on the dispatcher's verdict as
``deepseek_v41_mono_layer``'s route does; ``AKLR_DISABLE=deepseek_v41_mono_compress_index_layer@1.0`` hands every
call to vLLM."""

from __future__ import annotations

import logging

import torch

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.vllm.models.deepseek_v41.compress_index_layer.contract import (
    DEEPSEEK_V41_MONO_COMPRESS_INDEX_LAYER,
)
from aklr.plugins.vllm.models.deepseek_v41.compress_index_layer.reference import MAX_KEYS, RATIO
from aklr.plugins.vllm.models.deepseek_v41.index_layer.api import handoffs
from aklr.plugins.vllm.models.deepseek_v41.mono_layer.reference import HC

__all__ = ["deepseek_v41_mono_compress_index_layer", "serve", "serve_source"]

_LOGGER = logging.getLogger(__name__)
_SEEN: set[str] = set()
_EPS = 1e-20


@api(DEEPSEEK_V41_MONO_COMPRESS_INDEX_LAYER)
def deepseek_v41_mono_compress_index_layer(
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
    comp_state,  # written in place
    comp_state_slots,
    index_wk,
    index_k_norm_weight,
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


def _once(reason: str) -> None:
    if reason not in _SEEN:
        _SEEN.add(reason)
        _LOGGER.info("aklr DeepSeek-V4.1 mono KV source layer falls back: %s", reason)


def _source(runner, layer, rows, ratio) -> tuple[str | None, object | None, object | None]:
    """(Why the call is not a ratio-``ratio`` source's step the ops state, else None; the step's indexer and, at
    ratio 2, compressor state metadata)."""
    from vllm.forward_context import get_forward_context

    attn = layer.attn
    comp, indexer = attn.compressor, attn.indexer
    ring = ratio == RATIO
    if (
        attn.compress_ratio != ratio
        or comp is None
        or (comp.state_cache is not None) != ring
        or not indexer.owns_k
        or (not ring and not getattr(indexer.indexer_op, "candidate_write", False))
    ):
        return f"a source of compress ratio {attn.compress_ratio}", None, None
    if runner.timeline or runner.generic or runner.pending:
        return "a timeline, generic or merged runner", None, None
    if comp.pcp_size != 1 or comp.rms_norm_eps != _EPS or indexer.k_norm.variance_epsilon != _EPS:
        return "a compressor under PCP or of another eps", None, None
    if getattr(indexer.indexer_op, "max_model_len", RATIO * MAX_KEYS + 1) > RATIO * MAX_KEYS:
        return f"a max_model_len past {RATIO * MAX_KEYS} tokens", None, None
    md = get_forward_context().attn_metadata
    meta = md.get(indexer.k_cache.prefix) if isinstance(md, dict) else None
    state = md.get(comp.state_cache.prefix) if ring and isinstance(md, dict) else None
    native = getattr(meta, "decode_native", None)
    if (
        meta is None
        or (ring and state is None)
        or meta.decode is None
        or meta.prefill is not None
        or getattr(meta, "decode_shard", None) is not None
        or native is None
        or native.context_lens.shape[0] != 1
        or native.next_n != rows
    ):
        return f"{rows} rows not one request's verify step", None, None
    return None, meta, state


def source_call(runner, layer, w, x, residual, post_mix, res_mix, pre_mix, positions, slot_mapping, swa_cache,
                swa_indices, swa_lens, token_to_req, comp_cache, comp_block_table, fold, left, leaves, ratio,
                whole=False):  # fmt: skip
    """A KV source's call at ``ratio`` (its own compressor and index keys): (args, kwargs) as the source ops take
    them (``deepseek_v41_mono_compress_index_layer``'s at ratio 2, the ring's two last; the candidate source's at
    ratio 1, its pool the last), else why not (a str)."""
    rows = x.shape[0]
    why, meta, state = _source(runner, layer, rows, ratio)
    if why is not None:
        return why
    from aklr.plugins.vllm.models.deepseek_v41.mono_layer.api import dense_linears, preshuffled

    attn = layer.attn
    a, comp, indexer = w.attn, attn.compressor, attn.indexer
    heads = a.wq_b.shape[0] // 512
    layout, wqkv, wqb, wob = dense_linears(a, preshuffled(layer))
    if not fold and res_mix.dim() != 3:  # the first layer's: unread mixes
        post_mix = pre_mix.view(rows, HC, 1)
        res_mix = torch.zeros(rows, HC, HC, dtype=torch.float32, device=x.device)
    kv = indexer.k_cache.kv_cache
    pages, entries, width = kv.shape
    index_k = torch.as_strided(kv, (pages, entries, 1, width), (kv.stride(0), width, width, 1))
    keys = 2 * MAX_KEYS // ratio
    args = (
        x, residual, post_mix, res_mix, pre_mix, positions, slot_mapping, swa_cache.unsqueeze(2),
        swa_indices[:rows].view(rows, -1), swa_lens[:rows], token_to_req[:rows],
        w.hc_attn_fn, w.hc_attn_scale, w.hc_attn_base, w.attn_norm,
        wqkv, a.wqkv_scale, a.q_norm, a.kv_norm, wqb, a.wq_b_scale, a.cos_sin, a.attn_sink[:heads],
        a.wo_a, a.wo_a_scale, wob, a.wo_b_scale,
        w.hc_ffn_fn, w.hc_ffn_scale, w.hc_ffn_base, w.ffn_norm,
        w.gate_w, w.bias, w.w13, w.w13_s, w.w2, w.w2_s, w.sgu, w.sgu_s, w.sw2, w.sw2_s,
        comp_cache.unsqueeze(2), comp_block_table, indexer.wq_b.weight, indexer.wq_b.weight_scale.view(torch.uint8),
        indexer.weights_proj.weight, index_k, meta.decode.block_table[:1, : keys // entries],
        comp.fused_wkv_wgate.weight, comp.norm.weight,
    )  # fmt: skip
    if ratio == RATIO:
        args += (comp.state_cache.kv_cache.unsqueeze(2), state.slot_mapping[:rows])
    args += (indexer.wk.weight, indexer.k_norm.weight)
    if ratio != RATIO:
        args += (indexer.indexer_op.candidate_blocks[:rows],)
    kwargs = {
        **handoffs(left, leaves, rows, whole),
        "fold": fold,
        "rows_per_request": rows,
        "topk": runner.topk,
        "tp_size": runner.tp,
        "layout": layout,
        "topk_indices": attn.topk_indices_buffer[:rows],
    }
    return args, kwargs


def serve_source(op, name, runner, layer, w, x, *rest, fold, agreed, left, leaves, ratio, whole=False):
    """A KV source's call (``source_call``'s, ``rest`` its arguments past x) served by ``op`` as one launch, else
    why not: vLLM's runner's outputs, its top-k into the indexer's buffer. ``agreed(op, args, kwargs, key)``: the
    ranks' verdict on the call."""
    rows = x.shape[0]
    call = source_call(runner, layer, w, x, *rest, fold, left, leaves, ratio, whole)
    if isinstance(call, str):
        _once(call)
        return FallbackReason.OUT_OF_CONTRACT
    args, kwargs = call
    key = (name, x.device, rows, fold, kwargs["layout"], torch.cuda.is_current_stream_capturing())
    reason = agreed(op, args, kwargs, key)
    if reason is not None:
        _once(f"{name}, {rows} rows: {reason.value}")
        return reason
    served = op(*args, **kwargs)
    if isinstance(served, FallbackReason):
        raise RuntimeError(
            f"aklr DeepSeek-V4.1 mono {name} layer: this rank's dispatcher declines ({served.value}) a call every TP "
            f"rank's agreed to serve; the other ranks have launched it (AKLR_DISABLE=deepseek_v41_mono_{name}_layer@1.0 "
            "runs vLLM's)"
        )
    return served[:5]


def serve(runner, layer, w, x, residual, post_mix, res_mix, pre_mix, positions, slot_mapping, swa_cache, swa_indices,
          swa_lens, token_to_req, comp_cache, comp_block_table, fold, agreed, left, leaves, whole=False):  # fmt: skip
    """The mono layer route's ratio-2 source call (``layer``'s) served as one launch, else why not (``serve_source``;
    ``left`` / ``leaves``: its hand-offs, ``index_layer.api.serve``'s)."""
    return serve_source(
        deepseek_v41_mono_compress_index_layer, "compress_index", runner, layer, w, x, residual, post_mix, res_mix,
        pre_mix, positions, slot_mapping, swa_cache, swa_indices, swa_lens, token_to_req, comp_cache,
        comp_block_table, fold=fold, agreed=agreed, left=left, leaves=leaves, ratio=RATIO, whole=whole,
    )  # fmt: skip
