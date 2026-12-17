# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The mono index layer's api and its part of the mono layer's vLLM route.

vLLM's mono decode runs an index source as K1, its ``_select`` (the indexer's query, logits and top-k kernels) and
K2. An index consumer's call (no compressor; its keys and candidate blocks the candidate layer's) on one request's
verify step is served as one launch a rank. The decisions read what is the same on every rank, the ranks agreeing on
the dispatcher's verdict as ``deepseek_v41_mono_layer``'s route does; ``AKLR_DISABLE=deepseek_v41_mono_index_layer@1.0``
hands every call to vLLM."""

from __future__ import annotations

import logging

import torch

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.vllm.models.deepseek_v41.index_layer.contract import DEEPSEEK_V41_MONO_INDEX_LAYER
from aklr.plugins.vllm.models.deepseek_v41.index_layer.reference import CANDIDATES, MAX_KEYS
from aklr.plugins.vllm.models.deepseek_v41.mono_layer.reference import HC

__all__ = ["deepseek_v41_mono_index_layer", "handoffs", "serve"]

_LOGGER = logging.getLogger(__name__)
_SEEN: set[str] = set()
_PAGE = 128  # keys an index-K page at compress ratio 1


@api(DEEPSEEK_V41_MONO_INDEX_LAYER)
def deepseek_v41_mono_index_layer(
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
    comp_cache,
    comp_block_table,
    index_wqb,
    index_wqb_scale,
    index_weights_proj,
    index_k,
    index_block_table,
    candidates,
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


def handoffs(left, leaves, rows, whole=False) -> dict[str, bool]:
    """The hand-off flags of a call that takes ``left`` (the partials x is: (out's address, rows, sharded)) and leaves
    its out as partials where ``leaves`` (``whole``: its FFN seam unsharded, for a call that takes a DSpark capture),
    as ``deepseek_v41_mono_layer``'s route sets them."""
    from aklr.plugins.vllm.models.deepseek_v41.mono_layer.reference import SHARD_ROWS

    return {
        "x_partial": left is not None,
        "out_partial": leaves,
        "shard_in": left is not None and left[2],
        "shard_out": leaves and not whole and rows <= SHARD_ROWS,
    }


def _once(reason: str) -> None:
    if reason not in _SEEN:
        _SEEN.add(reason)
        _LOGGER.info("aklr DeepSeek-V4.1 mono index layer falls back: %s", reason)


def _layer_of(select):
    """The decoder layer of vLLM's selection (``lambda normed, qr: _select(layer, positions, normed, qr)``), else
    None: another selection."""
    from vllm.models.deepseek_v41.amd import mono_decode

    code = getattr(select, "__code__", None)
    if (
        code is None
        or getattr(select, "__module__", None) != mono_decode.__name__
        or "_select" not in code.co_names
        or "layer" not in code.co_freevars
    ):
        return None
    return select.__closure__[code.co_freevars.index("layer")].cell_contents


def _consumer(runner, layer, rows) -> tuple[str | None, object | None]:
    """(Why the call is not an index consumer's step the op states, else None; the step's indexer metadata)."""
    from vllm.forward_context import get_forward_context

    if layer is None:
        return "a selection other than vLLM's _select", None
    attn = layer.attn
    if attn.compressor is not None or attn.compress_ratio != 1:
        return "an index source with its own keys", None
    if runner.timeline or runner.generic or runner.pending:
        return "a timeline, generic or merged runner", None
    indexer = attn.indexer
    if getattr(indexer.indexer_op, "max_model_len", MAX_KEYS + 1) > MAX_KEYS:
        return f"a max_model_len past {MAX_KEYS} keys", None
    md = get_forward_context().attn_metadata
    meta = md.get(indexer.k_cache.prefix) if isinstance(md, dict) else None
    native = getattr(meta, "decode_native", None)
    if (
        meta is None
        or meta.decode is None
        or meta.prefill is not None
        or getattr(meta, "decode_shard", None) is not None
        or native is None
        or native.context_lens.shape[0] != 1
        or native.next_n != rows
    ):
        return f"{rows} rows not one request's verify step", None
    return None, meta


def serve(runner, w, select, x, residual, post_mix, res_mix, pre_mix, positions, slot_mapping, swa_cache, swa_indices,
          swa_lens, token_to_req, comp_cache, comp_block_table, fold, agreed, left, leaves, whole=False):  # fmt: skip
    """The mono layer route's index source call served as one launch, else why not: vLLM's runner's outputs, its
    top-k into the indexer's buffer; a source with a compressor's by ``compress_index_layer`` (ratio 2) or
    ``candidate_layer`` (ratio 1). ``agreed(op, args,
    kwargs, key)``: the ranks' verdict on the call; ``left``: the partials x is (``deepseek_v41_mono_layer``'s
    route's), ``leaves``: whether out is left so (``whole``: its FFN seam unsharded)."""
    rows = x.shape[0]
    layer = _layer_of(select)
    if layer is not None and layer.attn.compressor is not None:
        if layer.attn.compress_ratio == 1:
            from aklr.plugins.vllm.models.deepseek_v41.candidate_layer.api import serve as serve_source
        else:
            from aklr.plugins.vllm.models.deepseek_v41.compress_index_layer.api import serve as serve_source

        return serve_source(runner, layer, w, x, residual, post_mix, res_mix, pre_mix, positions, slot_mapping,
                            swa_cache, swa_indices, swa_lens, token_to_req, comp_cache, comp_block_table, fold,
                            agreed, left, leaves, whole)  # fmt: skip
    why, meta = _consumer(runner, layer, rows)
    if why is not None:
        _once(why)
        return FallbackReason.OUT_OF_CONTRACT
    from aklr.plugins.vllm.models.deepseek_v41.mono_layer.api import dense_linears, preshuffled

    attn = layer.attn
    a, indexer = w.attn, attn.indexer
    heads = a.wq_b.shape[0] // 512
    layout, wqkv, wqb, wob = dense_linears(a, preshuffled(layer))
    if not fold and res_mix.dim() != 3:  # the first layer's: unread mixes
        post_mix = pre_mix.view(rows, HC, 1)
        res_mix = torch.zeros(rows, HC, HC, dtype=torch.float32, device=x.device)
    kv = indexer.k_cache.kv_cache
    pages, entries, width = kv.shape
    index_k = torch.as_strided(kv, (pages, entries, 1, width), (kv.stride(0), width, width, 1))
    args = (
        x, residual, post_mix, res_mix, pre_mix, positions, slot_mapping, swa_cache.unsqueeze(2),
        swa_indices[:rows].view(rows, -1), swa_lens[:rows], token_to_req[:rows],
        w.hc_attn_fn, w.hc_attn_scale, w.hc_attn_base, w.attn_norm,
        wqkv, a.wqkv_scale, a.q_norm, a.kv_norm, wqb, a.wq_b_scale, a.cos_sin, a.attn_sink[:heads],
        a.wo_a, a.wo_a_scale, wob, a.wo_b_scale,
        w.hc_ffn_fn, w.hc_ffn_scale, w.hc_ffn_base, w.ffn_norm,
        w.gate_w, w.bias, w.w13, w.w13_s, w.w2, w.w2_s, w.sgu, w.sgu_s, w.sw2, w.sw2_s,
        comp_cache.unsqueeze(2), comp_block_table, indexer.wq_b.weight, indexer.wq_b.weight_scale.view(torch.uint8),
        indexer.weights_proj.weight, index_k, meta.decode.block_table[:1, : MAX_KEYS // _PAGE],
        indexer.indexer_op.candidate_blocks[:rows, :CANDIDATES],
    )  # fmt: skip
    kwargs = {
        **handoffs(left, leaves, rows, whole),
        "fold": fold,
        "rows_per_request": rows,
        "topk": runner.topk,
        "tp_size": runner.tp,
        "layout": layout,
        "topk_indices": attn.topk_indices_buffer[:rows],
    }
    capturing = torch.cuda.is_current_stream_capturing()
    key = ("index", x.device, rows, fold, layout, capturing)
    reason = agreed(deepseek_v41_mono_index_layer, args, kwargs, key)
    if reason is not None:
        _once(f"{rows} rows: {reason.value}")
        return reason
    served = deepseek_v41_mono_index_layer(*args, **kwargs)
    if isinstance(served, FallbackReason):
        raise RuntimeError(
            f"aklr DeepSeek-V4.1 mono index layer: this rank's dispatcher declines ({served.value}) a call every TP "
            "rank's agreed to serve; the other ranks have launched it (AKLR_DISABLE="
            "deepseek_v41_mono_index_layer@1.0 runs vLLM's)"
        )
    return served[:5]
