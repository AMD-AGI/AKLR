# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The indexer ops' apis and the route of vLLM's ``_fp4_indexer`` (``models/kimi_k3/amd/dsa.py``, its Kimi-K3.1
image), which ``_ms_indexer`` calls on a DSA layer's auxiliary stream.

The route tries the whole indexer first, ``kimi_k3_fp4_indexer_decode``: one launch for the key store, the scores
and the top-k rows, and vLLM's own function is not called. Where that op does not serve the step, the preparation
runs as ``kimi_k3_fp4_indexer_decode_prep`` and vLLM's own function takes the rest through its prepared entry (its
scorer and top-k); where neither serves, the call is vLLM's. ``AKLR_DISABLE=kimi_k3_fp4_indexer_decode@1.0`` keeps
every step on the preparation and vLLM's scorer and top-k.

A caller that prepares the step before ``_fp4_indexer`` (the DSA prologue's routes, on the stream ``_fp4_indexer``
then runs on) can leave the preparation to this route with ``deferred_prep``: it gets the preparation's outputs
without a launch, hands them to ``_fp4_indexer`` as vLLM hands ``prologue_b``'s, and the route runs the whole indexer
for that call, else the preparation into those outputs and vLLM's prepared entry. A caller that ran the preparation
itself names its outputs the same way: the route still runs the whole indexer where it serves the call, else vLLM's
prepared entry on them."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.vllm.hook import original, vllm_route
from aklr.plugins.vllm.models.kimi_k3.dsa_mid import api as dsa_mid
from aklr.plugins.vllm.models.kimi_k3.fp4_indexer_decode_prep.contract import (
    KIMI_K3_FP4_INDEXER_DECODE,
    KIMI_K3_FP4_INDEXER_DECODE_PREP,
)

__all__ = ["deferred_prep", "kimi_k3_fp4_indexer_decode", "kimi_k3_fp4_indexer_decode_prep", "whole_declines"]

_LOGGER = logging.getLogger(__name__)
# AKLR takes tensors whose first byte is 16-byte aligned
_ALIGN = 16
_SEEN: set[str] = set()


@dataclass
class _Deferred:
    """A step's preparation named to the route: kimi_k3_fp4_indexer_decode_prep's call and its two allocated
    outputs, which nothing has written yet, or which the caller's own run of it wrote (``is_prepared``).
    ``whole_only``: the step spans several of vLLM's score tiles, so vLLM's prepared entry, which scores one tile,
    cannot take it: the whole indexer runs it or the step stops."""

    payload: Any
    scales: Any
    call: dict
    is_prepared: bool = False
    whole_only: bool = False


# the preparations left to the route, by the id of their payload, until the _fp4_indexer call that gets it
_DEFERRED: dict[int, _Deferred] = {}


def _once(reason: str) -> None:
    """Log each distinct reason the route hands a call back to vLLM, once per process."""
    if reason not in _SEEN:
        _SEEN.add(reason)
        _LOGGER.warning("aklr fp4 indexer decode prep route falls back: %s", reason)


@api(KIMI_K3_FP4_INDEXER_DECODE_PREP)
def kimi_k3_fp4_indexer_decode_prep(
    q,
    keys,
    slots,
    weights,
    cache,
    indices,
    storage="row_major",
    weight_scale=0.015625,
    q_payload=None,
    q_scales=None,
    q_weights=None,
): ...


@api(KIMI_K3_FP4_INDEXER_DECODE)
def kimi_k3_fp4_indexer_decode(
    q,
    keys,
    slots,
    weights,
    cache,
    block_table,
    row_ends,
    storage="row_major",
    weight_scale=0.015625,
    indices=None,
    scores=None,
): ...


def deferred_prep(
    q,
    keys,
    slots,
    weights,
    cache,
    indices,
    storage="row_major",
    weight_scale=0.015625,
    q_payload=None,
    q_scales=None,
    q_weights=None,
    whole_only=False,
):
    """kimi_k3_fp4_indexer_decode_prep's outputs (q_payload, q_scales, q_weights) for a step whose _fp4_indexer
    call follows on the same stream, without its launch: tensors nothing has written, for that call's q_payload,
    q_scales and q_weights. The route recognizes the payload and runs the whole indexer for the step in one launch
    (the outputs then stay unwritten: vLLM reads them in _fp4_indexer alone), else this preparation into them and
    vLLM's prepared entry. None, nothing kept, where the route is not hooked: the caller prepares the step itself.

    With q_payload and q_scales the preparation ran already, into them and q_weights (a caller outside a graph
    capture: a Point serves inside a capture only once it ran outside one, and the route's own run of the
    preparation in a capture is such a Point): the route still runs the whole indexer where it serves the call,
    which runs that op's Point outside a capture too, else vLLM's prepared entry on them as they are.

    ``whole_only``: a step of several of vLLM's score tiles, which its prepared entry cannot take (the caller asked
    ``whole_declines`` first): the route runs the whole indexer or stops the step.

    One preparation a cache is kept: a step abandoned before _fp4_indexer is dropped by its layer's next."""
    import torch

    try:
        original(_fp4_indexer)
    except (RuntimeError, ValueError):  # not applied, not declared
        return None
    rows, heads = q.shape[:2]
    is_prepared = q_payload is not None
    if not is_prepared:
        q_payload = torch.empty((rows, heads, 64), dtype=torch.uint8, device=q.device)
        q_scales = torch.empty((rows, 1, 4, 16, 4), dtype=torch.uint8, device=q.device)
        if q_weights is None:
            q_weights = torch.empty((rows, heads), dtype=torch.float32, device=q.device)
    for stale in [key for key, step in _DEFERRED.items() if step.call["cache"] is cache]:
        del _DEFERRED[stale]
    call = dict(
        q=q,
        keys=keys,
        slots=slots,
        weights=weights,
        cache=cache,
        indices=indices,
        storage=storage,
        weight_scale=weight_scale,
        q_weights=q_weights,
    )
    _DEFERRED[id(q_payload)] = _Deferred(q_payload, q_scales, call, is_prepared, whole_only)
    return q_payload, q_scales, q_weights


def whole_declines(
    q,
    keys,
    slots,
    weights,
    cache,
    out,
    scores,
    prefix,
    max_model_len,
    weight_scale=1.0,
) -> FallbackReason | None:
    """Why the route would not run a step's whole indexer as kimi_k3_fp4_indexer_decode, asked before the step's
    queries and keys exist (``q``, ``keys`` and ``weights`` may be tensors nothing wrote: their shapes, dtypes
    and device are read) and with nothing launched; None where it would. For a caller that can leave a step to
    the route only if the whole indexer takes it (``deferred_prep``'s ``whole_only``): the route hooked, a step of
    decodes alone whose requests have one row count each, amd_kernels' own scorer not what vLLM would run for it,
    and the op serving the call (inside a graph capture: its Point run outside one before)."""
    import torch

    try:
        original(_fp4_indexer)
    except (RuntimeError, ValueError):  # not applied, not declared
        return FallbackReason.OUT_OF_CONTRACT
    if scores is None:
        return FallbackReason.OUT_OF_CONTRACT
    m = _decode_step(q, prefix)
    if isinstance(m, FallbackReason):
        return m
    # (the DCP geometry lays the rows' bounds out where the builder left none: no part of the verdict)
    uniform = _uniform_step(m, q, cache, out, scores, max_model_len, 0, 1, 1)
    if uniform is None:
        return FallbackReason.OUT_OF_CONTRACT
    rows = q.shape[0]
    ends = torch.empty(rows, dtype=torch.int32, device=q.device)
    return kimi_k3_fp4_indexer_decode.fallback_reason(
        q,
        keys,
        slots,
        weights,
        cache,
        uniform[0],
        ends,
        storage="strided_rows",
        weight_scale=weight_scale,
        indices=out[:rows],
        scores=scores[:rows],
    )


def _aligned(tensor):
    """``tensor`` with its first byte 16-byte aligned: itself, or a copy of a slice of a wider buffer off that."""
    return tensor.clone() if tensor.data_ptr() % _ALIGN else tensor


def _decode_step(q, prefix):
    """The indexer metadata of a step of decodes alone, every decode row and key within the rows handed over, else
    why the step stays vLLM's."""
    from vllm.forward_context import get_forward_context

    metadata = get_forward_context().attn_metadata
    # vLLM's warm-up pass, without attention metadata
    if not isinstance(metadata, dict):
        return FallbackReason.OUT_OF_CONTRACT
    m = metadata[prefix]
    rows = q.shape[0]
    if m.num_prefills or not m.num_decodes or m.block_table is None:
        return FallbackReason.OUT_OF_CONTRACT
    n_keys = m.slot_mapping.numel()
    # the prepared entry's own conditions: every decode row and every key within the rows handed over
    if m.num_decode_tokens > rows or n_keys > rows:
        _once(f"{m.num_decode_tokens} decode tokens and {n_keys} keys in {rows} rows")
        return FallbackReason.OUT_OF_CONTRACT
    return m


def _is_one_tile(m, q, out, max_model_len) -> bool:
    """Whether vLLM scores the step's rows as one tile, as its prepared entry takes them."""
    from vllm.models.kimi_k3.amd.ops.fp4_indexer import decode_tile_size

    tile_rows = decode_tile_size(max_model_len, m.block_table.shape[1] * 64, out.shape[1], q.shape[1])
    if tile_rows < m.num_decode_tokens:
        _once(f"{m.num_decode_tokens} decode tokens in score tiles of {tile_rows} rows")
        return False
    return True


def _amd_kernels_scores(q, cache, out, scores, table, starts, ends, per_seq, max_model_len) -> bool:
    """Whether amd_kernels' one-launch scorer and top-k takes the step in vLLM's _fp4_indexer, as vLLM decides it:
    for one score tile of every row it asks amd_kernels' preference (akr_dsa.score_topk_supported), then, in
    akr_dsa.score_topk, the entry's own reason against the call's operands, and runs its stock scorer and top-k
    where that names one (under a 1M-token model length the preference is yes at every step and the reason is
    the block table's width: that kernel never runs). The reason reads shapes, dtypes, strides and devices alone,
    so tensors nothing wrote stand in for the queries' payload, scales and scaled weights, and for the requests'
    first rows and the rows' bounds where vLLM has yet to lay them out (``starts`` and ``ends`` None)."""
    import torch
    from vllm.models.kimi_k3.amd import akr_dsa
    from vllm.models.kimi_k3.amd.ops.fp4_indexer import decode_tile_size

    rows, heads = q.shape[:2]
    width = table.shape[1] * 64
    if decode_tile_size(max_model_len, width, out.shape[1], heads) < rows:
        return False
    if not akr_dsa.score_topk_supported(table.shape[0], width, cache, out):
        return False
    from amd_kernels.indexer import mxfp4_indexer_common

    def stand_in(*shape, dtype):
        return torch.empty(shape, dtype=dtype, device=cache.device)

    reason = mxfp4_indexer_common.mxfp4_paged_score_topk_unsupported_reason(
        stand_in(rows, heads, 64, dtype=torch.uint8),
        stand_in(rows, 1, 4, 16, 4, dtype=torch.uint8),
        stand_in(rows, heads, dtype=torch.float32),
        cache,
        table,
        stand_in(table.shape[0] + 1, dtype=torch.int32) if starts is None else starts,
        stand_in(rows, dtype=torch.int32) if ends is None else ends,
        per_seq,
        out[:rows],
        scores[:rows],
    )
    return reason is None


def _uniform_step(m, q, cache, out, scores, max_model_len, dcp_rank, dcp_world_size, interleave):
    """(The sequences' block-table rows, the rows' key counts) of a step the whole indexer takes, as vLLM's
    _fp4_indexer scores it; None for a step that is not one. Taken: every row a decode token, the requests of one
    row count each (vLLM's own counts, on the host: the rows are then sequence after sequence of that many), and
    amd_kernels' one-launch scorer and top-k not the one that takes the step in vLLM's function
    (``_amd_kernels_scores``). Where the builder left no expanded bounds, the key counts are a function that lays
    them out as vLLM's _fp4_indexer does (launches of its own)."""
    rows = q.shape[0]
    decode = getattr(m, "decode", None)
    if decode is None or m.num_decode_tokens != rows:
        return None
    n_seqs, per_seq = m.num_decodes, decode.write_max_decode_len
    if decode.requires_padding or not per_seq or n_seqs * per_seq != rows:
        return None
    table = m.block_table[:n_seqs]
    if decode.query_start_loc is not None and decode.seq_lens.numel() == rows:
        # the builder's own rows: their causal bounds expanded and localized to this rank
        if decode.query_start_loc.numel() - 1 != n_seqs:
            return None
        ends = decode.seq_lens.reshape(-1)
        laid_out = (decode.query_start_loc, ends)
    else:
        if decode.per_req_decode_lens.numel() != n_seqs:
            return None
        laid_out = (None, None)

        def ends():
            from vllm.models.kimi_k3.amd.ops.fp4_indexer import decode_layout

            return decode_layout(
                m.seq_lens, decode.per_req_decode_lens, rows, dcp_rank, dcp_world_size, interleave
            )[1]

    if _amd_kernels_scores(q, cache, out, scores, table, *laid_out, per_seq, max_model_len):
        return None
    return table, ends


def _whole(operands, ends, kwargs):
    """The whole indexer on a uniform step: its outputs, or why it does not serve the step. Bounds that cost a
    launch to hand over (vLLM's own layout of them, a copy of ones off 16 bytes) are made only for a step the op
    serves, asked first on a stand-in: a step it declines costs nothing more than before."""
    import torch

    if callable(ends) or ends.data_ptr() % _ALIGN:
        rows = operands[0].shape[0]
        stand_in = torch.empty(rows, dtype=torch.int32, device=operands[0].device)
        reason = kimi_k3_fp4_indexer_decode.fallback_reason(*operands, stand_in, **kwargs)
        if reason is not None:
            return reason
        ends = _aligned(ends() if callable(ends) else ends)
    return kimi_k3_fp4_indexer_decode(*operands, ends, **kwargs)


@vllm_route(
    "vllm.models.kimi_k3.amd.dsa._ms_indexer",
    "vllm.models.kimi_k3.amd.dsa._fp4_indexer",
    versions=("0.0.0+kk31.020490a.rocm100.rocm100",),
)
def _fp4_indexer(
    q,
    k,
    weights,
    cache,
    out,
    prefix,
    max_model_len,
    dcp_rank=0,
    dcp_world_size=1,
    interleave=1,
    weight_scale=1.0,
    scores=None,
    fused_prep=False,
    k_norm_weight=None,
    k_norm_bias=None,
    k_norm_eps=0.0,
    q_payload=None,
    q_scales=None,
    q_weights=None,
):
    """The indexer of a multi-stream decode step (vLLM's _ms_indexer, on the layer's aux stream): _fp4_indexer
    stores the step's keys, resets the top-k rows, quantizes the queries, scores each row against its sequence's
    keys and takes its top-k keys with their scores, five launches in vLLM (three for the preparation).

    Taken: a step of decodes alone where amd_kernels' prologue did not prepare it, or where a caller named its
    preparation to this route (deferred_prep). The whole indexer runs as kimi_k3_fp4_indexer_decode, in one launch,
    where the step's requests have one row count each, amd_kernels' one-launch scorer and top-k is not what vLLM's
    function would run for it (its preference alone is not: the entry's own reason against the call decides, as
    in vLLM) and that op serves it (whatever tiles vLLM would score the rows in: a row's scores and top-k are its
    own); vLLM's own function is then not called: it would leave the same top-k and score rows, write nothing
    else and return nothing. Any other such step of one score tile is prepared
    by kimi_k3_fp4_indexer_decode_prep (unless its caller's own run of that op prepared it), and vLLM's own
    _fp4_indexer takes the rest of the call through its prepared entry (q_payload, q_scales, q_weights: the scores
    and the top-k, no key store, reset or quantization).

    A call another caller prepared, one with vLLM's fused key insert (fused_prep), one without DCP score rows and a
    step with a prefill stay vLLM's. A call whose q_payload is ``kimi_k3_dsa_mid``'s launches nothing: that op
    stored the step's keys and wrote the top-k and score rows before vLLM's forward of the layer
    (``dsa_mid.api.hand_over``)."""
    if q_payload is not None and dsa_mid.indexed(q_payload, out, scores):
        return None
    step = _DEFERRED.pop(id(q_payload), None) if q_payload is not None else None
    if step is not None and step.payload is not q_payload:
        step = None
    if step is None and (q_payload is not None or fused_prep or scores is None):
        return FallbackReason.OUT_OF_CONTRACT
    rows = q.shape[0]
    m = _decode_step(q, prefix) if scores is not None and not fused_prep else FallbackReason.OUT_OF_CONTRACT
    if step is None:
        if isinstance(m, FallbackReason):
            return m
        n_keys = m.slot_mapping.numel()
        # a slot mapping sliced from a wider buffer off 16 bytes is copied
        call = dict(
            q=q,
            keys=k[:n_keys],
            slots=_aligned(m.slot_mapping),
            weights=weights[:rows],
            cache=cache,
            indices=out[:rows],
            storage="strided_rows",
            weight_scale=weight_scale,
        )
    else:
        call = dict(step.call, q_payload=step.payload, q_scales=step.scales)
    uniform = None
    if not isinstance(m, FallbackReason):
        uniform = _uniform_step(m, q, cache, out, scores, max_model_len, dcp_rank, dcp_world_size, interleave)
    if uniform is not None:
        table, ends = uniform
        whole = _whole(
            (call["q"], call["keys"], call["slots"], call["weights"], cache, table),
            ends,
            dict(
                storage="strided_rows",
                weight_scale=call["weight_scale"],
                indices=out[:rows],
                scores=scores[:rows],
            ),
        )
        if not isinstance(whole, FallbackReason):
            return None
        _once(
            f"the whole indexer, {whole.value}: {rows} rows of {table.shape[0]} sequences, {call['keys'].shape[0]} "
            f"keys, cache {tuple(cache.shape)}/{cache.stride()}, block table {tuple(table.shape)}/{table.stride()} "
            f"{table.dtype}, scores {tuple(scores.shape)} {scores.dtype}"
        )
    if step is not None and step.whole_only:
        # several score tiles: vLLM's prepared entry would score the first as if it were every row
        raise RuntimeError(
            f"aklr: a step of several score tiles was left to the _fp4_indexer route and "
            f"kimi_k3_fp4_indexer_decode does not take it whole: {rows} rows, q {tuple(q.shape)}/{q.stride()} "
            f"{q.dtype}, cache {tuple(cache.shape)}/{cache.stride()} {cache.dtype}"
        )
    # the preparation, for vLLM's prepared entry: one tile of every row (a step a caller left here is one, by the
    # caller's own check)
    if step is None and not _is_one_tile(m, q, out, max_model_len):
        return FallbackReason.OUT_OF_CONTRACT
    if step is None:
        prepared = kimi_k3_fp4_indexer_decode_prep(
            call["q"],
            call["keys"],
            call["slots"],
            call["weights"],
            call["cache"],
            call["indices"],
            storage=call["storage"],
            weight_scale=call["weight_scale"],
        )
    elif step.is_prepared:
        # the caller's own run of it
        prepared = (step.payload, step.scales, call["q_weights"])
    else:
        # the caller's call, into the outputs it was handed
        prepared = kimi_k3_fp4_indexer_decode_prep(**call)
    if isinstance(prepared, FallbackReason):
        if step is not None:
            # the caller skipped its own preparation: vLLM's prepared entry would score what nothing wrote
            raise RuntimeError(
                f"aklr: a step's preparation was left to the _fp4_indexer route and neither "
                f"kimi_k3_fp4_indexer_decode nor kimi_k3_fp4_indexer_decode_prep serves it ({prepared.value}): "
                f"{rows} rows, q {tuple(q.shape)}/{q.stride()} {q.dtype}, cache {tuple(cache.shape)}/"
                f"{cache.stride()} {cache.dtype}"
            )
        _once(
            f"{prepared.value}: {rows} rows, {call['keys'].shape[0]} keys, q {tuple(q.shape)}/{q.stride()} "
            f"{q.dtype}, k {tuple(k.shape)}/{k.stride()}, weights {tuple(weights.shape)}/{weights.stride()}, cache "
            f"{tuple(cache.shape)}/{cache.stride()} {cache.dtype}, out {tuple(out.shape)}, slots "
            f"{tuple(call['slots'].shape)}/{call['slots'].stride()} {call['slots'].dtype}, weight_scale "
            f"{weight_scale!r}"
        )
        return prepared
    payload, scales, scaled = prepared
    original(_fp4_indexer)(
        q,
        k,
        weights,
        cache,
        out,
        prefix,
        max_model_len,
        dcp_rank,
        dcp_world_size,
        interleave,
        weight_scale,
        scores,
        q_payload=payload,
        q_scales=scales,
        q_weights=scaled,
    )
    return None
