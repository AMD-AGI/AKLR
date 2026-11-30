# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import logging

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.vllm.hook import original, vllm_route
from aklr.plugins.vllm.models.kimi_k3.fp4_indexer_decode_prep.contract import KIMI_K3_FP4_INDEXER_DECODE_PREP

__all__ = ["kimi_k3_fp4_indexer_decode_prep"]

_LOGGER = logging.getLogger(__name__)
_SEEN: set[str] = set()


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
    """The indexer of a multi-stream decode step (vLLM's _ms_indexer, on the layer's aux stream) where amd_kernels'
    prologue did not prepare it: _fp4_indexer then stores the step's keys, resets the top-k rows and quantizes the
    queries in three launches before its scores. The op does the three in one, and vLLM's own _fp4_indexer takes
    the rest of the call from what the op returns, through its prepared entry (q_payload, q_scales, q_weights:
    the scores and the top-k, no key store, reset or quantization).

    Taken: a step of decodes alone whose rows are one score tile, as that entry asserts. A call that comes
    prepared, one with vLLM's fused key insert (fused_prep), one without DCP score rows, a step with a prefill
    and one of several tiles stay vLLM's."""
    if q_payload is not None or fused_prep or scores is None:
        return FallbackReason.OUT_OF_CONTRACT
    from vllm.forward_context import get_forward_context
    from vllm.models.kimi_k3.amd.ops.fp4_indexer import decode_tile_size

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
    tile_rows = decode_tile_size(max_model_len, m.block_table.shape[1] * 64, out.shape[1], q.shape[1])
    if tile_rows < m.num_decode_tokens:
        _once(f"{m.num_decode_tokens} decode tokens in score tiles of {tile_rows} rows")
        return FallbackReason.OUT_OF_CONTRACT
    slots = m.slot_mapping
    # AKLR takes 16-byte aligned tensors: a slot mapping sliced from a wider buffer off that is copied
    if slots.data_ptr() % 16:
        slots = slots.clone()
    prepared = kimi_k3_fp4_indexer_decode_prep(
        q,
        k[:n_keys],
        slots,
        weights[:rows],
        cache,
        out[:rows],
        storage="strided_rows",
        weight_scale=weight_scale,
    )
    if isinstance(prepared, FallbackReason):
        _once(
            f"{prepared.value}: {rows} rows, {n_keys} keys, q {tuple(q.shape)}/{q.stride()} {q.dtype}, k "
            f"{tuple(k.shape)}/{k.stride()}, weights {tuple(weights.shape)}/{weights.stride()}, cache "
            f"{tuple(cache.shape)}/{cache.stride()} {cache.dtype}, out {tuple(out.shape)}, slots "
            f"{tuple(slots.shape)}/{slots.stride()} {slots.dtype}, weight_scale {weight_scale!r}"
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
