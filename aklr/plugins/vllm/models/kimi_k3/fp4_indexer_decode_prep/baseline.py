# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What vLLM's Kimi-K3.1-Pro image (0.0.0+kk31.020490a) runs before a decode step's scores where amd_kernels' prologue
does not take the step: ``_fp4_indexer``'s three launches, on the operands as it passes them. ``store_keys`` (Triton)
writes the step's keys into the index cache, ``out.fill_(-1)`` resets the top-k rows, and
``quantize_queries_and_weights`` (Triton) quantizes the decode tile's queries and scales its head weights. The two
Triton functions are that image's where it is installed, else their copy in ``_triton`` (the image's file is in no
vLLM release).

And what serving runs for the whole of ``_fp4_indexer`` on a decode step today, three launches: the preparation as
AKLR's committed kimi_k3_fp4_indexer_decode_prep kernel (which the routes run in place of vLLM's three), asked of a
dispatcher as kimi_k3_dsa_pre's baseline asks its stretch (vLLM's three where it declines), then vLLM's prepared
entry, aiter's FlyDSL row-group scorer (``score_paged``) and aiter's per-row top-k with the scores (``_select``:
``top_k_per_row_decode``). An aiter whose scorer does not read vLLM's merged pages (ROCm/aiter without the
Kimi-K3.1 image's page strides) runs no call of vLLM's there: the baseline raises ``NotImplementedError``."""

from __future__ import annotations

import functools

from aklr.core.contract.baseline import OpBaseline

__all__ = ["KimiK3Fp4IndexerDecodeBaseline", "KimiK3Fp4IndexerDecodePrepBaseline"]

# quantize_queries_and_weights also makes the tile's request starts relative, in the same launch: one request of
# every row here, by device and row count, made once and not in a timed call
_STARTS: dict = {}


@functools.cache
def _vllm_functions():
    """(store_keys, quantize_queries_and_weights, score_paged): vLLM's own where its Kimi-K3.1 image is installed."""
    try:
        from vllm.models.kimi_k3.amd.ops.fp4_indexer import (
            quantize_queries_and_weights,
            score_paged,
            store_keys,
        )
    except ImportError:
        from aklr.plugins.vllm.models.kimi_k3.fp4_indexer_decode_prep._triton import (
            quantize_queries_and_weights,
            score_paged,
            store_keys,
        )
    return store_keys, quantize_queries_and_weights, score_paged


class KimiK3Fp4IndexerDecodePrepBaseline(OpBaseline):
    def baseline(
        self,
        *,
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
    ):
        """vLLM's q_payload, q_scales and q_weights, which it allocates; cache and indices are written in place,
        as in vLLM."""
        import torch

        store_keys, quantize_queries_and_weights, _ = _vllm_functions()
        rows = q.shape[0]
        key = (q.device, rows)
        if key not in _STARTS:
            _STARTS[key] = torch.tensor([0, rows], dtype=torch.int32, device=q.device)
        store_keys(keys, cache, slots)
        indices.fill_(-1)
        payload, scales, scaled, _ = quantize_queries_and_weights(
            q, weights, weight_scale, _STARTS[key], 0, rows
        )
        outputs = {"q_payload": payload, "q_scales": scales, "q_weights": scaled}
        # a caller's buffers hold the result too (the bench passes none)
        for name, given in (("q_payload", q_payload), ("q_scales", q_scales), ("q_weights", q_weights)):
            if given is not None:
                outputs[name] = given.copy_(outputs[name])
        return outputs


class KimiK3Fp4IndexerDecodeBaseline(OpBaseline):
    def baseline(
        self,
        *,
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
    ):
        """indices and scores (the caller's rows: their width is the top-k), written in place as vLLM writes its
        top-k and DCP score rows; cache is written in place. The rows' sequences are vLLM's uniform ones:
        n_rows / n_seqs rows each."""
        import torch
        from aiter.ops.topk import top_k_per_row_decode

        from aklr.core.runtime.dispatch import FallbackReason
        from aklr.plugins.vllm.models.kimi_k3.dsa_pre.baseline import _served
        from aklr.plugins.vllm.models.kimi_k3.fp4_indexer_decode_prep.contract import (
            KIMI_K3_FP4_INDEXER_DECODE_PREP,
        )

        rows, heads = q.shape[:2]
        n_seqs = block_table.shape[0]
        per_seq = rows // n_seqs
        topk = indices.shape[1]
        key = (q.device, n_seqs, per_seq)
        if key not in _STARTS:
            _STARTS[key] = torch.arange(n_seqs + 1, dtype=torch.int32, device=q.device) * per_seq
        starts = _STARTS[key]
        store_keys, quantize_queries_and_weights, score_paged = _vllm_functions()
        payload = torch.empty((rows, heads, 64), dtype=torch.uint8, device=q.device)
        scales = torch.empty((rows, 1, 4, 16, 4), dtype=torch.uint8, device=q.device)
        scaled = torch.empty((rows, heads), dtype=torch.float32, device=q.device)
        prepared = _served(
            KIMI_K3_FP4_INDEXER_DECODE_PREP,
            q.device,
            q=q,
            keys=keys,
            slots=slots,
            weights=weights,
            cache=cache,
            indices=indices,
            storage=storage,
            weight_scale=weight_scale,
            q_payload=payload,
            q_scales=scales,
            q_weights=scaled,
        )
        if isinstance(prepared, FallbackReason):
            # vLLM's own three launches
            store_keys(keys, cache, slots)
            indices.fill_(-1)
            payload, scales, scaled, _ = quantize_queries_and_weights(
                q, weights, weight_scale, starts, 0, rows
            )
        logits = self._logits(
            score_paged, q, cache, scaled, block_table, starts, row_ends, per_seq, payload, scales
        )
        # vLLM's _select with score rows
        top_k_per_row_decode(logits, 1, row_ends, indices, rows, *logits.stride(), topk, values=scores)
        return {"indices": indices, "scores": scores}

    def _logits(self, score_paged, q, cache, scaled, block_table, starts, row_ends, per_seq, payload, scales):
        """vLLM's score_paged on the prepared queries. An aiter whose scorer addresses a page at its own bytes from
        the last (ROCm/aiter without the Kimi-K3.1 image's page strides) does not run vLLM's call: there is no
        baseline there."""
        operands = (scaled, block_table, starts, row_ends, per_seq, (payload, scales))
        try:
            return score_paged(q, cache, *operands)
        except AssertionError as e:
            raise NotImplementedError(
                "aiter's row-group scorer does not read vLLM's merged index-cache pages (the Kimi-K3.1 image's does)"
            ) from e
