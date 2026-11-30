# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What vLLM's Kimi-K3.1-Pro image (0.0.0+kk31.020490a) runs before a decode step's scores where amd_kernels' prologue
does not take the step: ``_fp4_indexer``'s three launches, on the operands as it passes them. ``store_keys`` (Triton)
writes the step's keys into the index cache, ``out.fill_(-1)`` resets the top-k rows, and
``quantize_queries_and_weights`` (Triton) quantizes the decode tile's queries and scales its head weights. The two
Triton functions are that image's where it is installed, else their copy in ``_triton`` (the image's file is in no
vLLM release)."""

from __future__ import annotations

import functools

from aklr.core.contract.baseline import OpBaseline

__all__ = ["KimiK3Fp4IndexerDecodePrepBaseline"]

# quantize_queries_and_weights also makes the tile's request starts relative, in the same launch: one request of
# every row here, by device and row count, made once and not in a timed call
_STARTS: dict = {}


@functools.cache
def _vllm_functions():
    """(store_keys, quantize_queries_and_weights): vLLM's own where its Kimi-K3.1 image is installed."""
    try:
        from vllm.models.kimi_k3.amd.ops.fp4_indexer import quantize_queries_and_weights, store_keys
    except ImportError:
        from aklr.plugins.vllm.models.kimi_k3.fp4_indexer_decode_prep._triton import (
            quantize_queries_and_weights,
            store_keys,
        )
    return store_keys, quantize_queries_and_weights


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

        store_keys, quantize_queries_and_weights = _vllm_functions()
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
