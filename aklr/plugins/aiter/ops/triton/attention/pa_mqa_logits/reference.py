# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.operator import Reference, SNRCriterion

_CHUNK_ELEMENTS = 2**26  # at most 256 MiB of gathered float32 keys


class _LogitsSNR(SNRCriterion):
    """Require the same causal mask, then measure SNR over the unmasked logits."""

    def measure(self, actual: torch.Tensor, expected: torch.Tensor) -> float:
        masked = expected.isneginf()
        if not torch.equal(actual.isneginf(), masked):
            return -float("inf")
        return super().measure(actual.masked_fill(masked, 0), expected.masked_fill(masked, 0))


class Fp8PagedMqaLogitsReference(Reference):
    """Undo the page shuffle and score each query against its request's dequantized keys."""

    # The indexer requires 30 dB after weighting and summing the FP8 head scores.
    criteria = {"out_logits": {torch.float32: _LogitsSNR(min_db=30)}}

    def run(
        self,
        q_fp8: torch.Tensor,
        kv_cache: torch.Tensor,
        weights: torch.Tensor,
        out_logits: torch.Tensor,
        context_lens: torch.Tensor,
        kv_indices: torch.Tensor,
        max_model_len: int,
        Preshuffle: bool = False,
        KVBlockSize: int = 1,
        ChunkK: int = 256,
        TotalCuCount: int | None = None,
        WavePerEU: int = 2,
        VarCtxSchedule: torch.Tensor | None = None,
        SplitKV: int | None = None,
        PersistentSchedule: torch.Tensor | None = None,
    ) -> None:
        batch, queries, heads, dim = q_fp8.shape
        q = q_fp8.float().view(batch, queries * heads, dim)
        pool = kv_cache.view(torch.uint8).flatten(1)
        key_bytes = KVBlockSize * dim
        chunk = max(1, _CHUNK_ELEMENTS // (max_model_len * max(dim, queries * heads)))
        for start in range(0, batch, chunk):
            requests = slice(start, start + chunk)
            rows = slice(start * queries, (start + chunk) * queries)
            pages = pool[kv_indices[requests].long()]
            tiles = pages[..., :key_bytes].reshape(*pages.shape[:2], KVBlockSize // 16, 8, 16, 16)
            keys = tiles.transpose(3, 4).reshape(len(pages), max_model_len, dim)
            scales = pages[..., key_bytes:].view(torch.float32).reshape(len(pages), max_model_len, 1)
            keys = keys.view(torch.float8_e4m3fn).float() * scales
            scores = torch.bmm(q[requests], keys.transpose(1, 2)).relu_().view(-1, heads, max_model_len)
            out_logits[rows] = torch.einsum("bht,bh->bt", scores, weights[rows])
        offsets = torch.arange(1 - queries, 1, device=q.device)
        lengths = context_lens.reshape(batch, 1) + offsets
        positions = torch.arange(max_model_len, device=q.device)
        out_logits.masked_fill_(positions >= lengths.reshape(-1, 1), -torch.inf)
