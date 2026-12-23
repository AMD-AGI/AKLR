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
    """Undo any page shuffle and score each query row against its request's dequantized keys. Like aiter,
    read the cache as rows of KVBlockSize keys, folding the key heads into the rows; a shuffled row holds
    tiles of 16 bytes by 16 keys, or by all its keys when fewer. Rows past batch times next_n and columns
    past max_model_len are left as they are.
    """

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
        block, width = KVBlockSize, kv_cache.shape[-1]
        columns = min(max_model_len, out_logits.shape[1])
        if batch * queries == 0 or columns <= 0:
            return
        pool = kv_cache.view(torch.uint8).reshape(-1, block * width)
        span = min(columns, kv_indices.shape[1] * block)
        if span > 0 and len(pool) > 0:
            key_bytes = block * dim
            needed = -(-span // block)
            table = kv_indices[:, :needed].long().clamp(0, len(pool) - 1)
            q = q_fp8.float().view(batch, queries * heads, dim)
            chunk = max(1, _CHUNK_ELEMENTS // (needed * block * max(dim, queries * heads)))
            for start in range(0, batch, chunk):
                stop = min(start + chunk, batch)
                pages = pool[table[start:stop]]
                keys = pages[..., :key_bytes]
                if Preshuffle:
                    group = min(block, 16)
                    tiles = keys.reshape(*pages.shape[:2], block // group, dim // 16, group, 16)
                    keys = tiles.transpose(3, 4)
                keys = keys.reshape(stop - start, -1, dim)[:, :span]
                scales = pages[..., key_bytes : key_bytes + 4 * block].contiguous().view(torch.float32)
                keys = keys.view(torch.float8_e4m3fn).float() * scales.reshape(stop - start, -1, 1)[:, :span]
                scores = torch.bmm(q[start:stop], keys.transpose(1, 2)).relu_().view(-1, heads, span)
                rows = slice(start * queries, stop * queries)
                out_logits[rows, :span] = torch.einsum("bht,bh->bt", scores, weights[rows])
        offsets = torch.arange(1 - queries, 1, device=q_fp8.device)
        lengths = context_lens.reshape(batch, -1)[:, -1:] + offsets
        positions = torch.arange(columns, device=q_fp8.device)
        out_logits[: batch * queries, :columns].masked_fill_(positions >= lengths.reshape(-1, 1), -torch.inf)
