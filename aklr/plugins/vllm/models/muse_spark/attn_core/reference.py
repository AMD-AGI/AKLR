# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The attention core from its math, in float32: the norm and the rotation of the new tokens' heads rounded
once to bf16, the insert of the keys and values into the cache, then the attention over the cache."""

import math

import torch

from aklr.core.contract.reference import OpReference

__all__ = ["MuseSparkAttnCoreReference"]

# Gathered KV elements per chunk of requests: 256 MiB in float32.
_CHUNK_ELEMENTS = 2**26

# The least SQNR of one query row (a token's heads) against the reference. The contract's bound on the whole
# output lets an error confined to a few rows pass in a large batch: one head of 16 of one token, halved, is 47.6
# dB over a batch of 128 requests and 18 dB on its own row. vLLM's two calls are at 45.5 dB or more on every row
# of a draw of each of Muse Spark's 160 workloads, and at 44.3 dB or more across the contract's head counts and
# block sizes (the lowest where a row is one head); the floor is 4 dB under that. A single head goes as low as
# 33.6 dB in vLLM's calls (a head whose values cancel), so the row is the smallest part bounded.
_ROW_MIN_SQNR_DB = 40.0


def _norm_rope(heads, eps, positions, cos_sin):
    """Weightless RMS norm over the last dim, then GPT-J RoPE when cos_sin is given: pair p is (x[2p],
    x[2p + 1]), its angle's cos at cos_sin[position, p] and sin at cos_sin[position, head_dim / 2 + p].
    heads: rows, heads, head_dim."""
    x = heads.float()
    x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)
    if cos_sin is not None:
        half = x.shape[-1] // 2
        table = cos_sin.float()[positions.long()]
        cos, sin = table[:, None, :half], table[:, None, half:]
        even, odd = x[..., 0::2], x[..., 1::2]
        x = torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)
    return x.to(heads.dtype)


class MuseSparkAttnCoreReference(OpReference):
    def reference(
        self,
        *,
        qkv,
        kv_cache,
        cu_seqlens_q,
        seqused_k,
        block_table,
        slot_mapping,
        positions,
        cos_sin,
        softmax_scale,
        max_seqlen_q,
        window_size,
        rope,
        eps,
        **_,
    ):
        """out, and kv_cache as the call leaves it: the insert, then each query row's causal attention over
        its request's context, every token of it read from the cache through block_table, in a window when
        window_size[0] >= 0."""
        n_kv_heads, block_size, head_dim = kv_cache.shape[1], kv_cache.shape[2], kv_cache.shape[3] // 2
        n_heads = (qkv.shape[1] // head_dim - 2 * n_kv_heads) // 2
        q_size, kv_size = n_heads * head_dim, n_kv_heads * head_dim
        raw_q, raw_k, new_values = (
            part.unflatten(1, (-1, head_dim))
            for part in qkv.split((q_size, kv_size, kv_size, q_size), dim=1)[:3]
        )
        table = cos_sin if rope else None
        queries = _norm_rope(raw_q, eps, positions, table).float()
        new_keys = _norm_rope(raw_k, eps, positions, table)
        # the insert: a row with a negative slot is padding and is not written
        written = slot_mapping >= 0
        slot = slot_mapping[written].long()
        after = kv_cache.clone()
        after[slot // block_size, :, slot % block_size] = torch.cat((new_keys, new_values), dim=-1)[written]
        # the cache a token a row: block, token, kv head
        tokens = after.transpose(1, 2).flatten(0, 1).float()
        keys, values = tokens[..., :head_dim], tokens[..., head_dim:]
        group = n_heads // n_kv_heads
        width = max_seqlen_q
        window = window_size[0]
        blocks = block_table.long()
        positions_k = torch.arange(blocks.shape[1] * block_size, device=blocks.device)
        slots = blocks.repeat_interleave(block_size, dim=1) * block_size
        slots += positions_k % block_size
        offsets = cu_seqlens_q.long()
        starts, lengths = offsets[:-1], offsets.diff()
        context = seqused_k.long()
        # row j of a request sits at context - length + j; rows past its length are padding
        rows = torch.arange(width, device=blocks.device)
        real = rows < lengths[:, None]
        at = context[:, None] - lengths[:, None] + rows
        visible = positions_k <= at[..., None]
        if window >= 0:
            visible &= positions_k >= at[..., None] - window
        index = (starts[:, None] + rows).clamp(max=queries.shape[0] - 1)
        out = torch.empty_like(queries)
        n_requests = max(1, _CHUNK_ELEMENTS // (positions_k.numel() * width * queries[0].numel()))
        for start in range(0, blocks.shape[0], n_requests):
            chunk = slice(start, start + n_requests)
            query = queries[index[chunk]].unflatten(2, (n_kv_heads, group))
            chunk_keys, chunk_values = keys[slots[chunk]], values[slots[chunk]]
            logits = torch.einsum("rlkgd,rtkd->rlkgt", query, chunk_keys) * softmax_scale
            logits = logits.masked_fill(~visible[chunk, :, None, None], -torch.inf)
            logits = logits.masked_fill(~real[chunk, :, None, None, None], 0.0)
            mixed = torch.einsum("rlkgt,rtkd->rlkgd", logits.softmax(dim=-1), chunk_values)
            out[index[chunk][real[chunk]]] = mixed.flatten(2, 3)[real[chunk]]
        return {"out": out.to(qkv.dtype), "kv_cache": after}

    def check(self, outputs, expected, schema):
        """``OpReference.check``, and each query row of the output on its own at ``_ROW_MIN_SQNR_DB``: its
        SQNR over the elements finite on both sides, in float64 (the contract's bound judges the others)."""
        failures = super().check(outputs, expected, schema)
        actual, reference = outputs["out"].double(), expected["out"].double()
        kept = actual.isfinite() & reference.isfinite()
        noise = torch.where(kept, actual - reference, 0.0).flatten(1).norm(dim=1)
        signal = torch.where(kept, reference, 0.0).flatten(1).norm(dim=1)
        within = noise <= signal * 10 ** (-_ROW_MIN_SQNR_DB / 20)
        if not bool(within.all()):
            row = int(
                (noise / signal.clamp(min=torch.finfo(torch.float64).tiny)).masked_fill(within, -1.0).argmax()
            )
            ratio = float(signal[row] / noise[row])
            sqnr_db = 20 * math.log10(ratio) if ratio else -math.inf
            detail = (
                f"{int((~within).sum())} of {within.numel()} query rows under {_ROW_MIN_SQNR_DB:g} dB, "
                f"the lowest row {row} at {sqnr_db:.3g} dB"
            )
            failures["out"] = f"{failures['out']}; {detail}" if "out" in failures else detail
        return failures
