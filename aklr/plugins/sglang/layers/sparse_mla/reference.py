# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import torch

from aklr.core.contract.reference import OpReference

__all__ = ["Dsv4SparseDecodeReference"]

# A DeepSeek-V4 pool slot: 448 fp8 e4m3 codes and 64 bf16 RoPE values (576 payload bytes); a page holds
# page_size payloads, then page_size 8-byte slots of 7 ue8m0 exponents (one per 64 codes) and a pad byte.
_CODES, _PAYLOAD_BYTES, _SCALE_BYTES, _EXPONENTS = 448, 576, 8, 7
_ROPE = 64
# Gathered keys per chunk of rows: 256 MiB of float32.
_CHUNK_ELEMENTS = 2**26


def _keys(cache, slots):
    """The 512 values of each slot (-1: none, read as slot 0 and masked by the caller), decoded in float32:
    code * 2**(exponent - 127) for the 448 NoPE values, the bf16 RoPE values as they are."""
    page_size = cache.shape[1]
    raw = cache.view(torch.uint8)
    page = (slots // page_size)[..., None]
    within = (slots % page_size)[..., None]
    flat = raw.reshape(raw.shape[0], -1)
    payload = within * _PAYLOAD_BYTES
    columns = torch.arange(_PAYLOAD_BYTES, device=cache.device)
    data = flat[page, payload + columns]
    exponents = flat[page, page_size * _PAYLOAD_BYTES + within * _SCALE_BYTES + columns[:_EXPONENTS]]
    codes = data[..., :_CODES].contiguous().view(torch.float8_e4m3fn).float()
    scales = torch.exp2(exponents.float() - 127.0).repeat_interleave(_CODES // _EXPONENTS, dim=-1)
    rope = data[..., _CODES:].contiguous().view(torch.bfloat16).float()
    return torch.cat((codes * scales, rope), dim=-1)


class Dsv4SparseDecodeReference(OpReference):
    def reference(
        self,
        *,
        q,
        kv_cache,
        indices,
        extra_kv_cache,
        extra_indices,
        attn_sink,
        sm_scale,
        freqs=None,
        positions=None,
        output=None,
        **_,
    ):
        """Each head of each token attends the slots of both pools its two index lists name (-1: none), with
        scores q . key * sm_scale and the head's sink in the softmax's denominator only; the output is the
        softmax-weighted sum of the keys (each key is its own value, all 512 values). With freqs, the last 64
        values of each head are rotated back by the token's position: each pair (x[2i], x[2i+1]) as a complex
        number times the conjugate of (freqs[p, 2i], freqs[p, 2i + 1]). Computed in float32, the output rounded
        to bfloat16 once."""
        n_tokens, n_heads, dim = q.shape
        qf = q.float()
        sink = attn_sink.float()[None, :, None]
        result = torch.empty((n_tokens, n_heads, dim), dtype=torch.float32, device=q.device)
        width = indices.shape[-1] + extra_indices.shape[-1]
        rows = max(1, _CHUNK_ELEMENTS // (width * dim))
        for start in range(0, n_tokens, rows):
            stop = min(start + rows, n_tokens)
            keys, seen = [], []
            for cache, table in ((kv_cache, indices), (extra_kv_cache, extra_indices)):
                slots = table[start:stop].long()
                valid = slots >= 0
                if (slots[valid] >= cache.shape[0] * cache.shape[1]).any():
                    raise ValueError("an index is outside its KV pool")
                keys.append(_keys(cache, slots.where(valid, 0)))
                seen.append(valid)
            k = torch.cat(keys, dim=1)
            visible = torch.cat(seen, dim=1)[:, None, :]
            scores = torch.einsum("thd,tkd->thk", qf[start:stop], k) * sm_scale
            scores = scores.masked_fill(~visible, -torch.inf)
            logits = torch.cat((scores, sink.expand(stop - start, n_heads, 1)), dim=-1)
            weights = logits.softmax(dim=-1)[..., :-1]
            result[start:stop] = torch.einsum("thk,tkd->thd", weights, k)
        if freqs is not None:
            table = freqs.float()[positions.long()].view(n_tokens, 1, _ROPE // 2, 2)
            pairs = result[..., -_ROPE:].reshape(n_tokens, n_heads, _ROPE // 2, 2)
            cos, sin = table[..., 0], table[..., 1]
            x, y = pairs[..., 0], pairs[..., 1]
            rotated = torch.stack((x * cos + y * sin, y * cos - x * sin), dim=-1)
            result[..., -_ROPE:] = rotated.reshape(n_tokens, n_heads, _ROPE)
        return {"output": result.to(torch.bfloat16)}
