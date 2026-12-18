# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What the MSA prologue contract says, in torch, in float32: each head Gemma RMS-normed and NeoX-rotated, rounded
once to bf16; the caches' and the index query's e4m3 converted from those bf16 values."""

import torch

from aklr.core.contract.reference import OpReference

__all__ = ["BLOCK_TOKENS", "INDEX_TOKENS", "ROTARY_DIM", "MiniMaxM3MsaPrologueReference"]

BLOCK_TOKENS = 128  # tokens a KV-cache block
INDEX_TOKENS = 128  # tokens an index-cache block
ROTARY_DIM = 64  # the rotated features of a head
_PAGE_TOKENS = 16
_FP8_OVERFLOW = 464.0  # e4m3fn's largest magnitude rounding to a finite value


def _norm_rope(x, weight, cos, sin, eps):
    """[rows, heads, head_dim] in float32: Gemma RMSNorm, then the first ROTARY_DIM features NeoX-rotated."""
    normed = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * (1.0 + weight.float())
    half = ROTARY_DIM // 2
    lo, hi, rest = normed[..., :half], normed[..., half:ROTARY_DIM], normed[..., ROTARY_DIM:]
    cos, sin = cos[:, None, :], sin[:, None, :]
    return torch.cat((lo * cos - hi * sin, hi * cos + lo * sin, rest), dim=-1)


def _e4m3(x):
    """float32 to e4m3fn, nearest even, a magnitude above 464 NaN."""
    x = torch.where(x.abs() > _FP8_OVERFLOW, torch.nan, x)
    return x.to(torch.float8_e4m3fn)


def _write(cache, index, rows):
    """A copy of an e4m3 cache with ``rows`` at ``index``, through its bytes (torch indexes no fp8 tensor on every
    device)."""
    codes = cache.view(torch.uint8).clone()
    codes[index] = rows.view(torch.uint8)
    return codes.view(cache.dtype)


class MiniMaxM3MsaPrologueReference(OpReference):
    def reference(self, *, qkv, q_norm_weight, k_norm_weight, index_q_norm_weight, index_k_norm_weight,
                  cos_sin_cache, positions, slot_mapping, index_slot_mapping, kv_cache, index_k_cache,
                  k_scale, v_scale, eps=1e-6, **_):  # fmt: skip
        """q, index_q and the two caches with the rows' writes."""
        n_tokens, head_dim = qkv.shape[0], kv_cache.shape[-1]
        heads = qkv.shape[1] // head_dim - 4
        x = qkv.float().view(n_tokens, heads + 4, head_dim)
        table = cos_sin_cache[positions.long()].float()
        cos, sin = table[:, : ROTARY_DIM // 2], table[:, ROTARY_DIM // 2 : ROTARY_DIM]

        def branch(first, count, weight):
            return _norm_rope(x[:, first : first + count], weight, cos, sin, eps).to(torch.bfloat16)

        q = branch(0, heads, q_norm_weight)
        key = branch(heads, 1, k_norm_weight)[:, 0]
        value = qkv[:, (heads + 1) * head_dim : (heads + 2) * head_dim]
        index_q = branch(heads + 2, 1, index_q_norm_weight)[:, 0]
        index_k = branch(heads + 3, 1, index_k_norm_weight)[:, 0]

        kept = slot_mapping >= 0
        slots = slot_mapping[kept].long()
        block, token = slots // (2 * BLOCK_TOKENS), slots % (2 * BLOCK_TOKENS)
        page, row = token // _PAGE_TOKENS, token % _PAGE_TOKENS
        key8 = _e4m3(key[kept].float() / k_scale.float())
        value8 = _e4m3(value[kept].float() / v_scale.float())
        # a block's key pages: [features // 16, token, features % 16]; its value pages: [feature, token]
        pages = BLOCK_TOKENS // _PAGE_TOKENS
        rows = kv_cache.view(torch.uint8).clone()
        keys = rows.view(-1, 2, pages, head_dim // 16, _PAGE_TOKENS, 16)
        keys[block, 0, page, :, row, :] = key8.view(-1, head_dim // 16, 16).view(torch.uint8)
        values = rows.view(-1, 2, pages, head_dim, _PAGE_TOKENS)
        values[block, 1, page, :, row] = value8.view(torch.uint8)

        indexed = index_slot_mapping >= 0
        index_slots = index_slot_mapping[indexed].long()
        index_rows = _write(
            index_k_cache,
            (index_slots // INDEX_TOKENS, index_slots % INDEX_TOKENS),
            _e4m3(index_k[indexed].float()),
        )
        return {
            "q": q,
            "index_q": _e4m3(index_q.float()),
            "kv_cache": rows.view(kv_cache.dtype),
            "index_k_cache": index_rows,
        }
