# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Created by OpenAI

"""What the dense attention contract says, in torch, in float32: the Gemma norm of each query and key head, NeoX
RoPE on its first 64 features, both rounded once to bf16; the query, when it has a scale, and the key and value
quantized to the cache's e4m3 (clamped to +-448) and the key and value written at each row's slot; then causal
softmax attention over each request's tokens through the block table, the cache dequantized exactly."""

import torch

from aklr.core.contract.reference import OpReference

__all__ = ["HEAD_DIM", "ROTARY_DIM", "MiniMaxM3DenseAttentionReference", "split_rows"]

HEAD_DIM = 128
ROTARY_DIM = 64
_FP8_MAX = 448.0


def split_rows(query_start, seq_lens, n_rows):
    """Each row's request and position (-1 past the last request's rows): request b holds rows query_start[b] ..
    query_start[b + 1] - 1, the last of its seq_lens[b] tokens."""
    row = torch.arange(n_rows, device=seq_lens.device)
    starts = query_start.long()
    request = torch.searchsorted(starts[1:].contiguous(), row, right=True)
    live = request < seq_lens.shape[0]
    request = torch.where(live, request, -1)
    clamped = request.clamp_min(0)
    position = seq_lens.long()[clamped] - starts[clamped + 1] + row
    return request, position


def _quantize(x, scale):
    return (x / scale).clamp(-_FP8_MAX, _FP8_MAX).to(torch.float8_e4m3fn)


def _norm_rope(x, weight, cos_sin, eps):
    """Gemma RMSNorm (weight + 1) of each head, then NeoX RoPE on its first 64 features, rounded to bf16."""
    y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * (1.0 + weight.float())
    half = ROTARY_DIM // 2
    cos, sin = cos_sin[:, None, :half], cos_sin[:, None, half:]
    first, second = y[..., :half].clone(), y[..., half:ROTARY_DIM].clone()
    y[..., :half] = first * cos - second * sin
    y[..., half:ROTARY_DIM] = second * cos + first * sin
    return y.to(torch.bfloat16).float()


class MiniMaxM3DenseAttentionReference(OpReference):
    def reference(self, *, qkv, q_norm_weight, k_norm_weight, cos_sin_cache, positions, kv_cache, slot_mapping,
                  query_start_loc, seq_lens, block_table, k_scale, v_scale, q_scale=None, eps=1e-6,
                  sm_scale=HEAD_DIM**-0.5, **_):  # fmt: skip
        """out and the written kv_cache."""
        n_rows = qkv.shape[0]
        n_heads = qkv.shape[1] // HEAD_DIM - 2
        x = qkv.float()
        cos_sin = cos_sin_cache.float()[positions[:n_rows].long()]
        q = _norm_rope(
            x[:, : n_heads * HEAD_DIM].view(n_rows, n_heads, HEAD_DIM), q_norm_weight, cos_sin, eps
        )
        k = _norm_rope(
            x[:, n_heads * HEAD_DIM : -HEAD_DIM].view(n_rows, 1, HEAD_DIM), k_norm_weight, cos_sin, eps
        )
        v = x[:, -HEAD_DIM:]
        if q_scale is not None:
            q = _quantize(q, q_scale.float()).float() * q_scale.float()
        ks, vs = k_scale.float(), v_scale.float()
        cache = kv_cache.view(torch.uint8).clone()
        n_blocks, _, block_size, width = cache.shape
        flat = cache.view(n_blocks * block_size, width)
        slots = slot_mapping[:n_rows].long()
        live = slots >= 0
        flat[slots[live], :HEAD_DIM] = _quantize(k[:, 0], ks)[live].view(torch.uint8)
        flat[slots[live], HEAD_DIM:] = _quantize(v, vs)[live].view(torch.uint8)
        request, position = split_rows(query_start_loc, seq_lens, n_rows)
        out = torch.zeros((n_rows, n_heads, HEAD_DIM), dtype=torch.float32, device=qkv.device)
        for b in torch.unique(request[request >= 0]).tolist():
            rows = (request == b).nonzero().flatten()
            length = int(seq_lens[b])
            if length <= 0:
                continue
            blocks = block_table[b, : -(-length // block_size)].long()
            tokens = flat.view(n_blocks, block_size, width)[blocks].reshape(-1, width)[:length]
            tokens = tokens.view(torch.float8_e4m3fn).float()
            keys, values = tokens[:, :HEAD_DIM] * ks, tokens[:, HEAD_DIM:] * vs
            scores = torch.einsum("rhd,td->rht", q[rows], keys) * float(sm_scale)
            visible = torch.arange(length, device=qkv.device)[None, :] <= position[rows][:, None]
            scores = scores.masked_fill(~visible[:, None, :], -torch.inf)
            weights = torch.softmax(scores, -1).nan_to_num(0.0)
            out[rows] = weights @ values
        return {"out": out.to(torch.bfloat16), "kv_cache": cache.view(torch.float8_e4m3fn)}
