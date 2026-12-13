# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.contract.reference import OpReference

__all__ = ["TritonUnifiedAttentionReference"]


def _scale(descale, tensor, cache) -> float | torch.Tensor:
    """A descale as vLLM's kernel applies it: to an FP8 tensor over an FP8 cache only."""
    if descale is None or tensor.element_size() != 1 or cache.element_size() != 1:
        return 1.0
    return descale.float().reshape(-1)[0]


class TritonUnifiedAttentionReference(OpReference):
    def reference(
        self,
        *,
        q,
        k,
        v,
        cu_seqlens_q,
        seqused_k,
        block_table,
        softmax_scale,
        window_size,
        causal,
        q_descale=None,
        k_descale=None,
        v_descale=None,
        out_dtype=None,
        **_,
    ):
        """Request by request in float32: its cached tokens gathered through its block table and dequantized,
        each new token's logits q . k * softmax_scale over the tokens it may read (at or before it when causal,
        every cached token when not; within window_size[0] of it either side when window_size[0] >= 0), their
        softmax times the values. Query head h reads KV head h // (n_heads / n_kv_heads)."""
        out_dtype = out_dtype or (q.dtype if q.element_size() > 1 else torch.bfloat16)
        block_size, n_kv_heads = k.shape[1], k.shape[2]
        group = q.shape[1] // n_kv_heads
        window = window_size[0]
        q_scale, k_scale, v_scale = _scale(q_descale, q, k), _scale(k_descale, k, k), _scale(v_descale, v, k)
        offsets, lengths = cu_seqlens_q.tolist(), seqused_k.tolist()
        out = torch.zeros(q.shape, dtype=torch.float32, device=q.device)
        for request, length in enumerate(lengths):
            start, stop = offsets[request], offsets[request + 1]
            if stop <= start or length <= 0:
                continue
            keys_at = torch.arange(length, device=q.device)
            blocks = block_table[request].long()[keys_at // block_size]
            keys = k[blocks, keys_at % block_size].float() * k_scale  # [length, n_kv_heads, head_dim]
            values = v[blocks, keys_at % block_size].float() * v_scale
            queries = q[start:stop].float() * q_scale  # [new tokens, n_heads, head_dim]
            at = length - (stop - start) + torch.arange(stop - start, device=q.device)
            readable = (
                keys_at[None, :] <= at[:, None] if causal else (keys_at < length)[None, :].expand(len(at), -1)
            )
            if window >= 0:
                readable = readable & ((at[:, None] - keys_at[None, :]).abs() <= window)
            heads_keys = keys.repeat_interleave(group, dim=1)  # [length, n_heads, head_dim]
            heads_values = values.repeat_interleave(group, dim=1)
            logits = torch.einsum("thd,khd->htk", queries, heads_keys) * softmax_scale
            weights = logits.masked_fill(~readable[None], -torch.inf).softmax(dim=-1)
            out[start:stop] = torch.einsum("htk,khd->thd", weights, heads_values)
        return {"out": out.to(out_dtype)}
