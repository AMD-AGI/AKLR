# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The front of an Ergo attention layer in a verify step, from its math."""

import torch

from aklr.core.contract.reference import OpReference

__all__ = ["ErgoQkvInsertReference"]


class ErgoQkvInsertReference(OpReference):
    def reference(
        self,
        *,
        x,
        weight,
        positions,
        slots,
        cos_sin_cache,
        q_norm_weight,
        k_norm_weight,
        eps,
        kv_cache,
        k_scale,
        v_scale,
        **_,
    ):
        """q, and the cache with k / v written (a copy): the projection in fp64 rounded once to bf16, the heads' norm and
        RoPE in fp32 rounded once."""
        rows, head_dim = x.shape[0], q_norm_weight.shape[0]
        n_q = (weight.shape[0] - 2 * head_dim) // head_dim
        qkv = (x.double() @ weight.double().t()).bfloat16()
        heads = qkv.float().view(rows, n_q + 2, head_dim)
        normed = heads[:, : n_q + 1]
        norm_weight = torch.cat(
            [q_norm_weight.float().expand(n_q, head_dim), k_norm_weight.float().view(1, head_dim)]
        )
        y = normed * torch.rsqrt(normed.pow(2).mean(-1, keepdim=True) + eps) * norm_weight
        if cos_sin_cache is not None:
            cs = cos_sin_cache[positions.long()].float()
            cos, sin = cs[:, None, : head_dim // 2], cs[:, None, head_dim // 2 :]
            a, b = y[..., 0::2], y[..., 1::2]
            y = torch.stack([a * cos - b * sin, b * cos + a * sin], -1).view(rows, n_q + 1, head_dim)
        y = y.bfloat16()
        cache = kv_cache.clone()
        written = slots.long() >= 0
        slot = slots.long()[written]
        block, token = slot // cache.shape[2], slot % cache.shape[2]
        for half, values, scale in (
            (slice(0, head_dim), y[:, n_q], k_scale),
            (slice(head_dim, None), heads[:, n_q + 1], v_scale),
        ):
            values = values.bfloat16()[written]
            if cache.dtype != torch.bfloat16:
                values = (values.float() / scale.float()).clamp(-448.0, 448.0).to(cache.dtype)
            cache[block, 0, token, half] = values
        return {"q": y[:, :n_q].reshape(rows, n_q * head_dim), "kv_cache": cache}
