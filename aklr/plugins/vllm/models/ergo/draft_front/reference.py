# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Ergo's draft front from its math."""

import torch

from aklr.core.contract.reference import OpReference

__all__ = ["ErgoDraftFrontReference", "draft_front_reference"]


def _rope(y, cos, sin):
    half = y.shape[-1] // 2
    y1, y2 = y[..., :half], y[..., half:]
    return torch.cat((y1 * cos - y2 * sin, y2 * cos + y1 * sin), dim=-1)


def _head_norm(h, weight, eps):
    return h * torch.rsqrt(h.square().mean(-1, keepdim=True) + eps) * weight.double()


def draft_front_reference(
    branch, residual, norm_weight, qkv_weight, q_norm_weight, k_norm_weight, cos_sin_cache, positions,
    slot_mapping, kv_cache, eps,
):  # fmt: skip
    """(residual_out, q, the written kv_cache): the float32 sum rounded to bf16; then the input norm (x
    rounded to bf16, as every kernel feeds its GEMM), the qkv GEMM, the head norms and RoPE in float64, q,
    k and v rounded to bf16; the cache a copy with each row of a slot >= 0 written."""
    n, d = branch.shape[0], q_norm_weight.shape[0]
    s = branch.float() + residual.float()
    sd = s.double()
    x = (sd * torch.rsqrt(sd.square().mean(-1, keepdim=True) + eps) * norm_weight.double()).to(torch.bfloat16)
    qkv = x.double() @ qkv_weight.double().t()
    kv_heads = kv_cache.shape[1]
    heads = qkv.shape[1] // d - 2 * kv_heads
    q = qkv[:, : heads * d].reshape(n, heads, d)
    k = qkv[:, heads * d : (heads + kv_heads) * d].reshape(n, kv_heads, d)
    v = qkv[:, (heads + kv_heads) * d :].reshape(n, kv_heads, d)
    cos, sin = cos_sin_cache[positions].double().chunk(2, dim=-1)
    cos, sin = cos[:, None, :], sin[:, None, :]
    q = _rope(_head_norm(q, q_norm_weight, eps), cos, sin).to(torch.bfloat16)
    k = _rope(_head_norm(k, k_norm_weight, eps), cos, sin).to(torch.bfloat16)
    cache = kv_cache.clone()
    live = slot_mapping >= 0
    slots = slot_mapping[live]
    block_size = kv_cache.shape[2]
    cache[slots // block_size, :, slots % block_size] = torch.cat(
        (k[live], v[live].to(torch.bfloat16)), dim=-1
    )
    return s.to(torch.bfloat16), q, cache


class ErgoDraftFrontReference(OpReference):
    def reference(
        self, *, branch, residual, norm_weight, qkv_weight, q_norm_weight, k_norm_weight, cos_sin_cache,
        positions, slot_mapping, kv_cache, eps=1e-12, **_,
    ):  # fmt: skip
        residual_out, q, cache = draft_front_reference(
            branch, residual, norm_weight, qkv_weight, q_norm_weight, k_norm_weight, cos_sin_cache, positions,
            slot_mapping, kv_cache, eps,
        )  # fmt: skip
        return {"residual_out": residual_out, "q": q, "kv_cache": cache}
