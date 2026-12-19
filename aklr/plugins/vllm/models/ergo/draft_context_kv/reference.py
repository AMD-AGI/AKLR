# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Ergo's draft context K / V from its math."""

import torch

from aklr.core.contract.reference import OpReference

__all__ = ["LAYERS", "ErgoDraftContextKvReference", "draft_context_kv_reference"]

# Ergo's DSpark draft's layers
LAYERS = 5


def _rope(y, cos, sin):
    half = y.shape[-1] // 2
    y1, y2 = y[..., :half], y[..., half:]
    return torch.cat((y1 * cos - y2 * sin, y2 * cos + y1 * sin), dim=-1)


def draft_context_kv_reference(
    states, norm_weight, kv_weight, k_norm_weight, cos_sin_cache, positions, slot_mapping, caches, eps
):
    """(kv, the written caches): the hidden norm (x rounded to bf16, as every kernel feeds its GEMM), the
    projection, each layer's K norm and RoPE in float64, K and V rounded to bf16; each cache a copy with each row
    of a slot >= 0 written."""
    n, d = states.shape[0], k_norm_weight.shape[1]
    s = states.double()
    x = (s * torch.rsqrt(s.square().mean(-1, keepdim=True) + eps) * norm_weight.double()).to(torch.bfloat16)
    kv = x.double() @ kv_weight.double().t()
    cos, sin = cos_sin_cache[positions].double().chunk(2, dim=-1)
    live = slot_mapping >= 0
    slots = slot_mapping[live]
    out = []
    for layer, cache in enumerate(caches):
        k = kv[:, layer * 2 * d : layer * 2 * d + d]
        v = kv[:, layer * 2 * d + d : (layer + 1) * 2 * d]
        k = k * torch.rsqrt(k.square().mean(-1, keepdim=True) + eps) * k_norm_weight[layer].double()
        k = _rope(k, cos, sin)
        written = cache.clone()
        block_size = cache.shape[2]
        written[slots // block_size, 0, slots % block_size] = torch.cat((k[live], v[live]), dim=-1).to(
            torch.bfloat16
        )
        out.append(written)
    return kv.to(torch.bfloat16), out


class ErgoDraftContextKvReference(OpReference):
    def reference(
        self, *, states, norm_weight, kv_weight, k_norm_weight, cos_sin_cache, positions, slot_mapping, eps=1e-12,
        **caches,
    ):  # fmt: skip
        names = [f"kv_cache{layer}" for layer in range(LAYERS)]
        kv, written = draft_context_kv_reference(
            states, norm_weight, kv_weight, k_norm_weight, cos_sin_cache, positions, slot_mapping,
            [caches[name] for name in names], eps,
        )  # fmt: skip
        return {"kv": kv, **dict(zip(names, written))}
