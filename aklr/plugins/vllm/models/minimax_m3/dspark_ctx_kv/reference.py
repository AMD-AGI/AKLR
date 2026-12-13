# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""minimax_m3_dspark_ctx_kv from its arithmetic."""

import torch

from aklr.core.contract.reference import OpReference

__all__ = ["MinimaxM3DsparkCtxKvReference"]


class MinimaxM3DsparkCtxKvReference(OpReference):
    def reference(self, *, all_kv, k_norm_weight, cos_sin_cache, positions, slot_mapping, eps, **tensors):
        """Each layer's cache after the call, in float32 throughout but the normed K, which the op materializes in
        bf16: each stored token's turned K and its V at its slot, in fp8; every other byte as it was."""
        names = [f"kv_cache_{layer}" for layer in range(all_kv.shape[1])]  # the contract's CACHES
        caches = [tensors[name] for name in names]
        block_size = caches[0].shape[2]
        half = cos_sin_cache.shape[-1] // 2
        k, v = all_kv[:, :, 0].float(), all_kv[:, :, 1].float()  # [tokens, layers, heads, head_dim]
        weight = 1 + k_norm_weight.float()[None, :, None, :]
        normed = (k * torch.rsqrt(k.square().mean(-1, keepdim=True) + eps) * weight).bfloat16().float()
        table = cos_sin_cache.float()[positions][:, None, None, :]
        cos, sin = table[..., :half], table[..., half:]
        x, y = normed[..., :half], normed[..., half : 2 * half]
        turned = torch.cat((x * cos - y * sin, y * cos + x * sin, normed[..., 2 * half :]), dim=-1)
        rows = torch.cat((turned, v), dim=-1).to(torch.float8_e4m3fn).view(torch.uint8)
        stored = (slot_mapping >= 0).nonzero().squeeze(-1)
        slots = slot_mapping[stored]
        result = {"no_values": torch.zeros(0, device=all_kv.device)}
        for layer, name in enumerate(names):
            cache = caches[layer].view(torch.uint8).clone()
            # [blocks, block_size, heads, width]: a slot's page and token first
            cache.permute(0, 2, 1, 3)[slots // block_size, slots % block_size] = rows[stored, layer]
            result[name] = cache.view(torch.float8_e4m3fn)
        return result
