# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""minimax_m3_dspark_ctx_kv from its arithmetic."""

import torch

from aklr.core.contract.reference import OpReference

__all__ = ["MinimaxM3DsparkCtxKvReference"]


class MinimaxM3DsparkCtxKvReference(OpReference):
    def reference(self, *, all_kv, k_norm_weight, cos_sin_cache, positions, slot_mapping, kv_cache, eps, **_):
        """kv_cache after the call, in float32 throughout but the normed K, which the op materializes in bf16:
        each stored token's turned K and its V at its slot of every layer, in fp8; every other byte as it was."""
        block_size = kv_cache.shape[3]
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
        cache = kv_cache.view(torch.uint8).clone()
        # [blocks, block_size, layers, heads, width]: a slot's page and token first
        cache.permute(1, 3, 0, 2, 4)[slots // block_size, slots % block_size] = rows[stored]
        return {
            "no_values": torch.zeros(0, device=kv_cache.device),
            "kv_cache": cache.view(torch.float8_e4m3fn),
        }
