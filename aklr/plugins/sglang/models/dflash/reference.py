# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What the contract says, in torch: the bf16 inputs decoded exactly, each rotated value computed in
float32 and rounded once."""

import torch

from aklr.core.contract.reference import OpReference

__all__ = ["NOPE_DIM", "ROPE_DIM", "MlaKvStoreFp8CastReference", "MlaQkRopeCatReference"]

NOPE_DIM = 512
ROPE_DIM = 64


def _turned(v, cos, sin):
    """v [..., ROPE_DIM] turned in interleaved pairs (2i, 2i + 1) by cos and sin [..., ROPE_DIM // 2]."""
    even, odd = v[..., 0::2].float(), v[..., 1::2].float()
    pairs = torch.stack((even * cos - odd * sin, odd * cos + even * sin), dim=-1)
    return pairs.flatten(-2).to(torch.bfloat16)


class MlaQkRopeCatReference(OpReference):
    def reference(self, *, q_nope, q_rope, k_nope, k_rope, positions, cos_cache, sin_cache, **_):
        """Each token's q heads and its key as [nope | RoPE(rope)], the rotation at the token's position; the
        key's two parts as torch casts them to FP8."""
        rows = positions.shape[0]
        cos, sin = cos_cache[positions].float()[:, None], sin_cache[positions].float()[:, None]
        q = torch.cat(
            (q_nope.view(rows, -1, NOPE_DIM), _turned(q_rope.view(rows, -1, ROPE_DIM), cos, sin)), dim=-1
        )
        k_turned = _turned(k_rope, cos, sin)
        return {
            "q": q,
            "k": torch.cat((k_nope, k_turned), dim=-1),
            "k_nope_fp8": k_nope.to(torch.float8_e4m3fn),
            "k_rope_fp8": k_turned.to(torch.float8_e4m3fn),
        }


class MlaKvStoreFp8CastReference(OpReference):
    def reference(self, *, k_nope, k_rope, loc, kv_buffer, rank=0, cp_world_size=8, **_):
        """Nothing, and kv_buffer with this rank's tokens' rows stored: [k_nope | k_rope] as torch casts them
        to float8_e4m3fn."""
        n_tokens = loc.shape[0]
        rows = torch.cat((k_nope.reshape(n_tokens, -1), k_rope.reshape(n_tokens, -1)), dim=-1)
        rows = rows.to(torch.float8_e4m3fn).view(torch.uint8)
        stored = kv_buffer.clone()
        own = (loc != 0) & (loc % cp_world_size == rank)
        stored[torch.div(loc[own], cp_world_size, rounding_mode="floor")] = rows[own]
        return {"no_values": torch.zeros(0, device=kv_buffer.device), "kv_buffer": stored}
