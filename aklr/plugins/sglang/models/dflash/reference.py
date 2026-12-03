# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What the contract says, in torch: the bf16 inputs decoded exactly, each rotated value computed in
float32 and rounded once."""

import torch

from aklr.core.contract.reference import OpReference

__all__ = [
    "NOPE_DIM",
    "ROPE_DIM",
    "DflashCommitStepsReference",
    "DflashConvKernelProjectionReference",
    "MlaKvStoreFp8CastReference",
    "MlaQkAbsorbRopeCatReference",
    "MlaQkRopeCatReference",
]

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


class MlaQkAbsorbRopeCatReference(MlaQkRopeCatReference):
    def reference(self, *, q_nope, w_kc, q_rope, k_nope, k_rope, positions, cos_cache, sin_cache, **_):
        """MlaQkRopeCatReference's outputs for the absorbed queries. Rounding points: each head's
        q_nope . w_kc^T, a float32 product, to bf16; then the rotation's."""
        heads = w_kc.shape[0]
        queries = q_nope.reshape(-1, heads, q_nope.shape[-1]).float()
        absorbed = torch.einsum("thk,hnk->thn", queries, w_kc.float()).to(q_nope.dtype)
        return super().reference(
            q_nope=absorbed.reshape(-1, 1, NOPE_DIM),
            q_rope=q_rope,
            k_nope=k_nope,
            k_rope=k_rope,
            positions=positions,
            cos_cache=cos_cache,
            sin_cache=sin_cache,
        )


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


class DflashCommitStepsReference(OpReference):
    def reference(self, *, seq_lens_pre, seq_lens_post, commit_lens, track_interval, **_):
        """Each request's last accepted step, and the step whose state lands on the tracking grid (-1: none)."""
        commit = commit_lens.to(torch.int64)
        crossed = seq_lens_pre // track_interval != seq_lens_post // track_interval
        step = torch.clamp(seq_lens_post // track_interval * track_interval - seq_lens_pre - 1, min=0)
        return {
            "last_steps": commit - 1,
            "track_steps": torch.where(crossed & (step < commit), step, torch.full_like(step, -1)),
        }


class DflashConvKernelProjectionReference(OpReference):
    def reference(self, *, hidden_states, weight, **_):
        """Rounding point: each product rounds once to bf16."""
        return {"coefficients": (hidden_states.float() @ weight.float().T).to(hidden_states.dtype)}
