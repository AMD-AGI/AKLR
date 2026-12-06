# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What the contract says, in torch: the bf16 inputs decoded exactly, each rotated value computed in
float32 and rounded once."""

import torch

from aklr.core.contract.reference import OpReference

__all__ = [
    "NOPE_DIM",
    "ROPE_DIM",
    "SCORE_TABLE_SIZE",
    "DflashArgmaxPickReference",
    "DflashCommitStepsReference",
    "DflashConvKernelProjectionReference",
    "DflashShardArgmaxReference",
    "DflashShardTopkReference",
    "DflashTopkPickReference",
    "MlaKvStoreFp8CastReference",
    "MlaQkAbsorbRopeCatReference",
    "MlaQkRopeCatReference",
]

NOPE_DIM = 512
ROPE_DIM = 64
# a score a bf16 bit pattern
SCORE_TABLE_SIZE = 1 << 16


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


def _first_ranked(scores, dim):
    """(values, indices) along ``dim`` of the entry torch.argmax takes there: a NaN before every number, a
    greater number before a smaller, among equals the first (two zeros of either sign are equal)."""
    nan = scores.isnan()
    numbers = scores.masked_fill(nan, -torch.inf)
    first = torch.where(nan.any(dim, keepdim=True), nan, numbers == numbers.amax(dim, keepdim=True))
    index = first.to(torch.uint8).argmax(dim, keepdim=True)
    return scores.gather(dim, index).squeeze(dim), index.squeeze(dim)


class DflashShardArgmaxReference(OpReference):
    def reference(self, *, logits, score_table, valid_width, col_offset, **_):
        """Each row's best score among its columns below valid_width and col_offset + the first column that
        has it, the scores read from the table at the logits' bits; (-inf, col_offset) without a column."""
        rows, width = logits.shape
        valid = max(0, min(int(valid_width), width))
        out = torch.zeros(rows, 4, dtype=torch.float32, device=logits.device)
        out[:, 0], out[:, 1] = -torch.inf, float(col_offset)
        if valid:
            bits = logits.contiguous().view(torch.int16)[:, :valid].to(torch.int64) & 0xFFFF
            score, col = _first_ranked(score_table[bits], 1)
            out[:, 0], out[:, 1] = score, (col + col_offset).to(torch.float32)
        return {"out": out}


class DflashArgmaxPickReference(OpReference):
    def reference(self, *, gathered, **_):
        """Each row's token of the rank whose score torch.argmax takes among the ranks', as an int64."""
        rank = _first_ranked(gathered[..., 0], 0)[1]
        return {"token_ids": gathered[..., 1].gather(0, rank[None]).squeeze(0).to(torch.int64)}


def _order_keys(values):
    """int64 keys of float32 values, greater where the candidates' order puts a value first: any NaN above every
    number, the numbers by value, two zeros of either sign equal."""
    bits = values.contiguous().view(torch.int32).to(torch.int64)
    bits = torch.where(values == 0, torch.zeros_like(bits), bits)
    keys = torch.where(bits < 0, bits ^ 0x7FFFFFFF, bits)
    return torch.where(values.isnan(), torch.full_like(keys, 1 << 31), keys)


def _first_k(values, tokens, k):
    """The places along the last dim of its k first entries: the greater key first, among equal keys the lower
    token, among equal tokens the earlier place."""
    by_token = torch.sort(tokens, dim=-1, stable=True).indices
    by_key = torch.sort(
        _order_keys(values).gather(-1, by_token), dim=-1, descending=True, stable=True
    ).indices
    return by_token.gather(-1, by_key)[..., :k]


class DflashShardTopkReference(OpReference):
    def reference(self, *, logits, col_offset, out, **_):
        """Each row's out.shape[1] first logits, (the logit as a float32, col_offset + its column), in order."""
        values = logits.float()
        columns = torch.arange(logits.shape[1], device=logits.device).expand_as(values)
        first = _first_k(values, columns, out.shape[1])
        return {
            "out": torch.stack((values.gather(-1, first), (first + col_offset).to(torch.float32)), dim=-1)
        }


class DflashTopkPickReference(OpReference):
    def reference(self, *, gathered, **_):
        """Each row's top_k first of the ranks' candidates: their tokens as int64 and their values."""
        ranks, rows, k, _pair = gathered.shape
        row_major = gathered.permute(1, 0, 2, 3).reshape(rows, ranks * k, 2)
        first = _first_k(row_major[..., 0], row_major[..., 1], k)
        return {
            "token_ids": row_major[..., 1].gather(-1, first).to(torch.int64),
            "values": row_major[..., 0].gather(-1, first),
        }
