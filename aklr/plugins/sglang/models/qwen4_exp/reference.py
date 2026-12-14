# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The QSA prologue and the PLE layer's prefill short convolution from the math, in float32 with the BF16 roundings
every correct implementation keeps (the prologue's normalized and rotated Q and K; the short convolution's state as
it enters the convolution); written independently of any kernel and never a speed baseline."""

import torch

from aklr.core.contract.reference import OpReference

__all__ = [
    "MROPE_SECTION",
    "ROTARY_DIM",
    "PleShortConvReference",
    "QsaPrologueKvStoreReference",
    "QsaPrologueReference",
]

# A QSA head's rotary part: NeoX RoPE on its first 64 channels, whose 32 frequencies Qwen3.8's interleaved mRoPE
# splits over the temporal, height and width positions
ROTARY_DIM = 64
MROPE_SECTION = (11, 11, 10)


def _rounded(x, dtype):
    """``x`` rounded to ``dtype``, kept in its own float dtype."""
    return x.to(dtype).to(x.dtype)


def _frequency_rows(position_rows, device):
    """Which row of positions each rotary frequency reads: with three rows, interleaved mRoPE's height row for
    f % 3 == 1 and f < 3 * sections[1], its width row for f % 3 == 2 and f < 3 * sections[2], else the temporal
    row; with one row, that row."""
    _, height, width = MROPE_SECTION
    rows = [
        1 if f % 3 == 1 and f < 3 * height else 2 if f % 3 == 2 and f < 3 * width else 0
        for f in range(ROTARY_DIM // 2)
    ]
    if position_rows == 1:
        rows = [0] * (ROTARY_DIM // 2)
    return torch.tensor(rows, device=device)


def _norm_rope(x, weight, eps, cos, sin):
    """Per-head RMSNorm with weight 1 + weight, rounded to BF16, then NeoX RoPE on the first ROTARY_DIM channels,
    rounded to BF16; ``x`` (rows, heads, head_dim), ``cos`` and ``sin`` (rows, ROTARY_DIM // 2)."""
    normalized = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * (1 + weight)
    normalized = _rounded(normalized, torch.bfloat16)
    half = ROTARY_DIM // 2
    first, second = normalized[..., :half], normalized[..., half:ROTARY_DIM]
    cos, sin = cos[:, None, :], sin[:, None, :]
    rotated = torch.cat((first * cos - second * sin, second * cos + first * sin), dim=-1)
    return torch.cat((_rounded(rotated, torch.bfloat16), normalized[..., ROTARY_DIM:]), dim=-1)


def _prologue(
    projected_query_gate, projected_key, q_norm_weight, k_norm_weight, positions, cos_sin_cache, eps
):
    """The rotated queries (rows, heads, head_dim) and keys (rows, kv_heads, head_dim), in float32."""
    query_gate, keys = projected_query_gate.float(), projected_key.float()
    head_dim, device = keys.shape[2], keys.device
    table = cos_sin_cache.float()
    frequencies = torch.arange(ROTARY_DIM // 2, device=device)
    rotary_positions = positions.index_select(0, _frequency_rows(positions.shape[0], device)).T
    cos = table[rotary_positions, frequencies]
    sin = table[rotary_positions, frequencies + ROTARY_DIM // 2]
    query = _norm_rope(query_gate[:, :, :head_dim], q_norm_weight.float(), eps, cos, sin)
    keys = _norm_rope(keys, k_norm_weight.float(), eps, cos, sin)
    return query, keys


class QsaPrologueReference(OpReference):
    def reference(
        self,
        *,
        projected_query_gate,
        projected_key,
        q_norm_weight,
        k_norm_weight,
        positions,
        cos_sin_cache,
        eps,
        **_,
    ):
        """The rotated Q and K (_prologue), each row's heads side by side, in BF16."""
        query, keys = _prologue(
            projected_query_gate, projected_key, q_norm_weight, k_norm_weight, positions, cos_sin_cache, eps
        )
        rows = query.shape[0]
        return {
            "rotated_query": query.reshape(rows, -1).to(torch.bfloat16),
            "rotated_key": keys.reshape(rows, -1).to(torch.bfloat16),
        }


class QsaPrologueKvStoreReference(OpReference):
    def reference(
        self,
        *,
        projected_query_gate,
        projected_key,
        projected_value,
        q_norm_weight,
        k_norm_weight,
        positions,
        cos_sin_cache,
        eps,
        cache_locations,
        key_cache,
        value_cache,
        **_,
    ):
        """The rotated Q (_prologue), each row's heads side by side, in BF16; then both pools as the call leaves
        them: each row's rotated K and its V cast to the pool's dtype at its slot, but for slot 0 (sglang's
        reserved padding slot, which its store skips)."""
        query, keys = _prologue(
            projected_query_gate, projected_key, q_norm_weight, k_norm_weight, positions, cos_sin_cache, eps
        )
        pool_dtype = key_cache.dtype
        # BF16 or FP8 pools: .float() is a new tensor, written in place below
        key_cache, value_cache = key_cache.float(), value_cache.float()
        written = cache_locations != 0
        locations = cache_locations[written]
        key_cache[locations] = _rounded(keys[written], pool_dtype)
        value_cache[locations] = _rounded(projected_value.float()[written], pool_dtype)
        return {
            "rotated_query": query.reshape(query.shape[0], -1).to(torch.bfloat16),
            "key_cache": key_cache.to(pool_dtype),
            "value_cache": value_cache.to(pool_dtype),
        }


class PleShortConvReference(OpReference):
    def reference(
        self,
        *,
        x,
        residual,
        weight,
        conv_state,
        state_indices,
        query_start_loc,
        track_indices,
        track_offsets,
        **_,
    ):
        """Sequence by sequence: the window (the slot's state rounded to x's dtype, the sequence's rows, zeros),
        residual + silu of the dilated taps over it in float32, rounded to BF16; zeros past the last sequence; then
        conv_state as the call leaves it, the windows at the sequence's end and at its tracked boundary written to
        the working and the tracking slots, slot 0 never."""
        channels, width = weight.shape[0], weight.shape[2]
        state_len = conv_state.shape[2]
        dilation = state_len // (width - 1)
        rows, taps = x.float(), weight.float()[:, 0]
        found = conv_state.to(x.dtype).float()
        state = conv_state.float().clone()
        out = torch.zeros_like(rows)
        offsets = query_start_loc.tolist()
        for seq, (slot, track_slot, boundary) in enumerate(
            zip(state_indices.tolist(), track_indices.tolist(), track_offsets.tolist(), strict=True)
        ):
            start, end = offsets[seq], offsets[seq + 1]
            length = end - start
            zeros = rows.new_zeros(channels, state_len + max(boundary, 0))
            window = torch.cat((found[slot], rows[start:end].T, zeros), dim=1)
            z = sum(taps[:, j, None] * window[:, j * dilation : j * dilation + length] for j in range(width))
            out[start:end] = residual[start:end].float() + torch.nn.functional.silu(z.T)
            if length > 0:
                if slot != 0:
                    state[slot] = window[:, length : length + state_len]
                if track_slot != 0:
                    state[track_slot] = window[:, boundary : boundary + state_len]
        return {"out": out.to(torch.bfloat16), "conv_state": state.to(conv_state.dtype)}
