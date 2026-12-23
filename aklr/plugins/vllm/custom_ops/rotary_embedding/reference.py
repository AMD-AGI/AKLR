# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import torch

from aklr.core.operator import EqualCriterion, Reference, ToleranceCriterion

# vLLM's own tolerance for its bf16 implementations of this rotation (override_tolerance,
# vllm/ir/ops/rotary_embedding.py): its native one rounds each product to bf16, so an output that is a
# difference of two products near a value's magnitude is off by more than BF16_TOLERANCE allows
ROTARY_BF16_TOLERANCE = ToleranceCriterion(atol=3e-2, rtol=2e-2)

# vLLM's ROCm-run M-RoPE test against forward_native (tests/kernels/core/test_mrope.py, MRoPETestInfo)
MROPE_BF16_TOLERANCE = ToleranceCriterion(atol=1e-2, rtol=1.6e-2)


class RotaryEmbeddingReference(Reference):
    """Each pair of channels rotated as a complex number times cos + i sin, in float32, rounded to bf16
    once.
    """

    criteria = {
        "query_out": {torch.bfloat16: ROTARY_BF16_TOLERANCE},
        "key_out": {torch.bfloat16: ROTARY_BF16_TOLERANCE},
    }

    def run(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor | None,
        cos_sin_cache: torch.Tensor,
        head_size: int,
        is_neox_style: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        cos, sin = cos_sin_cache[positions].float().unsqueeze(1).chunk(2, dim=-1)
        turn = torch.complex(cos, sin)
        query_out = _rotate_first(query, turn, is_neox_style)
        return query_out, None if key is None else _rotate_first(key, turn, is_neox_style)


class DeepseekV4ScalingRotaryEmbeddingReference(Reference):
    """Each pair of the last channels rotated as a complex number times cos + i sin, its conjugate where
    inverse, in float32, rounded to bf16 once.
    """

    criteria = {
        "query_out": {torch.bfloat16: ROTARY_BF16_TOLERANCE},
        "key_out": {torch.bfloat16: ROTARY_BF16_TOLERANCE},
    }

    def run(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor | None,
        cos_sin_cache: torch.Tensor,
        rotary_dim: int,
        is_neox_style: bool,
        offsets: torch.Tensor | None = None,
        inverse: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if offsets is not None:
            positions = positions + offsets
        cos, sin = cos_sin_cache[positions].float().unsqueeze(1).chunk(2, dim=-1)
        turn = torch.complex(cos, sin)
        if inverse:
            turn = turn.conj()
        query_out = self._rotate_last(query, turn, rotary_dim, is_neox_style)
        return query_out, None if key is None else self._rotate_last(key, turn, rotary_dim, is_neox_style)

    @staticmethod
    def _rotate_last(
        x: torch.Tensor, turn: torch.Tensor, rotary_dim: int, is_neox_style: bool
    ) -> torch.Tensor:
        """x with its last rotary_dim channels a head rotated by turn, the rest kept."""
        kept = x.shape[-1] - rotary_dim
        return torch.cat((x[..., :kept], _turn(x[..., kept:], turn, is_neox_style).to(x.dtype)), dim=-1)


class Llama4VisionRotaryEmbeddingReference(Reference):
    """Each pair of adjacent channels (a, b) becomes (a * cos - b * sin, b * cos + a * sin), in float32,
    rounded to bf16 once.
    """

    criteria = {
        "query_out": {torch.bfloat16: ROTARY_BF16_TOLERANCE},
        "key_out": {torch.bfloat16: ROTARY_BF16_TOLERANCE},
    }

    def run(
        self, query: torch.Tensor, key: torch.Tensor, cos_sin_cache: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cos, sin = cos_sin_cache.real, cos_sin_cache.imag
        return self._rotate(query, cos, sin), self._rotate(key, cos, sin)

    @staticmethod
    def _rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """x with each pair of adjacent channels of a head rotated by cos and sin of its patch."""
        first, second = x.float()[..., 0::2], x.float()[..., 1::2]
        rotated = torch.stack((first * cos - second * sin, second * cos + first * sin), dim=-1)
        return rotated.flatten(-2).to(x.dtype)


class BailingMRotaryEmbeddingReference(Reference):
    """Each pair's angle that of its section's position, odd in the position; each pair of channels rotated
    as vLLM's forward_native and ROCm Triton kernel compute it: in bf16, each product and sum rounded, unless
    enable_fp32_compute. vLLM's ROCm-run test requires T/H/W positions to match forward_native exactly
    (tests/model_executor/test_bailing_mrope.py,
    test_bailing_mrope_cuda_matches_native_for_strided_mla_views).
    """

    criteria = {
        "query_out": {torch.bfloat16: EqualCriterion()},
        "key_out": {torch.bfloat16: EqualCriterion()},
    }

    def run(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        head_size: int,
        rotary_dim: int,
        spatial_size: int,
        is_neox_style: bool,
        enable_fp32_compute: bool,
        offsets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pair = torch.arange(rotary_dim // 2, device=positions.device)
        section = torch.where(pair >= spatial_size, 0, torch.where(pair % 2 == 0, 1, 2))
        position = positions[section].T  # (tokens, pairs): each pair's position of each token
        cos, sin = cos_sin_cache.chunk(2, dim=-1)
        cos = cos[position.abs(), pair]
        sin = torch.where(position < 0, -sin[position.abs(), pair], sin[position.abs(), pair])
        query_out = _rotate_first_native(query, cos, sin, is_neox_style, enable_fp32_compute)
        key_out = _rotate_first_native(key, cos, sin, is_neox_style, enable_fp32_compute)
        return query_out, key_out


class Ernie45VLRotaryEmbeddingReference(Reference):
    """Each pair's angle that of its section's position; each pair of channels rotated as a complex number
    times cos + i sin, in float32, rounded to bf16 once.
    """

    criteria = {
        "query_out": {torch.bfloat16: ROTARY_BF16_TOLERANCE},
        "key_out": {torch.bfloat16: ROTARY_BF16_TOLERANCE},
    }

    def run(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        head_size: int,
        rotary_dim: int,
        mrope_section_h: int,
        mrope_section_w: int,
        mrope_section_t: int,
        is_neox_style: bool,
        enable_fp32_compute: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pair = torch.arange(rotary_dim // 2, device=positions.device)
        spatial_size = mrope_section_h + mrope_section_w
        section = torch.where(pair >= spatial_size, 0, torch.where(pair % 2 == 0, 1, 2))
        position = positions[section].T  # (tokens, pairs): each pair's position of each token
        cos, sin = cos_sin_cache.float().chunk(2, dim=-1)
        turn = torch.complex(cos[position, pair], sin[position, pair]).unsqueeze(1)
        query_out = _rotate_first(query.unflatten(-1, (-1, head_size)), turn, is_neox_style)
        key_out = _rotate_first(key.unflatten(-1, (-1, head_size)), turn, is_neox_style)
        return query_out.flatten(-2), key_out.flatten(-2)


class MRotaryEmbeddingReference(Reference):
    """Each pair's angle that of its section's position, the sections in a row or interleaved; each pair of
    channels rotated as vLLM's forward_native and ROCm Triton kernel compute it: in bf16, each product and sum
    rounded, unless enable_fp32_compute. Criteria of vLLM's ROCm-run M-RoPE test.
    """

    criteria = {
        "query_out": {torch.bfloat16: MROPE_BF16_TOLERANCE},
        "key_out": {torch.bfloat16: MROPE_BF16_TOLERANCE},
    }

    def run(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        head_size: int,
        rotary_dim: int,
        mrope_section_t: int,
        mrope_section_h: int,
        mrope_section_w: int,
        mrope_interleaved: bool,
        is_neox_style: bool,
        enable_fp32_compute: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pair = torch.arange(rotary_dim // 2, device=positions.device)
        if mrope_interleaved:
            height = (pair % 3 == 1) & (pair < 3 * mrope_section_h)
            width = (pair % 3 == 2) & (pair < 3 * mrope_section_w)
            section = torch.where(height, 1, torch.where(width, 2, 0))
        else:
            section = (pair >= mrope_section_t).long() + (pair >= mrope_section_t + mrope_section_h).long()
        position = positions[section].T  # (tokens, pairs): each pair's position of each token
        cos, sin = cos_sin_cache.chunk(2, dim=-1)
        cos, sin = cos[position, pair], sin[position, pair]
        query_out = _rotate_first_native(
            query.unflatten(-1, (-1, head_size)), cos, sin, is_neox_style, enable_fp32_compute
        )
        key_out = _rotate_first_native(
            key.unflatten(-1, (-1, head_size)), cos, sin, is_neox_style, enable_fp32_compute
        )
        return query_out.flatten(-2), key_out.flatten(-2)


class ApplyRotaryEmbReference(Reference):
    """Each pair of channels rotated as a complex number times cos + i sin, in float32, rounded to bf16
    once.
    """

    criteria = {"out": {torch.bfloat16: ROTARY_BF16_TOLERANCE}}

    def run(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        is_neox_style: bool,
        enable_fp32_compute: bool,
    ) -> torch.Tensor:
        turn = torch.complex(cos.float(), sin.float()).unsqueeze(1)
        return _turn(x, turn, is_neox_style).to(x.dtype)


class DeepseekScalingRotaryEmbeddingReference(Reference):
    """Each pair of channels rotated as a complex number times cos + i sin, in float32, rounded to bf16
    once.
    """

    criteria = {
        "query_out": {torch.bfloat16: ROTARY_BF16_TOLERANCE},
        "key_out": {torch.bfloat16: ROTARY_BF16_TOLERANCE},
    }

    def run(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        head_size: int,
        rotary_dim: int,
        is_neox_style: bool,
        offsets: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if offsets is not None:
            positions = positions + offsets
        cos, sin = cos_sin_cache[positions].float().unsqueeze(1).chunk(2, dim=-1)
        turn = torch.complex(cos, sin)
        return _rotate_first(query, turn, is_neox_style), _rotate_first(key, turn, is_neox_style)


class FourierRotaryEmbeddingReference(Reference):
    """Each head's channels rotated NeoX-style by its key head's cos and sin, in float32, rounded to bf16
    once.
    """

    criteria = {
        "query_out": {torch.bfloat16: ROTARY_BF16_TOLERANCE},
        "key_out": {torch.bfloat16: ROTARY_BF16_TOLERANCE},
    }

    def run(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        head_size: int,
        update_cache: bool,
        offsets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cos, sin = cos_sin_cache[positions].float().unsqueeze(2).chunk(2, dim=-1)
        return self._rotate(query, cos, sin), self._rotate(key, cos, sin)

    @staticmethod
    def _rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """x, a row a token, returned a head an axis, its heads in as many groups of consecutive heads as cos
        has, each head rotated by its group's cos and sin.
        """
        groups, head_size = cos.shape[1], cos.shape[-1]
        heads = x.float().unflatten(-1, (groups, -1, head_size))
        first, second = heads.chunk(2, dim=-1)
        rotated = torch.cat((-second, first), dim=-1)
        return (heads * cos + rotated * sin).flatten(1, 2).to(x.dtype)


def _rotate_first(x: torch.Tensor, turn: torch.Tensor, is_neox_style: bool) -> torch.Tensor:
    """x with its first 2 * turn.shape[-1] channels a head rotated by turn, the rest kept."""
    rotary_dim = 2 * turn.shape[-1]
    return torch.cat(
        (_turn(x[..., :rotary_dim], turn, is_neox_style).to(x.dtype), x[..., rotary_dim:]), dim=-1
    )


def _rotate_first_native(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    is_neox_style: bool,
    enable_fp32_compute: bool,
) -> torch.Tensor:
    """x with its first 2 * cos.shape[-1] channels a head rotated as vLLM's ApplyRotaryEmb.forward_static
    computes it, the rest kept.
    """
    rotary_dim = 2 * cos.shape[-1]
    compute_dtype = torch.float32 if enable_fp32_compute else x.dtype
    rotated = x[..., :rotary_dim].to(compute_dtype)
    cos = cos.unsqueeze(-2).to(compute_dtype)
    sin = sin.unsqueeze(-2).to(compute_dtype)
    if is_neox_style:
        first, second = rotated.chunk(2, dim=-1)
    else:
        first, second = rotated[..., 0::2], rotated[..., 1::2]
    first_out = first * cos - second * sin
    second_out = second * cos + first * sin
    if is_neox_style:
        output = torch.cat((first_out, second_out), dim=-1)
    else:
        output = torch.stack((first_out, second_out), dim=-1).flatten(-2)
    return torch.cat((output.to(x.dtype), x[..., rotary_dim:]), dim=-1)


def _turn(rotated: torch.Tensor, turn: torch.Tensor, is_neox_style: bool) -> torch.Tensor:
    """rotated in float32, each pair of its channels, (j, j + n / 2) of n NeoX-style, (2j, 2j + 1)
    GPT-J-style, as a complex number times turn.
    """
    rotated = rotated.float()
    if is_neox_style:
        pairs = torch.stack(rotated.chunk(2, dim=-1), dim=-1)
        turned = torch.view_as_real(torch.view_as_complex(pairs.contiguous()) * turn)
        return torch.cat((turned[..., 0], turned[..., 1]), dim=-1)
    pairs = rotated.unflatten(-1, (-1, 2))
    return torch.view_as_real(torch.view_as_complex(pairs.contiguous()) * turn).flatten(-2)
