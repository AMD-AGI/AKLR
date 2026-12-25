# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Correctness, Reference
from aklr.core.operator.criteria import Criterion, EqualCriterion, SNRCriterion

TILE = 16  # the rows, and the bytes, of a tile of aiter's shuffle_weight
FP8_MAX = 448.0
MROPE_SECTION = (11, 11, 10)  # of the rotary frequencies, by the axis of the position; interleaved
BF16_SNR = SNRCriterion(min_db=30)
CACHE: dict[torch.dtype, Criterion] = {torch.bfloat16: BF16_SNR, torch.float8_e4m3fn: SNRCriterion(min_db=25)}
WRITTEN_AT = {  # a cache, and the input that has the slots a step writes in it
    "key_cache": "cache_locations",
    "value_cache": "cache_locations",
    "index_ring": "index_ring_slots",
    "index_ring_positions": "index_ring_slots",
    "index_keys": "index_write_slots",
}


class Qwen38QsaPrepareReference(Reference):
    """In fp32, rounded where sglang rounds: to bf16 after each linear, each norm, each rotation and the mean
    of a block; inside the index's rotations also the cosines, the sines and each product.
    """

    criteria = {
        "query": {torch.bfloat16: BF16_SNR},
        "gate": {torch.bfloat16: BF16_SNR},
        "index_query": {torch.bfloat16: BF16_SNR},
        # by check's rule: of the slots written
        "key_cache": CACHE,
        "value_cache": CACHE,
        "index_ring": {torch.bfloat16: BF16_SNR},
        "index_ring_positions": {torch.int64: EqualCriterion()},
        "index_keys": {torch.bfloat16: BF16_SNR},
    }

    def run(
        self,
        hidden_states: torch.Tensor,
        qkv_proj_weight: torch.Tensor,
        qkv_proj_weight_scale: torch.Tensor,
        index_qk_proj_weight: torch.Tensor,
        index_qk_proj_weight_scale: torch.Tensor,
        q_norm_weight: torch.Tensor,
        k_norm_weight: torch.Tensor,
        index_q_norm_weight: torch.Tensor,
        index_k_norm_weight: torch.Tensor,
        eps: float,
        positions: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        cache_locations: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        index_ring_slots: torch.Tensor,
        index_ring: torch.Tensor,
        index_ring_positions: torch.Tensor,
        index_group_slots: torch.Tensor,
        index_write_slots: torch.Tensor,
        index_keys: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        query, gate, index_query, key, value, index_key = _projected(
            hidden_states,
            (qkv_proj_weight, qkv_proj_weight_scale),
            (index_qk_proj_weight, index_qk_proj_weight_scale),
            (q_norm_weight, k_norm_weight, index_q_norm_weight),
            eps,
            _rotation(positions.T, cos_sin_cache),
            key_cache.shape[1],
        )
        written = cache_locations != 0
        key_cache[cache_locations[written]] = key[written].to(key_cache.dtype)
        value_cache[cache_locations[written]] = value[written].to(value_cache.dtype)
        index_ring[index_ring_slots] = index_key
        index_ring_positions[index_ring_slots] = positions.T
        completed = index_write_slots != 0
        group = index_group_slots[completed].long()
        mean = _bf16(index_ring[group].float().mean(1))
        rotation = _rotation(index_ring_positions[group[:, 0]], cos_sin_cache)
        block = _rotated(_normalized(mean, index_k_norm_weight, eps), *rotation, _bf16)
        index_keys[index_write_slots[completed].long()] = block.bfloat16()
        return query, gate, index_query

    def check(self, actual: dict[str, Any], expected: dict[str, Any]) -> Correctness:
        """As Reference.check, but of a cache only the slots this step writes are judged, those of nobody left
        out, slot 0 and in the ring the first block's, which padded rows write at once and nobody reads; and a
        slot the step does not write has to hold what it held.
        """
        nobody = {
            name: expected["index_group_slots"].shape[1] if "ring" in name else 1 for name in WRITTEN_AT
        }
        slots = {name: expected[where].long() for name, where in WRITTEN_AT.items()}
        slots = {name: at[at >= nobody[name]] for name, at in slots.items()}
        judged = [
            values | {name: values[name][at] for name, at in slots.items()} for values in (actual, expected)
        ]
        found = super().check(*judged)
        failures = dict(found.failures)
        for name, at in slots.items():
            untouched = torch.ones(len(expected[name]), dtype=torch.bool)
            untouched[at] = untouched[: nobody[name]] = False
            parts = zip(
                *(whole.split(2**20) for whole in (actual[name], expected[name], untouched)), strict=True
            )
            if any((got[kept] != want[kept]).any() for got, want, kept in parts):
                failures[name] = f"{failures.get(name, '')} a slot that is not the step's was written".strip()
        return Correctness(metrics=found.metrics, failures=failures)


class Qwen38QsaPreparePrefillReference(Reference):
    """The projections as Qwen38QsaPrepareReference has them, no cache written."""

    criteria = {
        name: {torch.bfloat16: BF16_SNR}
        for name in ("query", "gate", "index_query", "key", "value", "index_key")
    }

    def run(
        self,
        hidden_states: torch.Tensor,
        qkv_proj_weight: torch.Tensor,
        qkv_proj_weight_scale: torch.Tensor,
        index_qk_proj_weight: torch.Tensor,
        index_qk_proj_weight_scale: torch.Tensor,
        q_norm_weight: torch.Tensor,
        k_norm_weight: torch.Tensor,
        index_q_norm_weight: torch.Tensor,
        eps: float,
        positions: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        kv_heads: int,
    ) -> tuple[torch.Tensor, ...]:
        return _projected(
            hidden_states,
            (qkv_proj_weight, qkv_proj_weight_scale),
            (index_qk_proj_weight, index_qk_proj_weight_scale),
            (q_norm_weight, k_norm_weight, index_q_norm_weight),
            eps,
            _rotation(positions.T, cos_sin_cache),
            kv_heads,
        )


def _projected(
    hidden_states: torch.Tensor,
    qkv_proj: tuple[torch.Tensor, torch.Tensor],
    index_qk_proj: tuple[torch.Tensor, torch.Tensor],
    norms: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    eps: float,
    rotation: tuple[torch.Tensor, torch.Tensor],
    kv: int,
) -> tuple[torch.Tensor, ...]:
    """query, gate, index_query, key, value and index_key [m, heads, head size] in bf16: queries and key
    normalized and rotated, the others as projected. A projection is its weight and its scale; the norms are
    of the queries, the keys and the index's queries.
    """
    m, d, e = len(hidden_states), len(norms[0]), len(norms[2])
    x = hidden_states.float()
    scale = x.abs().amax(1, keepdim=True).clamp(min=1e-10) / FP8_MAX
    x = (x * (1 / scale)).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).float()
    projected = _linear(x, qkv_proj[0], scale * qkv_proj[1].T)
    query_gate, key, value = projected.split((projected.shape[1] - 2 * kv * d, kv * d, kv * d), dim=1)
    query, gate = query_gate.reshape(m, -1, 2, d).unbind(2)
    query = _rotated(_normalized(query, norms[0], eps), *rotation, _exact)
    key = _rotated(_normalized(key.reshape(m, kv, d), norms[1], eps), *rotation, _exact)
    index = _linear(x, index_qk_proj[0], scale * index_qk_proj[1].T).reshape(m, -1, e)
    index_query = _rotated(_normalized(index[:, :-1], norms[2], eps), *rotation, _bf16)
    made = (query, gate, index_query, key, value.reshape(m, kv, d), index[:, -1:])
    return tuple(part.bfloat16() for part in made)


def _exact(x: torch.Tensor) -> torch.Tensor:
    return x


def _bf16(x: torch.Tensor) -> torch.Tensor:
    return x.bfloat16().float()


def _linear(x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """x [m, n] @ weight.T of the shuffled weight [outputs, n], times scale [m, outputs]."""
    outputs, n = weight.shape
    tiles = weight.float().reshape(outputs // TILE, n // TILE, TILE, TILE)
    return _bf16(x @ tiles.transpose(1, 2).reshape(outputs, n).T * scale)


def _normalized(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return _bf16(x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * (weight.float() + 1))


def _rotation(positions: torch.Tensor, cos_sin_cache: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The cosines and sines [m, 1, frequencies] of rows at positions [m, 3]: frequency i goes by the height
    where i % 3 is 1 and by the width where it is 2, for as long as the axis has frequencies left, else by the
    time.
    """
    frequency = torch.arange(cos_sin_cache.shape[1] // 2)
    axis = torch.zeros_like(frequency)
    for which in (1, 2):
        axis[(frequency % 3 == which) & (frequency < 3 * MROPE_SECTION[which])] = which
    of = positions[:, axis]
    return cos_sin_cache[of, frequency][:, None], cos_sin_cache[of, frequency + len(frequency)][:, None]


def _rotated(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, each: Any) -> torch.Tensor:
    """x [m, heads, d] rotated on its first values, NeoX: value i with value i + half. each rounds cos, sin
    and the products, or does not.
    """
    half = cos.shape[-1]
    a, b, rest = x.split((half, half, x.shape[-1] - 2 * half), dim=-1)
    cos, sin = each(cos), each(sin)
    return torch.cat(
        (_bf16(each(a * cos) - each(b * sin)), _bf16(each(b * cos) + each(a * sin)), rest), dim=-1
    )
