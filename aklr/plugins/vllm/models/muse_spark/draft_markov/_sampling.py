# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""vLLM's draft sampling as the Markov rounds state it: the draft's output transform and its Gumbel noise,
restated from vLLM's sampler (``vllm/v1/worker/gpu/sample/gumbel.py``: ``murmur3_hash32``,
``murmur3_uniform32``, ``gumbel_noised_argmax`` with its draft salt and ``spec_step_seed``)."""

import torch

__all__ = ["near_tie", "noise", "transformed"]

_MASK32 = 0xFFFFFFFF
_DRAFT_SALT = 1 << 30


def _rotl32(value, shift):
    return ((value << shift) | (value >> (32 - shift))) & _MASK32


def _mix(h, key):
    key = (key * 0xCC9E2D51) & _MASK32
    key = (_rotl32(key, 15) * 0x1B873593) & _MASK32
    h = _rotl32(h ^ key, 13)
    return (h * 5 + 0xE6546B64) & _MASK32


def _fmix(h):
    h = ((h ^ (h >> 16)) * 0x85EBCA6B) & _MASK32
    h = ((h ^ (h >> 13)) * 0xC2B2AE35) & _MASK32
    return h ^ (h >> 16)


def _log1p_neg(u):
    """log(1 - u) as vLLM's sampler computes it: a degree-8 series below 0.25, log(1 - u) above."""
    polynomial = torch.full_like(u, 1.0 / 8.0)
    for denominator in (7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0):
        polynomial = 1.0 / denominator + u * polynomial
    direct = torch.log(torch.clamp_min(1.0 - u, 5.960464477539063e-08))
    return torch.where(u < 0.25, -u * polynomial, direct)


def noise(seeds, round_idx, positions, tokens):
    """The draft Gumbel noise of ``tokens``, [requests, tokens] float32: 32 murmur3 bits a token as
    a uniform in (0, 1) (the two 16-bit halves converted apart, then half a step), then
    -log(-log1p(-u))."""
    seed = seeds ^ (round_idx << 32)
    position = positions - 1 + _DRAFT_SALT
    h = torch.zeros_like(seed)
    for key in (seed & _MASK32, (seed >> 32) & _MASK32, position & _MASK32):
        h = _mix(h, key)
    random32 = _fmix(_mix(h[:, None], tokens[None, :]) ^ 16)
    u = (random32 >> 16).float() * 1.52587890625e-05 + (
        (random32 & 0xFFFF).float() + 0.5
    ) * 2.3283064365386963e-10
    return -torch.log(-_log1p_neg(u))


def transformed(biased, multiplier, soft_cap):
    """The draft's output transform of bf16 logits: each step in float32, the result rounded to the logits'
    dtype (vLLM samples from, and keeps, the transformed logits as its draft-to-target buffer holds them)."""
    multiplier = torch.tensor(multiplier, dtype=torch.float32, device=biased.device)
    cap = torch.tensor(soft_cap, dtype=torch.float32, device=biased.device)
    return (cap * torch.tanh(biased.float() * multiplier * (1.0 / cap))).to(biased.dtype).float()


def near_tie(biased, tokens, *, temperature, seed, round_idx, position, multiplier, soft_cap) -> bool:
    """Whether two tokens' scores in one request's round are within what the rounding of a bias
    sum can move them: ``biased`` is the round's biased logits of the vocabulary, ``tokens`` the
    two tokens, ``temperature`` and ``seed`` the request's slot's (None without a slot),
    ``position`` its draft position. A bias sum and the biased logit each round to bf16: a step
    of the biased logit (2**-7 of it) each, or of a larger operand that cancelled (up to 8 here),
    through the transform, whose slope is at most ``multiplier``, over the temperature."""
    logits = biased[tokens]
    scores = transformed(logits, multiplier, soft_cap)
    scale = 1.0
    if temperature is not None and float(temperature) != 0.0:
        scores = scores / temperature + noise(seed.reshape(1), round_idx, position.reshape(1), tokens)[0]
        scale = abs(float(temperature))
    steps = (logits.float().abs() * 2.0**-6 + 2.0**-4) * (multiplier / scale)
    return bool((scores[0] - scores[1]).abs() <= steps.sum() + 2.0**-20)
