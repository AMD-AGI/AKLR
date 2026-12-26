# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The rounds from their math in float32, with vLLM's roundings: the bias, the biased logit and the
transformed logit each to bf16. The noise restates vLLM's sampler (vllm/v1/worker/gpu/sample/gumbel.py).
"""

from typing import Any

import torch
import torch.distributed as dist

from aklr.core.operator import DistReference, EqualCriterion
from aklr.core.operator.criteria import ToleranceCriterion
from aklr.core.operator.reference import Correctness

# Two right float32 sums of a bias can round to neighbouring bf16 values, and so can its sum with the base
# logit: a step of the larger operand each, up to 2 ** -4 where the two cancel. The transform's slope is at
# most the multiplier, under 1/4 for this draft, and its result is rounded to bf16 once more.
CACHE_TOLERANCE = ToleranceCriterion(atol=2**-6, rtol=2**-6 + 2**-8)
SCORE_SLACK = 2.0**-19  # of a float32 score, absolute and relative: the last bits of tanh and log
MASK32 = 0xFFFFFFFF
DRAFT_SALT = 1 << 30  # what vLLM adds to the position for a draft's noise


class MuseSparkDSparkMarkovSamplingReference(DistReference):
    """The rounds on the ranks' logits side by side. The token of a round decides the rounds after it, and a
    near tie has two right winners, so check follows the tokens the kernel chose: each is to have the largest
    score of its round given the tokens before it.
    """

    criteria = {
        "cache": {torch.bfloat16: CACHE_TOLERANCE},
        "tokens": {torch.int64: EqualCriterion()},
    }

    def run(
        self,
        logits: torch.Tensor,
        embed_weight: torch.Tensor,
        proj_weight: torch.Tensor,
        prev: torch.Tensor,
        slots: torch.Tensor,
        positions: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        cache: torch.Tensor,
        multiplier: float,
        soft_cap: float,
    ) -> torch.Tensor:
        base = _of_every_rank(logits)
        tokens = torch.empty_like(positions)
        previous = prev.long()
        for i in range(positions.shape[1]):
            x = _transformed(base[:, i], previous, embed_weight, proj_weight, multiplier, soft_cap)
            previous = _scores(x, i, slots, positions, temperature, seeds).argmax(dim=-1)
            tokens[:, i] = previous
            cache[slots[slots >= 0], i] = x[slots >= 0]
        return tokens

    def check(self, actual: dict[str, Any], expected: dict[str, Any]) -> Correctness:
        """The cache against the logits the kernel's own tokens lead to, and each token by the scores of the
        logits the kernel cached, which vLLM verifies it against. A padding request caches none: its token's
        score is to be the largest within what the cache's tolerance allows. Every rank calls this at once.
        """
        tokens, slots = actual["tokens"], expected["slots"]
        vocab = expected["embed_weight"].shape[0]
        base = _of_every_rank(expected["logits"])
        same = _is_same_on_every_rank(tokens)
        if tokens.shape != expected["tokens"].shape or tokens.dtype != torch.int64:
            return super().check(actual, expected)
        failures = {}
        if not same:
            failures["tokens"] = "the ranks return different tokens"
        if bool(((tokens < 0) | (tokens >= vocab)).any()):
            return Correctness(metrics={}, failures={"tokens": f"a token is outside [0, {vocab})"})
        cache = expected["cache"].clone()
        has_slot = slots >= 0
        previous, wrong = expected["prev"].long(), 0
        for i in range(tokens.shape[1]):
            x = _transformed(
                base[:, i],
                previous,
                expected["embed_weight"],
                expected["proj_weight"],
                expected["multiplier"],
                expected["soft_cap"],
            )
            cache[slots[has_slot], i] = x[has_slot]
            own = x.clone()
            own[has_slot] = actual["cache"][slots[has_slot], i].to(x.dtype)
            scores = _scores(own, i, slots, expected["positions"], expected["temperature"], expected["seeds"])
            largest = scores.max(dim=-1).values
            taken = scores.gather(1, tokens[:, i : i + 1])[:, 0]
            slack = SCORE_SLACK * (1 + largest.abs())
            padding = 2 * (CACHE_TOLERANCE.atol + CACHE_TOLERANCE.rtol * largest.abs())
            wrong += int((~(largest - taken <= torch.where(has_slot, slack, padding))).sum())
            previous = tokens[:, i]
        if wrong:
            failures["tokens"] = (
                f"{wrong} of {tokens.numel()} tokens have not the largest score of their round"
            )
        judged = super().check(actual | {"tokens": expected["tokens"]}, expected | {"cache": cache})
        return Correctness(
            metrics=judged.metrics | {"tokens": float(wrong)}, failures=judged.failures | failures
        )


def _of_every_rank(logits: torch.Tensor) -> torch.Tensor:
    """The ranks' columns side by side."""
    shards = [torch.empty_like(logits) for _ in range(dist.get_world_size())]
    dist.all_gather(shards, logits.contiguous())
    return torch.cat(shards, dim=-1)


def _is_same_on_every_rank(tokens: torch.Tensor) -> bool:
    of_ranks: list[Any] = [None] * dist.get_world_size()
    dist.all_gather_object(of_ranks, tokens.tolist())
    return all(other == of_ranks[0] for other in of_ranks)


def _transformed(
    base: torch.Tensor,
    previous: torch.Tensor,
    embed_weight: torch.Tensor,
    proj_weight: torch.Tensor,
    multiplier: float,
    soft_cap: float,
) -> torch.Tensor:
    """The logits a round samples from, [requests, vocab] in bf16."""
    bias = (embed_weight[previous].float() @ proj_weight.float().mT).to(base.dtype)
    biased = (base.float() + bias.float()).to(base.dtype)
    cap = torch.tensor(soft_cap, dtype=torch.float32, device=base.device)
    return (cap * torch.tanh(biased.float() * multiplier * (1.0 / cap))).to(base.dtype)


def _scores(
    x: torch.Tensor,
    round_idx: int,
    slots: torch.Tensor,
    positions: torch.Tensor,
    temperature: torch.Tensor,
    seeds: torch.Tensor,
) -> torch.Tensor:
    """What the largest of is a request's token, [requests, vocab] in float32."""
    slot, has_slot = slots.clamp_min(0), slots >= 0
    scale = torch.where(has_slot, temperature[slot], 0.0)[:, None]
    noise = _noise(seeds[slot], round_idx, positions[:, round_idx], x.shape[-1])
    return torch.where(scale != 0, x.float() / torch.where(scale != 0, scale, 1.0) + noise, x.float())


def _noise(seeds: torch.Tensor, round_idx: int, positions: torch.Tensor, vocab: int) -> torch.Tensor:
    """The draft's Gumbel noise of every token, [requests, vocab] in float32."""
    seed = seeds ^ (round_idx << 32)
    h = torch.zeros_like(seed)
    for key in (seed & MASK32, (seed >> 32) & MASK32, (positions - 1 + DRAFT_SALT) & MASK32):
        h = _mix(h, key)
    h = _mix(h[:, None], torch.arange(vocab, device=seeds.device)[None, :]) ^ 16
    h = ((h ^ (h >> 16)) * 0x85EBCA6B) & MASK32
    h = ((h ^ (h >> 13)) * 0xC2B2AE35) & MASK32
    h = h ^ (h >> 16)
    u = (h >> 16).float() * 2.0**-16 + ((h & 0xFFFF).float() + 0.5) * 2.0**-32
    return -torch.log(-_log1p_neg(u))


def _mix(h: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
    """murmur3's step for one 32-bit key."""
    key = (_rotl32((key * 0xCC9E2D51) & MASK32, 15) * 0x1B873593) & MASK32
    return (_rotl32(h ^ key, 13) * 5 + 0xE6546B64) & MASK32


def _rotl32(value: torch.Tensor, shift: int) -> torch.Tensor:
    return ((value << shift) | (value >> (32 - shift))) & MASK32


def _log1p_neg(u: torch.Tensor) -> torch.Tensor:
    """log(1 - u) as vLLM's sampler has it: a series of degree 8 below 0.25, the log above."""
    series = torch.full_like(u, 1.0 / 8.0)
    for denominator in (7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0):
        series = 1.0 / denominator + u * series
    return torch.where(u < 0.25, -u * series, torch.log(torch.clamp_min(1.0 - u, 2.0**-24)))
