# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The Markov rounds from their math, in float32. The roundings are the bias's and the biased
logit's, each to the base logits' dtype, as every engine holds them; the noise is restated from
vLLM's sampler (``vllm/v1/worker/gpu/sample/gumbel.py``: ``murmur3_hash32``,
``murmur3_uniform32``, ``gumbel_noised_argmax`` with its draft salt and ``spec_step_seed``)."""

import torch

from aklr.core.contract.reference import OpReference

__all__ = ["MuseSparkDraftMarkovReference"]

_MASK32 = 0xFFFFFFFF
_DRAFT_SALT = 1 << 30
# requests a chunk: float32 and int64 rows of the vocabulary
_CHUNK_REQS = 16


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


def _noise(seeds, round_idx, positions, vocab):
    """The draft Gumbel noise of every token, [requests, vocab] float32: 32 murmur3 bits a token
    as a uniform in (0, 1) (the two 16-bit halves converted apart, then half a step), then
    -log(-log1p(-u))."""
    seed = seeds ^ (round_idx << 32)
    position = positions - 1 + _DRAFT_SALT
    h = torch.zeros_like(seed)
    for key in (seed & _MASK32, (seed >> 32) & _MASK32, position & _MASK32):
        h = _mix(h, key)
    tokens = torch.arange(vocab, dtype=torch.int64, device=seeds.device)
    random32 = _fmix(_mix(h[:, None], tokens[None, :]) ^ 16)
    u = (random32 >> 16).float() * 1.52587890625e-05 + (
        (random32 & 0xFFFF).float() + 0.5
    ) * 2.3283064365386963e-10
    return -torch.log(-_log1p_neg(u))


def _scores(x, temperature, noise):
    """What the largest of decides a token: x / temperature + noise, or x at temperature 0."""
    sampled = (temperature != 0.0)[:, None]
    return torch.where(sampled, x / torch.where(sampled, temperature[:, None], 1.0) + noise, x)


class MuseSparkDraftMarkovReference(OpReference):
    def reference(
        self,
        *,
        logits,
        embed_weight,
        proj_weight,
        prev,
        slots,
        positions,
        temperature,
        seeds,
        cache,
        multiplier,
        soft_cap,
        **_,
    ):
        """out and cache as the call leaves them, and the call's inputs for the check."""
        out, rows = self._rounds(
            logits,
            embed_weight,
            proj_weight,
            prev,
            slots,
            positions,
            temperature,
            seeds,
            multiplier,
            soft_cap,
        )
        written = cache.clone()
        has_slot = slots >= 0
        written[slots[has_slot]] = rows[has_slot]
        return {
            "out": out,
            "cache": written,
            "logits": logits,
            "embed_weight": embed_weight,
            "proj_weight": proj_weight,
            "prev": prev,
            "slots": slots,
            "positions": positions,
            "temperature": temperature,
            "seeds": seeds,
            "multiplier": torch.tensor(multiplier, dtype=torch.float32),
            "soft_cap": torch.tensor(soft_cap, dtype=torch.float32),
        }

    def check(self, outputs, expected, schema):
        """``OpReference.check`` along the kernel's own tokens. Two float32 sums of a bias can
        round to neighbouring bf16 values, so two correct kernels can cache logits a bf16 step
        apart and, where two tokens' scores are that close, sample different tokens; every
        round after that then starts from another token. So each round is computed from the
        token the kernel sampled before it: the cache is compared with that under its bound,
        and each token must be a largest score of the kernel's own cached logits (of the
        logits computed here for a request without a slot, within the cache's bound), the
        lowest one at temperature 0."""
        produced, slots, temperature = outputs["out"], expected["slots"], expected["temperature"]
        logits, seeds = expected["logits"], expected["seeds"]
        n_reqs, n_rounds, vocab = logits.shape
        _, rows = self._rounds(
            logits,
            expected["embed_weight"],
            expected["proj_weight"],
            expected["prev"],
            slots,
            expected["positions"],
            temperature,
            seeds,
            float(expected["multiplier"]),
            float(expected["soft_cap"]),
            forced=produced,
        )
        has_slot = slots >= 0
        along = expected["cache"].clone()
        along[slots[has_slot]] = rows[has_slot]
        failures = super().check({**outputs, "out": expected["out"]}, {**expected, "cache": along}, schema)

        bound = schema.tensors()["cache"].error_bounds[0][1]
        slot = slots.clamp_min(0)
        slot_temperature = torch.where(has_slot, temperature[slot], 0.0)
        slot_seed = torch.where(has_slot, seeds[slot], 0)
        wrong = 0
        for start in range(0, n_reqs, _CHUNK_REQS):
            reqs = slice(start, start + _CHUNK_REQS)
            for i in range(n_rounds):
                kept = outputs["cache"][slot[reqs], i]
                x = torch.where(has_slot[reqs, None], kept, rows[reqs, i])
                noise = _noise(slot_seed[reqs], i, expected["positions"][reqs, i], vocab)
                scores = _scores(x, slot_temperature[reqs], noise)
                best = scores.max(dim=-1).values
                chosen = produced[reqs, i].clamp(0, vocab - 1)
                taken = scores.gather(1, chosen[:, None])[:, 0]
                # a float32 step of the score: the logarithm's last bit is the engine's
                slack = best.abs() * 2.0**-21 + 2.0**-20
                # a request without a slot keeps no logits: its own may be a bound away
                unkept = bound.absolute_tolerance + bound.relative_tolerance * x.abs().amax(dim=-1)
                slack = slack + torch.where(has_slot[reqs], 0.0, 2.0 * unkept)
                is_largest = (produced[reqs, i] == chosen) & (taken >= best - slack)
                greedy = has_slot[reqs] & (slot_temperature[reqs] == 0.0)
                is_lowest = chosen == scores.argmax(dim=-1)
                wrong += int((~torch.where(greedy, is_lowest, is_largest)).sum())
        if wrong:
            failures["out"] = (
                f"{wrong} of {n_reqs * n_rounds} tokens are not the largest score of their logits"
            )
        return failures

    @staticmethod
    def _rounds(
        logits,
        embed_weight,
        proj_weight,
        prev,
        slots,
        positions,
        temperature,
        seeds,
        multiplier,
        soft_cap,
        forced=None,
    ):
        """The tokens [requests, rounds] and the transformed logits [requests, rounds, vocab] of
        every round; with ``forced``, each round starts from ``forced``'s token of the round
        before instead of its own."""
        n_reqs, n_rounds, vocab = logits.shape
        dtype = logits.dtype
        has_slot = slots >= 0
        slot = slots.clamp_min(0)
        slot_temperature = torch.where(has_slot, temperature[slot], 0.0)
        slot_seed = torch.where(has_slot, seeds[slot], 0)
        proj = proj_weight.float()
        multiplier = torch.tensor(multiplier, dtype=torch.float32, device=logits.device)
        cap = torch.tensor(soft_cap, dtype=torch.float32, device=logits.device)
        out = torch.empty((n_reqs, n_rounds), dtype=torch.int64, device=logits.device)
        rows = torch.empty((n_reqs, n_rounds, vocab), dtype=torch.float32, device=logits.device)
        for start in range(0, n_reqs, _CHUNK_REQS):
            reqs = slice(start, start + _CHUNK_REQS)
            token = prev[reqs].long()
            for i in range(n_rounds):
                bias = (embed_weight[token].float() @ proj.mT).to(dtype)
                biased = (logits[reqs, i].float() + bias.float()).to(dtype).float()
                x = cap * torch.tanh(biased * multiplier * (1.0 / cap))
                rows[reqs, i] = x
                noise = _noise(slot_seed[reqs], i, positions[reqs, i], vocab)
                token = _scores(x, slot_temperature[reqs], noise).argmax(dim=-1)
                out[reqs, i] = token
                if forced is not None:
                    token = forced[reqs, i].clamp(0, vocab - 1)
        return out, rows
