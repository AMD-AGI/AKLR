# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""A Markov round on a span of the vocabulary and the rounds' finish, from their math, in float32: Muse Spark's
without an output transform, since Kimi-K3's drafts sample their biased bf16 logits as they are, with vLLM's draft
Gumbel noise. The roundings are the bias's and the biased logit's, each to the base logits' dtype."""

import torch

from aklr.core.contract.reference import OpReference

__all__ = ["KimiK3DraftMarkovFinishReference", "KimiK3DraftMarkovRoundReference", "near_tie"]

# requests a chunk: float32 and int64 rows of the columns
_CHUNK_REQS = 16


def _noise(seeds, round_idx, positions, tokens):
    # read at call time: muse_spark's route imports this package's ops
    from aklr.plugins.vllm.models.muse_spark.draft_markov._sampling import noise

    return noise(seeds, round_idx, positions, tokens)


def _token_of(candidates, vocab):
    """Each request's token of its first largest score, cut to an integer in [0, vocab - 1]."""
    first = candidates[..., 0].argmax(dim=1, keepdim=True)
    return candidates[..., 1].gather(1, first)[:, 0].clamp(0, vocab - 1).long()


def _scores(biased, slots, temperature, seeds, round_idx, positions, first_token):
    """What the largest of decides a column: x / temperature + noise, or x at temperature 0 and for a request
    without a slot. Also whether each request's are x alone."""
    has_slot = slots >= 0
    slot = slots.clamp_min(0)
    slot_temperature = torch.where(has_slot, temperature[slot], 0.0)
    slot_seed = torch.where(has_slot, seeds[slot], 0)
    tokens = first_token + torch.arange(biased.shape[-1], dtype=torch.int64, device=biased.device)
    x = biased.float()
    sampled = (slot_temperature != 0.0)[:, None]
    noise = _noise(slot_seed, round_idx, positions, tokens)
    scores = torch.where(sampled, x / torch.where(sampled, slot_temperature[:, None], 1.0) + noise, x)
    return scores, ~sampled[:, 0]


def _close(score, largest):
    """Within a float32 step of the largest score; equal to it where it is infinite (a tiny temperature
    overflows the division, and inf - inf is nan)."""
    return (score == largest) | (
        largest.isfinite() & ((score - largest).abs() <= largest.abs() * 2.0**-19 + 2.0**-19)
    )


def near_tie(biased, tokens, *, temperature, seed, round_idx, position) -> bool:
    """Whether two tokens' scores in one request's round are within what the rounding of a bias sum can move
    them: ``biased`` is the round's biased logits of the vocabulary, ``tokens`` the two tokens, ``temperature``
    and ``seed`` the request's slot's (None without a slot), ``position`` its draft position. A bias sum and the
    biased logit each round to bf16: a step of the biased logit (2**-7 of it) each, or of a larger operand that
    cancelled (up to 8 here), over the temperature."""
    logits = biased[tokens].float()
    scores, scale = logits, 1.0
    if temperature is not None and float(temperature) != 0.0:
        scores = logits / temperature + _noise(seed.reshape(1), round_idx, position.reshape(1), tokens)[0]
        scale = abs(float(temperature))
    steps = (logits.abs() * 2.0**-6 + 2.0**-4) / scale
    return bool((scores[0] == scores[1]) | ((scores[0] - scores[1]).abs() <= steps.sum() + 2.0**-20))


class KimiK3DraftMarkovRoundReference(OpReference):
    def reference(
        self,
        *,
        logits,
        embed_weight,
        proj_weight,
        slots,
        positions,
        temperature,
        seeds,
        biased,
        round_idx,
        first_token,
        picked,
        prev,
        candidates=None,
        **_,
    ):
        """best, biased and picked as the call leaves them, and what the check reads of the call."""
        n_reqs, _, n_cols = logits.shape
        dtype = logits.dtype
        token = prev.long() if candidates is None else _token_of(candidates, embed_weight.shape[0])
        proj = proj_weight.float()
        row = torch.empty((n_reqs, n_cols), dtype=dtype, device=logits.device)
        for start in range(0, n_reqs, _CHUNK_REQS):
            reqs = slice(start, start + _CHUNK_REQS)
            bias = (embed_weight[token[reqs]].float() @ proj.mT).to(dtype)
            row[reqs] = (logits[reqs, round_idx].float() + bias.float()).to(dtype)
        written = biased.clone()
        written[:, round_idx] = row
        best = torch.empty((n_reqs, 2, 2), dtype=torch.float32, device=row.device)
        best[:, 1, 0] = -torch.inf
        best[:, 1, 1] = 0.0
        for start in range(0, n_reqs, _CHUNK_REQS):
            reqs = slice(start, start + _CHUNK_REQS)
            scores, _plain = _scores(
                row[reqs], slots[reqs], temperature, seeds, round_idx, positions[reqs, round_idx], first_token
            )
            largest, first = scores.max(dim=-1)
            best[reqs, 0, 0] = largest
            best[reqs, 0, 1] = (first_token + first).float()
        expected = {
            "best": best,
            "biased": written,
            "slots": slots,
            "positions": positions[:, round_idx],
            "temperature": temperature,
            "seeds": seeds,
            "ints": torch.tensor([round_idx, first_token], dtype=torch.int64),
        }
        expected["picked"] = picked.clone()
        if candidates is not None:
            expected["picked"][:, round_idx - 1] = token
        return expected

    def check(self, outputs, expected, schema):
        """``OpReference.check``, with best judged by the kernel's own biased logits. Two float32 sums of a bias
        can round to neighbouring bf16 values, so two correct kernels can hold biased logits a bf16 step apart
        (the bound of biased) and then find another best where two columns' scores are that close. So a
        request's best must be a largest score of the logits the kernel itself wrote, within a float32 step of
        the score (the noise's last bits are the engine's), on its lowest token where the request's scores are
        its logits alone (temperature 0, no slot)."""
        failures = super().check({**outputs, "best": expected["best"]}, expected, schema)
        round_idx, first_token = (int(v) for v in expected["ints"])
        produced = outputs["best"]
        row = outputs["biased"][:, round_idx]
        n_reqs, n_cols = row.shape
        wrong = 0
        for start in range(0, n_reqs, _CHUNK_REQS):
            reqs = slice(start, start + _CHUNK_REQS)
            scores, plain = _scores(
                row[reqs],
                expected["slots"][reqs],
                expected["temperature"],
                expected["seeds"],
                round_idx,
                expected["positions"][reqs],
                first_token,
            )
            largest, first = scores.max(dim=-1)
            value, token = produced[reqs, 0, 0], produced[reqs, 0, 1]
            column = (token - first_token).long()
            in_columns = (column >= 0) & (column < n_cols) & (token == token.round())
            taken = scores.gather(1, column.clamp(0, n_cols - 1)[:, None])[:, 0]
            is_largest = in_columns & _close(taken, largest) & _close(value, largest)
            is_lowest = in_columns & (column == first) & _close(value, largest)
            never_wins = (produced[reqs, 1, 0] == -torch.inf) & (produced[reqs, 1, 1] == 0)
            wrong += int((~(torch.where(plain, is_lowest, is_largest) & never_wins)).sum())
        if wrong:
            failures["best"] = (
                f"{wrong} of {n_reqs} requests' bests are not a largest score of the round's biased logits"
            )
        return failures


class KimiK3DraftMarkovFinishReference(OpReference):
    def reference(self, *, biased, slots, candidates, cache, picked, **_):
        """out and cache as the call leaves them."""
        out = picked.clone()
        out[:, -1] = _token_of(candidates, biased.shape[-1])
        written = cache.clone()
        has_slot = slots >= 0
        for start in range(0, biased.shape[0], _CHUNK_REQS):
            reqs = torch.arange(start, min(start + _CHUNK_REQS, biased.shape[0]), device=biased.device)
            reqs = reqs[has_slot[reqs]]
            written[slots[reqs]] = biased[reqs].to(written.dtype)
        return {"out": out, "cache": written}
