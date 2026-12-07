# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""A Markov round on a span of the vocabulary and the rounds' finish, from their math, in float32.
The roundings are the bias's and the biased logit's, each to the base logits' dtype, as every
engine holds them; the transform and the noise are vLLM's draft sampling as ``_sampling`` restates it."""

import torch

from aklr.core.contract.reference import OpReference
from aklr.plugins.vllm.models.muse_spark.draft_markov._sampling import noise as _noise
from aklr.plugins.vllm.models.muse_spark.draft_markov._sampling import transformed as _transformed

__all__ = ["MuseSparkDraftMarkovFinishReference", "MuseSparkDraftMarkovRoundReference"]

# requests a chunk: float32 and int64 rows of the columns
_CHUNK_REQS = 16


def _token_of(candidates, vocab):
    """Each request's token of its first largest score, cut to an integer in [0, vocab - 1]."""
    first = candidates[..., 0].argmax(dim=1, keepdim=True)
    return candidates[..., 1].gather(1, first)[:, 0].clamp(0, vocab - 1).long()


def _scores(biased, multiplier, soft_cap, slots, temperature, seeds, round_idx, positions, first_token):
    """What the largest of decides a column: x / temperature + noise, or x at temperature 0 and
    for a request without a slot. Also whether each request's are x alone."""
    has_slot = slots >= 0
    slot = slots.clamp_min(0)
    slot_temperature = torch.where(has_slot, temperature[slot], 0.0)
    slot_seed = torch.where(has_slot, seeds[slot], 0)
    tokens = first_token + torch.arange(biased.shape[-1], dtype=torch.int64, device=biased.device)
    x = _transformed(biased, multiplier, soft_cap)
    sampled = (slot_temperature != 0.0)[:, None]
    noise = _noise(slot_seed, round_idx, positions, tokens)
    scores = torch.where(sampled, x / torch.where(sampled, slot_temperature[:, None], 1.0) + noise, x)
    return scores, ~sampled[:, 0]


class MuseSparkDraftMarkovRoundReference(OpReference):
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
        multiplier,
        soft_cap,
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
        expected = {
            "best": self._best(
                row,
                (multiplier, soft_cap, slots, temperature, seeds),
                round_idx,
                positions[:, round_idx],
                first_token,
            ),
            "biased": written,
            "slots": slots,
            "positions": positions[:, round_idx],
            "temperature": temperature,
            "seeds": seeds,
            "scalars": torch.tensor([multiplier, soft_cap], dtype=torch.float32),
            "ints": torch.tensor([round_idx, first_token], dtype=torch.int64),
        }
        expected["picked"] = picked.clone()
        if candidates is not None:
            expected["picked"][:, round_idx - 1] = token
        return expected

    def check(self, outputs, expected, schema):
        """``OpReference.check``, with best judged by the kernel's own biased logits. Two float32
        sums of a bias can round to neighbouring bf16 values, so two correct kernels can hold
        biased logits a bf16 step apart (the bound of biased) and then find another best where
        two columns' scores are that close. So a request's best must be a largest score of the
        logits the kernel itself wrote, within a float32 step of the score (the transform's and
        the noise's last bits are the engine's), on its lowest token where the request's scores
        are its logits alone (temperature 0, no slot)."""
        failures = super().check({**outputs, "best": expected["best"]}, expected, schema)
        round_idx, first_token = (int(v) for v in expected["ints"])
        multiplier, soft_cap = (float(v) for v in expected["scalars"])
        call = (multiplier, soft_cap, expected["slots"], expected["temperature"], expected["seeds"])
        produced = outputs["best"]
        row = outputs["biased"][:, round_idx]
        n_reqs, n_cols = row.shape
        wrong = 0
        for start in range(0, n_reqs, _CHUNK_REQS):
            reqs = slice(start, start + _CHUNK_REQS)
            scores, plain = _scores(
                row[reqs], call[0], call[1], call[2][reqs], call[3], call[4], round_idx,
                expected["positions"][reqs], first_token,
            )  # fmt: skip
            largest, first = scores.max(dim=-1)
            value, token = produced[reqs, 0, 0], produced[reqs, 0, 1]
            column = (token - first_token).long()
            in_columns = (column >= 0) & (column < n_cols) & (token == token.round())
            taken = scores.gather(1, column.clamp(0, n_cols - 1)[:, None])[:, 0]
            slack = largest.abs() * 2.0**-19 + 2.0**-19
            is_largest = in_columns & ((taken - largest).abs() <= slack) & ((value - largest).abs() <= slack)
            is_lowest = in_columns & (column == first) & ((value - largest).abs() <= slack)
            never_wins = (produced[reqs, 1, 0] == -torch.inf) & (produced[reqs, 1, 1] == 0)
            wrong += int((~(torch.where(plain, is_lowest, is_largest) & never_wins)).sum())
        if wrong:
            failures["best"] = (
                f"{wrong} of {n_reqs} requests' bests are not a largest score of the round's biased logits"
            )
        return failures

    @staticmethod
    def _best(row, call, round_idx, positions, first_token):
        """[requests, 2, 2]: the columns' largest score and its lowest token as a float, then (-inf, 0)."""
        best = torch.empty((row.shape[0], 2, 2), dtype=torch.float32, device=row.device)
        best[:, 1, 0] = -torch.inf
        best[:, 1, 1] = 0.0
        for start in range(0, row.shape[0], _CHUNK_REQS):
            reqs = slice(start, start + _CHUNK_REQS)
            scores, _ = _scores(
                row[reqs], call[0], call[1], call[2][reqs], call[3], call[4], round_idx, positions[reqs],
                first_token,
            )  # fmt: skip
            largest, first = scores.max(dim=-1)
            best[reqs, 0, 0] = largest
            best[reqs, 0, 1] = (first_token + first).float()
        return best


class MuseSparkDraftMarkovFinishReference(OpReference):
    def reference(self, *, biased, slots, candidates, cache, picked, multiplier, soft_cap, **_):
        """out and cache as the call leaves them."""
        out = picked.clone()
        out[:, -1] = _token_of(candidates, biased.shape[-1])
        written = cache.clone()
        has_slot = slots >= 0
        for start in range(0, biased.shape[0], _CHUNK_REQS):
            reqs = torch.arange(start, min(start + _CHUNK_REQS, biased.shape[0]), device=biased.device)
            reqs = reqs[has_slot[reqs]]
            written[slots[reqs]] = _transformed(biased[reqs], multiplier, soft_cap).to(written.dtype)
        return {"out": out, "cache": written}
