# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The draft Markov chain from its math: the bias as a float32 product rounded to bf16, the biased logit's bf16
rounding, and vLLM's draft Gumbel noise (``vllm/v1/worker/gpu/sample/gumbel.py``: ``murmur3_hash32``,
``murmur3_uniform32``, ``gumbel_noised_argmax`` with its draft salt and ``spec_step_seed``), restated here."""

import torch

from aklr.core.contract.reference import DistOpReference

__all__ = ["DraftMarkovSplitReference"]

_MASK32 = 0xFFFFFFFF
_DRAFT_SALT = 1 << 30
# a bf16 rounding moves a value by at most this much of it
_BF16_STEP = 2.0**-7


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


def _noise(seeds, step, positions, vocab):
    """The draft Gumbel noise of every token, [requests, vocab] float32: 32 murmur3 bits a token as a uniform in
    (0, 1) (the two 16-bit halves converted apart, then half a step), then -log(-log1p(-u)), log(1 - u) as vLLM's
    sampler takes it (a degree-8 series below 0.25)."""
    seed = seeds ^ (step << 32)
    position = positions - 1 + _DRAFT_SALT
    h = torch.zeros_like(seed)
    for key in (seed & _MASK32, (seed >> 32) & _MASK32, position & _MASK32):
        h = _mix(h, key)
    tokens = torch.arange(vocab, dtype=torch.int64, device=seeds.device)
    random32 = _fmix(_mix(h[:, None], tokens[None, :]) ^ 16)
    u = (random32 >> 16).float() * 1.52587890625e-05 + (
        (random32 & 0xFFFF).float() + 0.5
    ) * 2.3283064365386963e-10
    polynomial = torch.full_like(u, 1.0 / 8.0)
    for denominator in (7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0):
        polynomial = 1.0 / denominator + u * polynomial
    log1p_neg = torch.where(
        u < 0.25, -u * polynomial, torch.log(torch.clamp_min(1.0 - u, 5.960464477539063e-08))
    )
    return -torch.log(-log1p_neg)


def _step(x, step, prev):
    """Step ``step`` of every request from its previous tokens ``prev``: (the biased logits [requests, vocab] in
    float32, each column's score, how far a correct kernel's score can be from it: a step of the bias and of the
    logit, which round float32 sums of another order, over the temperature, and the float32 noise's last bits; how far
    its logit can be: those steps alone, whatever the temperature)."""
    proj = x["proj_weight"]
    bias = (x["embed_weight"][prev].float() @ proj.float().T).to(proj.dtype).float()
    logits = (x["base"][:, step].float() + bias).to(proj.dtype).float()
    logit_slack = _BF16_STEP * (bias.abs() + logits.abs()) + 2.0**-10
    slots = x["slots"][:, step]
    has_slot = slots >= 0
    slot = slots.clamp_min(0)
    temperature = torch.where(has_slot, x["temperature"][slot], 0.0)
    sampled = (temperature != 0.0)[:, None]
    divisor = torch.where(sampled[:, 0], temperature, 1.0)[:, None]
    noise = _noise(
        torch.where(has_slot, x["seeds"][slot], 0), step, x["positions"][:, step], logits.shape[-1]
    )
    scores = torch.where(sampled, logits / divisor + noise, logits)
    slack = torch.where(sampled, logit_slack / divisor.abs() + 2.0**-18 * (scores.abs() + 1.0), logit_slack)
    return logits, scores, slack, logit_slack, sampled[:, 0]


class DraftMarkovSplitReference(DistOpReference):
    def reference(self, calls, rank):
        """tokens and cache as the call leaves them, by the reference's own tokens (a greedy step's whole cache row
        written), and what the check reads of the calls: every rank's columns of the base logits side by side."""
        call = calls[rank]
        device = call["logits"].device
        x = {
            name: call[name]
            for name in ("embed_weight", "proj_weight", "slots", "positions", "temperature", "seeds", "cache")
        }
        x["base"] = torch.cat([c["logits"].to(device) for c in calls], dim=-1)
        x["prev"] = call["input_ids"][call["anchor_idx"]].long()
        n_reqs, n_steps, n_cols = call["logits"].shape
        tokens = torch.empty((n_reqs, n_steps), dtype=torch.int64, device=device)
        cache = call["cache"].clone()
        prev = x["prev"]
        for step in range(n_steps):
            logits, scores, _, _, _ = _step(x, step, prev)
            prev = tokens[:, step] = scores.argmax(dim=-1)
            for r in (x["slots"][:, step] >= 0).nonzero()[:, 0].tolist():
                cache[x["slots"][r, step], step] = logits[r].to(cache.dtype)
        x["columns"] = torch.tensor([rank * n_cols, (rank + 1) * n_cols])
        return {**x, "tokens": tokens, "cache": cache}

    def check(self, outputs, expected, schema):
        """The call's tokens and cache, judged by the call's own tokens: each step's previous token is the call's,
        and its token must score a largest score of the step within what the roundings of a correct kernel move it
        (the bias's and the logit's bf16 steps, which float32 sums of another order can reach, over the temperature;
        the noise's last bits), its cache row the step's logits within those steps, whatever the temperature (the
        cache holds logits, not scores): every column of a sampled request's, this rank's columns of a greedy one's.
        Cache rows no request writes are as they were; a row two requests write at one step is not judged."""
        x, tokens, cache = expected, outputs["tokens"], outputs["cache"]
        n_reqs, n_steps = tokens.shape
        vocab = x["base"].shape[-1]
        lo, hi = x["columns"].tolist()
        failures, wrong_tokens, wrong_rows = {}, 0, 0
        written = torch.zeros(cache.shape[:2], dtype=torch.int64, device=cache.device)
        prev = x["prev"]
        for step in range(n_steps):
            logits, scores, slack, logit_slack, sampled = _step(x, step, prev)
            token = tokens[:, step]
            fits = (token >= 0) & (token < vocab)
            picked = token.clamp(0, vocab - 1)[:, None]
            reach = scores.gather(1, picked)[:, 0] + slack.gather(1, picked)[:, 0]
            wrong_tokens += int((~fits | (reach < (scores - slack).max(dim=-1).values)).sum())
            slots = x["slots"][:, step]
            written[:, step].index_add_(0, slots.clamp_min(0), (slots >= 0).long())
            for r in (slots >= 0).nonzero()[:, 0].tolist():
                q = int(slots[r])
                if int(written[q, step]) != 1 or int((slots == q).sum()) != 1:
                    continue
                columns = slice(None) if bool(sampled[r]) else slice(lo, hi)
                got = cache[q, step, columns].float()
                bound = (_BF16_STEP * (logits[r, columns].abs()) + logit_slack[r, columns]).nan_to_num(0.0)
                if not bool(((got - logits[r, columns]).abs() <= bound).all()):
                    wrong_rows += 1
            prev = token.clamp(0, vocab - 1)
        if wrong_tokens:
            failures["tokens"] = (
                f"{wrong_tokens} of {tokens.numel()} draft tokens are not a largest score of their step"
            )
        untouched = written == 0
        if wrong_rows or not torch.equal(
            cache[untouched].view(torch.int16), x["cache"][untouched].view(torch.int16)
        ):
            failures["cache"] = (
                f"{wrong_rows} written rows are not their step's logits"
                if wrong_rows
                else "a cache row no request writes was changed"
            )
        return failures
