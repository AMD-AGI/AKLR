# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""minimax_m3_dspark_markov_step from its arithmetic: vLLM's draft Gumbel-max (``v1/worker/gpu/sample/gumbel.py``,
vLLM 0.35) written in torch, its counter hash in 64-bit integers."""

import torch

from aklr.core.contract.reference import OpReference

__all__ = ["MinimaxM3DsparkMarkovStepReference"]

_M32 = 0xFFFFFFFF
_SALT = 1 << 30  # gumbel.py's _DRAFT_NOISE_SALT
# a near-tie: two tokens' noised scores closer than a log's and a division's last bits move them (a score is at most
# a few hundred; fp32's step there is 3e-5)
_TIE_ABS, _TIE_REL = 1e-4, 1e-6
# a token off the reference's off a near-tie, against a baseline that holds no scores: at most this share of rows
_TIE_SHARE = 0.01


def _mul32(a, b: int):
    """(a * b) mod 2**32 of int64 tensors holding uint32 values, in halves no int64 product overflows."""
    return ((a & 0xFFFF) * b + (((a >> 16) * b & 0xFFFF) << 16)) & _M32


def _rotl(x, shift: int):
    return ((x << shift) | (x >> (32 - shift))) & _M32


def _mix(h, key):
    key = _rotl(_mul32(key, 0xCC9E2D51), 15)
    key = _mul32(key, 0x1B873593)
    h = _rotl(h ^ key, 13)
    return (_mul32(h, 5) + 0xE6546B64) & _M32


def _fmix(h):
    h = _mul32(h ^ (h >> 16), 0x85EBCA6B)
    h = _mul32(h ^ (h >> 13), 0xC2B2AE35)
    return h ^ (h >> 16)


def uniform(seed, pos, token):
    """vLLM's murmur3_uniform32 of int64 ``seed`` and ``pos`` (broadcast together) and the token ids ``token``: an
    fp32 in (0, 1) with both 16-bit halves of the hash."""
    h = _mix(torch.zeros_like(seed), seed & _M32)
    h = _mix(h, (seed >> 32) & _M32)
    h = _mix(h, pos & _M32)
    h = _mix(h, token & _M32)
    r = _fmix(h ^ 16)
    hi16, lo16 = (r >> 16).float(), (r & 0xFFFF).float()
    return hi16 * 1.52587890625e-05 + (lo16 + 0.5) * 2.3283064365386963e-10


def gumbel(u):
    """vLLM's -log(-_log1p_neg_stable(u)) in fp32."""
    p = torch.full_like(u, 0.125)
    for c in (1 / 7, 1 / 6, 1 / 5, 1 / 4, 1 / 3, 1 / 2, 1.0):
        p = c + u * p
    series = -u * p
    direct = torch.log(torch.clamp(1.0 - u, min=5.960464477539063e-08))
    return -torch.log(-torch.where(u < 0.25, series, direct))


class MinimaxM3DsparkMarkovStepReference(OpReference):
    def reference(
        self,
        *,
        base_logits,
        bias,
        idx_map,
        sample_pos,
        temperature,
        seeds,
        markov_w1,
        draft_logits,
        out_tokens,
        step,
        **_,
    ):
        """The position's logits rounded to bf16 (``logits + bias``), the cache's slots written in row order, the
        Gumbel-max token of each row (plain argmax where the temperature is 0 or the row has no request state),
        torch.argmax's first maximum, and its Markov embedding row. Also returns the noised scores, markov_w1 and
        the position's request states, which ``check`` reads."""
        vocab = base_logits.shape[-1]
        logits = (base_logits[:, step].float() + bias.float()).to(base_logits.dtype)
        req = idx_map[:, step]
        valid = req >= 0
        slot = req.clamp(min=0)
        cache = draft_logits.clone()
        for r in valid.nonzero().flatten().tolist():  # row order: of two rows on one slot, the later's
            cache[req[r], step] = logits[r]
        temp = torch.where(valid, temperature[slot], 0.0)
        seed = torch.where(valid, seeds[slot], 0) ^ (step << 32)
        pos = sample_pos[:, step] - 1 + _SALT
        token_ids = torch.arange(vocab, device=base_logits.device)
        noise = gumbel(uniform(seed[:, None], pos[:, None], token_ids[None, :]))
        values = logits.float()
        scores = torch.where(
            (temp != 0)[:, None], values / temp.where(temp != 0, 1.0)[:, None] + noise, values
        )
        token = scores.argmax(dim=-1)
        tokens = out_tokens.clone()
        tokens[:, step] = token
        return {
            "embed": markov_w1[token],
            "out_tokens": tokens,
            "draft_logits": cache,
            # read by check
            "scores": scores,
            "markov_w1": markov_w1,
            "req": req,
            "step": torch.tensor(step),
        }

    def check(self, outputs, expected, schema):
        """Against the reference: out_tokens exact but at the position's column, where a kernel's
        token may differ from the reference's only on a near-tie of the two tokens' noised scores; embed the
        embedding row of the kernel's own token; draft_logits exact but at a slot two rows wrote at the position.
        Against an expected without the reference's scores (a baseline's outputs): a token off it on at most 1% of
        the rows, those rows' embedding unread, and draft_logits off it at most on the rows of one column, half the
        request rows at most (the slots two rows wrote, which vLLM's kernel races on too)."""
        failures = {}
        tokens, want = outputs["out_tokens"], expected["out_tokens"]
        cache, cache_want = outputs["draft_logits"], expected["draft_logits"]
        if "scores" not in expected:
            return failures | _against_baseline(outputs, expected)
        step, scores, req = int(expected["step"]), expected["scores"], expected["req"]
        others = torch.ones(tokens.shape[1], dtype=torch.bool, device=tokens.device)
        others[step] = False
        got, ref = tokens[:, step], want[:, step]
        if not torch.equal(tokens[:, others], want[:, others]) or bool(
            ((got < 0) | (got >= scores.shape[1])).any()
        ):
            failures["out_tokens"] = (
                "a column other than the step's written, or a token outside the vocabulary"
            )
        else:
            rows = (got != ref).nonzero().flatten()
            gap = scores[rows, ref[rows]] - scores[rows, got[rows]]
            tied = gap <= _TIE_ABS + _TIE_REL * scores[rows, ref[rows]].abs()
            if not bool(tied.all()):
                failures["out_tokens"] = (
                    f"{int((~tied).sum())} of {got.numel()} tokens off the reference's, no tie"
                )
            if not torch.equal(outputs["embed"], expected["markov_w1"][got]):
                failures["embed"] = "not the embedding row of the kernel's token"
        # a slot two rows name at the position is not defined (contract.py, above the contract: serving never has
        # one, the draws do, vLLM's kernel races there too): not compared; every other slot is, exactly
        counts = torch.bincount(req[req >= 0], minlength=cache.shape[0])
        shared = (counts > 1).nonzero().flatten()
        if shared.numel():
            cache, cache_want = cache.clone(), cache_want.clone()
            cache[shared, step] = 0
            cache_want[shared, step] = 0
        if not torch.equal(cache, cache_want):
            failures["draft_logits"] = (
                "a slot off the position's bf16(base_logits + bias), or a slot not the step's"
            )
        return failures


def _against_baseline(outputs, expected):
    failures = {}
    tokens, want = outputs["out_tokens"], expected["out_tokens"]
    off = (tokens != want).any(dim=1)
    if int(off.sum()) > _TIE_SHARE * off.numel() or int((tokens != want).any(dim=0).sum()) > 1:
        failures["out_tokens"] = f"{int(off.sum())} of {off.numel()} rows' tokens off the baseline's"
    if not torch.equal(outputs["embed"][~off], expected["embed"][~off]):
        failures["embed"] = "an embedding row off the baseline's where the token is the baseline's"
    # against vLLM's baseline no request state is at hand: the differences its race on slots two rows name can leave
    # (contract.py, above the contract) are allowed, in the position's column alone and at most one for two rows;
    # any other fails
    differs = (outputs["draft_logits"] != expected["draft_logits"]).any(dim=-1)  # [slot, column]
    if int(differs.any(dim=0).sum()) > 1 or int(differs.sum()) > tokens.shape[0] // 2:
        failures["draft_logits"] = f"{int(differs.sum())} slots off the baseline's"
    return failures
