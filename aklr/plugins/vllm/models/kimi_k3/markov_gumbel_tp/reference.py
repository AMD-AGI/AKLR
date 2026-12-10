# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The TP-split Markov draft chain from the math. The vocabulary is cut into tp_size equal slices, slice q owned by
rank q's call; a token's logit and noise read its owner's operands. Per step s, for owner q and row r:

    prev      step 0: input_ids[anchor_idx[r]] of q's call; later: the row's token of step s - 1
    bias      bf16(sum_j f32(w1[prev, j]) * f32(w2[v, j])): float32 accumulation, rounded to bf16 once
    logits    bf16(f32(base[r, s, v]) + f32(bias[v])), rounded once
    noised    T = temperature[slot] of slot = idx_mapping[r, s] (0 for slot < 0); T = 0: the logits; else
              logits / T + gumbel, gumbel = -log(-log1p_neg_stable(u)) of vLLM's murmur3 uniform u of
              (seeds[slot] ^ (s << 32), sample_pos[r, s] - 1 + 2**30, v), log1p_neg_stable its degree-8 series below
              0.25 and log(max(1 - u, 2**-24)) above (vLLM's ``gumbel_noised_argmax``, drafting, fp32)

The row's token is the first v of the largest noised value. Rank ``rank``'s cache row row_mapping[slot] (its own
call's slot and mapping; none for slot < 0 or a mapping < 0) of step s holds the row's logits of every v. Where two
rows of the call take one cache row at one step, that cache row of that step is unspecified (``targets``).

The bias's sum order is torch's, not a kernel's: a kernel's bias may be one bf16 unit off, its logits two, and a token
drawn on a near tie (the noised values within that error) may differ, after which the row's chain is another's.
``check`` reads the extra entries (``bias``, ``logits``, ``noised``, ``scale``, ``cache_bias``, ``targets``,
``target_of``) for that."""

import torch

from aklr.core.contract.reference import DistOpReference

__all__ = ["KimiK3MarkovGumbelTpReference", "gumbel_noise", "murmur3_uniform"]

_M32 = 0xFFFFFFFF
_DRAFT_SALT = 1 << 30
# a bias or logit one bf16 unit apart: 2**-7 of its value (8 significand bits, the last one free)
_BF16_UNIT = 2.0**-7
# past the largest magnitude of a float32 uniform's Gumbel noise (about 22.2 at u = 2**-32, 2.8 at the clamp near 1)
_GUMBEL_BOUND = 32.0


def _rotl(x: torch.Tensor, s: int) -> torch.Tensor:
    return ((x << s) | (x >> (32 - s))) & _M32


def _mix(h: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
    key = (key * 0xCC9E2D51) & _M32
    key = (_rotl(key, 15) * 0x1B873593) & _M32
    h = _rotl(h ^ key, 13)
    return (h * 5 + 0xE6546B64) & _M32


def _fmix(h: torch.Tensor) -> torch.Tensor:
    h = h ^ (h >> 16)
    h = (h * 0x85EBCA6B) & _M32
    h = h ^ (h >> 13)
    h = (h * 0xC2B2AE35) & _M32
    return h ^ (h >> 16)


def murmur3_uniform(seed: int, pos: int, tokens: torch.Tensor) -> torch.Tensor:
    """vLLM's ``murmur3_uniform32`` of (seed, pos, token) for each of ``tokens``, as float32 in (0, 1)."""
    seed &= (1 << 64) - 1
    h = torch.zeros_like(tokens, dtype=torch.int64)
    for word in (seed & _M32, (seed >> 32) & _M32, pos & _M32):
        h = _mix(h, torch.full_like(h, word))
    r = _fmix(_mix(h, tokens.to(torch.int64) & _M32) ^ 16)
    hi = (r >> 16).to(torch.float32) * 1.52587890625e-05
    return hi + ((r & 0xFFFF).to(torch.float32) + 0.5) * 2.3283064365386963e-10


def gumbel_noise(u: torch.Tensor) -> torch.Tensor:
    """-log(-log1p_neg_stable(u)), float64 from the float32 ``u``, to float32."""
    u = u.to(torch.float64)
    poly = torch.full_like(u, 1.0 / 8.0)
    for k in (7, 6, 5, 4, 3, 2, 1):
        poly = 1.0 / k + u * poly
    series = -u * poly
    direct = torch.log(torch.clamp(1.0 - u, min=2.0**-24))
    return (-torch.log(-torch.where(u < 0.25, series, direct))).to(torch.float32)


class KimiK3MarkovGumbelTpReference(DistOpReference):
    def reference(self, calls, rank):
        """tokens [n_rows, n_steps] and ``rank``'s cache, with the extra entries ``check`` reads: the bias, the logits
        and the noised values [n_rows, n_steps, vocab] (float32), each step's largest 1 / T over the owners [n_rows,
        n_steps], the bias of each cache element the reference wrote (float32, as the cache), the number of call rows
        that take each cache row's step [n_cache_rows, n_steps] and each call row's cache row of a step (-1: none)."""
        world = len(calls)
        call = calls[rank]
        device = call["base"].device
        n, k, vocab = call["base"].shape
        share = vocab // world
        slices = [slice(q * share, (q + 1) * share) for q in range(world)]
        tokens = torch.zeros(n, k, dtype=torch.int64, device=device)
        logits = torch.zeros(n, k, vocab, dtype=torch.bfloat16, device=device)
        bias = torch.zeros(n, k, vocab, dtype=torch.float32, device=device)
        noised = torch.zeros(n, k, vocab, dtype=torch.float32, device=device)
        scale = torch.zeros(n, k, dtype=torch.float32, device=device)
        prev = [
            calls[q]["input_ids"].to(device)[calls[q]["anchor_idx"].to(device)].long() for q in range(world)
        ]
        for s in range(k):
            for q, cols in enumerate(slices):
                c = calls[q]
                w1, w2 = c["w1"].to(device).float(), c["w2"].to(device)[cols].float()
                b = (w1[prev[q]] @ w2.T).to(torch.bfloat16)
                y = (c["base"].to(device)[:, s, cols].float() + b.float()).to(torch.bfloat16)
                logits[:, s, cols], bias[:, s, cols] = y, b.float()
                ids = torch.arange(cols.start, cols.stop, device=device)
                for r in range(n):
                    slot = int(c["idx_mapping"][r, s])
                    temp = float(c["temperature"][slot]) if slot >= 0 else 0.0
                    row = y[r].float()
                    if temp != 0.0:
                        seed = int(c["seeds"][slot]) ^ (s << 32)
                        u = murmur3_uniform(seed, int(c["sample_pos"][r, s]) - 1 + _DRAFT_SALT, ids)
                        row = row / temp + gumbel_noise(u)
                        scale[r, s] = max(float(scale[r, s]), 1.0 / temp)
                    else:
                        scale[r, s] = max(float(scale[r, s]), 1.0)
                    noised[r, s, cols] = row
            tokens[:, s] = noised[:, s].argmax(-1)
            prev = [tokens[:, s]] * world
        cache = call["cache"].clone()
        cache_bias = torch.zeros(cache.shape, dtype=torch.float32, device=device)
        targets = torch.zeros(cache.shape[:2], dtype=torch.int64, device=device)
        target_of = torch.full((n, k), -1, dtype=torch.int64, device=device)
        for r in range(n):
            for s in range(k):
                slot = int(call["idx_mapping"][r, s])
                row = int(call["row_mapping"][slot]) if slot >= 0 else -1
                if row >= 0:
                    cache[row, s], cache_bias[row, s] = logits[r, s], bias[r, s]
                    targets[row, s] += 1
                    target_of[r, s] = row
        return {
            "tokens": tokens,
            "cache": cache,
            "bias": bias,
            "logits": logits.float(),
            "noised": noised,
            "scale": scale,
            "cache_bias": cache_bias,
            "targets": targets,
            "target_of": target_of,
        }

    def check(self, outputs, expected, schema):
        """Every token within the vocabulary. Token by token, each row in step order: a token equal to the
        reference's, else one whose noised value is within a near tie of the step's largest (the logits' error,
        bf16 units of the unscaled bias and logits, times the row's largest scale 1 / T, and float32 roundings of
        the noised value and of its noise against float64) ends the comparison of its row (its chain is another one
        from there). The cache: a row and step one row of the call takes, where that row's chain still matches,
        within one bf16 unit of the logit plus one of the bias (a NaN never is); one no row takes exactly as the call
        left it; the rest unspecified."""
        failures = {}
        got_tokens, want_tokens = outputs["tokens"].cpu(), expected["tokens"].cpu()
        noised, bias, scale = expected["noised"].cpu(), expected["bias"].cpu(), expected["scale"].cpu()
        logits = expected["logits"].cpu()
        n, k = want_tokens.shape
        outside = (got_tokens < 0) | (got_tokens >= noised.shape[-1])
        if outside.any():
            r, s = (int(i) for i in outside.nonzero()[0])
            failures["tokens"] = f"tokens[{r}, {s}] is {int(got_tokens[r, s])}, outside the vocabulary"
            return failures
        free = torch.zeros(expected["targets"].shape, dtype=torch.bool)
        target_of = expected["target_of"].cpu()
        for r in range(n):
            for s in range(k):
                got, ref = int(got_tokens[r, s]), int(want_tokens[r, s])
                if got == ref:
                    continue
                top = noised[r, s, ref]
                ulps = _BF16_UNIT * (2 * bias[r, s].abs().max() + logits[r, s].abs().max())
                # the logits' error at 1 / T, then float32 roundings of the noised value and of its noise
                tie = float(ulps) * float(scale[r, s]) + 2.0**-20 * (float(top.abs()) + _GUMBEL_BOUND)
                if float(top - noised[r, s, got]) > tie:
                    failures["tokens"] = (
                        f"tokens[{r}, {s}] is {got}, not {ref}: its noised value {float(noised[r, s, got]):.6g} is "
                        f"{float(top - noised[r, s, got]):.3g} below the largest, past a near tie's {tie:.3g}"
                    )
                    return failures
                # the row's later steps follow another chain: their cache rows are not the reference's
                for later in range(s + 1, k):
                    if target_of[r, later] >= 0:
                        free[target_of[r, later], later] = True
                break
        targets = expected["targets"].cpu()
        cache, want = outputs["cache"].cpu().float(), expected["cache"].cpu().float()
        bound = _BF16_UNIT * (want.abs() + expected["cache_bias"].cpu().abs())
        taken = ((targets == 1) & ~free)[..., None]
        kept = (targets == 0)[..., None]
        diff = (cache - want).abs()
        bad = (taken & ~(diff <= bound)) | (kept & (diff != 0))
        if bad.any():
            row, s, v = (int(i) for i in bad.nonzero()[0])
            failures["cache"] = (
                f"cache[{row}, {s}, {v}] is {float(cache[row, s, v]):.6g}, not {float(want[row, s, v]):.6g}"
                f"{'' if targets[row, s] else ' (a row no call row takes)'}"
            )
        return failures
