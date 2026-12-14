# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""vocab_sharded_rejection_sample from its arithmetic: vLLM 0.35's rejection_sample (synthetic or probability-ratio
acceptance, no block verification, no FLy window, no watermark, fp32 Gumbel noise) written in torch on the ranks'
shards side by side. The acceptance uniform is Triton's ``tl.rand`` (Philox 4x32, 10 rounds, as
``triton/language/random.py`` draws it from an int64 seed and offset) in Python integers; the resampling noise is
vLLM's murmur3 (``v1/worker/gpu/sample/gumbel.py``) in 64-bit integers. torch sums a block's exponentials in another
order than Triton's reductions, so the log-sum-exps can differ in their last bits: a token may differ from the
reference's only where the decision it hangs on is that close (the check)."""

import math

import torch

from aklr.core.contract.reference import DistOpReference

__all__ = ["VocabShardedRejectionSampleReference", "philox_uniform"]

_M32 = 0xFFFFFFFF
_M64 = 0xFFFFFFFFFFFFFFFF
_TL_RAND_MIN = 4.6566127342e-10  # gumbel.py's _TL_RAND_MIN
_STATS_BLOCK = 8192  # rejection_sample's VOCAB_BLOCK_SIZE
# a decision within this of its threshold may go either way on a last-bit difference of a log-sum-exp
_NEAR_ABS, _NEAR_REL = 1e-4, 1e-6


def _philox(c0: int, c1: int, k0: int, k1: int) -> int:
    """The first word of Philox 4x32-10 (Triton's philox_impl, uint32 lanes) of counter (c0, c1, 0, 0), key (k0, k1)."""
    c2 = c3 = 0
    for _ in range(10):
        p0, p2 = 0xD2511F53 * c0, 0xCD9E8D57 * c2
        c0, c2, c1, c3 = ((p2 >> 32) ^ c1 ^ k0) & _M32, ((p0 >> 32) ^ c3 ^ k1) & _M32, p2 & _M32, p0 & _M32
        k0, k1 = (k0 + 0x9E3779B9) & _M32, (k1 + 0xBB67AE85) & _M32
    return c0


def philox_uniform(seed: int, offset: int) -> float:
    """vLLM's ``tl_rand32(seed, offset, includes_zero=False)``: Triton's ``tl.rand`` of an int64 seed and an int64
    offset (randint4x: the offset's low and high words as the first two counter words; the seed's low and high words
    as the key), its int32 made a float32 in [0, 1) (``uint_to_uniform_float``), then at least _TL_RAND_MIN."""
    seed &= _M64
    offset &= _M64
    x = _philox(offset & _M32, offset >> 32, seed & _M32, seed >> 32)
    x = x - (1 << 32) if x >= 1 << 31 else x  # as int32
    x = -x - 1 if x < 0 else x
    u = torch.tensor(float(x), dtype=torch.float32) * torch.tensor(4.6566127342e-10, dtype=torch.float32)
    return max(float(u), float(torch.tensor(_TL_RAND_MIN, dtype=torch.float32)))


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


def murmur3_uniform(seed: int, pos: int, tokens):
    """vLLM's murmur3_uniform32 of a seed and a position (Python ints, int64) and token ids (an int64 tensor)."""
    seed &= _M64
    h = _mix(torch.zeros_like(tokens), torch.full_like(tokens, seed & _M32))
    h = _mix(h, torch.full_like(tokens, seed >> 32))
    h = _mix(h, torch.full_like(tokens, pos & _M32))
    h = _mix(h, tokens & _M32)
    r = _fmix(h ^ 16)
    hi16, lo16 = (r >> 16).float(), (r & 0xFFFF).float()
    return hi16 * 1.52587890625e-05 + (lo16 + 0.5) * 2.3283064365386963e-10


def _gumbel(u):
    """vLLM's -log(-_log1p_neg_stable(u)) in fp32."""
    p = torch.full_like(u, 0.125)
    for c in (1 / 7, 1 / 6, 1 / 5, 1 / 4, 1 / 3, 1 / 2, 1.0):
        p = c + u * p
    series = -u * p
    direct = torch.log(torch.clamp(1.0 - u, min=5.960464477539063e-08))
    return -torch.log(-torch.where(u < 0.25, series, direct))


def _lse(row):
    """vLLM's log-sum-exp of a row from its 8192-column blocks' maxima and summed exponentials (fp32)."""
    maxes, sums = [], []
    for b in range(0, row.shape[0], _STATS_BLOCK):
        block = row[b : b + _STATS_BLOCK]
        m = block.max()
        maxes.append(m)
        sums.append(torch.exp(block - m).sum() if m > float("-inf") else torch.zeros((), device=row.device))
    maxes, sums = torch.stack(maxes), torch.stack(sums)
    g = maxes.max()
    return g + torch.log((sums * torch.exp(maxes - g)).sum())


def _near(a: float, b: float) -> bool:
    return abs(a - b) <= _NEAR_ABS + _NEAR_REL * max(abs(a), abs(b))


class VocabShardedRejectionSampleReference(DistOpReference):
    def reference(self, calls, rank):
        """sampled and num_sampled, every rank's alike; also each request's ``near`` flag (a decision within
        _NEAR of its threshold, the request's tokens then unchecked past it), which ``check`` reads."""
        call = calls[rank]
        device = call["logits_local"].device
        target = torch.cat([c["logits_local"].to(device).flatten(0, 1) for c in calls], dim=1).float()
        draft_logits = call["draft_logits"].float()
        draft_sampled, pos = call["draft_sampled"].flatten().tolist(), call["pos"].flatten().tolist()
        idx_mapping = call["idx_mapping"].tolist()
        temperature, seeds = call["temperature"].float(), call["seeds"].tolist()
        rates = call["synthetic_rates"].float().tolist()
        synthetic = int(call.get("synthetic", 1)) == 1
        n_reqs = len(idx_mapping)
        k = call["synthetic_rates"].shape[0]
        vocab = target.shape[1]
        token_ids = torch.arange(vocab, device=device)
        sampled = torch.full((n_reqs, k + 1), -1, dtype=torch.int64, device=device)
        num_sampled = torch.zeros(n_reqs, dtype=torch.int32, device=device)
        near = torch.zeros(n_reqs, dtype=torch.int32, device=device)
        for i in range(n_reqs):
            q = idx_mapping[i]
            start = i * (k + 1)
            temp = float(temperature[q])
            greedy = temp == 0.0
            accepted_length, verifying = 0, True
            target_lse = draft_lse = None
            for s in range(k):
                row = start + s
                d = draft_sampled[row + 1]
                valid = d >= 0
                d = max(0, d)
                if not greedy:
                    verifying = verifying and valid
                if not verifying:
                    continue
                u = philox_uniform(seeds[q], pos[row])
                if greedy:
                    argmax = int(target[row].argmax())
                    accepted = (u < rates[s]) if synthetic else (argmax == d)
                    accepted = accepted and valid
                    if synthetic and _near(u, rates[s]):
                        near[i] = 1
                    sampled[i, s] = d if accepted else argmax
                else:
                    t_lse = _lse(target[row])
                    d_row = draft_logits[q, s] / temp
                    d_lse = _lse(d_row)
                    target_lse, draft_lse = t_lse, d_lse
                    if synthetic:
                        accepted = u < rates[s]
                        if _near(u, rates[s]):
                            near[i] = 1
                    else:
                        lhs = float(target[row, d] - t_lse)
                        rhs = math.log(u) + float(d_row[d] - d_lse)
                        accepted = lhs > rhs
                        if _near(lhs, rhs):
                            near[i] = 1
                    sampled[i, s] = d
                verifying = accepted
                accepted_length += int(accepted)
            row = start + accepted_length
            is_bonus = accepted_length == k
            num_sampled[i] = accepted_length + 1
            if greedy and not is_bonus:
                continue
            if is_bonus or draft_sampled[row + 1] < 0:
                residual = target[row]
            else:
                rejected = draft_sampled[row + 1]
                del rejected  # the residual's mass takes the draft's whole distribution
                log_p = target[row] - target_lse
                log_q = draft_logits[q, accepted_length] / temp - draft_lse
                ratio = torch.exp(log_q - log_p)
                residual = torch.where(ratio < 1.0, log_p + torch.log1p(-ratio), float("-inf"))
            if greedy:
                scores = residual
            else:
                scores = residual + _gumbel(murmur3_uniform(seeds[q], pos[row], token_ids))
            top2 = torch.topk(scores, 2).values
            if _near(float(top2[0]), float(top2[1])):
                near[i] = 1
            sampled[i, accepted_length] = int(scores.argmax())
        return {"sampled": sampled, "num_sampled": num_sampled, "near": near}

    def check(self, outputs, expected, schema):
        """Against the reference: num_sampled exact, and sampled's first num_sampled columns exact, but for a request
        whose acceptance or resampled token was a near-tie (``near``), which is not compared past its accepted
        tokens. Against vLLM's own outputs (no ``near``): both exact on those columns (the op runs vLLM's kernels on
        the same blocks)."""
        failures = {}
        got_n, want_n = outputs["num_sampled"], expected["num_sampled"]
        near = expected.get("near")
        rows = torch.ones_like(want_n, dtype=torch.bool) if near is None else near == 0
        if not torch.equal(got_n[rows], want_n[rows]):
            failures["num_sampled"] = f"{int((got_n[rows] != want_n[rows]).sum())} requests' counts differ"
        cols = torch.arange(outputs["sampled"].shape[1], device=got_n.device)
        live = (cols[None, :] < want_n[:, None].long()) & rows[:, None]
        bad = (outputs["sampled"] != expected["sampled"]) & live
        if bool(bad.any()):
            failures["sampled"] = (
                f"{int(bad.any(1).sum())} requests' tokens differ (of {int(rows.sum())} compared)"
            )
        return failures
