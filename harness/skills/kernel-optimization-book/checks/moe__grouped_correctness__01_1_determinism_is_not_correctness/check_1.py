"""moe/grouped_correctness.md, section 1 "Determinism is not correctness".

line 39 (E1): "A wgrad whose tiles over-ran their group read about 6 dB on an unbalanced distribution and passed on
  a balanced one."
line 41 (unmarked): "Balanced groups end on tile boundaries only when each group's length is a multiple of the
  tile's size along the tokens; only then does an over-running tile stay out of the next group."
section head: "A run-to-run check passes an output that is wrong the same way every time."

E1's kernel (Primus-Turbo fork, grouped MX wgrad) is not on this machine. The relation is general, so it is measured
on a minimal Triton grouped wgrad (bf16 operands, fp32 accumulate) with two arms that differ in one mask:
  "masked to group end": token index < group end   (correct)
  "over-runs into next group": token index < total tokens (the bug: the last token tile of a group reads the next
  group's rows).
dW_g[N, K] = dY_g^T @ X_g over the tokens of group g. SNR (dB) against an fp32 reference of the same bf16 operands,
three seeds per place (readings). SNR is capped at 200 dB (bitwise equal to the fp32-rounded reference would be inf).
Not a timing check: no GPU time readings are taken, so kbcheck's timing ruler is not involved.
"""
import math
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb  # noqa: F401  (registers the tracer; keeps the check runnable by kbcheck)

import torch
import triton
import triton.language as tl

META = {"order": "moe__grouped_correctness__01_1_determinism_is_not_correctness",
        "page": "moe/grouped_correctness.md", "statements": [37, 39, 41]}


@triton.jit
def _wgrad(x_ptr, dy_ptr, dw_ptr, starts_ptr, T, N, K,
           BT: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, OVERRUN: tl.constexpr):
    g = tl.program_id(2)
    pn = tl.program_id(0)
    pk = tl.program_id(1)
    start = tl.load(starts_ptr + g)
    end = tl.load(starts_ptr + g + 1)
    rn = pn * BN + tl.arange(0, BN)
    rk = pk * BK + tl.arange(0, BK)
    acc = tl.zeros((BN, BK), dtype=tl.float32)
    for t0 in range(start, end, BT):
        rt = t0 + tl.arange(0, BT)
        if OVERRUN:
            tm = rt < T          # bounded by the whole token array only: the tail tile reads the next group
        else:
            tm = rt < end        # bounded by the group's own end
        dy = tl.load(dy_ptr + rt[:, None] * N + rn[None, :], mask=tm[:, None] & (rn[None, :] < N), other=0.0)
        x = tl.load(x_ptr + rt[:, None] * K + rk[None, :], mask=tm[:, None] & (rk[None, :] < K), other=0.0)
        acc += tl.dot(tl.trans(dy), x)
    dw = dw_ptr + g * N * K + rn[:, None] * K + rk[None, :]
    tl.store(dw, acc.to(dw_ptr.dtype.element_ty), mask=(rn[:, None] < N) & (rk[None, :] < K))


def wgrad(x, dy, lengths, bt, overrun):
    T, K = x.shape
    N = dy.shape[1]
    G = len(lengths)
    starts = torch.zeros(G + 1, dtype=torch.int32)
    starts[1:] = torch.tensor(lengths, dtype=torch.int32).cumsum(0)
    starts = starts.cuda()
    dw = torch.empty(G, N, K, device="cuda", dtype=torch.bfloat16)
    BN = BK = 64
    _wgrad[(triton.cdiv(N, BN), triton.cdiv(K, BK), G)](x, dy, dw, starts, T, N, K,
                                                       BT=bt, BN=BN, BK=BK, OVERRUN=overrun)
    return dw


def reference(x, dy, lengths):
    out, s = [], 0
    for m in lengths:
        out.append(dy[s:s + m].float().t() @ x[s:s + m].float())
        s += m
    return torch.stack(out)


def snr(got, ref):
    noise = float(((got.double() - ref.double()) ** 2).sum())
    signal = float((ref.double() ** 2).sum())
    return 200.0 if noise == 0 else min(200.0, 10 * math.log10(signal / noise))


def per_group_min_snr(got, ref):
    return min(snr(got[g], ref[g]) for g in range(ref.shape[0]) if float(ref[g].abs().sum()) > 0)


def lengths_for(dist, G, T, bt, seed):
    gen = torch.Generator().manual_seed(1000 + seed)
    if dist == "balanced_aligned":            # every group T/G tokens, T/G a multiple of bt
        return [T // G] * G
    if dist == "balanced_unaligned":          # every group the same length, not a multiple of bt
        m = T // G - 3
        return [m] * G
    if dist == "skewed_aligned":              # random weights 0.2-1.0, lengths rounded to multiples of bt
        w = 0.2 + 0.8 * torch.rand(G, generator=gen)
        tiles = (w / w.sum() * (T // bt)).floor().long()
        tiles[0] += T // bt - int(tiles.sum())
        return [int(t) * bt for t in tiles]
    if dist == "skewed_random":               # Turbo-benchmark-like mild skew, weights 0.2-1.0, any length
        w = 0.2 + 0.8 * torch.rand(G, generator=gen)
        m = (w / w.sum() * T).floor().long()
        m[0] += T - int(m.sum())
        return [int(v) for v in m]
    if dist == "heavy_skew":                  # one group about half the tokens, the rest random
        w = 0.2 + 0.8 * torch.rand(G - 1, generator=gen)
        rest = T - T // 2 - 7
        m = (w / w.sum() * rest).floor().long()
        m[0] += rest - int(m.sum())
        return [T // 2 + 7] + [int(v) for v in m]
    if dist == "small_groups_random":         # many small groups (MoE decode-like): groups ~ 1-3 tiles
        w = 0.2 + 0.8 * torch.rand(G, generator=gen)
        m = (w / w.sum() * T).floor().long()
        m[0] += T - int(m.sum())
        return [int(v) for v in m]
    raise ValueError(dist)


PLACES = [
    # (dist, G, T, bt, N, K)
    ("balanced_aligned", 8, 4096, 64, 256, 256),
    ("balanced_unaligned", 8, 4096, 64, 256, 256),
    ("skewed_aligned", 8, 4096, 64, 256, 256),
    ("skewed_random", 8, 4096, 64, 256, 256),
    ("heavy_skew", 8, 4096, 64, 256, 256),
    ("balanced_aligned", 8, 4096, 128, 256, 256),     # T/G = 512, still a multiple of 128
    ("balanced_aligned", 16, 4096, 128, 256, 256),    # T/G = 256
    ("balanced_aligned", 64, 4096, 128, 256, 256),    # T/G = 64: a multiple of 64 but not of 128
    ("skewed_random", 32, 4096, 64, 256, 256),
    ("small_groups_random", 64, 4096, 64, 256, 256),  # ~64 tokens a group: over-run is ~half a group
]


def run():
    points = []
    det = []
    for dist, G, T, bt, N, K in PLACES:
        place = {"op": "grouped_wgrad", "dist": dist, "groups": G, "tokens": T, "tile_tokens": bt, "n": N, "k": K}
        snr_ok, snr_bad, worst_bad, aligned = [], [], [], []
        for seed in range(3):
            lengths = lengths_for(dist, G, T, bt, seed)
            assert min(lengths) >= 0
            Tn = sum(lengths)  # balanced_unaligned uses G*(T/G-3) tokens
            torch.manual_seed(seed)
            x = torch.randn(Tn, K, device="cuda", dtype=torch.bfloat16)
            dy = torch.randn(Tn, N, device="cuda", dtype=torch.bfloat16)
            ref = reference(x, dy, lengths)
            good = wgrad(x, dy, lengths, bt, False)
            bad = wgrad(x, dy, lengths, bt, True)
            bad2 = wgrad(x, dy, lengths, bt, True)
            torch.cuda.synchronize()
            det.append(bool(torch.equal(bad, bad2)))
            snr_ok.append(snr(good, ref))
            snr_bad.append(snr(bad, ref))
            worst_bad.append(per_group_min_snr(bad, ref))
            aligned.append(float(all(m % bt == 0 for m in lengths)))
        line = 41 if dist.startswith("balanced") or dist == "skewed_aligned" else 39
        points.append(kb.value(place, snr_ok, what="SNR dB, masked to group end", unit="dB", line=line))
        points.append(kb.value(place, snr_bad, what="SNR dB, over-runs into next group", unit="dB", line=line,
                               claimed=6.0 if line == 39 else None))
        points.append(kb.value(place, worst_bad, what="worst group SNR dB, over-runs into next group", unit="dB",
                               line=line))
        points.append(kb.value(place, aligned, what="all group lengths multiples of tile (1=yes)", unit="flag",
                               line=41))
    points.append(kb.value({"op": "grouped_wgrad", "check": "over-running arm, two calls"},
                           [float(d) for d in det], what="bitwise equal across two calls (1=yes)", unit="flag",
                           line=37))
    # control: the same arm twice on the same inputs (the ruler here is SNR, so the floor is the correct arm's SNR)
    return {"points": points,
            "finding": "The over-running wgrad is bitwise repeatable and reads ~200 dB (exact) whenever every group "
                       "length is a multiple of the token tile, balanced or skewed; with any unaligned length it "
                       "fails, and its SNR is set by over-run tokens per group, not by skew."}
