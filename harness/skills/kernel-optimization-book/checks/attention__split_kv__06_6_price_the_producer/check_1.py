"""attention/split_kv.md §6 "Price the producer", lines 226, 229, 236:

226 "Fit `t ≈ fixed + bytes / bandwidth`. (E25) `t ≈ (1.7–2.4 µs) + bytes / (6.0–6.2 TB/s)` over five shapes; the
    marginal bandwidth equalled the measured stream floor, so the body had no bandwidth left to buy. The fixed part is
    per-call latency: the dispatch and the start-up before the gathers stream."
229 "Confirm the fit on a clean axis: fix the group count, CTA count and tiles per CTA, and sweep only the number of
    real tiles. (E26) The two sweeps' slopes, 7.15 and 6.46 ns per tile, lay within ±5.1% of the per-tile fit
    `2.83 µs + 6.81 ns × tile`; single points lay up to 8% off it."
236 "Use the marginal-bandwidth fit above and never HBM peak."

The book's producer (aiter's sparse_mla_decode + mla_decode_combine, GLM-5.2) is not on this machine. Measured on the
delivered FlyDSL DSA sparse-MLA decode of the same model (16 heads, top-k 2048, fp8 576 B rows; producer and split
merge in one launch, 3011c94c), whole call, AKLR's ruler (graph replay, cache flushed: KV from HBM).
Part A (226): the call at 8..256 tokens; the bill as E25 (KV rows at 5 x 128 B, Q, bf16 partials written and read
back); per round a least-squares fit over the five places 18..78 (E25's range), its slope as TB/s; every place's
time against E25's formula at its midpoints (2.05 us + bytes / 6.1 TB/s); the same fit on a plain Triton gather of the
same rows (the gather floor of this pattern).
Part B (229): at 18, 30, 48 and 64 tokens (8, 8, 4, 4 splits: grid, CTAs and chunks per wave fixed), the share of
real 32-key chunks per wave swept 1/4..4/4 by pointing whole chunks of indices past the pool's end (the descriptor
bound returns zeros: a dead chunk keeps its MFMAs and LDS work and moves no data). A -1 key would not do: the kernel
reads it as row 0, every CU hitting the same L2 line.
The stream floor: the same Triton code reading contiguous 576 B rows, 75.5 and 302 MB, marginal TB/s.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, "/exp")
import kbcheck as kb
import common as C
import gather

META = {"order": "attention__split_kv__06_6_price_the_producer", "page": "attention/split_kv.md",
        "statements": [226, 229, 236]}

FIT_N = (18, 30, 48, 64, 78)  # E25's range (seq 18..84); 84 is outside the delivered workloads
ALL_N = (8, 18, 30, 48, 64, 78, 128, 256)
SWEEP_N = (18, 30, 48, 64)  # 8, 8, 4, 4 splits: no key sort (whose buckets an out-of-range index would break)
BOOK_FIXED, BOOK_BW = 2.05, 6.1  # us, TB/s: E25's midpoints


def per_round_fit(times, ns):
    """(intercepts us, slopes TB/s) of the per-round fits of t against billed bytes."""
    a_s, bw = [], []
    for r in range(len(times[ns[0]])):
        a, b = C.fit([C.billed_bytes(n) for n in ns], [times[n][r] for n in ns])
        a_s.append(a)
        bw.append(1e-6 / b)  # b in us per byte -> TB/s
    return a_s, bw


def part_a(points):
    t = C.task(ALL_N)
    d = C.arm("delivered")
    arms, calls = {}, {}
    for n in ALL_N:
        case = C.case_of(t, n)
        acc = kb.accuracy(t, d.run, case)["output"]
        print("delivered", n, "snr %.1f dB" % acc["snr_db"], flush=True)
        call = t.kernel_call(case)
        calls[n] = call
        arms[f"flydsl n{n}"] = lambda call=call: d.run(**call)
        go, _ = gather.make(call["kv_cache"].view(__import__("torch").int32), call["topk_indices"], words=144,
                            splits=128)
        arms[f"gather n{n}"] = go
    call48 = calls[48]
    arms["flydsl n48 again"] = lambda: d.run(**call48)
    import torch
    big = torch.zeros(2048 * 256, 144, dtype=torch.int32, device="cuda")  # 302 MB of 576 B rows
    seq = torch.arange(2048 * 256, dtype=torch.int32, device="cuda").view(256, 2048)
    arms["stream 64 x 2048 rows"] = gather.make(big, seq[:64].contiguous(), words=144, splits=64)[0]
    arms["stream 256 x 2048 rows"] = gather.make(big, seq, words=144, splits=64)[0]
    times = kb.time_arms(t, arms, rounds=16)
    fl = {n: times[f"flydsl n{n}"] for n in ALL_N}
    ga = {n: times[f"gather n{n}"] for n in ALL_N}
    points.append(kb.point(C.place(48), fl[48], times["flydsl n48 again"],
                           labels=("flydsl call", "flydsl call, second label"), control=True, line=226))
    a_s, bw = per_round_fit(fl, FIT_N)
    rng = "n_tokens 18..78 (5 places)"
    points.append(kb.value(C.place(rng, what_fit="flydsl call"), bw, what="marginal bandwidth of t vs billed bytes",
                           claimed=BOOK_BW, unit="TB/s", tolerance_pct=5.0, original=True, line=226))
    points.append(kb.value(C.place(rng, what_fit="flydsl call"), a_s, what="intercept of t vs billed bytes",
                           claimed=BOOK_FIXED, unit="us", tolerance_pct=20.0, original=True, line=226))
    ga_a, ga_bw = per_round_fit(ga, FIT_N)
    points.append(kb.value(C.place(rng, what_fit="plain Triton gather, 576 B rows"), ga_bw,
                           what="marginal bandwidth of the plain gather (gather floor)", claimed=BOOK_BW,
                           unit="TB/s", tolerance_pct=5.0, line=226))
    points.append(kb.value(C.place(rng, what_fit="plain Triton gather, 576 B rows"), ga_a,
                           what="intercept of the plain gather", unit="us", line=226))
    for n in ALL_N:
        pred = BOOK_FIXED + C.billed_bytes(n) / (BOOK_BW * 1e6)
        points.append(kb.value(C.place(n, billed_mb=round(C.billed_bytes(n) / 1e6, 2)), fl[n],
                               what="call time against E25's fit 2.05 us + bytes / 6.1 TB/s", claimed=pred,
                               tolerance_pct=10.0, original=n in FIT_N, line=226))
    st = [(256 - 64) * 2048 * 576 / (b - a) * 1e-6
          for a, b in zip(times["stream 64 x 2048 rows"], times["stream 256 x 2048 rows"])]
    points.append(kb.value({"op": "stream read", "kernel": "plain Triton gather, contiguous 576 B rows",
                            "bytes": "75.5 -> 302 MB"}, st, what="marginal bandwidth of a contiguous read",
                           claimed=BOOK_BW, unit="TB/s", tolerance_pct=5.0, line=226))
    print("stream TB/s", kb.statistics.median(st), flush=True)
    med = {n: sorted(v)[len(v) // 2] for n, v in fl.items()}
    print({n: (round(med[n], 2), round(C.billed_bytes(n) / 1e6, 1)) for n in ALL_N}, flush=True)
    print("fit bw TB/s", kb.statistics.median(bw), "intercept", kb.statistics.median(a_s), "gather bw", kb.statistics.median(ga_bw), flush=True)
    return kb.statistics.median(bw), kb.statistics.median(a_s), kb.statistics.median(ga_bw)


def masked_call(call, r, n):
    """The call with whole 32-key chunks of every wave pointed past the pool's end so that r of every 4 chunks stay
    real: the buffer descriptor's bound returns zeros for those rows and moves no data (outputs wrong: a time probe
    only, as E26's padding tiles)."""
    import torch
    c = dict(call)
    idx = call["topk_indices"].clone()
    pos = torch.arange(idx.shape[1], device=idx.device)
    dead = ((pos // 32) % 4) >= r
    idx[:, dead] = C.n_slots(n) + 1000000
    c["topk_indices"] = idx
    return c


def part_b(points):
    t = C.task(SWEEP_N)
    d = C.arm("delivered")
    arms = {}
    for n in SWEEP_N:
        call = t.kernel_call(C.case_of(t, n))
        for r in (1, 2, 3, 4):
            cr = masked_call(call, r, n)
            arms[f"n{n} r{r}"] = lambda cr=cr: d.run(**cr)
    times = kb.time_arms(t, arms, rounds=16)
    # a tile: one wave's 32-key chunk; real tiles of the call = n * 2048 / 32 * r / 4
    tiles = {n: {r: n * 2048 // 32 * r // 4 for r in (1, 2, 3, 4)} for n in SWEEP_N}
    xs, ys = [], []
    for n in SWEEP_N:
        for r in (1, 2, 3, 4):
            xs.append(tiles[n][r])
            ys.append(kb.statistics.median(times[f"n{n} r{r}"]))
    pa, pb = C.fit(xs, ys)  # the pooled per-tile fit over all three sweeps
    print("pooled fit %.3f us + %.3f ns/tile" % (pa, pb * 1e3), flush=True)
    for n in SWEEP_N:
        slopes, icpts = [], []
        for k in range(len(times[f"n{n} r1"])):
            a, b = C.fit([tiles[n][r] for r in (1, 2, 3, 4)], [times[f"n{n} r{r}"][k] for r in (1, 2, 3, 4)])
            slopes.append(b * 1e3)
            icpts.append(a)
        pl = C.place(n, axis="real 32-key chunks per wave 1/4..4/4, rest out of range, grid fixed")
        points.append(kb.value(pl, slopes, what="slope of one sweep, ns per real tile, against the pooled fit's",
                               claimed=pb * 1e3, unit="ns/tile", tolerance_pct=5.1, original=n == 48, line=229))
        points.append(kb.value(pl, icpts, what="intercept of one sweep (no real tile)", claimed=2.83,
                               unit="us", tolerance_pct=20.0, original=n == 48, line=229))
        for r in (1, 2, 3, 4):
            points.append(kb.value(dict(pl, real_tiles=tiles[n][r]), times[f"n{n} r{r}"],
                                   what="time against the pooled per-tile fit", claimed=pa + pb * tiles[n][r],
                                   tolerance_pct=8.0, line=229))
        print(n, "slope ns/tile", kb.statistics.median(slopes), "intercept", kb.statistics.median(icpts),
              [round(kb.statistics.median(times[f"n{n} r{r}"]), 2) for r in (1, 2, 3, 4)], flush=True)
    return pa, pb


def run():
    points = []
    bw, a, gbw = part_a(points)
    pa, pb = part_b(points)
    return {"points": points,
            "finding": ("flydsl call over 18..78 tokens: %.2f TB/s marginal, %.2f us intercept; plain gather %.2f "
                        "TB/s; real-tile sweeps pooled %.2f us + %.2f ns/tile" % (bw, a, gbw, pa, pb * 1e3))}
