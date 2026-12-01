"""moe/grouped_scheduling.md §7 "Two tiles per workgroup", line 270 (E39):
"Do not pair remainder tiles into "equal-cost" tiles. fp8 wgrad, one workgroup running two half-height tiles back to
back: MFMAs exactly 3.89% fewer, output bit-exact, wall 20% slower, L2 hit rate 68.0% -> 44.5%, DRAM reads +70%. A
half-height body is 0.5x the MFMAs and 0.75x the bytes but 1.0x the K walk, so the pair lives ~1.5x as long ..."

Turbo's fp8 grouped wgrad is not on this machine. Measured on wgt.py's bf16 Triton variable-K wgrad
(dW[g] = X_g^T dY_g, 128x128x64 bodies) with M % 128 == 64, so the last tile row of every group is a remainder:
    half tail, one per workgroup     remainder tiles run a 64-row body, each in its own workgroup
    half tails paired                the same 64-row bodies, two adjacent remainder tiles back to back in one
                                     workgroup (the E39 arm); full tiles unchanged
    full-height masked tail          remainder tiles run the 128-row body with rows >= M masked (the "before
                                     half-price M tails" baseline: more MFMAs)
L2 / DRAM counters are not read (wall/graph ruler only). Outputs bit-identical across arms (torch.equal).
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import kbcheck as kb

META = {"order": "moe__grouped_scheduling__07_7_two_tiles_per_workgroup", "page": "moe/grouped_scheduling.md",
        "statements": [270]}
HERE = Path(__file__).resolve().parent
CLOCK = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
H1, HP, FM = ("half tail, one per workgroup", "half tails paired, two per workgroup", "full-height masked tail")


def tokens_of(G, total, r):
    if r == 1:
        return [total // G] * G
    base = total // (G - 1 + r)
    return [total - base * (G - 1)] + [base] * (G - 1)


# (G, M, N, total tokens, skew r)
PLACES = [(32, 2880, 2880, 65536, 1), (32, 2880, 5760, 65536, 1), (32, 2880, 2880, 65536, 10),
          (32, 2880, 2880, 8192, 1), (32, 320, 2880, 65536, 1), (8, 576, 1024, 16384, 1)]


def run():
    sys.path.insert(0, str(HERE))
    import torch
    import wgt as W
    task = kb.Task(kb.schema_text(CLOCK, axes={"n": 1024, "k": 7168}, workloads=[{"m": 1}]))
    points, notes = [], []
    for i, (G, M, N, total, r) in enumerate(PLACES):
        p = W.WGrad(tokens_of(G, total, r), M, N, seed=90 + i)
        arms = {H1: p.arm(W.wgt(p.T, 1)), HP: p.arm(W.pair_halves(p.tiles)),
                FM: p.arm(W.wgt(p.T, 1), full_tail=True)}
        if i == 0:
            arms[H1 + " (control copy)"] = p.arm(W.wgt(p.T, 1))
        ref = arms[H1]().clone()
        snr = W.snr_db(p.reference(), ref)
        assert snr > 40, snr
        for k, c in arms.items():
            assert torch.equal(c(), ref), k
        notes.append(f"G={G} M={M} N={N} tok={total} {r}:1: T={p.T} snr={snr:.1f}")
        t = kb.time_arms(task, arms)
        place = {"op": "grouped_gemm_wgrad_bf16", "groups": G, "m": M, "n": N, "tokens": total, "skew": f"{r}:1",
                 "tiles": p.T, "remainder_tiles": sum(x["h"] for x in p.tiles)}
        points.append(kb.point(place, t[H1], t[HP], labels=(H1, HP), claim="a", original=i == 0, line=270))
        points.append(kb.point(place, t[H1], t[FM], labels=(H1, FM), claim=None, line=270))
        points.append(kb.point(place, t[FM], t[HP], labels=(FM, HP), claim=None, line=270))
        if i == 0:
            points.append(kb.point(place, t[H1], t[H1 + " (control copy)"], labels=(H1, H1 + " (control copy)"),
                                   control=True, line=270))
        del p, arms
        torch.cuda.empty_cache()
    return {"points": points, "finding": "; ".join(notes)}


if __name__ == "__main__":
    r = run()
    for p in r["points"]:
        print(kb.place_text(p["place"]), p["labels"], round(p["gap_pct"], 2), p["winner"], p.get("claim"))
