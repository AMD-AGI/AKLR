"""moe/grouped_scheduling.md §7 "Two tiles per workgroup", lines 259, 262 (variable-K wgrad) and 265 (M-split NT
forward).

line 259 (E37): "With half-price M-tail bodies and whole-line `nt` folded stores in place, WGT = 2 gained 1.8-2.3
points on the 10x skew and 0.7-1.0 on moderate skew; without them it lost 0.7-1.2% on heavy skew. WGT 3 dropped the
heavy config to 0.872 and 4 was worse; run-to-run spread on heavy tripled."
line 262 (unmarked, Turbo's comment MX4:1112-1121): "one tile per workgroup beat WGT = 2 on three of four cells (up to
2.7% under skew) and lost 1.05% on one balanced cell; WGT 4 and 8 lost up to 7.5% under skew and 11.9% balanced"
line 265 (E38, E34): "Plain MXFP4 NT, two tiles per workgroup with one emitted body: 1.1-3.7% slower on all four
cells (0.9% on one cell in another build, 1.8% there with four tiles)."

Turbo's MXFP4 grouped wgrad / NT kernels are not on this machine. The relation (WGT tiles run back to back by one
workgroup against one tile per workgroup, same tile body, same tiles) is measured on wgt.py: bf16 Triton,
128x128x64 bodies, gpt-oss dims (2880: the M tail of the wgrad is a half-height 64-row body, the "half-price M tail").
Arms: one tile per workgroup; WGT 2 consecutive tiles; WGT 2 from opposite ends of the stream (tile b with T-1-b);
WGT 3; WGT 4. Outputs bit-identical across arms (torch.equal), SNR vs fp32 torch >= 40 dB.
Skew 'r:1': one group (first or last) has r times the tokens of each other group; total tokens fixed.
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import kbcheck as kb

META = {"order": "moe__grouped_scheduling__07_7_two_tiles_per_workgroup", "page": "moe/grouped_scheduling.md",
        "statements": [259, 262, 265]}
HERE = Path(__file__).resolve().parent
CLOCK = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
W1, W2, E2, W3, W4 = ("one tile per workgroup", "WGT 2, consecutive tiles", "WGT 2, opposite ends paired",
                      "WGT 3, consecutive tiles", "WGT 4, consecutive tiles")


def tokens_of(G, total, r, hot):
    if r == 1:
        return [total // G] * G
    base = total // (G - 1 + r)
    t = [base] * G
    t[0 if hot == "first" else G - 1] = total - base * (G - 1)
    return t


# (G, M, N, total tokens, skew r, hot)
WGRAD = [(32, 2880, 2880, 65536, 1, "none"), (32, 2880, 2880, 65536, 3, "first"),
         (32, 2880, 2880, 65536, 10, "first"), (32, 2880, 2880, 65536, 10, "last"),
         (32, 2880, 2880, 8192, 1, "none"), (4, 1024, 1024, 16384, 1, "none")]
# (G, N, K, tokens per group list)
FWD = [("bal 2048/expert", [2048] * 32), ("skew 10:1 hot first", tokens_of(32, 65536, 10, "first")),
       ("bal 128/expert", [128] * 32), ("ragged 40..1540/expert", [40 + (g * 397) % 1501 for g in range(32)])]


def run():
    sys.path.insert(0, str(HERE))
    import torch
    import wgt as W
    task = kb.Task(kb.schema_text(CLOCK, axes={"n": 1024, "k": 7168}, workloads=[{"m": 1}]))
    points, notes = [], []
    for i, (G, M, N, total, r, hot) in enumerate(WGRAD):
        p = W.WGrad(tokens_of(G, total, r, hot), M, N, seed=7 + i)
        arms = {W1: p.arm(W.wgt(p.T, 1)), W2: p.arm(W.wgt(p.T, 2)), E2: p.arm(W.ends2(p.T)),
                W3: p.arm(W.wgt(p.T, 3)), W4: p.arm(W.wgt(p.T, 4))}
        if i == 0:
            arms[W1 + " (control copy)"] = p.arm(W.wgt(p.T, 1))
        ref = arms[W1]().clone()
        snr = W.snr_db(p.reference(), ref)
        assert snr > 40, snr
        for k, c in arms.items():
            assert torch.equal(c(), ref), k
        notes.append(f"wgrad G={G} M={M} N={N} tok={total} {r}:1: T={p.T} snr={snr:.1f}")
        t = kb.time_arms(task, arms)
        place = {"op": "grouped_gemm_wgrad_bf16", "groups": G, "m": M, "n": N, "tokens": total,
                 "skew": f"{r}:1", "hot": hot, "tiles": p.T}
        orig = G == 32 and total == 65536
        # line 259 says WGT 2 wins under skew (with half-price M tails, as here); line 262 says WGT 1 mostly wins
        points.append(kb.point(place, t[W2], t[W1], labels=(W2, W1), claim="a" if r > 1 else None,
                               original=orig, line=259))
        points.append(kb.point(place, t[E2], t[W1], labels=(E2, W1), claim="a" if r > 1 else None, line=259))
        points.append(kb.point(place, t[W1], t[W3], labels=(W1, W3), claim="a", original=orig, line=259))
        points.append(kb.point(place, t[W1], t[W4], labels=(W1, W4), claim="a", original=orig, line=262))
        points.append(kb.point(place, t[W1], t[W2], labels=(W1, W2), claim="a", original=orig, line=262))
        if i == 0:
            points.append(kb.point(place, t[W1], t[W1 + " (control copy)"], labels=(W1, W1 + " (control copy)"),
                                   control=True, line=259))
        del p, arms
        torch.cuda.empty_cache()
    for i, (name, toks) in enumerate(FWD):
        p = W.MSplit(toks, 2880, 2880, seed=50 + i)
        arms = {W1: p.arm(W.wgt(p.T, 1)), W2: p.arm(W.wgt(p.T, 2)), E2: p.arm(W.ends2(p.T)),
                W4: p.arm(W.wgt(p.T, 4))}
        ref = arms[W1]().clone()
        snr = W.snr_db(p.reference(), ref)
        assert snr > 40, snr
        for k, c in arms.items():
            assert torch.equal(c(), ref), k
        notes.append(f"fwd {name}: T={p.T} snr={snr:.1f}")
        t = kb.time_arms(task, arms)
        place = {"op": "grouped_gemm_fwd_nt_bf16", "groups": 32, "n": 2880, "k": 2880, "tokens": sum(toks),
                 "tokens_per_group": name, "tiles": p.T}
        orig = i < 2
        points.append(kb.point(place, t[W1], t[W2], labels=(W1, W2), claim="a", original=orig, line=265))
        points.append(kb.point(place, t[W1], t[E2], labels=(W1, E2), claim="a", line=265))
        points.append(kb.point(place, t[W1], t[W4], labels=(W1, W4), claim="a", original=orig, line=265))
        del p, arms
        torch.cuda.empty_cache()
    return {"points": points, "finding": "; ".join(notes)}


if __name__ == "__main__":
    r = run()
    for p in r["points"]:
        print(kb.place_text(p["place"]), p["labels"], round(p["gap_pct"], 2), p["winner"], p.get("claim"))
