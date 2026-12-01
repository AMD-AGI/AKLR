"""Same as check_2.py at M = N = 1024 (64 tiles per group, fewer than the 256 CUs: a hot group's tiles cannot
fill the card, so its dispatch time sets the tail). moe/grouped_scheduling.md §3 "Two schemes both called band-cyclic", group interleave on a variable-K wgrad.

line 153 (E15, E16): "fp8 per-tensor wgrad at identity XCD order: group-contiguous dispatch was 20%, 34% and 59%
slower at 2:1, 4:1 and 32:1 skew than balanced. Interleaving cost 0.9% balanced and cut the 30:1 penalty from 46%
to 26%."
line 156 (E17): "It also dispatches a hot group's later bands late ... Combined with contiguous XCD slices it stacks
the hottest groups on XCD 0. MXFP8 wgrad: interleave plus 8 contiguous slices was the skew collapse; group-major
order with the identity XCD order took the heavy down config from 0.474 to 1.005 ... balanced from 0.955 to 1.001.
Group-major is longest-first whenever group sizes fall with group index."
line 162: "Do not interleave per tile."   line 163 (E18): "Turbo bf16 wgrad with `group = tile % G`: 1081 -> 833
TF/s balanced, 1048 -> 482 at 8:1 skew."

Turbo's fp8 / MXFP8 / bf16 grouped wgrad kernels are not on this machine. The relations are measured on a minimal
bf16 Triton variable-K wgrad (grouped.py: dW[g] = X_g^T dY_g, 128x128x64 tiles, one tile per workgroup, group-major
row-major tile list) whose arms differ only in the bid -> tile permutation (outputs bit-identical, checked):
    group-major          identity (tile = bid), the hardware's bid % 8 XCD order
    band interleave      tile row r (N/128 tiles, the band) of every group, then row r+1 (FP8:2024 style)
    per-tile interleave  group = tile % G
    interleave + slices  band interleave, then 8 contiguous XCD slices of that order (E17's collapse arm)
Skew 'r:1 hot first/last': one group (index 0 or G-1) has r times the tokens of each other group; total tokens fixed.
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import kbcheck as kb

META = {"order": "moe__grouped_scheduling__03_3_two_schemes_both_called_band_cyclic",
        "page": "moe/grouped_scheduling.md", "statements": [153, 156, 162, 163]}
HERE = Path(__file__).resolve().parent
CLOCK = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
MN = 1024
TOTAL = 65536
GM, BI, PT, IS = ("group-major, identity XCD", "band interleave (tile row), identity XCD",
                  "per-tile interleave (group = tile % G)", "band interleave + 8 contiguous XCD slices")


def tokens_of(G, r, hot):
    if r == 1:
        return [TOTAL // G] * G
    base = TOTAL // (G - 1 + r)
    t = [base] * G
    t[0 if hot == "first" else G - 1] = TOTAL - base * (G - 1)
    return t


def perms(G, tpg, tn):
    T = G * tpg
    import grouped as gr
    inter = gr.interleave(G, tpg, tn)
    return {GM: list(range(T)), BI: gr.identity(inter), PT: gr.interleave(G, tpg, 1), IS: gr.slices8(inter)}


# (G, skew r, hot position)
SKEWS = [(32, 8, "first"), (32, 32, "first"), (32, 8, "last"), (32, 32, "last")]


def run():
    sys.path.insert(0, str(HERE))
    import torch
    import grouped as gr
    task = kb.Task(kb.schema_text(CLOCK, axes={"n": 1024, "k": 7168}, workloads=[{"m": 1}]))
    points, notes = [], []
    bal = {}

    def make(G, r, hot):
        prob = gr.WGrad(tokens_of(G, r, hot), MN, MN, seed=G * 100 + r)
        ps = perms(G, prob.tpg, prob.tn)
        calls = {k: prob.arm(p) for k, p in ps.items()}
        ref = calls[GM]().clone()
        snr = gr.snr_db(prob.reference(), ref)
        assert snr > 40, (G, r, hot, snr)
        for k, c in calls.items():
            assert torch.equal(c(), ref), k
        notes.append(f"G={G} {r}:1 {hot}: T={prob.T} snr={snr:.1f} dB")
        return prob, calls

    for G in (32,):
        bal[G] = make(G, 1, "first")
    # balanced: every arm against group-major, and the control
    for G in (32,):
        prob, calls = bal[G]
        arms = dict(calls)
        if G == 32:
            arms[GM + " (control copy)"] = prob.arm(list(range(prob.T)))
        t = kb.time_arms(task, arms)
        place = {"op": "grouped_gemm_wgrad_bf16", "groups": G, "m": MN, "n": MN, "tokens": TOTAL,
                 "skew": "1:1", "hot": "none"}
        points.append(kb.point(place, t[GM], t[BI], labels=(GM, BI), claim="tie", original=False, line=153))
        points.append(kb.point(place, t[GM], t[IS], labels=(GM, IS), claim="a", line=156))
        points.append(kb.point(place, t[GM], t[PT], labels=(GM, PT), claim="a", original=False, line=163))
        if G == 32:
            points.append(kb.point(place, t[GM], t[GM + " (control copy)"], labels=(GM, GM + " (control copy)"),
                                   control=True, line=153))
    for G, r, hot in SKEWS:
        prob, calls = make(G, r, hot)
        bprob, bcalls = bal[G]
        arms = dict(calls)
        arms[GM + " @ balanced"] = bcalls[GM]
        arms[BI + " @ balanced"] = bcalls[BI]
        t = kb.time_arms(task, arms)
        place = {"op": "grouped_gemm_wgrad_bf16", "groups": G, "m": MN, "n": MN, "tokens": TOTAL,
                 "skew": f"{r}:1", "hot": hot}
        # skew penalty of each dispatch order (same kernel, balanced against skewed tokens, same total)
        points.append(kb.point({**place, "q": "skew penalty"}, t[GM + " @ balanced"], t[GM],
                               labels=(GM + " @ balanced", GM + " @ skewed"), claim="a",
                               original=False and hot == "first", line=153))
        points.append(kb.point({**place, "q": "skew penalty"}, t[BI + " @ balanced"], t[BI],
                               labels=(BI + " @ balanced", BI + " @ skewed"), claim=None, line=153))
        # interleave against group-major under skew
        points.append(kb.point(place, t[GM], t[BI], labels=(GM, BI),
                               claim="b" if r >= 8 else None, original=False and r == 32, line=153))
        points.append(kb.point(place, t[GM], t[IS], labels=(GM, IS), claim="a", original=False, line=156))
        points.append(kb.point(place, t[GM], t[PT], labels=(GM, PT), claim="a", original=False, line=163))
        del prob, calls
        torch.cuda.empty_cache()
    return {"points": points, "finding": "; ".join(notes)}


if __name__ == "__main__":
    r = run()
    for p in r["points"]:
        print(kb.place_text(p["place"]), p["labels"], round(p["gap_pct"], 2), p["winner"], p.get("claim"))
