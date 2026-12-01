"""moe/grouped_scheduling.md §3 "Two schemes both called band-cyclic", XCD band deal on an M-split grouped GEMM.

line 136 (E12): "MXFP4 NT, 32 groups of 16 M blocks under uniform tokens. Run of 2 M blocks (one GROUP_M band):
~10% slower balanced. Run of 16 (one group): balanced 0-0.8% slower, heavy skew 4.5-6.1% faster. Run of 32: heavy
skew only 3-4% faster. Net +1.6% geomean, ... the heavy-vs-balanced penalty fell from 6.7-7.4% to 0-1.8%"
line 140 (E14): "a run is the M blocks of one group under uniform tokens, with at least 4 runs per XCD ... the bf16
grouped GEMM of E14 was faster at a band of 32 tiles ... than at wider bands; sweep the run length per kernel."

Turbo's MXFP4 / bf16 grouped NT kernels are not on this machine. The relation (run length of the XCD band deal
against eight contiguous XCD slices, the reference E12's changes are measured against) is measured on a minimal
bf16 Triton M-split grouped GEMM (grouped.py, 128x128x64 tiles, GROUP_M = 2 bands, one tile per workgroup) whose
arms differ only in the bid -> tile permutation (outputs bit-identical, checked). Runs are in M blocks of the group
(one M block = N/128 tiles). Routing: 'balanced' = equal tokens per group; 'heavy' = group 0 holds half the tokens,
the rest equal; 'moderate' = tokens ~ 1.1^-g.
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import kbcheck as kb

META = {"order": "moe__grouped_scheduling__03_3_two_schemes_both_called_band_cyclic",
        "page": "moe/grouped_scheduling.md", "statements": [136, 140]}
HERE = Path(__file__).resolve().parent
CLOCK = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"

# (G, tokens per group when balanced, N=K, routings)
PLACES = [(32, 2048, 2048, ("balanced", "moderate", "heavy")),   # E12's geometry: 32 groups x 16 M blocks
          (32, 2048, 1024, ("balanced", "heavy")),               # slab 2 MiB, under one XCD's 4 MiB L2
          (8, 8192, 2048, ("balanced", "heavy")),                # one group-run per XCD (< 4 runs per XCD)
          (32, 512, 2048, ("balanced",))]                        # 4 M blocks per group: a 16-block run spans 4 groups


def tokens_of(G, per, kind):
    total = G * per
    if kind == "balanced":
        return [per] * G
    if kind == "heavy":
        rest = total - total // 2
        t = [total // 2] + [rest // (G - 1)] * (G - 1)
    else:
        w = [1.1 ** -g for g in range(G)]
        t = [int(total * x / sum(w)) for x in w]
    t[-1] += total - sum(t)
    return t


def run():
    sys.path.insert(0, str(HERE))
    import torch
    import grouped as gr
    task = kb.Task(kb.schema_text(CLOCK, axes={"n": 1024, "k": 7168}, workloads=[{"m": 1}]))
    points, notes = [], []
    for G, per, nk, kinds in PLACES:
        for kind in kinds:
            prob = gr.MSplit(tokens_of(G, per, kind), nk, nk, seed=G + per)
            order = list(range(prob.T))
            tpm = prob.tiles_per_mblock
            arms = {"8 contiguous XCD slices": gr.slices8(order),
                    "band deal, run 2 M blocks (one GROUP_M band)": gr.deal(order, 2 * tpm),
                    "band deal, run 16 M blocks (one balanced group at 2048 tokens)": gr.deal(order, 16 * tpm),
                    "band deal, run 32 M blocks": gr.deal(order, 32 * tpm),
                    "identity order (bid % 8 round-robin)": gr.identity(order)}
            control = (G, per, nk, kind) == (32, 2048, 2048, "balanced")
            if control:
                arms["identity order (control copy)"] = gr.identity(order)
            calls = {k: prob.arm(p) for k, p in arms.items()}
            ref = calls["8 contiguous XCD slices"]().clone()
            snr = gr.snr_db(prob.reference(), ref)
            assert snr > 40, (G, per, nk, kind, snr)
            for k, c in calls.items():
                assert torch.equal(c(), ref), k
            notes.append(f"G={G} tok={per} nk={nk} {kind}: T={prob.T} snr={snr:.1f} dB, arms bit-identical")
            times = kb.time_arms(task, calls)
            place = {"op": "grouped_gemm_msplit_bf16", "groups": G, "tokens_per_group": per, "n": nk, "k": nk,
                     "routing": kind, "mblocks_per_group": (per + 127) // 128}
            orig = G == 32 and per == 2048 and nk == 2048
            ref_label = "8 contiguous XCD slices"
            for k in arms:
                if k == ref_label or "control" in k:
                    continue
                claim = None
                if orig and "run 2 " in k and kind == "balanced":
                    claim = "a"           # E12: run 2 ~10% slower balanced than the reference
                if orig and "run 16 " in k:
                    claim = {"balanced": "tie", "heavy": "b", "moderate": "b"}[kind]
                if orig and "run 32 " in k and kind == "heavy":
                    claim = "b"
                points.append(kb.point(place, times[ref_label], times[k], labels=(ref_label, k), claim=claim,
                                       original=orig, line=136))
            # line 140: group-aligned run against the narrower run of 2 M blocks (E14: narrow band of 32 tiles won)
            points.append(kb.point({**place, "q": "run16_vs_run2"},
                                   times["band deal, run 2 M blocks (one GROUP_M band)"],
                                   times["band deal, run 16 M blocks (one balanced group at 2048 tokens)"],
                                   labels=("band deal, run 2 M blocks", "band deal, run 16 M blocks"),
                                   claim="b" if (G, per) == (32, 2048) else None,   # group-aligned run, 4 runs per XCD
                                   original=False, line=140))
            if control:
                points.append(kb.point(place, times["identity order (bid % 8 round-robin)"],
                                       times["identity order (control copy)"],
                                       labels=("identity order", "identity order (control copy)"),
                                       control=True, line=136))
            del prob, calls
            torch.cuda.empty_cache()
    return {"points": points, "finding": "; ".join(notes)}


if __name__ == "__main__":
    import json
    r = run()
    for p in r["points"]:
        print(kb.place_text(p["place"]), p["labels"], round(p["gap_pct"], 2), p["winner"], p.get("claim"))
